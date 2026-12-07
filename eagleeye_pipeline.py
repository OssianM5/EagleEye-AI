import threading
import time

import cv2
import numpy as np
from pynq_dpu import DpuOverlay

# --- CONFIGURATION ---
CAM_INDEX = 0
FRAME_W, FRAME_H = 640, 480
ALPHA = 0.15          # Smooth tracking speed
BLUR_SCALE = 0.2      # Fast downscale factor for background blur
CONF_THRESH = 0.65    # Minimum face confidence
NMS_THRESH = 0.3      # Non-Maximum Suppression threshold
MAX_CANDIDATES = 200  # Keep only the best N cells before NMS
MODEL_PATH = "densebox_320_320.xmodel"

# ---------------------------------------------------------------------------
# 1. Load DPU bitstream and model
# ---------------------------------------------------------------------------
overlay = DpuOverlay("dpu.bit")
overlay.load_model(MODEL_PATH)

dpu = overlay.runner
input_tensors = dpu.get_input_tensors()
output_tensors = dpu.get_output_tensors()

in_shape = tuple(input_tensors[0].dims)  # (1, 320, 320, 3)
in_h, in_w = in_shape[1], in_shape[2]
in_fixpos = input_tensors[0].get_attr("fix_point")
in_scale = 2 ** in_fixpos

out_shapes = [tuple(t.dims) for t in output_tensors]
out_fixpos = [t.get_attr("fix_point") for t in output_tensors]
conf_idx = 0 if out_shapes[0][-1] == 2 else 1
bbox_idx = 1 - conf_idx
conf_scale = 2 ** (-out_fixpos[conf_idx])
bbox_scale = 2 ** (-out_fixpos[bbox_idx])

# DOUBLE BUFFERING: two sets of input/output buffers.
# While the DPU works on set A, the CPU prepares / decodes set B.
in_bufs = [[np.empty(in_shape, dtype=np.int8, order="C")] for _ in range(2)]
out_bufs = [
    [np.empty(out_shapes[0], dtype=np.int8, order="C"),
     np.empty(out_shapes[1], dtype=np.int8, order="C")]
    for _ in range(2)
]


# ---------------------------------------------------------------------------
# 2. Pre / post processing (split out so they can overlap with the DPU)
# ---------------------------------------------------------------------------
def preprocess(frame, dst):
    """Resize, center, quantize to int8 directly into the DPU input buffer."""
    img = cv2.resize(frame, (in_w, in_h)).astype(np.float32) - 128.0
    if in_fixpos > 2:
        img = img / 128.0
    dst[0][0] = np.clip(np.round(img * in_scale), -128, 127).astype(np.int8)


def postprocess(outs, orig_w, orig_h):
    """Decode DPU outputs into (x, y, w, h) of the largest face (vectorized)."""
    raw_conf = outs[conf_idx][0].astype(np.float32) * conf_scale  # (80, 80, 2)
    raw_bbox = outs[bbox_idx][0].astype(np.float32) * bbox_scale  # (80, 80, 4)

    # softmax over 2 classes == sigmoid of the difference (cheaper)
    probs = 1.0 / (1.0 + np.exp(-(raw_conf[..., 1] - raw_conf[..., 0])))

    ys, xs = np.where(probs > CONF_THRESH)
    if xs.size == 0:
        return None

    scores = probs[ys, xs]
    if xs.size > MAX_CANDIDATES:
        top = np.argpartition(scores, -MAX_CANDIDATES)[-MAX_CANDIDATES:]
        ys, xs, scores = ys[top], xs[top], scores[top]

    bb = raw_bbox[ys, xs]                      # (N, 4)
    sx = orig_w / float(in_w)
    sy = orig_h / float(in_h)
    x1 = ((xs * 4 + bb[:, 0]) * sx).astype(np.int32)
    y1 = ((ys * 4 + bb[:, 1]) * sy).astype(np.int32)
    x2 = ((xs * 4 + bb[:, 2]) * sx).astype(np.int32)
    y2 = ((ys * 4 + bb[:, 3]) * sy).astype(np.int32)
    ws = np.maximum(1, x2 - x1)
    hs = np.maximum(1, y2 - y1)

    boxes = np.stack([x1, y1, ws, hs], axis=1).tolist()
    idx = cv2.dnn.NMSBoxes(boxes, scores.tolist(), CONF_THRESH, NMS_THRESH)
    if len(idx) == 0:
        return None

    valid = [boxes[i] for i in np.array(idx).flatten()]
    return tuple(max(valid, key=lambda b: b[2] * b[3]))


# ---------------------------------------------------------------------------
# 3. Shared state between threads
# ---------------------------------------------------------------------------
class Shared:
    def __init__(self):
        self.lock = threading.Lock()
        self.frame = None        # latest camera frame
        self.frame_id = 0
        self.face = None         # latest detection
        self.det_fps = 0.0
        self.stop = threading.Event()


shared = Shared()


def capture_loop(cap):
    """Thread 1: read the camera as fast as possible, keep only the latest frame."""
    while not shared.stop.is_set():
        ret, frame = cap.read()
        if not ret:
            shared.stop.set()
            break
        with shared.lock:
            shared.frame = frame
            shared.frame_id += 1


def detect_loop():
    """Thread 2: pipelined DPU inference.

    Timeline per iteration (DPU never waits for the CPU):
        CPU: preprocess frame N+1        | DPU: running frame N
        CPU: wait(N) -> submit(N+1)
        CPU: postprocess results of N    | DPU: running frame N+1
    """
    cur = 0
    pending = None  # (job_id, buffer_index, orig_w, orig_h)
    last_id = -1
    t_prev = time.time()

    while not shared.stop.is_set():
        with shared.lock:
            frame, fid = shared.frame, shared.frame_id
        if frame is None or fid == last_id:
            time.sleep(0.001)
            continue
        last_id = fid
        h, w = frame.shape[:2]

        # (a) CPU preprocess while the DPU is still busy with the previous job
        preprocess(frame, in_bufs[cur])

        # (b) make sure the previous job is done, then immediately feed the DPU
        if pending is not None:
            dpu.wait(pending[0])
        job = dpu.execute_async(in_bufs[cur], out_bufs[cur])

        # (c) decode the previous result while the DPU runs the new job
        if pending is not None:
            _, pbuf, pw, ph = pending
            face = postprocess(out_bufs[pbuf], pw, ph)
            now = time.time()
            with shared.lock:
                shared.face = face
                shared.det_fps = 1.0 / max(1e-6, now - t_prev)
            t_prev = now

        pending = (job, cur, w, h)
        cur ^= 1

    # drain the last in-flight job
    if pending is not None:
        dpu.wait(pending[0])


# ---------------------------------------------------------------------------
# 4. Camera + start threads
# ---------------------------------------------------------------------------
cap = cv2.VideoCapture(CAM_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # ignored by some drivers, harmless

t_cap = threading.Thread(target=capture_loop, args=(cap,), daemon=True)
t_det = threading.Thread(target=detect_loop, daemon=True)
t_cap.start()
t_det.start()

focus_w = FRAME_W // 2
focus_h = FRAME_H // 2
focus_cx = float(FRAME_W // 2)
focus_cy = float(FRAME_H // 2)
target_cx, target_cy = focus_cx, focus_cy

prev_time = time.time()

# ---------------------------------------------------------------------------
# 5. Main thread: display only (blur + draw), never blocks on the DPU
# ---------------------------------------------------------------------------
try:
    while not shared.stop.is_set():
        with shared.lock:
            frame = shared.frame
            face = shared.face
            det_fps = shared.det_fps
        if frame is None:
            time.sleep(0.005)
            continue

        h, w = frame.shape[:2]

        fx1 = int(focus_cx - focus_w / 2)
        fy1 = int(focus_cy - focus_h / 2)
        fx2 = fx1 + focus_w
        fy2 = fy1 + focus_h

        if face is not None:
            bx, by, bw, bh = face
            out_of_focus = (bx < fx1) or (bx + bw > fx2) or (by < fy1) or (by + bh > fy2)
            if out_of_focus:
                target_cx = bx + bw / 2.0
                target_cy = by + bh / 2.0

        focus_cx = np.clip(ALPHA * target_cx + (1.0 - ALPHA) * focus_cx,
                           focus_w / 2, w - focus_w / 2)
        focus_cy = np.clip(ALPHA * target_cy + (1.0 - ALPHA) * focus_cy,
                           focus_h / 2, h - focus_h / 2)

        fx1 = int(focus_cx - focus_w / 2)
        fy1 = int(focus_cy - focus_h / 2)
        fx2 = fx1 + focus_w
        fy2 = fy1 + focus_h

        small = cv2.resize(frame, (0, 0), fx=BLUR_SCALE, fy=BLUR_SCALE)
        blurred_small = cv2.GaussianBlur(small, (15, 15), 0)
        output = cv2.resize(blurred_small, (w, h), interpolation=cv2.INTER_LINEAR)
        output[fy1:fy2, fx1:fx2] = frame[fy1:fy2, fx1:fx2]

        cv2.rectangle(output, (fx1, fy1), (fx2, fy2), (0, 255, 0), 2)
        if face is not None:
            bx, by, bw, bh = face
            cv2.rectangle(output, (bx, by), (bx + bw, by + bh), (255, 200, 0), 1)

        now = time.time()
        fps = 1.0 / max(1e-6, now - prev_time)
        prev_time = now
        cv2.putText(output, f"KR260 DPU | disp {fps:.1f} FPS | det {det_fps:.1f} FPS",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("EagleEye AI - KR260 DPU (pipelined)", output)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    shared.stop.set()
    t_cap.join(timeout=1.0)
    t_det.join(timeout=2.0)
    cap.release()
    cv2.destroyAllWindows()
    del dpu
    del overlay
