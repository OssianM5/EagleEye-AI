"""
EagleEye AI - KR260 DPU face-tracking focus window (optimized version)

Changes vs. the original:
  - Camera is read in a background thread (cap.read() no longer blocks the loop)
  - Preprocessing uses a 256-entry lookup table instead of float math
  - Postprocessing thresholds the raw int8 logits; exp/decode only on candidates
  - Feature-map stride is computed from the tensor shapes (no hard-coded 4)
  - Optional detection every N frames (DETECT_EVERY)
  - Cheaper background blur, plain-Python scalar math, smoothed FPS
  - Working per-stage profiler (PROFILE = True)
  - Black background with only the sharp focus window (no blur), drawn into
    one reused buffer instead of allocating a new image every frame
  - Focus window size is based on the resolution the camera really delivers
"""
import threading
import time

import cv2
import numpy as np
from pynq_dpu import DpuOverlay

# --- CONFIGURATION ---
CAM_INDEX = 0
FRAME_W, FRAME_H = 440, 400  # requested; camera may pick the nearest mode it supports
ALPHA = 0.15          # Smooth tracking speed
CONF_THRESH = 0.65    # Minimum face confidence
NMS_THRESH = 0.3      # Non-Maximum Suppression threshold
MAX_CANDIDATES = 200  # Keep only the best N cells before NMS
DETECT_EVERY = 10      # Run face detection every N frames (2-3 is usually fine)
SHOW_WINDOW = True    # False = no imshow (headless benchmark, stop with Ctrl+C)
MODEL_PATH = "densebox_320_320.xmodel"
PROFILE = True        # Print average time per stage every 2 seconds

cv2.setUseOptimized(True)
cv2.setNumThreads(4)  # KR260 has 4x Cortex-A53

# 1. Load DPU
overlay = DpuOverlay("dpu.bit")
overlay.load_model(MODEL_PATH)

dpu = overlay.runner
input_tensors = dpu.get_input_tensors()
output_tensors = dpu.get_output_tensors()

in_shape = tuple(input_tensors[0].dims)
in_h, in_w = in_shape[1], in_shape[2]
in_fixpos = input_tensors[0].get_attr("fix_point")
in_scale = 2 ** in_fixpos

out_shapes = [tuple(t.dims) for t in output_tensors]
out_fixpos = [t.get_attr("fix_point") for t in output_tensors]
conf_idx = 0 if out_shapes[0][-1] == 2 else 1
bbox_idx = 1 - conf_idx
conf_scale = 2 ** (-out_fixpos[conf_idx])
bbox_scale = 2 ** (-out_fixpos[bbox_idx])

# Feature-map stride (320 input / 80 grid = 4 for densebox_320)
grid_h, grid_w = out_shapes[bbox_idx][1], out_shapes[bbox_idx][2]
stride_x = in_w / float(grid_w)
stride_y = in_h / float(grid_h)

input_data = [np.empty(in_shape, dtype=np.int8, order="C")]
output_data = [
    np.empty(out_shapes[0], dtype=np.int8, order="C"),
    np.empty(out_shapes[1], dtype=np.int8, order="C"),
]

# --- Preprocessing lookup table: uint8 pixel -> int8 DPU value ---
# NOTE: the "/128 when fix_point > 2" rule is kept from the original code;
# verify it against densebox's real preprocessing (mean/scale) for your model.
_v = np.arange(256, dtype=np.float32) - 128.0
if in_fixpos > 2:
    _v /= 128.0
PRE_LUT = np.clip(np.round(_v * in_scale), -128, 127).astype(np.int8).view(np.uint8)
in_view = input_data[0][0].view(np.uint8)  # same memory, seen as uint8

# softmax(2 classes) > T  <=>  (logit1 - logit0) > log(T / (1 - T))
# Expressed in raw int8 units so no float/exp is needed for the full grid.
LOGIT_THR_RAW = np.log(CONF_THRESH / (1.0 - CONF_THRESH)) / conf_scale


def preprocess(frame):
    resized = cv2.resize(frame, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
    in_view[...] = cv2.LUT(resized, PRE_LUT)


def postprocess(orig_w, orig_h):
    """Decode DPU output -> (x, y, w, h) of the largest face, or None."""
    conf = output_data[conf_idx][0]
    diff = conf[..., 1].astype(np.int16) - conf[..., 0]

    ys, xs = np.nonzero(diff > LOGIT_THR_RAW)
    if xs.size == 0:
        return None

    logits = diff[ys, xs].astype(np.float32) * conf_scale
    if xs.size > MAX_CANDIDATES:
        top = np.argpartition(logits, -MAX_CANDIDATES)[-MAX_CANDIDATES:]
        ys, xs, logits = ys[top], xs[top], logits[top]
    scores = 1.0 / (1.0 + np.exp(-logits))

    bb = output_data[bbox_idx][0][ys, xs].astype(np.float32) * bbox_scale
    sx = orig_w / float(in_w)
    sy = orig_h / float(in_h)
    cx = xs * stride_x
    cy = ys * stride_y
    x1 = ((cx + bb[:, 0]) * sx).astype(np.int32)
    y1 = ((cy + bb[:, 1]) * sy).astype(np.int32)
    x2 = ((cx + bb[:, 2]) * sx).astype(np.int32)
    y2 = ((cy + bb[:, 3]) * sy).astype(np.int32)
    boxes = np.stack([x1, y1, np.maximum(1, x2 - x1), np.maximum(1, y2 - y1)],
                     axis=1).tolist()

    idx = cv2.dnn.NMSBoxes(boxes, scores.tolist(), CONF_THRESH, NMS_THRESH)
    if len(idx) == 0:
        return None
    valid = [boxes[i] for i in np.array(idx).flatten()]
    return tuple(max(valid, key=lambda b: b[2] * b[3]))


class FrameGrabber:
    """Reads the camera in a background thread; read() returns only new frames."""

    def __init__(self, cap):
        self.cap = cap
        self.cond = threading.Condition()
        self.frame = None
        self.seq = 0
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.running:
            ok, f = self.cap.read()  # OpenCV releases the GIL here
            with self.cond:
                if ok:
                    self.frame = f
                    self.seq += 1
                else:
                    self.running = False
                self.cond.notify_all()

    def read(self, last_seq, timeout=1.0):
        """Wait for a frame newer than last_seq. Returns (frame or None, seq)."""
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq or not self.running,
                               timeout)
            if self.seq != last_seq:
                return self.frame, self.seq
            return None, last_seq

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.0)


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


# 2. Camera
cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_V4L2)  # force V4L2 (no OBSENSOR fallback)
if not cap.isOpened():
    raise RuntimeError(
        f"Cannot open camera /dev/video{CAM_INDEX}. Is another script/kernel "
        "still using it? Check with: ls /dev/video* and v4l2-ctl --list-devices")
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always get the freshest frame

# Use the resolution the camera actually delivers (it may ignore 440x400)
ok, first = cap.read()
if not ok:
    raise RuntimeError("Camera opened but returned no frame")
cam_h, cam_w = first.shape[:2]
print(f"Camera resolution: {cam_w}x{cam_h} (requested {FRAME_W}x{FRAME_H})")

grabber = FrameGrabber(cap)

output = np.zeros((cam_h, cam_w, 3), dtype=np.uint8)  # reused every frame

focus_w = cam_w // 2
focus_h = cam_h // 2
focus_cx = float(cam_w // 2)
focus_cy = float(cam_h // 2)
target_cx, target_cy = focus_cx, focus_cy

face = None      # latest detection result (used while the DPU works on the next one)
job_id = None
last_seq = 0
frame_idx = 0
fps = 0.0
prev_time = time.perf_counter()

acc = {"read": 0.0, "pre": 0.0, "render": 0.0, "wait": 0.0, "post": 0.0}
n_frames = 0
t_report = time.perf_counter()

try:
    while True:
        t0 = time.perf_counter()
        frame, last_seq = grabber.read(last_seq)
        if frame is None:
            if not grabber.running:
                break
            continue
        t1 = time.perf_counter()
        h, w = frame.shape[:2]

        # --- CPU: prepare input, then launch the DPU (returns immediately) ---
        run_detection = (frame_idx % DETECT_EVERY) == 0
        if run_detection:
            preprocess(frame)
            t2 = time.perf_counter()
            job_id = dpu.execute_async(input_data, output_data)
        else:
            t2 = time.perf_counter()

        # --- CPU: render while the DPU is computing (uses latest face result) ---
        fx1 = int(focus_cx - focus_w / 2)
        fy1 = int(focus_cy - focus_h / 2)
        fx2 = fx1 + focus_w
        fy2 = fy1 + focus_h

        if face is not None:
            bx, by, bw, bh = face
            if bx < fx1 or bx + bw > fx2 or by < fy1 or by + bh > fy2:
                target_cx = bx + bw / 2.0
                target_cy = by + bh / 2.0

        focus_cx = clamp(ALPHA * target_cx + (1.0 - ALPHA) * focus_cx,
                         focus_w / 2, w - focus_w / 2)
        focus_cy = clamp(ALPHA * target_cy + (1.0 - ALPHA) * focus_cy,
                         focus_h / 2, h - focus_h / 2)

        fx1 = int(focus_cx - focus_w / 2)
        fy1 = int(focus_cy - focus_h / 2)
        fx2 = fx1 + focus_w
        fy2 = fy1 + focus_h

        # Black canvas + sharp focus window (buffer reused, no new allocation)
        if output.shape[:2] != (h, w):
            output = np.zeros((h, w, 3), dtype=np.uint8)
        else:
            output.fill(0)
        output[fy1:fy2, fx1:fx2] = frame[fy1:fy2, fx1:fx2]

        cv2.rectangle(output, (fx1, fy1), (fx2, fy2), (0, 255, 0), 2)
        if face is not None:
            bx, by, bw, bh = face
            cv2.rectangle(output, (bx, by), (bx + bw, by + bh), (255, 200, 0), 1)

        now = time.perf_counter()
        inst = 1.0 / max(1e-6, now - prev_time)
        fps = inst if fps == 0.0 else 0.9 * fps + 0.1 * inst
        prev_time = now
        cv2.putText(output, f"KR260 DPU | {fps:.1f} FPS", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        key = -1
        if SHOW_WINDOW:
            cv2.imshow("EagleEye AI - KR260 DPU", output)
            key = cv2.waitKey(1) & 0xFF
        t3 = time.perf_counter()

        # --- DPU result is needed now ---
        if job_id is not None:
            dpu.wait(job_id)
            job_id = None
            t4 = time.perf_counter()
            face = postprocess(w, h)
            t5 = time.perf_counter()
        else:
            t4 = t5 = t3

        frame_idx += 1

        if PROFILE:
            for k, dt in zip(acc, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4)):
                acc[k] += dt
            n_frames += 1
            if t5 - t_report > 2.0:
                print(" | ".join(f"{k} {1000 * v / n_frames:.1f}ms"
                                 for k, v in acc.items())
                      + f" | {fps:.1f} FPS")
                acc = dict.fromkeys(acc, 0.0)
                n_frames = 0
                t_report = t5

        if key == ord("q"):
            break
except KeyboardInterrupt:
    pass
finally:
    if job_id is not None:
        dpu.wait(job_id)  # never free the DPU with a job still running
    grabber.stop()
    cap.release()
    cv2.destroyAllWindows()
    del dpu
    del overlay
