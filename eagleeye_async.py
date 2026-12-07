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
PROFILE = True        # Print average time per stage every 2 seconds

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

input_data = [np.empty(in_shape, dtype=np.int8, order="C")]
output_data = [
    np.empty(out_shapes[0], dtype=np.int8, order="C"),
    np.empty(out_shapes[1], dtype=np.int8, order="C"),
]


def preprocess(frame):
    img = cv2.resize(frame, (in_w, in_h)).astype(np.float32) - 128.0
    if in_fixpos > 2:
        img = img / 128.0
    input_data[0][0] = np.clip(np.round(img * in_scale), -128, 127).astype(np.int8)


def postprocess(orig_w, orig_h):
    """Vectorized decode of the DPU output -> (x, y, w, h) of largest face."""
    raw_conf = output_data[conf_idx][0].astype(np.float32) * conf_scale
    raw_bbox = output_data[bbox_idx][0].astype(np.float32) * bbox_scale

    # softmax over 2 classes == sigmoid of the difference
    probs = 1.0 / (1.0 + np.exp(-(raw_conf[..., 1] - raw_conf[..., 0])))

    ys, xs = np.where(probs > CONF_THRESH)
    if xs.size == 0:
        return None

    scores = probs[ys, xs]
    if xs.size > MAX_CANDIDATES:
        top = np.argpartition(scores, -MAX_CANDIDATES)[-MAX_CANDIDATES:]
        ys, xs, scores = ys[top], xs[top], scores[top]

    bb = raw_bbox[ys, xs]
    sx = orig_w / float(in_w)
    sy = orig_h / float(in_h)
    x1 = ((xs * 4 + bb[:, 0]) * sx).astype(np.int32)
    y1 = ((ys * 4 + bb[:, 1]) * sy).astype(np.int32)
    x2 = ((xs * 4 + bb[:, 2]) * sx).astype(np.int32)
    y2 = ((ys * 4 + bb[:, 3]) * sy).astype(np.int32)
    boxes = np.stack([x1, y1, np.maximum(1, x2 - x1), np.maximum(1, y2 - y1)],
                     axis=1).tolist()

    idx = cv2.dnn.NMSBoxes(boxes, scores.tolist(), CONF_THRESH, NMS_THRESH)
    if len(idx) == 0:
        return None
    valid = [boxes[i] for i in np.array(idx).flatten()]
    return tuple(max(valid, key=lambda b: b[2] * b[3]))


# 2. Camera
cap = cv2.VideoCapture(CAM_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

focus_w = FRAME_W // 2
focus_h = FRAME_H // 2
focus_cx = float(FRAME_W // 2)
focus_cy = float(FRAME_H // 2)
target_cx, target_cy = focus_cx, focus_cy

face = None  # result from the previous frame (used while the DPU works on the current one)
prev_time = time.time()
acc = {"read": 0.0, "pre": 0.0, "render": 0.0, "wait": 0.0, "post": 0.0}
n_frames = 0
t_report = time.time()

try:
    while True:
        t0 = time.time()
        ret, frame = cap.read()
        if not ret:
            break
        t1 = time.time()
        h, w = frame.shape[:2]

        # --- CPU: prepare input, then launch the DPU (returns immediately) ---
        preprocess(frame)
        t2 = time.time()
        job_id = dpu.execute_async(input_data, output_data)

        # --- CPU: render while the DPU is computing (uses previous face result) ---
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
        cv2.putText(output, f"KR260 DPU | {fps:.1f} FPS", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("EagleEye AI - KR260 DPU", output)
        key = cv2.waitKey(1) & 0xFF
        t3 = time.time()

        # --- DPU result is needed now ---
        dpu.wait(job_id)
        t4 = time.time()
        face = postprocess(w, h)
        t5 = time.time()

        if key == ord("q"):
            break

        if PROFILE:
            acc["read"] += t1 - t0
            acc["pre"] += t2 - t1
            acc["render"] += t3 - t2
            acc["wait"] += t4 - t3
            acc["post"] += t5 - t4
            n_frames += 1
            if t5 - t_report >= 2.0:
                print("avg ms/frame: " + " | ".join(
                    f"{k} {1000 * v / n_frames:.1f}" for k, v in acc.items()))
                acc = {k: 0.0 for k in acc}
                n_frames = 0
                t_report = t5
finally:
    cap.release()
    cv2.destroyAllWindows()
    del dpu
    del overlay
