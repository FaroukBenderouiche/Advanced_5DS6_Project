import cv2, numpy as np
from ultralytics import YOLO
from device import select_device

VIDEO_IN = "lunge.mp4"          # your uploaded video
VIDEO_OUT = "squat_result.mp4"  # annotated output

_, DEVICE = select_device()
model = YOLO("yolo11n-pose.pt")
model.to(DEVICE)
cap = cv2.VideoCapture(VIDEO_IN)

fps = cap.get(cv2.CAP_PROP_FPS) or 30
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(VIDEO_OUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

def angle(a, b, c):
    a, b, c = map(np.array, (a, b, c))
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))

reps, stage, min_angle, msg = 0, "up", 180, ""
rep_log = []   # stores results per rep

cv2.namedWindow("coach", cv2.WINDOW_NORMAL)
cv2.resizeWindow("coach", 540, 960)   # adjust to fit your screen

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    r = model(frame, device=DEVICE, verbose=False)[0]
    annotated = r.plot()

    if r.keypoints is not None and len(r.keypoints.xy):
        kp = r.keypoints.xy[0].cpu().numpy()
        conf = r.keypoints.conf[0].cpu().numpy()
        if min(conf[[11, 13, 15]]) > 0.5:      # left leg
            knee = angle(kp[11], kp[13], kp[15])
            min_angle = min(min_angle, knee)
            if knee < 110 and stage == "up":
                stage = "down"
            elif knee > 160 and stage == "down":
                stage = "up"
                reps += 1
                msg = "Good depth!" if min_angle < 95 else "Go deeper"
                rep_log.append((reps, round(min_angle), msg))
                min_angle = 180
            cv2.putText(annotated, f"Knee: {int(knee)}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.putText(annotated, f"Reps: {reps}  {msg}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    out.write(annotated)
    cv2.imshow("coach", annotated)
    if cv2.waitKey(1) == 27:
        break

cap.release(); out.release(); cv2.destroyAllWindows()

print("\nSummary:")
for rep, depth, m in rep_log:
    print(f"Rep {rep}: lowest knee angle {depth} deg -> {m}")