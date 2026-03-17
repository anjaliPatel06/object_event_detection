import cv2
import torch
from tracker import track_objects
from features import get_center, compute_features
from model import EventModel

# load trained LSTM model
model = EventModel()
model.load_state_dict(torch.load("event_model.pth"))
model.eval()

cap = cv2.VideoCapture("videos/video1.mp4")

tracks = {}
prediction_buffer = {}

classes = ["normal", "risk", "accident"]

while True:
    ret, frame = cap.read()
    if not ret:
        break

    objects = track_objects(frame)

    for obj in objects:
        tid = obj["id"]
        box = obj["box"]

        center = get_center(box)

        if tid not in tracks:
            tracks[tid] = []

        tracks[tid].append(center)

        # keep last 15 points (for stability)
        if len(tracks[tid]) > 15:
            tracks[tid].pop(0)

        # DEBUG: check tracking
        print(f"ID: {tid}, Track length: {len(tracks[tid])}")

        # =============================
        # PREDICTION (LOWER THRESHOLD)
        # =============================
        if len(tracks[tid]) >= 5:
            seq = tracks[tid][-5:]
            features = compute_features(seq)

            if len(features) == 4:
                print("Running prediction...")

                x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)

                out = model(x)
                prob = torch.softmax(out, dim=1)

                pred = torch.argmax(prob, dim=1).item()
                conf = prob[0][pred].item()

                print(f"Prediction: {classes[pred]}, Confidence: {conf:.2f}")

                # smoothing (stability)
                if tid not in prediction_buffer:
                    prediction_buffer[tid] = []

                prediction_buffer[tid].append(pred)

                if len(prediction_buffer[tid]) > 5:
                    prediction_buffer[tid].pop(0)

                final_pred = max(
                    set(prediction_buffer[tid]),
                    key=prediction_buffer[tid].count
                )

                event = classes[final_pred]

                # severity logic
                if event == "accident":
                    if conf > 0.8:
                        severity = "HIGH"
                    elif conf > 0.5:
                        severity = "MEDIUM"
                    else:
                        severity = "LOW"
                else:
                    severity = "NONE"

                x1, y1, x2, y2 = box

                # draw output
                cv2.putText(frame, f"{event} {conf:.2f} {severity}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imshow("frame", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()