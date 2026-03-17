import supervision as sv
from ultralytics import YOLO

model = YOLO("runs/detect/train_final/weights/best.pt")
tracker = sv.ByteTrack()


def track_objects(frame):
    results = model(frame,verbose=False)[0]
    detections = sv.Detections.from_ultralytics(results)
    detections = tracker.update_with_detections(detections)

    objects = []

    for box, track_id, cls in zip(detections.xyxy, detections.tracker_id, detections.class_id):
        if track_id is None:
            continue

        label = model.names[int(cls)]

        if label in ["person", "car", "motorbike", "bus", "truck"]:
            x1, y1, x2, y2 = map(int, box)
            objects.append({
                "id": track_id,
                "label": label,
                "box": (x1, y1, x2, y2)
            })

    return objects