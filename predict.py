from ultralytics import YOLO

# model load
model = YOLO("yolov8n.pt")
#"runs/detect/train/weights/best.pt"
# image test
results = model.predict(
    source="dataset/images/train/video1.mp4_frame_200.jpg", 
    conf=0.2,
    save=True
)

print("Done")