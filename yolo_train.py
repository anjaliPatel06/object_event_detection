from ultralytics import YOLO

# pretrained model load
model = YOLO("yolov8n.pt")

#  training
model.train(
    data="data.yaml",
    epochs=25,     
    imgsz=640,    
    batch=4,       
    name="train_final"
)