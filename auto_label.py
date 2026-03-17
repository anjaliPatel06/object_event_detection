from ultralytics import YOLO
import os

# pretrained model load
model = YOLO("yolov8n.pt")

# input images folder
image_folder = "frames"

#  output labels folder
label_folder = "labels"

os.makedirs(label_folder, exist_ok=True)

for img_name in os.listdir(image_folder):
    img_path = os.path.join(image_folder, img_name)

    results = model(img_path)[0]

    boxes = results.boxes.xyxy.cpu().numpy()
    classes = results.boxes.cls.cpu().numpy()
    names = model.names

    h, w = results.orig_shape

    label_file = os.path.join(label_folder, img_name.replace(".jpg", ".txt"))

    with open(label_file, "w") as f:
        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes[i]
            cls = int(classes[i])

            # YOLO format convert
            x_center = ((x1 + x2) / 2) / w
            y_center = ((y1 + y2) / 2) / h
            width = (x2 - x1) / w
            height = (y2 - y1) / h

            f.write(f"{cls} {x_center} {y_center} {width} {height}\n")

    print(f"Labeled: {img_name}")

print(" Auto labeling done!")