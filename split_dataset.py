import os
import shutil
import random

# source folders
image_folder = "frames"
label_folder = "labels"

# destination folders
base_path = "dataset"

train_img = os.path.join(base_path, "images/train")
val_img = os.path.join(base_path, "images/val")

train_lbl = os.path.join(base_path, "labels/train")
val_lbl = os.path.join(base_path, "labels/val")

# folders create karo
for path in [train_img, val_img, train_lbl, val_lbl]:
    os.makedirs(path, exist_ok=True)

#  all images list
images = [f for f in os.listdir(image_folder) if f.endswith(".jpg")]

# shuffle
random.shuffle(images)

#  split ratio (80-20)
split_ratio = 0.8
split_index = int(len(images) * split_ratio)

train_files = images[:split_index]
val_files = images[split_index:]

# copy function
def copy_files(file_list, img_dest, lbl_dest):
    for file in file_list:
        img_src = os.path.join(image_folder, file)
        lbl_src = os.path.join(label_folder, file.replace(".jpg", ".txt"))

        if os.path.exists(lbl_src):  # ensure label exists
            shutil.copy(img_src, os.path.join(img_dest, file))
            shutil.copy(lbl_src, os.path.join(lbl_dest, file.replace(".jpg", ".txt")))

# copy train
copy_files(train_files, train_img, train_lbl)

# copy val
copy_files(val_files, val_img, val_lbl)

print("Dataset split done!")
print(f"Train images: {len(train_files)}")
print(f"Val images: {len(val_files)}")