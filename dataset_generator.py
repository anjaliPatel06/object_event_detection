import cv2
import numpy as np
import os
from tracker import track_objects
from features import get_center, compute_features

# =========================
# LABEL MAP (file name based)
# =========================
def get_label(filename):
    filename = filename.lower()
    
    if "accident" in filename:
        return 2
    elif "risk" in filename:
        return 1
    else:
        return 0  # normal

# =========================

video_folder = "video1"

tracks = {}
X, y = [], []

for video_file in os.listdir(video_folder):
    video_path = os.path.join(video_folder, video_file)

    print("Processing:", video_file)

    cap = cv2.VideoCapture(video_path)

    CURRENT_LABEL = get_label(video_file)

    tracks = {}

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

            if len(tracks[tid]) >= 10:
                seq = tracks[tid][-10:]
                features = compute_features(seq)

                if len(features) == 9:
                    X.append(features)
                    y.append(CURRENT_LABEL)

    cap.release()

# =========================
# SAVE (append mode)
# =========================

X = np.array(X)
y = np.array(y)

try:
    old_X = np.load("data/X.npy")
    old_y = np.load("data/y.npy")

    X = np.concatenate([old_X, X])
    y = np.concatenate([old_y, y])

except:
    pass

np.save("data/X.npy", X)
np.save("data/y.npy", y)

print("Final Saved:", X.shape, y.shape)