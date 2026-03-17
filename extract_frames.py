import cv2
import os

video_folder = "videos"

output_folder = "frames"

# folder create karo agar exist nahi hai
os.makedirs(output_folder, exist_ok=True)

frame_interval = 5  

for video_name in os.listdir(video_folder):
    video_path = os.path.join(video_folder, video_name)

    cap = cv2.VideoCapture(video_path)

    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            frame_filename = f"{video_name}_frame_{frame_count}.jpg"
            frame_path = os.path.join(output_folder, frame_filename)

            cv2.imwrite(frame_path, frame)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"{video_name} → {saved_count} frames saved")

print("All videos processed")