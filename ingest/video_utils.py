import cv2
import os

def extract_frames(video_path, out_dir, every_n=30):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)

    idx = 0
    saved = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if idx % every_n == 0:
            cv2.imwrite(f"{out_dir}/frame_{saved:05d}.jpg", frame)
            saved += 1
        idx += 1

    cap.release()
