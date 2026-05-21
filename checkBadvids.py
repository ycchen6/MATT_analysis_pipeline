from pathlib import Path
import cv2

folder = Path(r"X:\Research\Rat MATT\randomNumGen\muscimol_earlyPM-26spring\earlyAfternoonVids")

bad_videos = []

for video in folder.glob("*.mp4"):
    cap = cv2.VideoCapture(str(video))
    ok = cap.isOpened()
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ret, frame = cap.read()
    cap.release()

    if (not ok) or frame_count <= 0 or (not ret):
        bad_videos.append(video)

print("Bad videos:")
for v in bad_videos:
    print(v)