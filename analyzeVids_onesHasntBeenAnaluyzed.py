import deeplabcut
from pathlib import Path

config_path = r"D:\1st_floor_maze-YC-2025-10-25\config.yaml"

video_folder = Path(r"X:\Research\Rat MATT\randomNumGen\muscimol_earlyPM-26spring\earlyAfternoonVids")  # ← 改这里

videos_to_run = []

for video in video_folder.rglob("*.mp4"):  # 支持子文件夹
    h5_files = list(video.parent.glob(video.stem + "DLC*.h5"))
    if not h5_files:
        videos_to_run.append(str(video))

print(f"需要跑的视频数量: {len(videos_to_run)}")

# optional: 看看哪些
for v in videos_to_run[:10]:
    print(v)

# 真正跑
deeplabcut.analyze_videos(
    config_path,
    videos_to_run,
    shuffle=2,
    save_as_csv=True
)