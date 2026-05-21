import pandas as pd
from pathlib import Path
import re


def extract_dlc_csv_info(csv_path):
    pattern = (
        r"(?P<animal>\d+)_"
        r"(?P<date>\d{4}-\d{2}-\d{2})_"
        r"(?P<h>\d{2})-(?P<m>\d{2})-(?P<s>\d{2})"
    )

    match = re.search(pattern, csv_path.name)

    if not match:
        return None

    time_seconds = (
        int(match.group("h")) * 3600
        + int(match.group("m")) * 60
        + int(match.group("s"))
    )

    return {
        "animal_id": match.group("animal"),
        "date": match.group("date"),
        "time_seconds": time_seconds,
        "dlc_csv_path": str(csv_path),
    }


def add_dlc_to_merged(merged_df, dlc_folders):
    merged_df = merged_df.copy()
    dlc_folders = [Path(p) for p in dlc_folders]

    records = []

    for folder in dlc_folders:
        for csv_path in folder.glob("*DLC*.csv"):
            info = extract_dlc_csv_info(csv_path)
            if info is not None:
                records.append(info)

    video_df = pd.DataFrame(records)

    print(f"Found {len(video_df)} DLC csv files.")

    merged_df["animal_id_for_merge"] = merged_df["animal_id_for_merge"].astype(str)
    merged_df["behavior_date"] = pd.to_datetime(
        merged_df["behavior_date"]
    ).dt.strftime("%Y-%m-%d")
    merged_df["session_from_file"] = (
        merged_df["session_from_file"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    matched_paths = []
    match_notes = []

    for _, row in merged_df.iterrows():
        animal = row["animal_id_for_merge"]
        date = row["behavior_date"]
        session = row["session_from_file"]

        candidates = video_df[
            (video_df["animal_id"] == animal)
            & (video_df["date"] == date)
        ].copy()

        if candidates.empty:
            matched_paths.append("")
            match_notes.append("NO_VIDEO_FOUND")
            continue

        if len(candidates) == 1:
            matched_paths.append(candidates.iloc[0]["dlc_csv_path"])
            match_notes.append("ONLY_ONE_VIDEO")
            continue

        candidates = candidates.sort_values("time_seconds").reset_index(drop=True)

        if session == "s1":
            matched_paths.append(candidates.iloc[0]["dlc_csv_path"])
            match_notes.append("MULTI_VIDEO_S1_EARLIER")
        elif session == "s2":
            matched_paths.append(candidates.iloc[-1]["dlc_csv_path"])
            match_notes.append("MULTI_VIDEO_S2_LATER")
        else:
            matched_paths.append("")
            match_notes.append(f"UNKNOWN_SESSION_{session}")

    merged_df["dlc_csv_path"] = matched_paths
    merged_df["dlc_match_note"] = match_notes

    return merged_df