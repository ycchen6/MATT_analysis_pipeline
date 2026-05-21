from pathlib import Path
import pandas as pd
import numpy as np


# =========================================================
# USER SETTINGS
# =========================================================

MASTER_EXCEL_PATH = Path(
    r"C:\Users\yc24b\Desktop\2026MuscimolProject\complete_behavioral_summary.xlsx"
)

SESSION_EXCEL_FOLDER = Path(
    r"C:\Users\yc24b\Desktop\2026MuscimolProject\entered_files"
)

OUTPUT_MASTER_PATH = Path(
    r"C:\Users\yc24b\Desktop\2026MuscimolProject\center_occupancy_velocity_mps_stop_threshold10.xlsx"
)

# Circle definition
CENTER_X = 314
CENTER_Y = 268
RADIUS = 65

# DLC bodypart used to define rat position
BODY_PART = "head"

# DLC video fps
FPS = 20.0

# DLC likelihood cutoff
MIN_LIKELIHOOD = 0.75

# For Observed = 0 trials, assume 30 sec in circle
OBSERVED_ZERO_ASSUMED_TIME_SEC = 30.0

# Real-world scale conversion
# Maze radius in video ~= 230 px, real maze diameter = 1.5 m
MAZE_RADIUS_PIXELS = 230
MAZE_DIAMETER_METERS = 1.5
METERS_PER_PIXEL = MAZE_DIAMETER_METERS / (MAZE_RADIUS_PIXELS * 2)

# Movement settings
# 7.5 px/s ~= 0.0245 m/s, rounded to 0.025 m/s
STOP_SPEED_THRESHOLD_M_PER_SEC = 0.025


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def parse_time_to_seconds(value):
    if pd.isna(value):
        return np.nan

    if isinstance(value, pd.Timestamp):
        return value.hour * 3600 + value.minute * 60 + value.second

    if hasattr(value, "hour") and hasattr(value, "minute") and hasattr(value, "second"):
        return value.hour * 3600 + value.minute * 60 + value.second

    text = str(value).strip()

    if text == "" or text.lower() in ["nan", "none", "na"]:
        return np.nan

    text = text.replace("，", ",")
    text = text.replace(":", ",")

    parts = [p.strip() for p in text.split(",") if p.strip() != ""]

    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return np.nan

    if len(nums) == 3:
        h, m, s = nums
        return h * 3600 + m * 60 + s

    if len(nums) == 2:
        m, s = nums
        return m * 60 + s

    if len(nums) == 1:
        return nums[0]

    return np.nan


def find_column_case_insensitive(df, possible_names):
    lower_map = {str(c).strip().lower(): c for c in df.columns}

    for name in possible_names:
        key = name.strip().lower()
        if key in lower_map:
            return lower_map[key]

    raise KeyError(
        f"Could not find any of these columns: {possible_names}\n"
        f"Existing columns are: {list(df.columns)}"
    )


def load_dlc_csv(dlc_csv_path, bodypart=BODY_PART):
    dlc_csv_path = Path(dlc_csv_path)

    if not dlc_csv_path.exists():
        raise FileNotFoundError(f"DLC csv not found: {dlc_csv_path}")

    df = pd.read_csv(dlc_csv_path, header=[0, 1, 2])

    if df.columns[0][0] == "scorer":
        df = df.iloc[:, 1:]

    scorer = df.columns[0][0]
    available_bodyparts = list(dict.fromkeys(df.columns.get_level_values(1)))

    if bodypart not in available_bodyparts:
        raise KeyError(
            f"Bodypart '{bodypart}' not found in DLC csv: {dlc_csv_path.name}\n"
            f"Available bodyparts: {available_bodyparts}"
        )

    x = pd.to_numeric(df[(scorer, bodypart, "x")], errors="coerce").to_numpy()
    y = pd.to_numeric(df[(scorer, bodypart, "y")], errors="coerce").to_numpy()

    if (scorer, bodypart, "likelihood") in df.columns:
        likelihood = pd.to_numeric(
            df[(scorer, bodypart, "likelihood")],
            errors="coerce"
        ).to_numpy()
    else:
        likelihood = np.ones(len(x))

    return x, y, likelihood


def compute_trial_center_occupancy(
    x,
    y,
    likelihood,
    start_sec,
    end_sec,
    fps=FPS,
    center_x=CENTER_X,
    center_y=CENTER_Y,
    radius=RADIUS,
    min_likelihood=MIN_LIKELIHOOD,
):
    if pd.isna(start_sec) or pd.isna(end_sec):
        return None

    if end_sec <= start_sec:
        return None

    n_frames = len(x)

    start_frame = int(np.floor(start_sec * fps))
    end_frame = int(np.ceil(end_sec * fps))

    start_frame = max(0, start_frame)
    end_frame = min(n_frames, end_frame)

    if end_frame <= start_frame:
        return None

    trial_x = x[start_frame:end_frame]
    trial_y = y[start_frame:end_frame]
    trial_likelihood = likelihood[start_frame:end_frame]

    valid = ~np.isnan(trial_x) & ~np.isnan(trial_y)

    if min_likelihood is not None:
        valid = valid & (trial_likelihood >= min_likelihood)

    dx = trial_x - center_x
    dy = trial_y - center_y

    inside = (dx ** 2 + dy ** 2) <= radius ** 2

    inside_frames = int(np.sum(inside & valid))
    inside_time_sec = inside_frames / fps

    return {
        "inside_time_sec": inside_time_sec,
    }


def compute_trial_movement_metrics(
    x,
    y,
    likelihood,
    start_sec,
    end_sec,
    fps=FPS,
    min_likelihood=MIN_LIKELIHOOD,
    stop_speed_threshold=STOP_SPEED_THRESHOLD_M_PER_SEC,
):
    if pd.isna(start_sec) or pd.isna(end_sec):
        return None

    if end_sec <= start_sec:
        return None

    n_frames = len(x)

    start_frame = int(np.floor(start_sec * fps))
    end_frame = int(np.ceil(end_sec * fps))

    start_frame = max(0, start_frame)
    end_frame = min(n_frames, end_frame)

    if end_frame - start_frame < 2:
        return None

    trial_x = x[start_frame:end_frame]
    trial_y = y[start_frame:end_frame]
    trial_likelihood = likelihood[start_frame:end_frame]

    valid = ~np.isnan(trial_x) & ~np.isnan(trial_y)

    if min_likelihood is not None:
        valid = valid & (trial_likelihood >= min_likelihood)

    dx = np.diff(trial_x)
    dy = np.diff(trial_y)

    speed_px_per_sec = np.sqrt(dx ** 2 + dy ** 2) * fps
    speed_m_per_sec = speed_px_per_sec * METERS_PER_PIXEL

    valid_speed = valid[:-1] & valid[1:] & ~np.isnan(speed_m_per_sec)

    if np.sum(valid_speed) == 0:
        return {
            "movement_only_velocity_m_per_sec": np.nan,
            "stopped_time_sec": np.nan,
        }

    valid_speeds = speed_m_per_sec[valid_speed]

    moving = valid_speeds > stop_speed_threshold
    stopped = valid_speeds <= stop_speed_threshold

    if np.sum(moving) > 0:
        movement_only_velocity = float(np.mean(valid_speeds[moving]))
    else:
        movement_only_velocity = 0.0

    stopped_time_sec = float(np.sum(stopped) / fps)

    return {
        "movement_only_velocity_m_per_sec": movement_only_velocity,
        "stopped_time_sec": stopped_time_sec,
    }


def summarize_average_inside_time(real_trial_df, adjusted_trial_df):
    if real_trial_df.empty:
        n_real_trials = 0
        average_time = np.nan
        average_time_exclude_first = np.nan
        movement_only_velocity = np.nan
        stopped_time = np.nan
    else:
        n_real_trials = len(real_trial_df)
        average_time = real_trial_df["inside_time_sec"].mean()

        if len(real_trial_df) > 1:
            average_time_exclude_first = real_trial_df.iloc[1:]["inside_time_sec"].mean()
        else:
            average_time_exclude_first = np.nan

        movement_only_velocity = real_trial_df["movement_only_velocity_m_per_sec"].mean()
        stopped_time = real_trial_df["stopped_time_sec"].mean()

    if adjusted_trial_df.empty:
        n_adjusted_trials = 0
        n_observed_zero_trials = 0
        adjusted_average_time = np.nan
        adjusted_average_time_exclude_first = np.nan
    else:
        n_adjusted_trials = len(adjusted_trial_df)
        n_observed_zero_trials = int(
            (adjusted_trial_df["trial_type"] == "observed_0_assumed_30_sec").sum()
        )

        adjusted_average_time = adjusted_trial_df["inside_time_sec"].mean()

        if len(adjusted_trial_df) > 1:
            adjusted_average_time_exclude_first = adjusted_trial_df.iloc[1:]["inside_time_sec"].mean()
        else:
            adjusted_average_time_exclude_first = np.nan

    return {
        "n_trials": n_real_trials,
        "average_time_in_circle_sec": average_time,
        "average_time_in_circle_exclude_first_trial_sec": average_time_exclude_first,

        "n_trials_including_observed0": n_adjusted_trials,
        "n_observed0_trials_assumed_30_sec": n_observed_zero_trials,
        "average_time_in_circle_observed0_as_30_sec": adjusted_average_time,
        "average_time_in_circle_observed0_as_30_sec_exclude_first_trial": adjusted_average_time_exclude_first,

        "real_valid_trials_movement_only_velocity_m_per_sec": movement_only_velocity,
        "real_valid_trials_stopped_time_sec": stopped_time,
    }


# =========================================================
# MAIN
# =========================================================

def main():
    master_df = pd.read_excel(MASTER_EXCEL_PATH)

    file_col = find_column_case_insensitive(master_df, ["file"])
    dlc_col = find_column_case_insensitive(master_df, ["dlc_csv_path"])

    output_records = []

    for row_idx, row in master_df.iterrows():
        session_file_value = row[file_col]
        dlc_csv_path = row[dlc_col]

        session_file = Path(str(session_file_value))

        if not session_file.exists():
            session_file = SESSION_EXCEL_FOLDER / str(session_file_value)

        base_record = dict(row)

        if pd.isna(dlc_csv_path) or str(dlc_csv_path).strip() == "":
            base_record.update({
                "n_trials": 0,
                "average_time_in_circle_sec": np.nan,
                "average_time_in_circle_exclude_first_trial_sec": np.nan,
                "n_trials_including_observed0": 0,
                "n_observed0_trials_assumed_30_sec": 0,
                "average_time_in_circle_observed0_as_30_sec": np.nan,
                "average_time_in_circle_observed0_as_30_sec_exclude_first_trial": np.nan,
                "real_valid_trials_movement_only_velocity_m_per_sec": np.nan,
                "real_valid_trials_stopped_time_sec": np.nan,
                "analysis_note": "MISSING_DLC_CSV_PATH",
            })
            output_records.append(base_record)
            continue

        if not session_file.exists():
            base_record.update({
                "n_trials": 0,
                "average_time_in_circle_sec": np.nan,
                "average_time_in_circle_exclude_first_trial_sec": np.nan,
                "n_trials_including_observed0": 0,
                "n_observed0_trials_assumed_30_sec": 0,
                "average_time_in_circle_observed0_as_30_sec": np.nan,
                "average_time_in_circle_observed0_as_30_sec_exclude_first_trial": np.nan,
                "real_valid_trials_movement_only_velocity_m_per_sec": np.nan,
                "real_valid_trials_stopped_time_sec": np.nan,
                "analysis_note": "SESSION_EXCEL_NOT_FOUND",
            })
            output_records.append(base_record)
            continue

        try:
            session_df = pd.read_excel(session_file)

            start_col = find_column_case_insensitive(session_df, ["start", "Start"])
            end_col = find_column_case_insensitive(session_df, ["end", "End"])
            observed_col = find_column_case_insensitive(session_df, ["Observed", "observed"])

            x, y, likelihood = load_dlc_csv(dlc_csv_path, bodypart=BODY_PART)

        except Exception as e:
            base_record.update({
                "n_trials": 0,
                "average_time_in_circle_sec": np.nan,
                "average_time_in_circle_exclude_first_trial_sec": np.nan,
                "n_trials_including_observed0": 0,
                "n_observed0_trials_assumed_30_sec": 0,
                "average_time_in_circle_observed0_as_30_sec": np.nan,
                "average_time_in_circle_observed0_as_30_sec_exclude_first_trial": np.nan,
                "real_valid_trials_movement_only_velocity_m_per_sec": np.nan,
                "real_valid_trials_stopped_time_sec": np.nan,
                "analysis_note": f"LOAD_ERROR: {e}",
            })
            output_records.append(base_record)
            continue

        real_trial_records = []
        adjusted_trial_records = []

        for trial_idx, trial in session_df.iterrows():
            observed = trial[observed_col]

            if pd.isna(observed):
                continue

            try:
                observed_num = float(observed)
            except (ValueError, TypeError):
                continue

            if observed_num == 0:
                adjusted_trial_records.append({
                    "inside_time_sec": OBSERVED_ZERO_ASSUMED_TIME_SEC,
                    "trial_type": "observed_0_assumed_30_sec",
                })
                continue

            start_sec = parse_time_to_seconds(trial[start_col])
            end_sec = parse_time_to_seconds(trial[end_col])

            circle_result = compute_trial_center_occupancy(
                x=x,
                y=y,
                likelihood=likelihood,
                start_sec=start_sec,
                end_sec=end_sec,
            )

            if circle_result is None:
                continue

            movement_result = compute_trial_movement_metrics(
                x=x,
                y=y,
                likelihood=likelihood,
                start_sec=start_sec,
                end_sec=end_sec,
            )

            if movement_result is None:
                movement_result = {
                    "movement_only_velocity_m_per_sec": np.nan,
                    "stopped_time_sec": np.nan,
                }

            real_trial_records.append({
                "inside_time_sec": circle_result["inside_time_sec"],
                "trial_type": "real_observed_nonzero",
                **movement_result,
            })

            adjusted_trial_records.append({
                "inside_time_sec": circle_result["inside_time_sec"],
                "trial_type": "real_observed_nonzero",
            })

        real_trial_df = pd.DataFrame(real_trial_records)
        adjusted_trial_df = pd.DataFrame(adjusted_trial_records)

        summary = summarize_average_inside_time(
            real_trial_df=real_trial_df,
            adjusted_trial_df=adjusted_trial_df,
        )

        base_record.update(summary)

        if real_trial_df.empty and adjusted_trial_df.empty:
            base_record["analysis_note"] = "NO_VALID_TRIALS"
        elif real_trial_df.empty and not adjusted_trial_df.empty:
            base_record["analysis_note"] = "ONLY_OBSERVED0_TRIALS_ASSUMED_30_SEC"
        else:
            base_record["analysis_note"] = "OK"

        output_records.append(base_record)

    output_df = pd.DataFrame(output_records)

    output_df.to_excel(OUTPUT_MASTER_PATH, index=False)

    print("\nDone.")
    print(f"Saved output to:\n{OUTPUT_MASTER_PATH}")
    print("\nAnalysis note summary:")
    print(output_df["analysis_note"].value_counts(dropna=False))
    print(f"\nMeters per pixel used: {METERS_PER_PIXEL:.6f}")
    print(f"Stopped threshold used: {STOP_SPEED_THRESHOLD_M_PER_SEC:.4f} m/s")


if __name__ == "__main__":
    main()