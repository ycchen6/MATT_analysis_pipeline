import pandas as pd
from pathlib import Path
from toolkit import parse_filename
from incorrect_deviation import calculate_incorrect_deviation
from first_collapse import calculate_accuracy_after_first_wrong 
from turningPreferences import calculate_turning_preference
from trial_duration_summary import summarize_trial_duration_for_file
from trial_duration_ignore_first import summarize_trial_duration_ignore_first_for_file

def AccuracyAndNoResponse(folder_path, observed_col="Observed"):
    folder_path = Path(folder_path)

    results = []

    excel_files = list(folder_path.glob("*.xlsx")) + list(folder_path.glob("*.xls"))

    for file in excel_files:
        if file.name.startswith("~$"):
            continue

        df = pd.read_excel(file)

        if observed_col not in df.columns:
            print(f"Skipping {file.name}: no column named '{observed_col}'")
            continue

        observed = pd.to_numeric(df[observed_col], errors="coerce")
        observed_nonempty = observed.dropna()

        correct = (observed_nonempty == 3).sum()

        incorrect = (
            (observed_nonempty >= 1)
            & (observed_nonempty <= 8)
            & (observed_nonempty != 3)
        ).sum()

        no_response = (observed_nonempty == 0).sum()

        total_trials = correct + incorrect + no_response

        if total_trials > 0:
            correct_rate = correct / total_trials
            incorrect_rate = incorrect / total_trials
            no_response_rate = no_response / total_trials
        else:
            correct_rate = None
            incorrect_rate = None
            no_response_rate = None

        file_info = parse_filename(file.name)

        mean_deviation, median_deviation, max_deviation = calculate_incorrect_deviation(file)

        accuracy_after_wrong_result = calculate_accuracy_after_first_wrong(file)

        # only wrong trials are counted && at least have more than 1 wrong trials
        turning_result = calculate_turning_preference(file)

        # trials thats are not NA and not 0 are included
        trial_duration_summary = summarize_trial_duration_for_file(file)
        trial_duration_summary_ignoring_1st_trial = summarize_trial_duration_ignore_first_for_file(file)

        results.append({
            "file": file.name,
            "animal_id": file_info["animal_id"],
            "date": file_info["date"],
            "session": file_info["session"],

            # "correct": correct,
            # "incorrect": incorrect,
            # "no_response": no_response,
            "total_trials": total_trials,
            "correct_rate": correct_rate,
            "incorrect_rate": incorrect_rate,
            "no_response_rate": no_response_rate,

            "mean_deviation": mean_deviation,
            # "median_deviation": median_deviation,
            # "max_deviation": max_deviation,

            "first_wrong_valid_trial_number": accuracy_after_wrong_result["first_wrong_valid_trial_number"],
            # "first_wrong_excel_row": accuracy_after_wrong_result["first_wrong_excel_row"],
            "accuracy_after_first_wrong": accuracy_after_wrong_result["accuracy_after_first_wrong"],
            "correct_trials_after_first_wrong": accuracy_after_wrong_result["correct_trials_after_first_wrong"],
            "total_trials_after_first_wrong": accuracy_after_wrong_result["total_trials_after_first_wrong"], 

            "left_turn_count": turning_result["left_turn_count"],
            "right_turn_count": turning_result["right_turn_count"],
            "other_turn_count": turning_result["other_turn_count"],
            "total_directional_trials": turning_result["total_directional_trials"],
            "left_turn_rate": turning_result["left_turn_rate"],
            "right_turn_rate": turning_result["right_turn_rate"],
            "turning_preference": turning_result["turning_preference"],

            "valid_trials_by_observed": trial_duration_summary["valid_trials_by_observed"],
            "duration_rows_used": trial_duration_summary["duration_rows_used"],
            "average_trial_duration_seconds": trial_duration_summary["average_trial_duration_seconds"],
            "average_trial_duration_seconds_ignoring1st": trial_duration_summary_ignoring_1st_trial["average_trial_duration_seconds_ignore_first"]

        })

    summary = pd.DataFrame(results)

    # print(summary)

    return summary


# if __name__ == "__main__":
#     folder_path = r"C:\Users\yc24b\Desktop\2026MuscimolProject\data_folder"

#     AccuracyAndNoResponse(folder_path)

