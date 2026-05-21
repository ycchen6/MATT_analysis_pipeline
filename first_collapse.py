# accuracy_after_first_wrong.py

import pandas as pd
from pathlib import Path


def calculate_accuracy_after_first_wrong(
    excel_file,
    correct_col="Correct",
    observed_col="Observed"
):
    """
    For one Excel file:
    - skip rows where Observed is empty
    - find the first valid trial where Correct == 0
    - calculate accuracy rate after that first wrong trial

    Accuracy after first wrong =
        number of Correct == 1 trials after first wrong
        /
        number of valid trials after first wrong

    The first wrong trial itself is NOT included in the rate.
    """

    excel_file = Path(excel_file)

    df = pd.read_excel(excel_file)

    if correct_col not in df.columns:
        raise ValueError(f"Column '{correct_col}' not found in {excel_file.name}")

    if observed_col not in df.columns:
        raise ValueError(f"Column '{observed_col}' not found in {excel_file.name}")

    correct = pd.to_numeric(df[correct_col], errors="coerce")
    observed = pd.to_numeric(df[observed_col], errors="coerce")

    # Valid trial = Observed is not empty
    # Observed == 0 is still valid because it means no response
    valid_mask = observed.notna()

    valid_trials = df.loc[valid_mask].copy()
    valid_trials["Correct_numeric"] = correct.loc[valid_mask].values
    valid_trials["Observed_numeric"] = observed.loc[valid_mask].values

    # Find first wrong trial among valid trials
    wrong_mask = valid_trials["Correct_numeric"] == 0

    if not wrong_mask.any():
        return {
            "first_wrong_valid_trial_number": 0,
            "first_wrong_excel_row": 0,
            "accuracy_after_first_wrong": None,
            "correct_trials_after_first_wrong": 0,
            "total_trials_after_first_wrong": 0
        }

    first_wrong_position = wrong_mask.idxmax()

    # Convert original dataframe index to position inside valid_trials
    first_wrong_valid_trial_number = valid_trials.index.get_loc(first_wrong_position) + 1

    # Excel row number: +2 because pandas index starts at 0 and Excel has header row
    first_wrong_excel_row = first_wrong_position + 2

    # Trials AFTER the first wrong trial
    trials_after = valid_trials.iloc[first_wrong_valid_trial_number:]

    total_trials_after = len(trials_after)

    if total_trials_after == 0:
        accuracy_after_first_wrong = 0
        correct_trials_after = 0
    else:
        correct_trials_after = (trials_after["Correct_numeric"] == 1).sum()
        accuracy_after_first_wrong = correct_trials_after / total_trials_after

    return {
        "first_wrong_valid_trial_number": first_wrong_valid_trial_number,
        "first_wrong_excel_row": first_wrong_excel_row,
        "accuracy_after_first_wrong": accuracy_after_first_wrong,
        "correct_trials_after_first_wrong": correct_trials_after,
        "total_trials_after_first_wrong": total_trials_after
    }