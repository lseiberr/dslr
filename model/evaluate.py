import csv
import sys
from typing import Dict, List, Tuple
from utils.normalize_dataset import (
    _read_csv,
    compute_normalization_params,
    normalize_rows_with_params
)
from model.predict import load_weights, predict_house_for_row
from config.config import (
    USE_ALL_FEATURES_FOR_MODEL,
    DEFAULT_TRAIN_DATASET_PATH
)


WEIGHTS_PATH = "results/weights.csv"


def load_train_raw(path: str) -> Tuple[List[Dict[str, str]], List[str]]:
    """Load raw training data from a CSV file.

    Parameters
    ----------
    path : str
        Path to the CSV training dataset.

    Returns
    -------
    rows : list[dict[str, str]]
        List of data rows as dictionaries mapping column names to string values.
    header : list[str]
        List of column names in the dataset.
    """

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError("Empty train dataset")
        rows: List[Dict[str, str]] = []
        for row in reader:
            if not row:
                continue
            rows.append({header[i]: row[i] for i in range(len(header))})
    return rows, header


def evaluate_on_train() -> None:
    """Evaluate the logistic regression model on the training dataset.
    Computes and prints the accuracy and confusion matrix.
    """

    if len(sys.argv) > 2:
        print("Usage: python3 histogram.py [path_to_dataset]")
        sys.exit(1)

    file_path = sys.argv[1] if len(sys.argv) == 2 else DEFAULT_TRAIN_DATASET_PATH

    # Load raw train data
    raw_rows, raw_header = _read_csv(file_path)
    numeric_cols, means, stds = compute_normalization_params(raw_rows, raw_header)
    norm_rows = normalize_rows_with_params(raw_rows, numeric_cols, means, stds)

    # Decide feature names exactly as in training/predict
    if USE_ALL_FEATURES_FOR_MODEL:
        feature_names = [name for name in numeric_cols]
    else:
        import json
        with open("results/selected_features_scatter.json", "r", encoding="utf-8") as f:
            selected_features = json.load(f)
        feature_names = [name for name in numeric_cols if name in selected_features]

    houses, weights = load_weights(WEIGHTS_PATH)

    # Confusion counts
    classes = sorted({row["Hogwarts House"] for row in raw_rows})
    confusion: Dict[str, Dict[str, int]] = {true: {pred: 0 for pred in classes} for true in classes}

    correct = 0
    total = 0
    for orig_row, norm_row in zip(raw_rows, norm_rows):
        true_house = orig_row["Hogwarts House"]
        pred_house = predict_house_for_row(norm_row, houses, weights, feature_names)
        if true_house in confusion and pred_house in confusion[true_house]:
            confusion[true_house][pred_house] += 1
        if pred_house == true_house:
            correct += 1
        total += 1

    accuracy = correct / total if total > 0 else 0.0
    print(f"Train accuracy: {accuracy * 100:.2f}% ({correct}/{total})")

    # Pretty-print confusion matrix with aligned columns
    print("\nConfusion matrix (rows=true, cols=predicted):")

    # Compute column width: max between house names and counts
    col_widths = {}
    for house in classes:
        col_widths[house] = len(house)
    for true in classes:
        for pred in classes:
            val_str = str(confusion[true][pred])
            if len(val_str) > col_widths[pred]:
                col_widths[pred] = len(val_str)

    # Width for the row label
    row_label_width = max(len(""), max(len(h) for h in classes)) + 2

    # Header row
    header_cells = ["".rjust(row_label_width)]
    for pred in classes:
        header_cells.append(pred.rjust(col_widths[pred] + 2))
    print("".join(header_cells))

    # Each row of the matrix
    for true in classes:
        row_cells = [true.ljust(row_label_width)]
        for pred in classes:
            val_str = str(confusion[true][pred])
            row_cells.append(val_str.rjust(col_widths[pred] + 2))
        print("".join(row_cells))


# Execute evaluation on train dataset
if __name__ == "__main__":
    evaluate_on_train()
