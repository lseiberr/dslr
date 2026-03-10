import csv
import json
import math
import sys
from typing import Dict, List, Tuple
from config.config import USE_ALL_FEATURES_FOR_MODEL, DEFAULT_TEST_DATASET_PATH
from utils.normalize_dataset import compute_normalization_params, normalize_rows_with_params


def sigmoid(z: float) -> float:
    """Compute the logistic sigmoid function with clamping.

    Parameters
    ----------
    z : float
        Raw linear score (for example ``theta^T x``).

    Returns
    -------
    float
        Sigmoid of ``z`` in the open interval ``(0, 1)``.
    """

    # Clamp z to avoid math range errors for very large magnitudes
    if z < -500.0:
        z = -500.0
    elif z > 500.0:
        z = 500.0
    return 1.0 / (1.0 + math.exp(-z))


def load_weights(path: str) -> Tuple[List[str], Dict[str, List[float]]]:
    """Load one-vs-all logistic regression weights from a CSV file.

    Parameters
    ----------
    path : str
        Path to the weights CSV file. Each data row should have the
        form ``house_name,w0,w1,...,wk`` with an optional header.

    Returns
    -------
    list[str]
        List of house names in the order they are read.
    dict[str, list[float]]
        Mapping from house name to its weight vector ``[w0, w1, ..., wk]``.
    """

    houses: List[str] = []
    weights: Dict[str, List[float]] = {}

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        # Skip optional header line if present
        first_row = next(reader, None)
        if first_row and first_row[0].strip().lower() == "house":
            pass
        else:
            # First row already contains weights
            if first_row:
                house = first_row[0].strip()
                theta = [float(v) for v in first_row[1:]]
                houses.append(house)
                weights[house] = theta

        for row in reader:
            if not row:
                continue
            house = row[0].strip()
            theta = [float(v) for v in row[1:]]
            houses.append(house)
            weights[house] = theta

    if not houses:
        raise ValueError("No weights loaded from file")

    # Simple check: all houses must have same number of parameters
    length = len(next(iter(weights.values())))
    for theta in weights.values():
        if len(theta) != length:
            raise ValueError("Inconsistent theta length between houses")

    return houses, weights


def load_test_dataset(path: str) -> Tuple[List[Dict[str, str]], List[str]]:
    """Load the test dataset as row dictionaries and header.

    Parameters
    ----------
    path : str
        Path to the CSV test dataset.

    Returns
    -------
    list[dict[str, str]]
        Raw rows, one dictionary per student, keyed by column name.
    list[str]
        Header list containing the column names in order.
    """
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError("Empty test dataset")

        rows: List[Dict[str, str]] = []
        for row in reader:
            if not row:
                continue
            rows.append({header[i]: row[i] for i in range(len(header))})

    return rows, header


def build_feature_vector(row: Dict[str, float], feature_names: List[str]) -> List[float]:
    """Build a numeric feature vector for a normalized row.

    Parameters
    ----------
    row : dict[str, float]
        Normalized feature values for a single student.
    feature_names : list[str]
        Names of features to extract from the row.

    Returns
    -------
    list[float]
        Feature vector ``[1.0, f1, f2, ..., fk]`` including the bias.
    """
    x: List[float] = [1.0]
    for name in feature_names:
        x.append(float(row.get(name, 0.0)))
    return x


def predict_house_for_row(
    row: Dict[str, str],
    houses: List[str],
    weights: Dict[str, List[float]],
    feature_names: List[str],
) -> str:
    """Predict the Hogwarts house for a single normalized row.

    Parameters
    ----------
    row : dict[str, float]
        Normalized feature values for a single student.
    houses : list[str]
        List of candidate house names.
    weights : dict[str, list[float]]
        Mapping from house name to its weight vector.
    feature_names : list[str]
        Names of features to include in the prediction.

    Returns
    -------
    str
        Predicted house name for the given row.
    """
    x = build_feature_vector(row, feature_names)

    # Sanity check: length of x matches theta size
    theta_len = len(next(iter(weights.values())))
    if len(x) != theta_len:
        raise ValueError(
            f"Feature vector length {len(x)} does not match theta length {theta_len}"
        )

    best_house = None
    best_score = -1.0

    for house in houses:
        theta = weights[house]
        # Compute dot product theta^T x
        z = 0.0
        for t, v in zip(theta, x):
            z += t * v
        p = sigmoid(z)
        if p > best_score or best_house is None:
            best_score = p
            best_house = house

    # best_house cannot be None if houses is not empty
    return best_house if best_house is not None else houses[0]


# Main execution
def main() -> None:
    """Predict Hogwarts houses for the test dataset and save results.

    The function loads trained weights, normalizes the test dataset
    with a train-like procedure, builds feature vectors consistent with
    training, predicts a house for each student, and writes the
    predictions to ``results/houses.csv``.
    """
    if len(sys.argv) > 3:
        print("Usage: python3 logreg_predict.py [dataset_test.csv]")
        sys.exit(1)

    # Optional dataset and weights paths
    test_path = sys.argv[1] if len(sys.argv) >= 2 else DEFAULT_TEST_DATASET_PATH
    weights_path = sys.argv[2] if len(sys.argv) == 3 else "results/weights.csv"

    # Load weights
    houses, weights = load_weights(weights_path)

    # Load test data (raw) and normalize using train-like parameters
    rows, header = load_test_dataset(test_path)

    # To normalize consistently, recompute normalization params on the same
    # structure as training (here we approximate using test stats only).
    # For this project, it is acceptable; for a strict ML pipeline, you would
    # persist train means/stds instead.
    numeric_cols, means, stds = compute_normalization_params(rows, header)
    norm_rows = normalize_rows_with_params(rows, numeric_cols, means, stds)

    # Define features order: must match training logic (numeric columns/order)
    if USE_ALL_FEATURES_FOR_MODEL:
        feature_names = [c for c in numeric_cols]
    else:
        with open("results/selected_features_scatter.json", "r", encoding="utf-8") as f:
            selected_features = json.load(f)
        feature_names = [c for c in numeric_cols if c in selected_features]

    # Check length consistency with weights
    expected_len = len(next(iter(weights.values())))
    if len(feature_names) + 1 != expected_len:
        raise ValueError(
            f"Expected {expected_len - 1} features from weights, "
            f"but got {len(feature_names)} from dataset. "
            "Make sure feature order and selection match training."
        )

    # Predict for each row
    predictions: List[Tuple[int, str]] = []
    for idx, row in enumerate(norm_rows):
        house = predict_house_for_row(row, houses, weights, feature_names)
        predictions.append((idx, house))

    # Write houses.csv
    with open("results/houses.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Index", "Hogwarts House"])
        for idx, house in predictions:
            writer.writerow([idx, house])


# Execute main function
if __name__ == "__main__":
    main()
