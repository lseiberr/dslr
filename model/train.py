from utils.normalize_dataset import (
    _read_csv,
    compute_normalization_params,
    normalize_rows_with_params
)
import json
import os
import sys
from config.config import (
    USE_ALL_FEATURES_FOR_MODEL,
    LEARNING_RATE, NUM_EPOCHS,
    DEFAULT_TRAIN_DATASET_PATH
)


def train_logistic_regression(df, feature_cols, target_house):
    """Train a binary logistic regression model for a single house.

    Parameters
    ----------
    df : list[dict[str, float]]
        Normalized training rows as dictionaries, including the
        ``"Hogwarts House"`` target column.
    feature_cols : list[str]
        Names of feature columns to use for training.
    target_house : str
        Name of the house to consider as the positive class (label 1).

    Returns
    -------
    list[float]
        Learned weight vector ``[w0, w1, ..., wk]`` including the bias.
    """

    # Build y vector (0/1) and X matrix (with bias term)
    y = [1.0 if row["Hogwarts House"] == target_house else 0.0 for row in df]

    X = []
    for row in df:
        features = [row[name] for name in feature_cols]
        X.append([1.0] + features)  # prepend bias term

    return gradient_descent(X, y)


def _sigmoid(z: float) -> float:
    """Compute the logistic sigmoid function with clamping.

    Parameters
    ----------
    z : float
        Raw linear combination value ``theta^T x``.

    Returns
    -------
    float
        Sigmoid of ``z`` in the open interval ``(0, 1)``.
    """

    if z < -500.0:
        z = -500.0
    elif z > 500.0:
        z = 500.0
    from math import exp
    return 1.0 / (1.0 + exp(-z))


def gradient_descent(X, y):
    """Perform gradient descent for logistic regression on pure Python lists.

    Parameters
    ----------
    X : list[list[float]]
        Design matrix where each inner list is a sample and the first
        element is the bias term ``1.0``.
    y : list[float]
        Target labels for each sample, using ``0.0`` or ``1.0``.

    Returns
    -------
    list[float]
        Learned weights for the logistic regression model.
    """

    learning_rate = LEARNING_RATE
    num_iterations = NUM_EPOCHS
    m = len(y)
    n_features = len(X[0]) if X else 0
    weights = [0.0] * n_features

    for _ in range(num_iterations):
        # Compute predictions and errors
        errors = [0.0] * m
        for i in range(m):
            z = 0.0
            xi = X[i]
            for w, v in zip(weights, xi):
                z += w * v
            p = _sigmoid(z)
            errors[i] = p - y[i]

        # Compute gradient
        gradient = [0.0] * n_features
        for j in range(n_features):
            s = 0.0
            for i in range(m):
                s += errors[i] * X[i][j]
            gradient[j] = s / m

        # Update weights
        for j in range(n_features):
            weights[j] -= learning_rate * gradient[j]

    return weights


def train_one_vs_all(df, feature_cols):
    """Train one binary classifier per Hogwarts house (one-vs-all).

    Parameters
    ----------
    df : list[dict[str, float]]
        Normalized training rows including the ``"Hogwarts House"`` key.
    feature_cols : list[str]
        Names of feature columns to use for all binary classifiers.

    Returns
    -------
    dict[str, list[float]]
        Mapping from house name to its learned weight vector.
    """

    # df is a list of dicts from normalize_dataset
    houses = sorted({row["Hogwarts House"] for row in df})
    weights_matrix = {}
    for house in houses:
        weights = train_logistic_regression(df, feature_cols, house)
        weights_matrix[house] = weights
    return weights_matrix


def save_weights(weights_matrix, filename="weights.csv"):
    """Save the weight matrix (bias + weights) to a CSV file.

    Parameters
    ----------
    weights_matrix : dict[str, list[float]]
        Mapping from house name to its corresponding weight vector.
    filename : str, optional
        Output CSV path, by default ``"weights.csv"``.
    """

    # Ensure parent directory exists if a path is provided
    directory = os.path.dirname(filename)
    if directory:
        os.makedirs(directory, exist_ok=True)

    with open(filename, "w", encoding="utf-8") as f:
        n_weights = len(next(iter(weights_matrix.values())))
        # w0 is the bias term, w1..w_k are feature weights
        header = "House," + ",".join([f"w{i}" for i in range(n_weights)])
        f.write(header + "\n")

        for house, weights in weights_matrix.items():
            weights_str = ",".join(map(str, weights))
            f.write(f"{house},{weights_str}\n")


def main():
    """Entry point for training the one-vs-all logistic regression model.

    The function parses the optional dataset path, normalizes the
    training data, selects feature columns (all or filtered), trains one
    classifier per house, and saves the resulting weights to
    ``results/weights.csv``.
    """

    if len(sys.argv) > 2:
        print("Usage: python3 logreg_train.py [path_to_train_dataset]")
        sys.exit(1)

    train_path = sys.argv[1] if len(sys.argv) == 2 else DEFAULT_TRAIN_DATASET_PATH

    # Load raw training data and compute normalization on it
    raw_rows, header = _read_csv(train_path)
    numeric_cols, means, stds = compute_normalization_params(raw_rows, header)

    # Apply normalization to get numeric features for train
    norm_rows = normalize_rows_with_params(raw_rows, numeric_cols, means, stds)

    # Feature columns: either all numeric features, or filtered by selected_features_scatter
    if USE_ALL_FEATURES_FOR_MODEL:
        feature_cols = [c for c in numeric_cols]
    else:
        with open("results/selected_features_scatter.json", "r", encoding="utf-8") as f:
            selected_features = json.load(f)
        feature_cols = [c for c in numeric_cols if c in selected_features]

    weights = train_one_vs_all(norm_rows, feature_cols)
    save_weights(weights, "results/weights.csv")
    print("Training completed. Weights saved to results/weights.csv")


# Entry point for script
if __name__ == "__main__":
    main()
