import csv
from typing import Dict, List, Tuple, Iterable
from config.config import DEFAULT_TRAIN_DATASET_PATH


def _read_csv(path: str) -> Tuple[List[Dict[str, str]], List[str]]:
    """Read a CSV file and return rows as list of dicts and header.

    Parameters
    ----------
    path : str
        Path to the CSV file.

    Returns
    -------
    rows : list[dict[str, str]]
        List of rows, each row as a dict mapping column name to value.
    header : list[str]
        List of column names.
    """

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError("Empty dataset")
        rows: List[Dict[str, str]] = []
        for row in reader:
            if not row:
                continue
            rows.append({header[i]: row[i] for i in range(len(header))})
    return rows, header


def _is_float(s: str) -> bool:
    """Check if a string can be converted to float.
    
    Parameters
    ----------
    s : str
        Input string.
        
    Returns
    -------
    bool
        True if s can be converted to float, False otherwise.
    """

    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


def compute_normalization_params(
    rows: List[Dict[str, str]],
    header: List[str],
) -> Tuple[List[str], Dict[str, float], Dict[str, float]]:
    """Compute normalization parameters (numeric columns, means, stds) from raw rows.

    This helper is used by training, prediction and evaluation to ensure
    they share the same normalization logic as normalize_dataset.
    
    Parameters
    ----------
    rows : list[dict[str, str]]
        Raw data rows as list of dicts.
    header : list[str]
        List of column names.
        
    Returns
    -------
    list[str]
        List of numeric column names.
    dict[str, float]
        Means per numeric column.
    dict[str, float]
        Standard deviations per numeric column.
    """
    
    # Columns to drop completely
    drop_cols = {"Index", "First Name", "Last Name", "Birthday", "Best Hand"}

    # Determine numeric columns (excluding target)
    numeric_cols: List[str] = []
    for name in header:
        if name in drop_cols or name == "Hogwarts House":
            continue
        vals = [r.get(name, "") for r in rows]
        non_empty = [v for v in vals if v != ""]
        if non_empty and all(_is_float(v) for v in non_empty):
            numeric_cols.append(name)

    # Prepare cleaned numeric data per column (as floats, with NaNs represented by None)
    col_values: Dict[str, List[float | None]] = {name: [] for name in numeric_cols}
    for r in rows:
        for name in numeric_cols:
            v = r.get(name, "")
            if v == "":
                col_values[name].append(None)
            else:
                try:
                    col_values[name].append(float(v))
                except ValueError:
                    col_values[name].append(None)

    # Fill missing with median per column
    medians: Dict[str, float] = {}
    for name, vals in col_values.items():
        clean = sorted(v for v in vals if v is not None)
        if not clean:
            medians[name] = 0.0
            continue
        n = len(clean)
        mid = n // 2
        if n % 2 == 1:
            med = clean[mid]
        else:
            med = 0.5 * (clean[mid - 1] + clean[mid])
        medians[name] = med

    # Compute mean and std per column after filling missing
    means: Dict[str, float] = {}
    stds: Dict[str, float] = {}
    for name, vals in col_values.items():
        filled = [v if v is not None else medians[name] for v in vals]
        n = len(filled)
        s = sum(filled)
        mean = s / n if n > 0 else 0.0
        var = sum((x - mean) ** 2 for x in filled) / n if n > 0 else 0.0
        std = var ** 0.5 if var > 0.0 else 0.0
        means[name] = mean
        stds[name] = std

    return numeric_cols, means, stds


def normalize_dataset(path: str = DEFAULT_TRAIN_DATASET_PATH) -> Tuple[List[Dict[str, float]], List[str]]:
    """Load and normalize the training dataset without using pandas or numpy.

    Steps:
    - Read CSV as list of dicts
    - Drop non-feature id/text/date columns
    - Fill missing numeric values with median
    - Standardize numeric features (mean 0, std 1) when possible
    - Keep "Hogwarts House" as the target column (not scaled)
    """
    
    rows, header = _read_csv(path)

    # Columns to drop completely
    drop_cols = {"Index", "First Name", "Last Name", "Birthday", "Best Hand"}

    # Determine numeric columns (excluding target)
    numeric_cols: List[str] = []
    for name in header:
        if name in drop_cols or name == "Hogwarts House":
            continue
        # Consider column numeric if all non-empty values are float-convertible
        vals = [r.get(name, "") for r in rows]
        non_empty = [v for v in vals if v != ""]
        if non_empty and all(_is_float(v) for v in non_empty):
            numeric_cols.append(name)

    # Prepare cleaned numeric data per column (as floats, with NaNs represented by None)
    col_values: Dict[str, List[float | None]] = {name: [] for name in numeric_cols}
    for r in rows:
        for name in numeric_cols:
            v = r.get(name, "")
            if v == "":
                col_values[name].append(None)
            else:
                try:
                    col_values[name].append(float(v))
                except ValueError:
                    col_values[name].append(None)

    # Fill missing with median per column
    medians: Dict[str, float] = {}
    for name, vals in col_values.items():
        clean = sorted(v for v in vals if v is not None)
        if not clean:
            medians[name] = 0.0
            continue
        n = len(clean)
        mid = n // 2
        if n % 2 == 1:
            med = clean[mid]
        else:
            med = 0.5 * (clean[mid - 1] + clean[mid])
        medians[name] = med

    # Compute mean and std per column after filling missing
    means: Dict[str, float] = {}
    stds: Dict[str, float] = {}
    for name, vals in col_values.items():
        filled = [v if v is not None else medians[name] for v in vals]
        n = len(filled)
        s = sum(filled)
        mean = s / n if n > 0 else 0.0
        var = sum((x - mean) ** 2 for x in filled) / n if n > 0 else 0.0
        std = var ** 0.5 if var > 0.0 else 0.0
        means[name] = mean
        stds[name] = std
        col_values[name] = filled  # replace with filled values

    # Build normalized rows
    normalized_rows: List[Dict[str, float]] = []
    feature_header: List[str] = []

    # Final header: all numeric feature columns (in original order, after drops) + target
    for name in header:
        if name in drop_cols:
            continue
        if name == "Hogwarts House" or name in numeric_cols:
            feature_header.append(name)

    # Rebuild row-wise
    for i, orig in enumerate(rows):
        out: Dict[str, float] = {}
        # Numeric features scaled
        for name in numeric_cols:
            x = col_values[name][i]
            mean = means[name]
            std = stds[name]
            if std > 0.0:
                out[name] = (x - mean) / std
            else:
                out[name] = 0.0
        # Target house (kept as-is, but stored under same key)
        house = orig.get("Hogwarts House", "")
        out["Hogwarts House"] = house  # type: ignore[assignment]
        normalized_rows.append(out)

    return normalized_rows, feature_header


def normalize_rows_with_params(
    rows: Iterable[Dict[str, str]],
    numeric_cols: List[str],
    means: Dict[str, float],
    stds: Dict[str, float],
) -> List[Dict[str, float]]:
    """Apply previously-computed normalization params to raw rows.

    This is used so that train/predict/evaluate share the same normalization
    logic and scale.
    """

    normalized: List[Dict[str, float]] = []
    for orig in rows:
        out: Dict[str, float] = {}
        for name in numeric_cols:
            v = orig.get(name, "")
            if v == "":
                x = means.get(name, 0.0)
            else:
                try:
                    x = float(v)
                except ValueError:
                    x = means.get(name, 0.0)
            mean = means.get(name, 0.0)
            std = stds.get(name, 0.0)
            if std > 0.0:
                out[name] = (x - mean) / std
            else:
                out[name] = 0.0
        # Keep target if present
        if "Hogwarts House" in orig:
            out["Hogwarts House"] = orig["Hogwarts House"]  # type: ignore[assignment]
        normalized.append(out)
    return normalized


if __name__ == "__main__":
    data, header = normalize_dataset()
    print(header)
