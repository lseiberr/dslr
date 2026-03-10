from math import isnan
from typing import Dict, List, Tuple
from utils.utils import (
    clean_numeric,
    percentile,
    skewness,
    kurtosis,
    load_numeric_columns_from_csv,
)
from config.config import DEFAULT_TRAIN_DATASET_PATH


def load_dataset(path: str) -> Dict[str, List[float]]:
    """Load a CSV dataset and keep only numeric columns.

    Parameters
    ----------
    path : str
        Path to the CSV dataset.

    Returns
    -------
    Dict[str, list[float]]
        Mapping from numeric column name to list of floats.
    """
    
    return load_numeric_columns_from_csv(path)


def describe(data: Dict[str, List[float]]) -> Tuple[dict, List[str]]:
    """Compute descriptive statistics for each numeric column in the dataset.
    
    Parameters
    ----------
    data : Dict[str, List[float]]
    Mapping from numeric column name to a list of floats.
    
    Returns
    -------
    stats : dict
    Descriptive statistics for each column.
    columns : list[str]
    List of column names in the dataset.
    """
    
    stats = {
        "count": {},
        "mean": {},
        "std": {},
        "min": {},
        "25%": {},
        "50%": {},
        "75%": {},
        "max": {},
        "range": {},
        "iqr": {},
        "skewness": {},
        "kurtosis": {},
    }

    # Column names
    columns = list(data.keys())

    # Compute statistics for each column
    for col, values in data.items():
        clean = clean_numeric(values)
        n = len(clean)
        stats["count"][col] = n
        if n == 0:
            for k in ("mean", "std", "min", "25%", "50%", "75%", "max"):
                stats[k][col] = float("NaN")
            continue

        # Mean and standard deviation calculation
        s = sum(clean)
        mean = s / n
        var = sum((x - mean) ** 2 for x in clean) / (n - 1) if n > 1 else 0.0
        std = var ** 0.5

        # Other statistics calculation and storage
        ordered = sorted(clean)
        stats["mean"][col] = mean
        stats["std"][col] = std
        stats["min"][col] = ordered[0]
        stats["25%"][col] = percentile(ordered, 25)
        stats["50%"][col] = percentile(ordered, 50)
        stats["75%"][col] = percentile(ordered, 75)
        stats["max"][col] = ordered[-1]
        stats["range"][col] = ordered[-1] - ordered[0]
        q1 = stats["25%"][col]
        q3 = stats["75%"][col]
        stats["iqr"][col] = q3 - q1
        stats["skewness"][col] = skewness(values)
        stats["kurtosis"][col] = kurtosis(values)

    return stats, columns


def format_table(stats: dict, columns: list[str], cols_per_block: int = 5) -> str:
    """Format the descriptive statistics into a readable table.
    
    Parameters
    ----------
    stats : dict
    Descriptive statistics as returned by `describe()`.
    columns : list[str]
    List of column names in the dataset.
    cols_per_block : int, optional
    Number of columns to display per block. Default is 5.
        
    Returns
-------
    table_str : str
    Formatted table as a string.
    """
    
    metrics = [
        "count",
        "mean",
        "std",
        "min",
        "25%",
        "50%",
        "75%",
        "max",
        "range",
        "iqr",
        "skewness",
        "kurtosis",
    ]
    lines: list[str] = []

    # Helper function to format values
    def _fmt(v):
        if isinstance(v, int):
            return str(v)
        try:
            if isnan(v):
                return "NaN"
        except TypeError:
            pass
        return f"{v:.6f}"

    # Process columns in blocks
    for start in range(0, len(columns), cols_per_block):
        block_cols = columns[start : start + cols_per_block]
        if not block_cols:
            continue

        # Column widths
        col_widths = {"metric": max(len(m) for m in metrics)}
        for col in block_cols:
            col_widths[col] = len(col)

        # Calculate max width for each column
        for metric in metrics:
            for col in block_cols:
                v = stats[metric][col]
                txt = _fmt(v)
                if len(txt) > col_widths[col]:
                    col_widths[col] = len(txt)

        # Header
        parts = ["".ljust(col_widths["metric"])]
        for col in block_cols:
            parts.append(col.rjust(col_widths[col]))
        lines.append("  ".join(parts))

        # Separator
        lines.append("-" * len(lines[-1]))

        # Rows
        for metric in metrics:
            row = [metric.ljust(col_widths["metric"])]
            for col in block_cols:
                row.append(_fmt(stats[metric][col]).rjust(col_widths[col]))
            lines.append("  ".join(row))

        # Add a blank line between blocks
        lines.append("")

    # Remove trailing blank line if present
    if lines and lines[-1] == "":
        lines.pop()

    return "\n".join(lines)


# Entry point for execution
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 2:
        print("Usage: python describe.py [path_to_dataset]")
        sys.exit(1)

    path = sys.argv[1] if len(sys.argv) == 2 else DEFAULT_TRAIN_DATASET_PATH
    data = load_dataset(path)
    stats, columns = describe(data)
    print(format_table(stats, columns))
