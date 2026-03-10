from pathlib import Path
import csv
from math import isnan
from typing import List, Dict, Tuple


def get_data(file_path: str) -> Tuple[list[list[str]], list[str]]:
    """Read a CSV file and return its content as rows and header.

    Parameters
    ----------
    file_path : str
    Path to the CSV file to read.

    Returns
    -------
    rows : list[list[str]]
    All rows of the CSV file, including the header row.
    header : list[str]
    The header row.

    Raises
    ------
    FileNotFoundError :
    If the file does not exist.
    ValueError :
    If the file is empty.
    """

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path.resolve()}")

    try:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            rows = list(reader)
    except UnicodeDecodeError:
        with open(path, newline="", encoding="latin-1") as f:
            reader = csv.reader(f)
            rows = list(reader)

    if not rows:
        raise ValueError(f"Fichier vide : {path.resolve()}")
    header = get_header(rows)
    return rows, header


def get_header(rows: List[List[str]]) -> List[str]:
    """Extract the header row from a list of CSV rows.

    Parameters
    ----------
    rows : list[list[str]]
    All rows read from a CSV file.

    Returns
    -------
    row :  list[str]
    The first row, interpreted as the header.
    """

    return rows[0]


def get_courses(header: List[str]) -> List[str]:
    """Extract course column names from a dataset header.

    Parameters
    ----------
    header : list[str]
    Full header row of the dataset.

    Returns
    -------
    courses :  List[str]
    Names of the course columns.
    """

    courses = header[:-1]
    return courses


def get_houses(rows: List[List[str]]) -> Tuple[list[list[str]],
                list[list[str]], list[list[str]], list[list[str]]]:
    """Split dataset rows into four lists, one per Hogwarts house.

    Parameters
    ----------
    rows : list[list[str]]
    All rows from the dataset, including header.

    Returns
    -------
    gryffindor : list[list[str]]
    Rows belonging to house Gryffindor.
    slytherin : list[list[str]]
    Rows belonging to house Slytherin.
    ravenclaw : list[list[str]]
    Rows belonging to house Ravenclaw.
    hufflepuff : list[list[str]]
    Rows belonging to house Hufflepuff.
    """

    header = rows[0]
    house_idx = header.index("Hogwarts House")
    gryffindor: list[list[str]] = []
    slytherin: list[list[str]] = []
    ravenclaw: list[list[str]] = []
    hufflepuff: list[list[str]] = []
    for row in rows[1:]:
        if not row:
            continue
        house = row[house_idx]
        if house == "Gryffindor":
            gryffindor.append(row)
        elif house == "Slytherin":
            slytherin.append(row)
        elif house == "Ravenclaw":
            ravenclaw.append(row)
        elif house == "Hufflepuff":
            hufflepuff.append(row)
    return gryffindor, slytherin, ravenclaw, hufflepuff


def get_students_data(house: List[List[str]], courses: List[str],
                    header: List[str]) -> Dict[str, List[float]]:
    """Collect numeric course values for all students of a given house.

    Parameters
    ----------
    house : list[list[str]]
    Rows corresponding to a single Hogwarts house.
    courses : list[str]
    Names of course columns to extract.
    header : list[str]
    Header row used to locate column indices.

    Returns
    -------
    student_data_for_a_house: dict[str, list[float]]
    Mapping course name, list of float values for that house.
    """

    student_data_for_a_house: Dict[str, List[float]] = {}
    for course in courses:
        student_data_for_a_house[course] = []
    for row in house:
        for course in courses:
            try:
                value = float(row[header.index(course)])
                student_data_for_a_house[course].append(value)
            except (ValueError, IndexError):
                continue
    return student_data_for_a_house


def is_float(value: str) -> bool:
    """Return True if a string can be safely converted to float.

    Parameters
    ----------
    value : str
    Input string to test.

    Returns
    -------
    result : bool
    True if conversion to float succeeds, False otherwise.
    """

    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def clean_numeric(values: List[float]) -> List[float]:
    """Clean NaN values from a list of floats.

    Parameters
    ----------
    values : list[float]
    List of numeric values possibly containing NaNs.

    Returns
    -------
    cleaned : list[float]
    List containing only finite values.
    """

    return [v for v in values if not isnan(v)]


def percentile(sorted_vals: List[float], p: float) -> float:
    """Compute a simple percentile from sorted values.

    Parameters
    ----------
    sorted_vals : List[float]
    Values sorted in ascending order.
    p : float
    Percentile to compute, between 0 and 100.

    Returns
    -------
    value : float
    The percentile estimate, or NaN if the list is empty.
    """

    if not sorted_vals:
        return float("nan")
    k = (len(sorted_vals) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    d0 = sorted_vals[f] * (c - k)
    d1 = sorted_vals[c] * (k - f)
    return d0 + d1


def skewness(values: List[float]) -> float:
    """Compute empirical skewness of a numeric sample.

    Parameters
    ----------
    values : List[float]
    Raw numeric values.

    Returns
    -------
    skew : float
    Skewness value, or NaN if there are fewer than 3 valid values.
    """
    
    clean = clean_numeric(values)
    n = len(clean)
    if n < 3:
        return float("nan")
    mean = sum(clean) / n
    var = sum((x - mean) ** 2 for x in clean) / n
    if var == 0:
        return 0.0
    std = var ** 0.5
    num = sum((x - mean) ** 3 for x in clean) / n
    return num / (std ** 3)


def kurtosis(values: List[float]) -> float:
    """Compute empirical excess kurtosis (kurtosis - 3) of a sample.

    Parameters
    ----------
    values : List[float]
    Raw numeric values.

    Returns
    -------
    kurt : float
    Excess kurtosis, or NaN if there are fewer than 4 valid values.
    """

    clean = clean_numeric(values)
    n = len(clean)
    if n < 4:
        return float("nan")
    mean = sum(clean) / n
    var = sum((x - mean) ** 2 for x in clean) / n
    if var == 0:
        return 0.0
    std = var ** 0.5
    num = sum((x - mean) ** 4 for x in clean) / n
    return num / (std ** 4) - 3.0


def load_numeric_columns_from_csv(path: str) -> Dict[str, List[float]]:
    """Load a CSV dataset and keep only numeric columns.

    Parameters
    ----------
    path : str
        Path to the CSV dataset.

    Returns
    -------
    numeric_data: dict[str, list[float]]
        Mapping from numeric column name to list of floats.
    """

    rows, header = get_data(path)
    raw_cols: Dict[str, List[str]] = {h: [] for h in header}
    for row in rows[1:]:
        if not row:
            continue
        for i, h in enumerate(header):
            val = row[i] if i < len(row) else ""
            raw_cols[h].append(val)

    numeric_data: Dict[str, List[float]] = {}
    for col, values in raw_cols.items():
        non_empty = [v for v in values if v != ""]
        if not non_empty:
            continue
        if all(is_float(v) for v in non_empty):
            floats: List[float] = []
            for v in values:
                if v == "":
                    floats.append(float("NaN"))
                else:
                    floats.append(float(v))
            numeric_data[col] = floats

    return numeric_data