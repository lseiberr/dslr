import os
import sys
import json
from typing import Dict, List
import matplotlib.pyplot as plt
from utils.utils import get_data, get_courses, get_houses, get_students_data
from config.config import (
    HISTOGRAM_THRESHOLD,
    HISTOGRAM_STRENGTH,
    DEFAULT_TRAIN_DATASET_PATH
)


def build_house_course_values(file_path: str) -> Dict[str, Dict[str, List[float]]]:
    """Load dataset and return per-house, per-course numeric values.

    Parameters
    ----------
    file_path : str
        Path to the CSV dataset.

    Returns
    -------
    values_by_house : dict[str, dict[str, list[float]]]
        Mapping house -> (mapping course -> list of float scores).
    """

    rows, header = get_data(file_path)
    courses = get_courses(header)
    gryffindor, slytherin, ravenclaw, hufflepuff = get_houses(rows)

    values_by_house: Dict[str, Dict[str, List[float]]] = {
        "Gryffindor": get_students_data(gryffindor, courses, header),
        "Slytherin": get_students_data(slytherin, courses, header),
        "Ravenclaw": get_students_data(ravenclaw, courses, header),
        "Hufflepuff": get_students_data(hufflepuff, courses, header),
    }
    return values_by_house


def _compute_bins(values: List[float], num_bins: int = 20) -> List[float]:
    """Compute histogram bin edges for a list of values.

    Parameters
    ----------
    values : list[float]
        Numeric values to bin.
    num_bins : int, optional
        Desired number of bins, by default 20.

    Returns
    -------
    bins : list[float]
        List of bin edges usable with matplotlib.
    """

    if not values:
        return []

    v_min = values[0]
    v_max = values[0]
    for v in values[1:]:
        if v < v_min:
            v_min = v
        if v > v_max:
            v_max = v

    if v_min == v_max:
        return [v_min - 0.5, v_max + 0.5]

    bin_width = (v_max - v_min) / num_bins
    return [v_min + i * bin_width for i in range(num_bins + 1)]


def plot_histograms(values_by_house: Dict[str, Dict[str, List[float]]]) -> None:
    """Display histograms for each course, colored by house.

    All courses are arranged in a grid of subplots (one subplot per
    course). Within each subplot, four overlaid histograms (one per
    house) are drawn using common bins.

    Parameters
    ----------
    values_by_house : dict[str, dict[str, list[float]]]
        Mapping house -> (mapping course -> list of float scores).
    """

    # Get course keys and drop non-score-like columns
    some_house = next(iter(values_by_house.values()))
    all_courses = list(some_house.keys())
    courses = [c for c in all_courses if c not in {
        "Index", "First Name", "Last Name", "Birthday", "Best Hand", "Hogwarts House",
    }]
    num_courses = len(courses)

    if num_courses == 0:
        return

    # Determine grid size
    n_cols = 3
    n_rows = (num_courses + n_cols - 1) // n_cols

    # Define colors for each house
    house_colors = {
        "Gryffindor": "gold",
        "Slytherin": "green",
        "Ravenclaw": "red",
        "Hufflepuff": "blue",
    }

    # Flatten axes array for easy indexing
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 2.8 * n_rows))
    if n_rows == 1 and n_cols == 1:
        axes_grid = [[axes]]
    elif n_rows == 1:
        axes_grid = [list(axes)]
    elif n_cols == 1:
        axes_grid = [[ax] for ax in axes]
    else:
        axes_grid = [list(row) for row in axes]

    # Plot each course
    for idx, course in enumerate(courses):
        row = idx // n_cols
        col = idx % n_cols
        ax = axes_grid[row][col]

        # Gather all values across houses to define common bins
        all_values: List[float] = []
        for house in values_by_house:
            all_values.extend(values_by_house[house][course])
        if not all_values:
            ax.set_visible(False)
            continue

        bins = _compute_bins(all_values)
        if not bins:
            ax.set_visible(False)
            continue

        # Plot histogram for each house
        for house, color in house_colors.items():
            vals = values_by_house[house][course]
            if not vals:
                continue
            ax.hist(
                vals,
                bins=bins,
                alpha=0.5,
                label=house,
                color=color,
            )

        ax.set_title(course)
        ax.set_xlabel("Score")
        ax.set_ylabel("Number of students")

    # Hide any unused axes (when grid is larger than number of courses)
    total_slots = n_rows * n_cols
    if total_slots > num_courses:
        for empty_idx in range(num_courses, total_slots):
            row = empty_idx // n_cols
            col = empty_idx % n_cols
            axes_grid[row][col].set_visible(False)

    # Put a single legend for all subplots
    handles, labels = axes_grid[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right")

    fig.suptitle("Score distribution by house per course")
    fig.tight_layout(rect=[0, 0, 0.98, 0.94])
    plt.subplots_adjust(hspace=0.6)
    plt.show()


def select_discriminant_courses(
    values_by_house: Dict[str, Dict[str, List[float]]],
    threshold: float = HISTOGRAM_THRESHOLD * HISTOGRAM_STRENGTH,
) -> List[str]:
    """Automatically select courses whose distributions differ between houses.

    The idea is: for each course and each house, we compute the mean
    score. If, for a given course, at least one house has a mean that
    is far from the global mean (by ``threshold * (max - min)``), then
    this course is considered discriminant and kept.

    Parameters
    ----------
    values_by_house : dict[str, dict[str, list[float]]]
        Mapping house -> (mapping course -> list of float scores).
    threshold : float, optional
        Fraction of the total score range used as a cutoff. Larger
        values mean fewer courses are selected. Default is 0.15.

    Returns
    -------
    selected : list[str]
        List of course names considered discriminant.
    """

    some_house = next(iter(values_by_house.values()))
    courses = list(some_house.keys())
    courses.remove("Index")
    selected: List[str] = []

    # Evaluate each course
    for course in courses:
        all_values: List[float] = []
        per_house_means: Dict[str, float] = {}

        for house, course_values in values_by_house.items():
            vals = course_values[course]
            if not vals:
                continue
            all_values.extend(vals)
            s = 0.0
            for v in vals:
                s += v
            per_house_means[house] = s / float(len(vals))

        if len(all_values) == 0 or len(per_house_means) == 0:
            continue

        # compute global range and mean
        v_min = all_values[0]
        v_max = all_values[0]
        total_sum = all_values[0]
        for v in all_values[1:]:
            if v < v_min:
                v_min = v
            if v > v_max:
                v_max = v
            total_sum += v

        score_range = v_max - v_min
        # If all values are identical, this is not discriminant
        if score_range == 0.0:
            continue

        global_mean = total_sum / float(len(all_values))
        cutoff = threshold * score_range

        # Check if any house mean is far from the global mean
        keep_course = False
        for mean in per_house_means.values():
            if abs(mean - global_mean) >= cutoff:
                keep_course = True
                break

        if keep_course:
            selected.append(course)

    return selected


def save_selected_courses(courses: List[str], output_path: str) -> None:
    """Save selected course names to a JSON file.

    Parameters
    ----------
    courses : list[str]
        Names of the courses to store.
    output_path : str
        Path to the JSON file to create or overwrite.
    """

    # Ensure parent directory exists if a path is provided
    directory = os.path.dirname(output_path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(courses, f, indent=2, ensure_ascii=False)


def main() -> None:
    # Parse command-line arguments (optional dataset path)
    if len(sys.argv) > 2:
        print("Usage: python3 histogram.py [path_to_dataset]")
        sys.exit(1)

    file_path = sys.argv[1] if len(sys.argv) == 2 else DEFAULT_TRAIN_DATASET_PATH

    # Load dataset and build per-house course values
    values_by_house = build_house_course_values(file_path)

    # Select discriminant courses and save to JSON
    selected = select_discriminant_courses(values_by_house)
    save_selected_courses(selected, "results/selected_features_histogram.json")
    print("Initial selected features (histogram step):", selected)
    print("Selected courses from histogram saved to results/selected_features_histogram.json")

    # Plot histograms for all courses
    plot_histograms(values_by_house)

# Execute main function
if __name__ == "__main__":
    main()
