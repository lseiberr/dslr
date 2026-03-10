import matplotlib.pyplot as plt
from utils.normalize_dataset import normalize_dataset
import json
from visualization.histogram import save_selected_courses
from config.config import (
USE_PAIR_PLOT_FILTERING,
PAIR_CORR_THRESHOLD,
DEFAULT_TRAIN_DATASET_PATH
)


def selected_courses(json_path):
    """Load final selected feature names from a JSON file.
    
    Parameters
    ----------
    json_path : str
        Path to the JSON file containing selected features.

    Returns
    -------
    data : list[str]
        List of selected feature (course) names.
    """

    with open(json_path, 'r') as f:
        data = json.load(f)
    return data


def scatter_plot_on_axis(ax, data, course_x, course_y, corr):
    """Draw a scatter plot on an existing Axes if correlation passes threshold.
    
    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes on which to draw the scatter plot.
    data : list[dict[str, float]]
        Normalized dataset rows.
    course_x : str
        Name of the feature for the x-axis.
    course_y : str
        Name of the feature for the y-axis.
    corr : float
        Pearson correlation coefficient between course_x and course_y.
    """

    if abs(corr) < PAIR_CORR_THRESHOLD:
        # Leave the axis blank if correlation too low
        ax.set_visible(False)
        return

    # Identify houses from the data
    houses = sorted({row["Hogwarts House"] for row in data})
    colors = ['#E63946', '#2A9D8F', '#457B9D', '#F4A261']
    color_map = dict(zip(houses, colors))

    for house in houses:
        xs = [row[course_x] for row in data if row["Hogwarts House"] == house]
        ys = [row[course_y] for row in data if row["Hogwarts House"] == house]
        ax.scatter(xs, ys, label=house, color=color_map[house], alpha=0.6, s=10)

    ax.set_xlabel(course_x)
    ax.set_ylabel(course_y)
    ax.set_title(f'{course_x} vs {course_y} (corr={corr:.3f})')
    ax.grid(True)


# Main execution block
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 2:
        print("Usage: python3 scatter_plot.py [path_to_dataset]")
        sys.exit(1)

    path = sys.argv[1] if len(sys.argv) == 2 else DEFAULT_TRAIN_DATASET_PATH

    data, header = normalize_dataset(path)
    courses = [name for name in header if name != "Hogwarts House"]
    hist_selected = selected_courses("results/selected_features_histogram.json")
    selected_course_names = [course for course in courses if course in hist_selected]

    if len(selected_course_names) < 2:
        print("Not enough selected courses for scatter plot.")
    else:
        corrs_for_courses = {}
        for i in range(len(selected_course_names)):
            for j in range(i + 1, len(selected_course_names)):
                c1 = selected_course_names[i]
                c2 = selected_course_names[j]

                # Build simple column vectors from normalized rows
                corr = 0.0
                xs = [row[c1] for row in data]
                ys = [row[c2] for row in data]

                # Compute Pearson correlation manually
                n = len(xs)
                if n > 1:
                    mean_x = sum(xs) / n
                    mean_y = sum(ys) / n
                    num = sum((xs[k] - mean_x) * (ys[k] - mean_y) for k in range(n))
                    den_x = sum((xs[k] - mean_x) ** 2 for k in range(n))
                    den_y = sum((ys[k] - mean_y) ** 2 for k in range(n))
                    if den_x > 0 and den_y > 0:
                        corr = num / (den_x ** 0.5 * den_y ** 0.5)

                # Store correlation for later analysis and plotting
                corrs_for_courses[(c1, c2)] = corr

        # Always print analysis info
        sorted_pairs = sorted(
            corrs_for_courses.items(),
            key=lambda kv: abs(kv[1])
        )
        print("\nPairs sorted by increasing absolute correlation (lowest first):")
        for (c1, c2), corr in sorted_pairs:
            print(f"{c1} - {c2}: corr = {corr:.3f} (|corr| = {abs(corr):.3f})")

        usefulness = {course: [] for course in selected_course_names}
        for (c1, c2), corr in corrs_for_courses.items():
            usefulness[c1].append(abs(corr))
            usefulness[c2].append(abs(corr))
        avg_usefulness = {
            c: (sum(vals) / len(vals)) if vals else 0.0
            for c, vals in usefulness.items()
        }
        print("\nMean absolute correlation per course:")
        for c, score in sorted(avg_usefulness.items(), key=lambda kv: kv[1]):
            print(f"{c}: mean |corr| = {score:.3f}")

        # Optional automatic filtering based on correlation
        if USE_PAIR_PLOT_FILTERING:
            courses_to_delete = set()
            for (c1, c2), corr in corrs_for_courses.items():
                if abs(corr) >= PAIR_CORR_THRESHOLD:
                    # Drop the one with higher average |corr| to keep the "most independent" set
                    score1 = avg_usefulness.get(c1, 0.0)
                    score2 = avg_usefulness.get(c2, 0.0)
                    if score1 >= score2:
                        courses_to_delete.add(c1)
                    else:
                        courses_to_delete.add(c2)

            filtered_courses = [c for c in selected_course_names if c not in courses_to_delete]

            print("\nAutomatic scatter/pair filtering enabled.")
            print("Courses removed due to high correlation:", sorted(courses_to_delete))
            print("Final selected features:", filtered_courses)

            save_selected_courses(filtered_courses, "results/selected_features_scatter.json")
        else:
            print("\nAutomatic scatter/pair filtering is disabled (USE_PAIR_PLOT_FILTERING = False).")

        # --- Plotting section: arrange scatter plots in one or more figures ---
        if not corrs_for_courses:
            sys.exit(0)

        # We only want to create axes for actually plotted pairs (corr above threshold)
        plotted_pairs = [item for item in corrs_for_courses.items() if abs(item[1]) >= PAIR_CORR_THRESHOLD]

        if not plotted_pairs:
            print("No course pairs passed the correlation threshold for plotting.")
            sys.exit(0)

        # Fixed grid size per figure (e.g., 3x3 = 9 plots per window)
        plots_per_fig = 9

        for start in range(0, len(plotted_pairs), plots_per_fig):
            fig_pairs = plotted_pairs[start:start + plots_per_fig]
            n_sub = len(fig_pairs)
            n_cols = 3
            n_rows = (n_sub + n_cols - 1) // n_cols

            fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))

            # Normalize axes to a flat list for simple indexing
            if n_rows == 1 and n_cols == 1:
                axes_list = [axes]
            elif n_rows == 1 or n_cols == 1:
                axes_list = list(axes)
            else:
                axes_list = [ax for row_axes in axes for ax in row_axes]

            for idx, ((c1, c2), corr) in enumerate(fig_pairs):
                ax = axes_list[idx]
                scatter_plot_on_axis(ax, data, c1, c2, corr)

            # If there are unused axes in the last figure, hide them
            for ax in axes_list[n_sub:]:
                ax.set_visible(False)

            fig.suptitle("Scatter plots of selected course pairs")
            fig.tight_layout(rect=[0, 0, 1, 0.96])

        plt.show()
