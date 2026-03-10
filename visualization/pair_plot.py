import json
from typing import List
import matplotlib.pyplot as plt
from utils.normalize_dataset import normalize_dataset
from config.config import DEFAULT_TRAIN_DATASET_PATH


def load_selected_features(path: str) -> List[str]:
    """Load final selected feature names from a JSON file.

    Parameters
    ----------
    path : str
        Path to the JSON file produced by scatter_plot.py.

    Returns
    -------
    features : list[str]
        List of feature (course) names.
    """

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return list(data)


def plot_pairplot(path: str = DEFAULT_TRAIN_DATASET_PATH) -> None:
    """Display a pair plot (scatter matrix) of the selected features.

    Parameters
    ----------
    path : str
        Path to the CSV dataset.
    """

    # Load normalized dataset and header
    data, header = normalize_dataset(path)
    courses = [name for name in header if name != "Hogwarts House"]

    # Load features selected after histogram + scatter
    selected = load_selected_features("results/selected_features_scatter.json")
    features = [c for c in courses if c in selected]

    if len(features) < 2:
        print("Not enough features to build a pair plot.")
        return

    # Extract houses and set colors
    houses = sorted({row["Hogwarts House"] for row in data})
    colors = ["#E63946", "#2A9D8F", "#457B9D", "#F4A261"]
    color_map = {house: colors[i % len(colors)] for i, house in enumerate(houses)}

    n = len(features)
    fig, axes = plt.subplots(n, n, figsize=(3 * n, 3 * n))

    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            feat_y = features[i]
            feat_x = features[j]

            if i == j:
                # Show histogram of the feature on the diagonal
                xs = [row[feat_x] for row in data]
                ax.hist(xs, bins=20, color="#888888", alpha=0.7)
                ax.set_ylabel("")
                ax.set_xlabel("")
            else:
                for house in houses:
                    xs = [row[feat_x] for row in data if row["Hogwarts House"] == house]
                    ys = [row[feat_y] for row in data if row["Hogwarts House"] == house]
                    ax.scatter(xs, ys, color=color_map[house], alpha=0.5, s=10)
                ax.set_ylabel("")
                ax.set_xlabel("")

            # Only label outer axes to keep the plot readable
            if i == n - 1:
                ax.set_xlabel(feat_x)
            if j == 0:
                ax.set_ylabel(feat_y)

    # Build a single legend outside the grid
    handles = []
    labels = []
    for house in houses:
        handles.append(
            plt.Line2D(
                [], [], marker="o", linestyle="", color=color_map[house], label=house
            )
        )
        labels.append(house)
    fig.legend(handles, labels, loc="upper right")

    fig.suptitle("Pair plot of selected features (colored by house)")
    fig.tight_layout(rect=[0, 0, 0.9, 0.95])
    plt.show()


def main() -> None:
    """Entry point for the pair plot program."""
    import sys

    if len(sys.argv) > 2:
        print("Usage: python3 pair_plot.py [path_to_dataset]")
        sys.exit(1)

    path = sys.argv[1] if len(sys.argv) == 2 else DEFAULT_TRAIN_DATASET_PATH
    plot_pairplot(path)


# Entry point for the script
if __name__ == "__main__":
    main()
