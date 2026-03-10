from __future__ import annotations
import os
import sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print(PROJECT_ROOT)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ---------------------------------------------------------------------------
# Histogram selection configuration
# ---------------------------------------------------------------------------

# Base threshold used in histogram.select_discriminant_courses
# Higher value -> fewer courses selected by histogram
HISTOGRAM_THRESHOLD: float = 0.15

# Optional multiplier to make histogram selection more or less aggressive.
# Effective threshold used in code will be HISTOGRAM_THRESHOLD * HISTOGRAM_STRENGTH.
HISTOGRAM_STRENGTH: float = 1.0


# ---------------------------------------------------------------------------
# Pair-plot / scatter filtering configuration
# ---------------------------------------------------------------------------

# Whether to apply an automatic correlation-based filtering step after histogram.
# If False, scatter_plot.py can still be used for analysis/visualization only.
USE_PAIR_PLOT_FILTERING: bool = True

# Correlation threshold (absolute value) above which two features are
# considered "too similar" in scatter/pair-plot analysis.
# Higher value -> fewer features removed.
PAIR_CORR_THRESHOLD: float = 0.9


# ---------------------------------------------------------------------------
# Training / prediction feature configuration
# ---------------------------------------------------------------------------

# If True: use all numeric-like features (except non-feature columns) from the
# dataset for training and prediction.
# If False: use only the features listed in results/selected_features_scatter.json
USE_ALL_FEATURES_FOR_MODEL: bool = True


# ---------------------------------------------------------------------------
# Logistic regression hyperparameters
# ---------------------------------------------------------------------------

# Learning rate used in gradient descent inside logreg_train.py
LEARNING_RATE: float = 0.01

# Number of iterations (epochs) for gradient descent
NUM_EPOCHS: int = 50


# ---------------------------------------------------------------------------
# Dataset paths configuration
# ---------------------------------------------------------------------------

# Default paths for train and test datasets
DEFAULT_TRAIN_DATASET_PATH: str = PROJECT_ROOT + "/datasets/dataset_train.csv"
DEFAULT_TEST_DATASET_PATH: str = PROJECT_ROOT + "/datasets/dataset_test.csv"
