# 42_DSLR

Logistic Regression and data science **from scratch**, without pandas or numpy, to classify Hogwarts students into their houses.

The project is split into three main parts:

- **Exploration & visualization**
- **Preprocessing & feature selection**
- **Training, evaluation and prediction** of a logistic regression model

All global thresholds, hyperparameters and dataset paths are centralized in `config/config.py`.

---

## 1. Installation & environment

### 1.1. Prerequisites

- Python 3.10+
- `venv` available (standard Python module)

### 1.2. Clone the repository

```bash
git clone git@vogsphere.42perpignan.fr:vogsphere/intra-uuid-4188b180-3379-43dc-bab8-bae0473d9248-7112837-lseiberr 42_DSLR
cd 42_DSLR
```

### 1.3. Create and activate the virtualenv

On UNIX systems:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 1.4. Install dependencies

Dependencies are listed in `requirements.txt`:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 2. Project structure (high level)

- `config/config.py`

  - Global configuration:
    - histogram & scatter thresholds (`HISTOGRAM_THRESHOLD`, `HISTOGRAM_STRENGTH`, `PAIR_CORR_THRESHOLD`, `USE_PAIR_PLOT_FILTERING`, `USE_ALL_FEATURES_FOR_MODEL`)
    - model hyperparameters (`LEARNING_RATE`, `NUM_EPOCHS`)
    - dataset paths (`DEFAULT_TRAIN_DATASET_PATH`, `DEFAULT_TEST_DATASET_PATH`)

- `utils/`

  - `utils/utils.py`: CSV reading, splitting by house, basic numeric utilities.
  - `utils/normalize_dataset.py`: pure-Python dataset normalization (median fill + standardization).

- `visualization/`

  - `visualization/describe.py`: descriptive statistics.
  - `visualization/histogram.py`: per-course histograms & initial feature selection.
  - `visualization/scatter_plot.py`: pairwise correlations + optional automatic feature filtering.
  - `visualization/pair_plot.py`: pair plot on the final selected features.

- Top-level model scripts

  - `train.py`: train the one-vs-all logistic regression and save weights.
  - `evaluate.py`: evaluate the trained model on the training set.
  - `predict.py`: predict on the test set and write `results/houses.csv`.

- `datasets/`

  - `datasets/dataset_train.csv`
  - `datasets/dataset_test.csv`

- `results/` (created on the fly)
  - `results/selected_features_histogram.json`
  - `results/selected_features_scatter.json`
  - `results/weights.csv`
  - `results/houses.csv`

</br></br>
All commands below are meant to be run **from the project root** (`42_DSLR/`) with the virtualenv activated.

---

## 3. Data exploration & visualization

### 3.1. Descriptive statistics

Script: `visualization/describe.py`

Goal: reproduce a `df.describe()`-like summary by hand (count, mean, std, min, percentiles, max, range, IQR, skewness, kurtosis) on all numeric columns.

Run:

```bash
python3 -m visualization.describe
```

- By default, the train dataset path comes from `config/config.py` (`DEFAULT_TRAIN_DATASET_PATH`).
- You can pass a custom dataset path as an argument:

```bash
python3 -m visualization.describe path/to/your_dataset.csv
```

The script prints a nicely formatted table to the terminal.

---

### 3.2. Histograms & initial feature selection

Script: `visualization/histogram.py`

Goal:

- Display score distributions per course, colored by house (one subplot per course).
- Automatically select “discriminant” courses whose per-house means significantly deviate from the global mean.

Run:

```bash
python3 -m visualization.histogram
```

What it does:

1. Loads the training dataset (`DEFAULT_TRAIN_DATASET_PATH`).
2. Splits rows by house and extracts numeric course values.
3. Selects discriminant courses using `HISTOGRAM_THRESHOLD * HISTOGRAM_STRENGTH`.
4. Saves the selected course list to `results/selected_features_histogram.json`.
5. Prints the initial selected features in the terminal.
6. Opens one or more `matplotlib` windows showing histograms per course and house.

---

### 3.3. Scatter plot & correlation-based filtering

Script: `visualization/scatter_plot.py`

Goal:

- Take the histogram-selected features.
- Compute pairwise Pearson correlations on the **normalized** dataset.
- Optionally filter out highly correlated features.
- Display scatter plots for the most relevant pairs.

Run:

```bash
python3 -m visualization.scatter_plot
```

What it does:

1. Normalizes the training dataset via `utils.normalize_dataset.normalize_dataset`.
2. Loads `results/selected_features_histogram.json` and keeps only those features.
3. For each feature pair, computes Pearson correlation.
4. Prints to the terminal:
   - all pairs sorted by increasing absolute correlation,
   - the mean absolute correlation per feature.
5. If `USE_PAIR_PLOT_FILTERING = True` in `config/config.py`:
   - automatically prunes some highly correlated features using `PAIR_CORR_THRESHOLD` and the average |corr|,
   - saves the final feature list to `results/selected_features_scatter.json`,
   - prints which features were removed and which were kept.
6. Opens scatter plot windows for all feature pairs whose |corr| ≥ `PAIR_CORR_THRESHOLD` (up to 9 plots per figure).

---

### 3.4. Global pair plot

Script: `visualization/pair_plot.py`

Goal:

- Visualize the final selected features (after histogram + scatter) as a full pair plot (scatter matrix):
  - diagonal: histograms per feature,
  - off-diagonal: scatter plots colored by house.

Run:

```bash
python3 -m visualization.pair_plot
```

What it does:

1. Normalizes the training dataset.
2. Loads `results/selected_features_scatter.json`.
3. Builds an n×n grid (n = number of final features).
4. Displays the matrix of plots with a legend mapping colors to houses.

---

## 4. Training, evaluation, and prediction

### 4.1. Training

Script: `logreg_train.py`

Goal: train a one-vs-all logistic regression and save the learned weights.

Run:

```bash
python3 -m model.train
```

Behavior:

1. Loads the training dataset (`DEFAULT_TRAIN_DATASET_PATH` or a custom path passed as argument).
2. Normalizes features (median fill + standardization).
3. Chooses feature columns:
   - all numeric features if `USE_ALL_FEATURES_FOR_MODEL = True`,
   - otherwise, only features listed in `results/selected_features_scatter.json`.
4. Trains one logistic regression classifier per house (one-vs-all) using `LEARNING_RATE` and `NUM_EPOCHS` from config.
5. Saves the resulting weight matrix to `results/weights.csv`.
6. Prints a short message indicating training completion and where the weights were saved.

You can pass a custom training dataset path:

```bash
python3 -m model.train path/to/your_train.csv
```

---

### 4.2. Evaluation on train

Script: `evaluate_train.py`

Goal: evaluate the trained model on the training dataset and display accuracy and confusion matrix.

Run:

```bash
python3 -m model.evaluate
```

Behavior:

1. Loads the raw training dataset (`DEFAULT_TRAIN_DATASET_PATH`).
2. Computes normalization parameters and normalizes rows using the same logic as training.
3. Chooses feature columns exactly as in `logreg_train.py`.
4. Loads weights from `results/weights.csv`.
5. Predicts the house for every training row.
6. Prints:
   - overall accuracy (`X.XX% (correct/total)`),
   - a neatly aligned confusion matrix (rows = true house, columns = predicted house).

This is useful to quickly gauge model quality and to verify that normalization and feature selection are consistent across scripts.

---

### 4.3. Prediction on test

Script: `logreg_predict.py`

Goal: predict houses for the test dataset and generate `results/houses.csv` in the required format.

Run:

```bash
python3 -m model.predict
```

Behavior:

1. Loads weights from `results/weights.csv`.
2. Loads the test dataset (`DEFAULT_TEST_DATASET_PATH` or a custom path passed as argument).
3. Computes normalization parameters on the test set and normalizes it using the same procedure as for training (for this project, using test-only stats is acceptable).
4. Selects the same feature columns order as in training.
5. For each row, builds a feature vector and predicts the most likely house.
6. Writes `results/houses.csv` with columns:

   ```csv
   Index,Hogwarts House
   0,Gryffindor
   1,Slytherin
   ...
   ```

You can also provide alternative paths:

```bash
python3 -m model.predict path/to/test.csv path/to/weights.csv
```

---

## 5. End-to-end workflow (summary)

From a fresh clone and virtualenv, a typical full run looks like this:

```bash
cd 42_DSLR
source .venv/bin/activate

# 1) Quick descriptive stats
python3 -m visualization.describe

# 2) Histograms + first feature selection
python3 -m visualization.histogram

# 3) Scatter plots + correlation analysis + optional filtering
python3 -m visualization.scatter_plot

# 4) Pair plot on final features
python3 -m visualization.pair_plot

# 5) Train the logistic regression model
python3 -m model.train

# 6) Evaluate on the training set
python3 -m model.evaluate

# 7) Predict houses for the test set
python3 -m model.predict
```

## 6. Bonus Part

1. The main:
Three differents ways to use it:

```bash
python3 main.py
```

```bash
python3 main.py [training_dataset]

```
```bash
python3 main.py [training_dataset] [testing_dataset]
```

2. The accuracy calculation
In the evaluate script `model/evaluate.py`, the model accuracy is calculated and printed to show the effenciency of the training.

3. The confusion matrix
In the evaluate script `model/evaluate.py`, a confusion matrix is done. This can help calculated, the accuracy, the precision and the recall of the model.

4. Describe verbose
In the describe script `visualization/describe.py`, the infos range, iqr, skewness, kurtosis are added.
Range

5. Docstring
All the code is documented with the Python docstring norm, respecting the PEP 257 conventions.

6. Global config
All programs are configurable through a centralized configuration file `config/config.py`.

7. Features filters
Ability to filter features with adjustable parameters in the configuration file.

8. This incredible Readme
