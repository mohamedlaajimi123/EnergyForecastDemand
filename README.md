---
title: Household Energy Forecasting
sdk: gradio
sdk_version: "5.50.0"
python_version: "3.12"
app_file: app/app.py
---

# EnergyForecastDemand

## Python environment setup (Windows)

Use Python 3.12 as the project target. It is available as a Colab runtime and
can be selected for a Hugging Face Space. The pinned packages also support the
Spaces default Python 3.10.

Python 3.12 must already be installed before running these commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --prefix .venv --name energyforecastdemand --display-name "Python (.venv) - EnergyForecastDemand"
```

In VS Code, open the repository and select `.venv\Scripts\python.exe` as the
Python interpreter. The workspace defaults to this interpreter. For a Jupyter
notebook, select `Python (.venv) - EnergyForecastDemand` from the kernel
picker. The kernel specification is installed inside `.venv`.

## Data

Keep untracked raw datasets under `data/raw/`, `raw/`, or `raw_data/`.
These directories are ignored by Git.

For a Gradio Hugging Face Space, set `python_version: 3.12` in the Space
README YAML metadata; Spaces otherwise defaults to Python 3.10.

## Phase 1: data preparation and EDA

Run the unit tests and open the notebook from the repository root:

```powershell
python -m unittest discover -s tests -v
jupyter lab notebooks/phase1_data_preparation_eda.ipynb
```

The notebook writes hourly features and quality tables under `data/processed/`
and static EDA figures under `reports/figures/`. The loader tries `ucimlrepo`
first and, if needed, reads the official ZIP fallback in memory; it does not
save raw data. Any manually added raw files belong under ignored `data/raw/`.
EDA figures and IQR fences use observations before 1 June 2010 only. Rolling
feature windows allow 18 of 24 or 126 of 168 preceding valid hourly targets;
the generated forecast-horizon availability table marks which lag and rolling
features can be constructed without forecast-period observations.

## Phase 2: day types and abnormal days

Run the training-only clustering and anomaly comparison after Phase 1:

```powershell
python -m src.day_analysis
```

Only complete 24-hour days enter the analysis; incomplete days are listed in
`data/processed/daily_curve_quality.csv` and excluded rather than imputed.
Raw-magnitude and daily-normalized shape curves are compared for k=2, 3, and 4
using K-means and Ward hierarchical clustering. `StandardScaler`, clustering,
DBSCAN, PCA, and Isolation Forest are fit on complete days before 1 June 2010.
Later complete days use only the training scaler and fitted models: K-means
predicts directly, hierarchical clustering assigns to the nearest
training-cluster centroid, PCA-DBSCAN flags a day if it is farther than `eps`
from every training core day, and Isolation Forest predicts with its training
fit. DBSCAN settings are selected on training days to target about 5% noise
(within the requested 1-10% range); the sweep compares raw and PCA-reduced
spaces and several `min_samples` values.

Phase 2 writes comparison tables and day labels to `data/processed/`, including
`day_clusters.csv` for the selected day-type method, plus diagnostic PNGs under
`reports/figures/`. Weekday/weekend, month, and season shares are computed on
training days and saved for every k/representation/method candidate. To refit
the selected scaler and clustering model inside a later time-series fold, pass
that fold's complete-day curves and the selected configuration to
`fit_chosen_day_clustering` in `src/day_analysis.py`. Detector comparisons
report counts and agreement only; there is no anomaly ground-truth accuracy
score.

## Phase 3: supervised models

After Phases 1 and 2, run expanding-window `TimeSeriesSplit` model selection
and one final evaluation on complete target days starting 1 June 2010:

```powershell
python -m src.forecast
```

Every model receives only energy history available before its forecast origin,
known calendar values, and, for cluster-feature variants, the previous
complete day's cluster. An incomplete previous day is encoded as `unknown`.
The fold's scaler and day clusterer are fitted only on its training days;
model imputers, level thresholds, and estimators are also fitted per fold.
Global intensity, voltage, reactive power, and sub-meter measurements are not
model inputs. The comparison includes a same-hour-last-week baseline for
forecasting, hourly levels, and each sub-meter target.

Phase 3 writes cross-validation and test metrics, per-horizon forecast errors,
classification reports, quantile scores, and test predictions under
`data/processed/`. The trained forecast, classification, and multi-output
sub-meter model bundles are saved under `models/`. `predict_24h(history, date,
model)` in `src/forecast.py` accepts hourly history with an `energy_kwh` column
and a model name (`ridge` or `lightgbm`); it returns the next 24 timestamps,
forecast, and interval columns. Ridge interval values are null; LightGBM's
lower and upper values come from its fitted 0.1 and 0.9 quantile estimators.

## Phase 4: Gradio app and Hugging Face Spaces

Run the app locally from the repository root after Phases 1-3 artifacts are
present:

```powershell
.\.venv\Scripts\python.exe app\app.py
```

Open `http://127.0.0.1:7860`. The app loads saved model bundles and processed
history; it performs inference for the selected date without fitting models
or downloading the source dataset. Forecast, classification, and sub-meter
features use only observations before that date plus known calendar values.
The date picker includes every calendar date in the test period. If some or
all actual target readings are missing, the app still forecasts when prior
history is available and explicitly marks actuals as unavailable or partial.
Forecast energy is floored at zero for display. Meter predictions are clipped
at zero; when their sum exceeds the nonnegative forecast total, the three
meter values are proportionally scaled and `Other` is the remaining amount.
The allocation therefore has no negative shares and sums to the displayed
nonnegative forecast total.

`scripts/prepare_space_snapshot.py` builds a clean upload folder containing
only the app, its source modules, the processed CSVs it reads, and the saved
models. It maps `README-space.md` and `requirements-space.txt` to the filenames
that Spaces expects. It does not copy Git history, `.git`, `.venv`, raw data,
notebooks, tests, reports, or unused processed files.

To prepare and test the exact snapshot before publishing, run these commands
from the repository root in PowerShell:

```powershell
$snapshot = Join-Path $env:TEMP ("energyforecast-space-" + [guid]::NewGuid().ToString("N"))
.\.venv\Scripts\python.exe scripts\prepare_space_snapshot.py $snapshot
$env:PORT = "7861"
& .\.venv\Scripts\python.exe "$snapshot\app\app.py"
```

Open `http://127.0.0.1:7861` and confirm the app loads. Stop the local server
with Ctrl+C before publishing. The snapshot builder refuses a non-empty
destination so it will not silently overwrite an existing folder.
It also rejects model files that are still Git LFS pointers; if necessary,
run `git lfs pull` first so the real model files are present in the worktree.

To publish without transferring GitHub history, authenticate and upload that
folder directly with the Hugging Face CLI. Create or select the intended
Gradio Space first; `--delete="*"` replaces its existing root contents with
this curated snapshot.

```powershell
hf auth login
$repoId = "your-account/your-space"
hf upload --repo-type=space --delete="*" --commit-message="Publish clean app snapshot" $repoId $snapshot .
```

Authentication stays in the local CLI; never put tokens in this repository or
chat. This uses a snapshot upload, not a Git remote or `git push`, and does not
rewrite GitHub history. Hugging Face CLI handles transferring the model files;
the included three model files total about 63 MiB.
