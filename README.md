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
