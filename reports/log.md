# Decision log

- The GitHub repository was empty when inspected. The local workspace was connected to `origin` on the task branch `setup-python-environment` without overwriting repository content.
- The user's project workflow and environment requirements are recorded in `.github/copilot-instructions.md`.
- Phase 0 was accepted. Bootstrap commit `36d50b7` created remote `main`; setup commit `50a6f96` is pushed to `setup-python-environment`. The task branch is not merged and awaits separate user confirmation. Phase 1 has not started.
- Project dependencies are installed only in `.venv`; the Jupyter kernel specification is registered inside that environment.
- After pin changes, the registered kernel executed imports for every direct dependency and reported the `.venv` Python executable.
- `.vscode/settings.json` uses `${workspaceFolder}` for its interpreter path; it contains no machine-specific absolute paths.
- Python 3.12 is the chosen hosted-runtime target. Google Colab currently offers Python 3.12 and 3.13 runtimes; Hugging Face Spaces allows selecting a Python version and defaults to 3.10.
- Exact direct dependency pins: `ucimlrepo==0.0.7`, `jupyter==1.1.1`, `ipykernel==7.3.0`, `pandas==2.3.3`, `numpy==2.2.6`, `scikit-learn==1.7.2`, `lightgbm==4.6.0`, `scipy==1.15.3`, `matplotlib==3.10.9`, `plotly==7.3.0`, `joblib==1.6.0`, and `gradio==5.50.0`.
- PyPI release metadata and wheel files support these pins on Linux CPython 3.10 and 3.12; the local Windows Python 3.13.1 environment imports every pinned library and `pip check` reports no broken requirements.
- Python 3.12 (Colab/Spaces) has not been tested by running the packages under that interpreter or on either hosted service. The machine only has Python 3.13.1; no Python runtime was installed outside `.venv`.
- The pip compatibility dry runs used Python 3.13.1 with simulated `--python-version` and platform tags. The first unpinned run backtracked for a long time. Later runs were not valid hosted-runtime tests: the narrow manylinux tag filter initially excluded the selected pandas/NumPy wheels, and pip still evaluated Python-conditional dependencies such as `audioop-lts` against the host interpreter. PyPI metadata showed LightGBM 4.7.0 requires Python 3.11+, so it was replaced with 4.6.0; pandas 2.3.3, NumPy 2.2.6, and Gradio 5.50.0 have metadata/wheels matching the intended runtimes. Package imports were then tested locally on Python 3.13.1.
- Raw datasets belong in `data/raw/`, `raw/`, or `raw_data/`; these locations are ignored by Git. No raw data is currently present.
