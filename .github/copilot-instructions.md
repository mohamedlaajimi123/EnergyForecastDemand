# EnergyForecastDemand project instructions

## Repository workflow

- Repository: `https://github.com/mohamedlaajimi123/EnergyForecastDemand`.
- During Phase 0, inspect the repository and connect without overwriting existing content.
- Use one task branch per task and keep commits small and clearly named.
- After the user accepts a phase, show the changed files and proposed commit message, then commit and push that task branch.
- Merge a task branch into `main` only after the user's separate confirmation.
- Never force-push or invent commits or authors. Use the configured Git author; ask the user if it is missing or incorrect.
- Never commit raw data, tokens, or passwords.
- Do not install packages outside `.venv` without asking first.
- Keep `.venv` and raw data ignored by Git.
- Preserve the project scaffold directories `data/`, `notebooks/`, `src/`, `models/`, `app/`, and `reports/figures/` with `.gitkeep` files where needed.
- Record project decisions in `reports/log.md`.
- Do not begin a later phase or commit/push before the user authorizes it.

## Python and notebooks

- Keep exact `package==version` pins for `ucimlrepo`, `jupyter`, `ipykernel`, `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `scipy`, `matplotlib`, `plotly`, `joblib`, and `gradio` in `requirements.txt`.
- Use Python 3.12 as the target runtime and verify dependency compatibility with Google Colab and Hugging Face Spaces before changing pins.
- Create `.venv`, install all requirements into it, use it as the Jupyter kernel, and verify/report imports for every direct dependency.
- Keep reproducible Windows setup and notebook-kernel commands in `README.md`.
- Phase feedback should show the requested tree, pinned requirements, and Git status, and include a `For my presentation and report` section.
