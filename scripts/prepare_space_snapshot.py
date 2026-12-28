from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

APP_FILES = {
    "README-space.md": "README.md",
    "requirements-space.txt": "requirements.txt",
    "app/app.py": "app/app.py",
    "src/__init__.py": "src/__init__.py",
    "src/data_preparation.py": "src/data_preparation.py",
    "src/day_analysis.py": "src/day_analysis.py",
    "src/forecast.py": "src/forecast.py",
    "models/classification_models.joblib": "models/classification_models.joblib",
    "models/forecast_models.joblib": "models/forecast_models.joblib",
    "models/submeter_models.joblib": "models/submeter_models.joblib",
}

APP_DATA_FILES = (
    "hourly_features.csv",
    "phase3_forecast_test_predictions.csv",
    "phase3_classification_test_predictions.csv",
    "phase3_submeter_test_predictions.csv",
    "day_cluster_candidate_labels.csv",
    "day_cluster_average_curves.csv",
    "day_cluster_calendar_shares.csv",
    "day_cluster_model_comparison.csv",
    "anomaly_day_labels.csv",
    "phase3_forecast_metrics.csv",
    "phase3_classification_metrics.csv",
    "phase3_submeter_metrics.csv",
    "phase3_forecast_cv_scores.csv",
    "phase3_classification_cv_scores.csv",
    "phase3_submeter_cv_scores.csv",
)

MODEL_FILES = (
    "models/classification_models.joblib",
    "models/forecast_models.joblib",
    "models/submeter_models.joblib",
)

SNAPSHOT_FILES = {
    **APP_FILES,
    **{
        f"data/processed/{filename}": f"data/processed/{filename}"
        for filename in APP_DATA_FILES
    },
}


def _validate_model_files(
    root: Path, model_files: tuple[str, ...] = MODEL_FILES
) -> None:
    pointer_header = b"version https://git-lfs.github.com/spec/v1"
    for filename in model_files:
        path = root / filename
        with path.open("rb") as model_file:
            if model_file.read(len(pointer_header)) == pointer_header:
                raise ValueError(
                    f"Model file is only a Git LFS pointer: {path}. "
                    "Fetch its actual contents before preparing the snapshot."
                )


def prepare_space_snapshot(destination: Path) -> Path:
    destination = destination.resolve()
    try:
        destination.relative_to(ROOT)
    except ValueError:
        pass
    else:
        raise ValueError("Snapshot destination must be outside the repository")
    try:
        ROOT.relative_to(destination)
    except ValueError:
        pass
    else:
        raise ValueError("Snapshot destination cannot contain the repository")

    missing = [
        str(ROOT / source)
        for source in SNAPSHOT_FILES
        if not (ROOT / source).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Required Space snapshot files are missing:\n" + "\n".join(missing)
        )
    _validate_model_files(ROOT)

    if destination.exists():
        if not destination.is_dir():
            raise NotADirectoryError(destination)
        if any(destination.iterdir()):
            raise FileExistsError(
                f"Snapshot destination is not empty: {destination}"
            )
    else:
        destination.mkdir(parents=True)

    total_bytes = 0
    for source, target in SNAPSHOT_FILES.items():
        source_path = ROOT / source
        target_path = destination / target
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, target_path)
        total_bytes += target_path.stat().st_size

    print(
        f"Prepared clean Space snapshot at {destination} "
        f"({len(SNAPSHOT_FILES)} files, {total_bytes:,} bytes)"
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Copy only the Hugging Face Space runtime files and artifacts."
    )
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare_space_snapshot(args.destination)


if __name__ == "__main__":
    main()
