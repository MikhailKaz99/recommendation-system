"""Runs the full offline training pipeline.

Run from project root:
    python -m training.run_training_pipeline
"""

from training.prepare_features import main as prepare_features_main
from training.model_fit import main as model_fit_main


def main() -> None:
    prepare_features_main()
    model_fit_main()


if __name__ == "__main__":
    main()
