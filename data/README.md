# Local experiment data

This folder is reserved for local A/B experiment files.

Expected files for experiment scripts:

- `views.csv`
- `likes.csv`

They are used only by:

- `experiments/hitrate_analysis.py`
- `experiments/ab_test_check.py`

The CSV files are intentionally not included in the repository and are ignored by `.gitignore`.
