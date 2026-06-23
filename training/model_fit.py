"""Train CatBoost models for control and test recommendation groups.

By default the script trains two models:
- control: baseline feature set without user-history similarity scores;
- test: full feature set with similarity scores.

Run from project root:
    python -m training.model_fit --version both
"""

from pathlib import Path
import argparse
import pickle

import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score, roc_auc_score

from training.config import ARTIFACTS_DIR, CATBOOST_PARAMS, MODELS_DIR

SIMILARITY_COLUMNS = [
    "sim_user_like_post",
    "sim_user_view_post",
    "max_sim_to_liked_posts",
]


def load_train_test(artifacts_dir: Path):
    X_train = pd.read_csv(artifacts_dir / "X_train.csv")
    X_test = pd.read_csv(artifacts_dir / "X_test.csv")
    y_train = pd.read_csv(artifacts_dir / "y_train.csv").values.ravel()
    y_test = pd.read_csv(artifacts_dir / "y_test.csv").values.ravel()
    return X_train, X_test, y_train, y_test


def prepare_features(X_train: pd.DataFrame, X_test: pd.DataFrame, version: str):
    X_train = X_train.copy()
    X_test = X_test.copy()

    if version == "control":
        X_train = X_train.drop(columns=SIMILARITY_COLUMNS, errors="ignore")
        X_test = X_test.drop(columns=SIMILARITY_COLUMNS, errors="ignore")
    elif version == "test":
        pass
    else:
        raise ValueError(f"Unknown model version: {version}")

    bool_cols = X_train.select_dtypes(include=["bool"]).columns.tolist()
    for col in bool_cols:
        X_train[col] = X_train[col].astype(int)
        X_test[col] = X_test[col].astype(int)

    categorical_cols = X_train.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    return X_train, X_test, categorical_cols


def train_one(version: str, artifacts_dir: Path, models_dir: Path) -> dict:
    X_train_raw, X_test_raw, y_train, y_test = load_train_test(artifacts_dir)
    X_train, X_test, categorical_cols = prepare_features(X_train_raw, X_test_raw, version)

    print(f"\nTraining {version} model")
    print(f"Train shape: {X_train.shape}")
    print(f"Test shape: {X_test.shape}")
    print(f"Positive class share: {y_train.mean():.4f}")
    print(f"Categorical columns: {categorical_cols}")

    model = CatBoostClassifier(**CATBOOST_PARAMS)
    model.fit(X_train, y_train, cat_features=categorical_cols)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_proba)
    f1 = f1_score(y_test, y_pred)

    feature_importance = pd.DataFrame({
        "feature": X_train.columns,
        "importance": model.get_feature_importance(),
    }).sort_values("importance", ascending=False)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    feature_importance.to_csv(
        artifacts_dir / f"feature_importance_{version}.csv",
        index=False,
    )

    metrics = {
        "version": version,
        "auc": float(auc),
        "f1": float(f1),
        "train_rows": int(X_train.shape[0]),
        "test_rows": int(X_test.shape[0]),
        "features": int(X_train.shape[1]),
    }

    with open(artifacts_dir / f"metrics_{version}.txt", "w", encoding="utf-8") as file:
        for key, value in metrics.items():
            file.write(f"{key}: {value}\n")

    model_path = models_dir / f"model_{version}.pkl"
    with open(model_path, "wb") as file:
        pickle.dump(model, file)

    print(feature_importance.head(30))
    print(f"{version} AUC: {auc:.4f}")
    print(f"{version} F1: {f1:.4f}")
    print(f"Saved model: {model_path}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--version",
        choices=["control", "test", "both"],
        default="both",
        help="Which model to train.",
    )
    args = parser.parse_args()

    artifacts_dir = Path(ARTIFACTS_DIR)
    models_dir = Path(MODELS_DIR)

    versions = ["control", "test"] if args.version == "both" else [args.version]
    all_metrics = [train_one(version, artifacts_dir, models_dir) for version in versions]

    pd.DataFrame(all_metrics).to_csv(artifacts_dir / "metrics_summary.csv", index=False)
    print("\nTraining finished.")
    print(pd.DataFrame(all_metrics))


if __name__ == "__main__":
    main()
