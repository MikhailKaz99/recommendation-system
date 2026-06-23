"""Checks A/B split quality and basic user-level metrics.

The script expects local CSV files:
- data/views.csv
- data/likes.csv

These files are not stored in GitHub by default. Put them into data/ before running.
"""

from pathlib import Path
import os

import pandas as pd
from scipy.stats import binomtest, mannwhitneyu


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
VIEWS_PATH = DATA_DIR / "views.csv"
LIKES_PATH = DATA_DIR / "likes.csv"


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {path}. Put views.csv and likes.csv into the data/ folder."
        )


def main() -> None:
    require_file(VIEWS_PATH)
    require_file(LIKES_PATH)

    views = pd.read_csv(VIEWS_PATH)
    likes = pd.read_csv(LIKES_PATH)

    user_groups_raw = views[["user_id", "exp_group"]].drop_duplicates()

    groups_per_user = (
        user_groups_raw
        .groupby("user_id")["exp_group"]
        .nunique()
    )

    bad_users = groups_per_user[groups_per_user > 1].index

    print("Пользователей в обеих группах:", len(bad_users))
    print("Их user_id:", list(bad_users))

    views_clean = views[~views["user_id"].isin(bad_users)].copy()
    likes_clean = likes[~likes["user_id"].isin(bad_users)].copy()

    user_group = (
        views_clean[["user_id", "exp_group"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    check = user_group.groupby("user_id")["exp_group"].nunique()
    print("Максимальное число групп на пользователя:", check.max())

    group_counts = user_group["exp_group"].value_counts()
    group_shares = user_group["exp_group"].value_counts(normalize=True)

    print("\nКоличество пользователей по группам:")
    print(group_counts)

    print("\nДоли пользователей по группам:")
    print(group_shares)

    n_users = len(user_group)
    n_control = group_counts["control"]

    binom_result = binomtest(
        k=n_control,
        n=n_users,
        p=0.5,
        alternative="two-sided",
    )

    print("\nВсего пользователей:", n_users)
    print("Пользователей в control:", n_control)
    print("p-value биномиального теста:", binom_result.pvalue)

    likes_per_user = (
        likes_clean
        .groupby("user_id")
        .size()
        .reset_index(name="likes_count")
    )

    df = user_group.merge(
        likes_per_user,
        on="user_id",
        how="left",
    )

    df["likes_count"] = df["likes_count"].fillna(0).astype(int)
    df["has_like"] = (df["likes_count"] > 0).astype(int)

    total_users = len(df)
    users_with_likes = df["has_like"].sum()
    share_with_likes = users_with_likes / total_users

    print("\nВсего пользователей:", total_users)
    print("Пользователей с хотя бы одним лайком:", users_with_likes)
    print("Пользователей без лайков:", total_users - users_with_likes)
    print("Доля пользователей с хотя бы одним лайком:", share_with_likes)

    control = df[df["exp_group"] == "control"]
    test = df[df["exp_group"] == "test"]

    print("\nМетрики по группам:")
    print(df.groupby("exp_group").agg(
        users=("user_id", "count"),
        avg_likes=("likes_count", "mean"),
        share_with_like=("has_like", "mean"),
    ))

    mw_likes = mannwhitneyu(
        test["likes_count"],
        control["likes_count"],
        alternative="greater",
    )

    mw_has_like = mannwhitneyu(
        test["has_like"],
        control["has_like"],
        alternative="greater",
    )

    print("\np-value Mann-Whitney для likes_count:", mw_likes.pvalue)
    print("p-value Mann-Whitney для has_like:", mw_has_like.pvalue)


if __name__ == "__main__":
    main()
