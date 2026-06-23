"""Calculates hitrate and compares control/test groups.

The script expects local CSV files:
- data/views.csv
- data/likes.csv

These files are not stored in GitHub by default. Put them into data/ before running.
"""

from pathlib import Path
import os
import re

import pandas as pd
from scipy.stats import ttest_ind


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
VIEWS_PATH = DATA_DIR / "views.csv"
LIKES_PATH = DATA_DIR / "likes.csv"


def parse_recommendations(x):
    return list(map(int, re.findall(r"\d+", str(x))))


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

    bad_users = (
        user_groups_raw
        .groupby("user_id")["exp_group"]
        .nunique()
    )
    bad_users = bad_users[bad_users > 1].index

    views_clean = views[~views["user_id"].isin(bad_users)].copy().reset_index(drop=True)
    likes_clean = likes[~likes["user_id"].isin(bad_users)].copy()

    print("views raw:", len(views))
    print("views clean:", len(views_clean))
    print("likes raw:", len(likes))
    print("likes clean:", len(likes_clean))

    views_clean["view_id"] = views_clean.index
    views_clean["rec_list"] = views_clean["recommendations"].apply(parse_recommendations)

    rec_posts = (
        views_clean[["view_id", "user_id", "exp_group", "timestamp", "rec_list"]]
        .explode("rec_list")
        .rename(columns={
            "timestamp": "view_ts",
            "rec_list": "post_id",
        })
    )
    rec_posts["post_id"] = rec_posts["post_id"].astype(int)

    print("После explode рекомендаций:", len(rec_posts))

    likes_for_join = likes_clean.rename(columns={"timestamp": "like_ts"})

    merged = rec_posts.merge(
        likes_for_join,
        on=["user_id", "post_id"],
        how="left",
    )

    print("После merge:", len(merged))
    print("Кандидатов с лайками:", merged["like_ts"].notna().sum())

    valid_likes = merged[
        merged["like_ts"].notna()
        & (merged["like_ts"] >= merged["view_ts"])
        & (merged["like_ts"] <= merged["view_ts"] + 3600)
    ].copy()

    print("Валидных пар показ-лайк до dedup:", len(valid_likes))

    valid_likes = valid_likes.drop_duplicates(
        subset=["view_id", "post_id", "like_ts"]
    )

    print("Валидных пар показ-лайк после dedup:", len(valid_likes))

    likes_per_view = (
        valid_likes
        .groupby("view_id")
        .agg(
            likes_count=("post_id", "count"),
            liked_posts=("post_id", "nunique"),
        )
        .reset_index()
    )

    views_with_likes = views_clean.merge(
        likes_per_view,
        on="view_id",
        how="left",
    )

    views_with_likes["likes_count"] = views_with_likes["likes_count"].fillna(0).astype(int)
    views_with_likes["liked_posts"] = views_with_likes["liked_posts"].fillna(0).astype(int)
    views_with_likes["has_like"] = views_with_likes["likes_count"] > 0

    print("Итоговое число строк:", len(views_with_likes))
    print("Должно быть как views_clean:", len(views_clean))

    hitrate = views_with_likes["has_like"].mean()
    print("Показов с хотя бы одним лайком:", views_with_likes["has_like"].sum())
    print("Hitrate:", hitrate)

    views_with_likes["has_like"] = views_with_likes["has_like"].astype(int)
    views_with_likes["bucket"] = views_with_likes["user_id"] % 100

    bucket_stats = (
        views_with_likes
        .groupby(["exp_group", "bucket"])
        .agg(
            views=("view_id", "count"),
            hits=("has_like", "sum"),
        )
        .reset_index()
    )
    bucket_stats["hitrate"] = bucket_stats["hits"] / bucket_stats["views"]

    print(bucket_stats.groupby("exp_group").agg(
        buckets=("bucket", "count"),
        avg_bucket_hitrate=("hitrate", "mean"),
        total_views=("views", "sum"),
        total_hits=("hits", "sum"),
    ))

    control_buckets = bucket_stats[bucket_stats["exp_group"] == "control"]["hitrate"]
    test_buckets = bucket_stats[bucket_stats["exp_group"] == "test"]["hitrate"]

    result = ttest_ind(
        test_buckets,
        control_buckets,
        equal_var=False,
        alternative="greater",
    )

    print("p-value:", result.pvalue)
    print("control mean:", control_buckets.mean())
    print("test mean:", test_buckets.mean())
    print("diff:", test_buckets.mean() - control_buckets.mean())


if __name__ == "__main__":
    main()
