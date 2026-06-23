"""Feature generation for the post recommendation system.

This script:
1. loads raw users, posts and feed actions from PostgreSQL;
2. builds user, post, text embedding and user-history similarity features;
3. writes prepared feature tables back to PostgreSQL;
4. saves train/test CSV files into the artifacts/ directory for model training.

Run from project root:
    python -m training.prepare_features
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool
from transformers import AutoModel, AutoTokenizer

from app.database import postgres_connection
from training.config import (
    ARTIFACTS_DIR,
    LAST_K,
    LIMIT,
    MAX_EMB_FEATURES,
    MODEL_NAME,
    RANDOM_STATE,
    USERNAME,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_engine():
    return create_engine(
        "postgresql+psycopg2://",
        creator=postgres_connection,
        poolclass=NullPool,
        pool_pre_ping=True,
    )


def load_embedding_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
    model.eval()
    return tokenizer, model


def mean_pooling(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


@torch.no_grad()
def encode_texts(texts, tokenizer, embedding_model, batch_size=32, max_length=256):
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]

        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(DEVICE) for k, v in encoded.items()}

        # Some BERT-like models expect token_type_ids; some do not.
        if "token_type_ids" not in encoded:
            encoded["token_type_ids"] = torch.zeros_like(encoded["input_ids"], device=DEVICE)

        outputs = embedding_model(**encoded)
        embeddings = mean_pooling(outputs.last_hidden_state, encoded["attention_mask"])
        embeddings = F.normalize(embeddings, p=2, dim=1)
        all_embeddings.append(embeddings.cpu().numpy())

    return np.vstack(all_embeddings)


def load_base(engine):
    users_df = pd.read_sql("SELECT * FROM public.user_data", engine)
    posts_df = pd.read_sql("SELECT * FROM public.post_text_df", engine)

    limit_clause = f"LIMIT {LIMIT}" if LIMIT and LIMIT > 0 else ""
    feeds_df = pd.read_sql(
        f"""
        SELECT timestamp, user_id, post_id, action, target
        FROM public.feed_data
        WHERE action = 'view'
        {limit_clause}
        """,
        engine,
    )
    feeds_df["target"] = feeds_df["target"].astype(int)
    return users_df, posts_df, feeds_df


def make_user_features(users: pd.DataFrame) -> pd.DataFrame:
    df = users.copy()

    bins = [0, 18, 25, 35, 45, 100]
    labels = ["0-18", "19-25", "26-35", "36-45", "45+"]
    df["age_group"] = pd.cut(df["age"], bins=bins, labels=labels, right=True)

    top_cities = [
        "Luninyets", "Samsun", "Brianka", "Kastamonu", "Kovel",
        "Eskişehir", "Malaryta", "İnegöl", "Molodohvardiisk", "Adana",
    ]
    df["city_group"] = df["city"].apply(lambda x: x if x in top_cities else "other")

    categorical_cols = ["gender", "os", "source", "country", "city_group"]
    for col in categorical_cols:
        dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
        df = pd.concat([df, dummies], axis=1)
        df = df.drop(columns=[col])

    df = df.drop(columns=["exp_group", "city", "age"], errors="ignore")
    return df


def make_post_features(posts: pd.DataFrame, feeds: pd.DataFrame, tokenizer, embedding_model) -> pd.DataFrame:
    df = posts.copy()

    df["text"] = df["text"].fillna("")
    df["topic"] = df["topic"].fillna("unknown")

    df["text_len"] = df["text"].str.len()
    df["word_count"] = df["text"].str.split().str.len()

    topic_dummies = pd.get_dummies(df["topic"], prefix="topic", drop_first=True)
    df = pd.concat([df, topic_dummies], axis=1)

    post_stats = (
        feeds.groupby("post_id")
        .agg(
            post_views_global=("target", "size"),
            post_likes_global=("target", "sum"),
            post_like_rate_global=("target", "mean"),
            post_unique_users_global=("user_id", "nunique"),
        )
        .reset_index()
    )

    df = df.merge(post_stats, on="post_id", how="left")

    for col in [
        "post_views_global",
        "post_likes_global",
        "post_like_rate_global",
        "post_unique_users_global",
    ]:
        df[col] = df[col].fillna(0)

    text_embeddings = encode_texts(
        df["text"].tolist(),
        tokenizer=tokenizer,
        embedding_model=embedding_model,
        batch_size=64,
        max_length=256,
    )

    n_components = min(MAX_EMB_FEATURES, text_embeddings.shape[0], text_embeddings.shape[1])
    svd = TruncatedSVD(n_components=n_components, random_state=RANDOM_STATE)
    text_embeddings_reduced = svd.fit_transform(text_embeddings)

    emb_df = pd.DataFrame(
        text_embeddings_reduced,
        columns=[f"emb_{i}" for i in range(text_embeddings_reduced.shape[1])],
    )

    df = pd.concat([df.reset_index(drop=True), emb_df.reset_index(drop=True)], axis=1)
    return df


def get_embedding_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col.startswith("emb_")]


def build_user_similarity_features(
    feeds: pd.DataFrame,
    post_features: pd.DataFrame,
    last_k: int = LAST_K,
):
    emb_cols = get_embedding_columns(post_features)
    post_emb = post_features[["post_id"] + emb_cols].copy()

    liked = feeds[feeds["target"] == 1].copy().merge(post_emb, on="post_id", how="left")
    viewed = feeds.copy().merge(post_emb, on="post_id", how="left")

    if liked.empty:
        cols = (
            ["user_id"]
            + [f"user_like_{col}" for col in emb_cols]
            + [f"user_view_{col}" for col in emb_cols]
        )
        empty_hist = pd.DataFrame(columns=["user_id", "rank", "post_id"])
        return pd.DataFrame(columns=cols), {}, empty_hist

    user_like_emb = (
        liked.groupby("user_id")[emb_cols]
        .mean()
        .reset_index()
        .rename(columns={col: f"user_like_{col}" for col in emb_cols})
    )

    user_view_emb = (
        viewed.groupby("user_id")[emb_cols]
        .mean()
        .reset_index()
        .rename(columns={col: f"user_view_{col}" for col in emb_cols})
    )

    liked_sorted = liked.sort_values(["user_id", "timestamp"])
    last_k_liked = liked_sorted.groupby("user_id").tail(last_k).copy()

    user_last_k_map = {}
    history_rows = []

    for user_id, group in last_k_liked.groupby("user_id"):
        group = group.sort_values("timestamp")
        user_last_k_map[int(user_id)] = group[emb_cols].to_numpy(dtype=np.float32)

        for rank, post_id in enumerate(group["post_id"].tolist(), start=1):
            history_rows.append(
                {
                    "user_id": int(user_id),
                    "rank": rank,
                    "post_id": int(post_id),
                }
            )

    user_history_df = pd.DataFrame(history_rows)
    user_similarity_features = user_like_emb.merge(user_view_emb, on="user_id", how="outer")
    return user_similarity_features, user_last_k_map, user_history_df


def rowwise_cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = np.linalg.norm(a, axis=1)
    b_norm = np.linalg.norm(b, axis=1)
    denom = a_norm * b_norm
    denom = np.where(denom == 0, 1e-9, denom)
    return np.sum(a * b, axis=1) / denom


def max_sim_to_user_history(
    user_ids: np.ndarray,
    post_emb: np.ndarray,
    user_last_k_map: dict[int, np.ndarray],
) -> np.ndarray:
    result = np.zeros(len(user_ids), dtype=np.float32)

    for i, user_id in enumerate(user_ids):
        hist = user_last_k_map.get(int(user_id))
        if hist is None or len(hist) == 0:
            continue

        candidate = post_emb[i:i + 1]
        hist_norm = np.linalg.norm(hist, axis=1)
        cand_norm = np.linalg.norm(candidate, axis=1)[0]

        denom = hist_norm * max(cand_norm, 1e-9)
        denom = np.where(denom == 0, 1e-9, denom)

        sims = np.sum(hist * candidate[0], axis=1) / denom
        result[i] = np.max(sims)

    return result


def add_time_features(feeds: pd.DataFrame) -> pd.DataFrame:
    df = feeds.copy()
    df["datetime"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["datetime"].dt.hour
    df["day_of_week"] = df["datetime"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    return df.drop(columns=["timestamp", "datetime", "action"], errors="ignore")


def build_train_dataset(
    user_features: pd.DataFrame,
    user_similarity_features: pd.DataFrame,
    user_last_k_map: dict[int, np.ndarray],
    post_features: pd.DataFrame,
    feeds_features: pd.DataFrame,
) -> pd.DataFrame:
    df = feeds_features.merge(user_features, on="user_id", how="left")
    df = df.merge(user_similarity_features, on="user_id", how="left")
    df = df.merge(post_features, on="post_id", how="left")

    emb_cols = [col for col in df.columns if col.startswith("emb_")]
    user_like_cols = [f"user_like_{col}" for col in emb_cols]
    user_view_cols = [f"user_view_{col}" for col in emb_cols]

    for cols in [user_like_cols, user_view_cols]:
        for col in cols:
            if col not in df.columns:
                df[col] = 0.0
            df[col] = df[col].fillna(0.0)

    post_emb = df[emb_cols].fillna(0.0).to_numpy(dtype=np.float32)
    user_like_emb = df[user_like_cols].fillna(0.0).to_numpy(dtype=np.float32)
    user_view_emb = df[user_view_cols].fillna(0.0).to_numpy(dtype=np.float32)

    df["sim_user_like_post"] = rowwise_cosine_similarity(user_like_emb, post_emb)
    df["sim_user_view_post"] = rowwise_cosine_similarity(user_view_emb, post_emb)
    df["max_sim_to_liked_posts"] = max_sim_to_user_history(
        user_ids=df["user_id"].to_numpy(),
        post_emb=post_emb,
        user_last_k_map=user_last_k_map,
    )

    df = df.drop(columns=user_like_cols + user_view_cols, errors="ignore")
    df = df.drop(columns=["text", "topic"], errors="ignore")
    df = df.drop(columns=["user_id", "post_id"], errors="ignore")
    return df


def main() -> None:
    print("Используется устройство:", DEVICE)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    artifacts_dir = Path(ARTIFACTS_DIR)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, embedding_model = load_embedding_model()
    engine = get_engine()
    users, posts, feeds = load_base(engine)

    feeds_train, feeds_test = train_test_split(
        feeds,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=feeds["target"],
    )

    user_features = make_user_features(users)
    post_features_train = make_post_features(posts, feeds_train, tokenizer, embedding_model)

    user_similarity_features, user_last_k_map, user_history_df = build_user_similarity_features(
        feeds_train,
        post_features_train,
        last_k=LAST_K,
    )

    user_features.to_sql(
        f"{USERNAME}_user_features",
        engine,
        if_exists="replace",
        index=False,
        chunksize=10000,
        method="multi",
    )
    post_features_train.to_sql(
        f"{USERNAME}_post_features",
        engine,
        if_exists="replace",
        index=False,
        chunksize=5000,
        method="multi",
    )
    user_similarity_features.to_sql(
        f"{USERNAME}_user_similarity_features",
        engine,
        if_exists="replace",
        index=False,
        chunksize=10000,
        method="multi",
    )
    user_history_df.to_sql(
        f"{USERNAME}_user_last_k_liked_posts",
        engine,
        if_exists="replace",
        index=False,
        chunksize=10000,
        method="multi",
    )

    train_df = build_train_dataset(
        user_features=user_features,
        user_similarity_features=user_similarity_features,
        user_last_k_map=user_last_k_map,
        post_features=post_features_train,
        feeds_features=add_time_features(feeds_train),
    )

    test_df = build_train_dataset(
        user_features=user_features,
        user_similarity_features=user_similarity_features,
        user_last_k_map=user_last_k_map,
        post_features=post_features_train,
        feeds_features=add_time_features(feeds_test),
    )

    X_train = train_df.drop(columns=["target"])
    y_train = train_df["target"]
    X_test = test_df.drop(columns=["target"])
    y_test = test_df["target"]

    X_train.to_csv(artifacts_dir / "X_train.csv", index=False)
    X_test.to_csv(artifacts_dir / "X_test.csv", index=False)
    y_train.to_csv(artifacts_dir / "y_train.csv", index=False)
    y_test.to_csv(artifacts_dir / "y_test.csv", index=False)

    print("Таблицы признаков сохранены в БД.")
    print(f"Train/test сохранены в {artifacts_dir.resolve()}.")


if __name__ == "__main__":
    main()
