import hashlib
import os
import pickle
from datetime import datetime
from typing import Any, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from loguru import logger

from dotenv import load_dotenv

from .database import postgres_connection
from .schema import PostGet, Response

load_dotenv()


AB_TEST_SALT = "post_recommendations_ab_test_salt_v1"
CONTROL_PERCENT = 50
USERNAME = os.getenv("USERNAME", "gleb-alparov-kqp5887")


def get_exp_group(user_id: int) -> str:
    """
    Deterministically splits users into A/B groups by user_id.
    Do not use exp_group from the user table here.
    """
    hash_input = f"{user_id}_{AB_TEST_SALT}".encode("utf-8")
    hash_value = int(hashlib.md5(hash_input).hexdigest(), 16)
    bucket = hash_value % 100

    if bucket < CONTROL_PERCENT:
        return "control"
    return "test"


def load_sql(query: str) -> pd.DataFrame:
    conn = postgres_connection()
    try:
        return pd.read_sql(query, conn)
    finally:
        conn.close()


def load_optional_sql(query: str, description: str) -> pd.DataFrame:
    """Loads optional SQL data. If it is missing, the service can still start."""
    try:
        return load_sql(query)
    except Exception as e:
        logger.warning(f"Не удалось загрузить {description}: {e}")
        return pd.DataFrame()


def load_model(model_version: str = "default") -> Any:
    """
    Loads model_control.pkl or model_test.pkl.

    By default models are expected in ./models.
    The directory can be changed via MODELS_DIR in .env.
    """
    models_dir = os.environ.get("MODELS_DIR", "models")

    candidate_paths = [
        os.path.join(models_dir, f"model_{model_version}.pkl"),
        os.path.join(".", f"model_{model_version}.pkl"),
    ]

    # Local fallbacks for files downloaded from notebook / LMS interface.
    if model_version == "control":
        candidate_paths.extend([
            os.path.join(models_dir, "model (1).pkl"),
            os.path.join(".", "model (1).pkl"),
            os.path.join(".", "model.pkl"),
        ])
    elif model_version == "test":
        candidate_paths.extend([
            os.path.join(models_dir, "model (3).pkl"),
            os.path.join(".", "model (3).pkl"),
        ])

    model_path = next((path for path in candidate_paths if os.path.exists(path)), candidate_paths[0])
    logger.info(f"Загрузка модели версии '{model_version}' из файла {model_path}...")

    try:
        with open(model_path, "rb") as file:
            model = pickle.load(file)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Файл модели версии '{model_version}' не найден. "
            f"Ожидался один из файлов: {candidate_paths}"
        )
    except Exception as e:
        raise RuntimeError(f"Ошибка при загрузке модели версии '{model_version}': {e}") from e

    logger.success(f"Модель версии '{model_version}' успешно загружена")
    return model

def rowwise_cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = np.linalg.norm(a, axis=1)
    b_norm = np.linalg.norm(b, axis=1)
    denom = a_norm * b_norm
    denom = np.where(denom == 0, 1e-9, denom)
    return np.sum(a * b, axis=1) / denom


def max_sim_to_user_history(
    user_id: int,
    post_emb: np.ndarray,
    user_last_k_map: dict[int, np.ndarray],
) -> np.ndarray:
    hist = user_last_k_map.get(int(user_id))
    if hist is None or len(hist) == 0:
        return np.zeros(len(post_emb), dtype=np.float32)

    hist_norm = np.linalg.norm(hist, axis=1)
    result = np.zeros(len(post_emb), dtype=np.float32)

    for i, candidate in enumerate(post_emb):
        cand_norm = np.linalg.norm(candidate)
        denom = hist_norm * max(cand_norm, 1e-9)
        denom = np.where(denom == 0, 1e-9, denom)
        sims = np.sum(hist * candidate, axis=1) / denom
        result[i] = np.max(sims)

    return result


logger.info("Инициализация сервиса...")
app = FastAPI()


model_control = load_model("control")
model_test = load_model("test")

feature_columns_control = (
    list(model_control.feature_names_) if hasattr(model_control, "feature_names_") else None
)
feature_columns_test = (
    list(model_test.feature_names_) if hasattr(model_test, "feature_names_") else None
)

logger.success("Модели control и test загружены")


logger.info("Загружаем признаки пользователей")
user_features = load_sql(f'SELECT * FROM "{USERNAME}_user_features";').set_index("user_id")
user_features_dict = user_features.to_dict("index")

logger.info("Загружаем признаки постов")
post_features = load_sql(f'SELECT * FROM "{USERNAME}_post_features";').set_index("post_id")
post_ids = list(post_features.index)

posts_text_dict = post_features[["text", "topic"]].to_dict("index")
post_model_df = post_features.drop(columns=["text", "topic"], errors="ignore")

logger.info("Загружаем историю последних лайкнутых постов")
user_history_df = load_optional_sql(
    f'SELECT * FROM "{USERNAME}_user_last_k_liked_posts";',
    description="историю последних лайкнутых постов",
)

emb_cols_for_history = [col for col in post_model_df.columns if col.startswith("emb_")]
user_last_k_map: dict[int, np.ndarray] = {}

if (
    not user_history_df.empty
    and {"user_id", "post_id"}.issubset(user_history_df.columns)
    and emb_cols_for_history
):
    post_embeddings_for_history = post_model_df.reset_index()[["post_id"] + emb_cols_for_history]
    history_with_emb = user_history_df.merge(
        post_embeddings_for_history,
        on="post_id",
        how="left",
    )
    sort_cols = ["user_id"] + (["rank"] if "rank" in history_with_emb.columns else [])
    history_with_emb = history_with_emb.sort_values(sort_cols)

    for history_user_id, group in history_with_emb.groupby("user_id"):
        user_last_k_map[int(history_user_id)] = (
            group[emb_cols_for_history]
            .fillna(0.0)
            .to_numpy(dtype=np.float32)
        )

logger.info("Загружаем similarity-признаки пользователей")
user_similarity_features = load_optional_sql(
    f'SELECT * FROM "{USERNAME}_user_similarity_features";',
    description="similarity-признаки пользователей",
)

if not user_similarity_features.empty and "user_id" in user_similarity_features.columns:
    user_similarity_features = user_similarity_features.set_index("user_id")
    user_similarity_features_dict = user_similarity_features.to_dict("index")
else:
    user_similarity_features_dict = {}

logger.info("Загружаем популярность постов для fallback")
popularity_df = load_optional_sql(
    """
    SELECT
        post_id,
        COUNT(*) AS views,
        SUM(CASE WHEN target = 1 THEN 1 ELSE 0 END) AS likes,
        AVG(target) AS like_rate,
        COUNT(DISTINCT user_id) AS unique_users
    FROM public.feed_data
    WHERE target IS NOT NULL
    GROUP BY post_id
    """,
    description="популярность постов",
)

if not popularity_df.empty and "post_id" in popularity_df.columns:
    popularity_df = popularity_df.sort_values("like_rate", ascending=False)
    popular_posts = popularity_df["post_id"].astype(int).tolist()
else:
    popular_posts = list(post_ids)


logger.success("Сервис готов")


def build_batch_features(
    user_id: int,
    user_feat: dict,
    user_similarity_feat: Optional[dict],
    dt: datetime,
    post_model_df: pd.DataFrame,
    feature_columns: Optional[List[str]],
) -> pd.DataFrame:
    time_feat = {
        "hour": dt.hour,
        "day_of_week": dt.weekday(),
        "is_weekend": 1 if dt.weekday() >= 5 else 0,
    }

    n_posts = len(post_model_df)
    user_block = pd.DataFrame([user_feat] * n_posts)
    time_block = pd.DataFrame([time_feat] * n_posts)

    X = pd.concat(
        [
            user_block.reset_index(drop=True),
            time_block.reset_index(drop=True),
            post_model_df.reset_index(drop=True),
        ],
        axis=1,
    ).fillna(0)

    emb_cols = [col for col in X.columns if col.startswith("emb_")]
    user_like_cols = [f"user_like_{col}" for col in emb_cols]
    user_view_cols = [f"user_view_{col}" for col in emb_cols]

    if user_similarity_feat is not None and emb_cols:
        for col in user_like_cols:
            X[col] = user_similarity_feat.get(col, 0.0)
        for col in user_view_cols:
            X[col] = user_similarity_feat.get(col, 0.0)

        post_emb = X[emb_cols].fillna(0.0).to_numpy(dtype=np.float32)
        user_like_emb = X[user_like_cols].fillna(0.0).to_numpy(dtype=np.float32)
        user_view_emb = X[user_view_cols].fillna(0.0).to_numpy(dtype=np.float32)

        X["sim_user_like_post"] = rowwise_cosine_similarity(user_like_emb, post_emb)
        X["sim_user_view_post"] = rowwise_cosine_similarity(user_view_emb, post_emb)
        X["max_sim_to_liked_posts"] = max_sim_to_user_history(
            user_id,
            post_emb,
            user_last_k_map,
        )
    else:
        for col in user_like_cols + user_view_cols:
            X[col] = 0.0
        X["sim_user_like_post"] = 0.0
        X["sim_user_view_post"] = 0.0
        X["max_sim_to_liked_posts"] = 0.0

    # These columns are only used to calculate similarity and are not model features.
    X = X.drop(columns=user_like_cols + user_view_cols, errors="ignore")

    for col in X.columns:
        if X[col].dtype == bool:
            X[col] = X[col].astype(int)

    if feature_columns is not None:
        for col in feature_columns:
            if col not in X.columns:
                X[col] = 0

        extra_cols = [col for col in X.columns if col not in feature_columns]
        if extra_cols:
            X = X.drop(columns=extra_cols)

        X = X[feature_columns]

    return X


def get_popular_recommendations(limit: int) -> List[PostGet]:
    recs: List[PostGet] = []

    for post_id in popular_posts[:limit]:
        if post_id in posts_text_dict:
            post_data = posts_text_dict[post_id]
            recs.append(
                PostGet(
                    id=int(post_id),
                    text=str(post_data["text"]),
                    topic=str(post_data["topic"]),
                )
            )

    return recs


def make_recommendations(
    user_id: int,
    dt: datetime,
    limit: int,
    model: Any,
    feature_columns: Optional[List[str]],
    model_name: str,
) -> List[PostGet]:
    logger.info(f"Используем модель {model_name} для пользователя {user_id}")

    user_feat = user_features_dict[user_id]
    user_similarity_feat = user_similarity_features_dict.get(user_id)

    X = build_batch_features(
        user_id=user_id,
        user_feat=user_feat,
        user_similarity_feat=user_similarity_feat,
        dt=dt,
        post_model_df=post_model_df,
        feature_columns=feature_columns,
    )

    preds = model.predict_proba(X)[:, 1]
    top_idx = np.argsort(preds)[::-1][:limit]
    recommended_ids = [post_ids[i] for i in top_idx]

    recs: List[PostGet] = []
    for post_id in recommended_ids:
        post_data = posts_text_dict[post_id]
        recs.append(
            PostGet(
                id=int(post_id),
                text=str(post_data["text"]),
                topic=str(post_data["topic"]),
            )
        )

    logger.info(f"Модель {model_name}: {len(recs)} рекомендаций")
    return recs


def recommend_control(user_id: int, dt: datetime, limit: int) -> List[PostGet]:
    return make_recommendations(
        user_id=user_id,
        dt=dt,
        limit=limit,
        model=model_control,
        feature_columns=feature_columns_control,
        model_name="control",
    )


def recommend_test(user_id: int, dt: datetime, limit: int) -> List[PostGet]:
    return make_recommendations(
        user_id=user_id,
        dt=dt,
        limit=limit,
        model=model_test,
        feature_columns=feature_columns_test,
        model_name="test",
    )


@app.get("/post/recommendations/", response_model=Response)
def recommended_posts(
    id: Optional[int] = None,
    time: Optional[datetime] = None,
    limit: int = 10,
    user_id: Optional[int] = None,
    dt: Optional[datetime] = None,
) -> Response:
    """
    Supports both parameter formats:
    - /post/recommendations/?id=123&time=2021-10-10T12:00:00&limit=10
    - /post/recommendations/?user_id=123&dt=2021-10-10T12:00:00&limit=10
    """
    resolved_user_id = id if id is not None else user_id
    resolved_dt = time if time is not None else dt

    if resolved_user_id is None:
        raise HTTPException(status_code=422, detail="Query parameter 'id' or 'user_id' is required")
    if resolved_dt is None:
        raise HTTPException(status_code=422, detail="Query parameter 'time' or 'dt' is required")

    exp_group = get_exp_group(resolved_user_id)
    logger.info(f"user_id={resolved_user_id}, exp_group={exp_group}")

    try:
        if resolved_user_id in user_features_dict and len(post_model_df) > 0:
            if exp_group == "control":
                recommendations = recommend_control(resolved_user_id, resolved_dt, limit)
            elif exp_group == "test":
                recommendations = recommend_test(resolved_user_id, resolved_dt, limit)
            else:
                raise ValueError(f"unknown group: {exp_group}")

            return Response(
                exp_group=exp_group,
                recommendations=recommendations,
            )

        logger.warning(
            f"Пользователь {resolved_user_id} не найден в признаках. Используем fallback."
        )
    except Exception as e:
        logger.error(
            f"Ошибка ML-рекомендаций для user_id={resolved_user_id}, "
            f"group={exp_group}: {e}"
        )

    return Response(
        exp_group=exp_group,
        recommendations=get_popular_recommendations(limit),
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "users": len(user_features_dict),
        "users_similarity": len(user_similarity_features_dict),
        "posts_features": len(post_model_df),
        "posts_text": len(posts_text_dict),
        "popularity": len(popularity_df) if popularity_df is not None else 0,
        "user_history": len(user_last_k_map),
        "model_control": model_control is not None,
        "model_test": model_test is not None,
        "control_features": len(feature_columns_control) if feature_columns_control else None,
        "test_features": len(feature_columns_test) if feature_columns_test else None,
    }


@app.get("/debug/{user_id}")
def debug(user_id: int):
    return {
        "user_id": user_id,
        "exp_group": get_exp_group(user_id),
        "in_features": user_id in user_features_dict,
        "in_user_similarity_features": user_id in user_similarity_features_dict,
        "in_user_last_k_history": user_id in user_last_k_map,
        "top_popular": popular_posts[:5] if popular_posts else [],
    }


if __name__ == "__main__":
    import uvicorn

    logger.info("Запуск сервера...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
