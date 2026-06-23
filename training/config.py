"""Training configuration.

All values can be overridden through environment variables in .env.
"""

import os

from dotenv import load_dotenv

load_dotenv()

# PostgreSQL table prefix for generated feature tables.
USERNAME = os.getenv("USERNAME", "your_lms_username")

# Text embedding model used to build post embedding features.
# A compact multilingual model is used by default to keep training practical locally.
MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "cointegrated/rubert-tiny2")

# Number of feed rows loaded from public.feed_data for feature generation.
# Set FEED_LIMIT=0 to load all available rows.
LIMIT = int(os.getenv("FEED_LIMIT", "500000"))

# Dimensionality after TruncatedSVD for text embeddings.
MAX_EMB_FEATURES = int(os.getenv("MAX_EMB_FEATURES", "32"))

# Number of recent liked posts used for max similarity to user history.
LAST_K = int(os.getenv("LAST_K", "5"))

RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", "artifacts")
MODELS_DIR = os.getenv("MODELS_DIR", "models")

CATBOOST_PARAMS = {
    "iterations": int(os.getenv("CATBOOST_ITERATIONS", "300")),
    "depth": int(os.getenv("CATBOOST_DEPTH", "6")),
    "learning_rate": float(os.getenv("CATBOOST_LEARNING_RATE", "0.1")),
    "loss_function": "Logloss",
    "eval_metric": "AUC",
    "random_seed": RANDOM_STATE,
    "verbose": int(os.getenv("CATBOOST_VERBOSE", "50")),
    "allow_writing_files": False,
}
