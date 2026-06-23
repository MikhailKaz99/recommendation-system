# Post Recommendation System

[Русская версия / Russian version](README.ru.md)

An end-to-end post recommendation system with offline training, online inference and A/B testing.

The project combines:
- user and post tabular features from PostgreSQL
- post text embeddings
- user-history similarity features
- CatBoost training for control/test models
- online inference via FastAPI
- offline A/B experiment analysis with Hitrate

---

## Project overview

The goal of the project is to recommend relevant posts to a user based on:
- user profile features
- post content and post statistics
- view and like history
- request time
- A/B experiment group

The API receives a user id and request datetime, deterministically assigns the user to an experiment group, applies the corresponding model and returns top post recommendations.

If a user is missing from feature tables or model inference fails, the service returns a fallback list of popular posts.

---

## Architecture

```text
Raw PostgreSQL data
(users, posts, feed actions)
        ↓
Feature generation
(user features, post features, text embeddings, similarity features)
        ↓
Train / test split
        ↓
CatBoost training
(control model + test model)
        ↓
Saved models
(model_control.pkl, model_test.pkl)
        ↓
FastAPI service
        ↓
Deterministic A/B split by user_id hash
        ↓
Model scoring with predict_proba
        ↓
Top-N recommended posts
```

---

## Repository structure

```text
recommendation-system/
├─ app/
│  ├─ main.py                 # FastAPI app, A/B split and recommendation logic
│  ├─ database.py             # PostgreSQL connection via environment variables
│  ├─ schema.py               # Pydantic API schemas
│  ├─ models.py               # Dataclass models for baseline entities
│  └─ helpers.py              # Legacy/baseline database helper functions
│
├─ training/
│  ├─ config.py               # training and feature generation config
│  ├─ prepare_features.py     # feature generation and train/test preparation
│  ├─ model_fit.py            # CatBoost training for control/test models
│  └─ run_training_pipeline.py # one-command offline pipeline runner
│
├─ models/
│  ├─ model_control.pkl       # model for the control group
│  └─ model_test.pkl          # model for the test group
│
├─ experiments/
│  ├─ hitrate_analysis.py     # Hitrate calculation and bucket t-test
│  └─ ab_test_check.py        # A/B split checks and user-level tests
│
├─ scripts/
│  ├─ check_tables.py         # checks available feature tables in PostgreSQL
│  └─ test_request.py         # sends a test request to the local API
│
├─ data/
│  ├─ README.md               # explains local CSV files for experiments
│  └─ .gitkeep                # keeps the empty folder in Git
│
├─ artifacts/
│  ├─ README.md               # explains local training artifacts
│  └─ .gitkeep                # keeps the empty folder in Git
│
├─ requirements.txt
├─ README.md
├─ README.ru.md
├─ .env.example
├─ .gitignore
├─ Dockerfile
├─ .dockerignore
└─ LICENSE
```

---

## Offline training pipeline

### 1. Feature generation

`training/prepare_features.py`:
- loads users, posts and feed interactions from PostgreSQL
- builds user features
- builds post features
- computes text embeddings for posts with a Transformers model
- reduces embedding dimensionality with `TruncatedSVD`
- builds user-history similarity features
- saves feature tables back to PostgreSQL
- saves local train/test datasets into `artifacts/`

Generated PostgreSQL tables:

```text
<USERNAME>_user_features
<USERNAME>_post_features
<USERNAME>_user_similarity_features
<USERNAME>_user_last_k_liked_posts
```

Generated local files:

```text
artifacts/X_train.csv
artifacts/X_test.csv
artifacts/y_train.csv
artifacts/y_test.csv
```

### 2. Model training

`training/model_fit.py` trains CatBoost models:

- `control` model: baseline feature set without final similarity-score columns
- `test` model: full feature set with similarity-score columns

The script saves:

```text
models/model_control.pkl
models/model_test.pkl
artifacts/feature_importance_control.csv
artifacts/feature_importance_test.csv
artifacts/metrics_control.txt
artifacts/metrics_test.txt
artifacts/metrics_summary.csv
```

### 3. Full pipeline

Run the full offline pipeline:

```bash
python -m training.run_training_pipeline
```

Or run steps separately:

```bash
python -m training.prepare_features
python -m training.model_fit --version both
```

---

## Online inference

At service startup, `app/main.py` loads:

- prepared feature tables from PostgreSQL
- `model_control.pkl`
- `model_test.pkl`
- optional last-liked-post history for `max_sim_to_liked_posts`
- fallback post popularity

For each request, the service:

1. resolves `user_id` and datetime
2. assigns the user to `control` or `test`
3. builds features for candidate posts
4. scores posts with the selected model
5. returns the top `limit` recommendations

---

## A/B testing

Users are split into groups deterministically by a hash of `user_id`:

- `control` → `model_control.pkl`
- `test` → `model_test.pkl`

This makes the split stable: the same user always receives the same experiment group.

Offline A/B analysis is located in `experiments/`:

- `ab_test_check.py` checks group balance and user-level metrics
- `hitrate_analysis.py` calculates Hitrate and runs a bucket t-test

The experiment scripts expect local files:

```text
data/views.csv
data/likes.csv
```

These CSV files are not included in GitHub and are ignored by `.gitignore`.

---

## Features

### User features

Examples:
- age group
- gender
- country
- city group
- operating system
- traffic source

### Post features

Examples:
- topic
- text length
- word count
- post popularity statistics
- reduced text embedding features

### Time features

Generated from request datetime:
- hour
- day of week
- weekend flag

### User-history similarity features

The final version uses:
- `sim_user_like_post`
- `sim_user_view_post`
- `max_sim_to_liked_posts`

---

## Model

The ranking model is:

- `CatBoostClassifier`

The model is trained on:
- user features
- post features
- time features
- text embedding features
- similarity features

The API supports model feature alignment through `feature_names_`. Missing columns are filled with zeros, and extra columns are dropped.

---

## Evaluation

Offline training calculates:
- AUC
- F1
- feature importance

Offline A/B scripts calculate:
- A/B group sizes
- share of users with at least one like
- likes per user
- Hitrate by recommendation view
- bucket-level Hitrate
- binomial test for split balance
- Mann–Whitney tests for user-level metrics
- Welch t-test for bucketed Hitrate

---

## How to run

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment variables

Create `.env` based on `.env.example`:

```bash
cp .env.example .env
```

Example:

```env
POSTGRES_HOST=postgres.lab.karpov.courses
POSTGRES_PORT=6432
POSTGRES_DB=startml
POSTGRES_USER=your_username
POSTGRES_PASSWORD=your_password
USERNAME=your_lms_username
MODELS_DIR=./models
ARTIFACTS_DIR=./artifacts
DATA_DIR=./data
```

### 3. Generate features and train models

```bash
python -m training.run_training_pipeline
```

### 4. Check feature tables

```bash
python -m scripts.check_tables
```

### 5. Start the API

```bash
uvicorn app.main:app --reload
```

or:

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## API

### Get recommendations

```http
GET /post/recommendations/?user_id=123&dt=2024-01-01T12:00:00&limit=10
```

Alternative query parameter format:

```http
GET /post/recommendations/?id=123&time=2024-01-01T12:00:00&limit=10
```

Example response:

```json
{
  "exp_group": "test",
  "recommendations": [
    {
      "id": 123,
      "text": "Post text",
      "topic": "topic"
    }
  ]
}
```

### Health check

```http
GET /health
```

### User debug endpoint

```http
GET /debug/{user_id}
```

---

## Test request

First start the API:

```bash
uvicorn app.main:app --reload
```

Then run:

```bash
python scripts/test_request.py
```

---

## A/B analysis

Put local experiment files into `data/`:

```text
data/views.csv
data/likes.csv
```

Then run:

```bash
python experiments/ab_test_check.py
python experiments/hitrate_analysis.py
```

---

## Docker

Build image:

```bash
docker build -t recommendation-system .
```

Run container:

```bash
docker run --env-file .env -p 8000:8000 recommendation-system
```

---

## Notes

Raw experiment CSV files and local training artifacts are not included in GitHub.
They are generated or stored locally and ignored through `.gitignore`.
