# Система рекомендаций постов

[English version / Английская версия](README.md)

End-to-end проект рекомендательной системы постов с offline-обучением, online inference и A/B-тестированием.

Проект объединяет:
- табличные признаки пользователей и постов из PostgreSQL
- текстовые embedding-признаки постов
- similarity-признаки по истории пользователя
- обучение CatBoost-моделей для control/test групп
- online inference через FastAPI
- offline-анализ A/B-эксперимента через Hitrate

---

## Обзор проекта

Цель проекта — рекомендовать пользователю релевантные посты на основе:
- признаков пользователя
- контента и статистики постов
- истории просмотров и лайков
- времени запроса
- группы A/B-эксперимента

API получает `user_id` и дату/время запроса, детерминированно определяет группу пользователя, применяет соответствующую модель и возвращает топ рекомендованных постов.

Если пользователь отсутствует в таблицах признаков или inference завершается ошибкой, сервис возвращает fallback — популярные посты.

---

## Архитектура

```text
Сырые данные PostgreSQL
(users, posts, feed actions)
        ↓
Генерация признаков
(user features, post features, text embeddings, similarity features)
        ↓
Train / test split
        ↓
Обучение CatBoost
(control model + test model)
        ↓
Сохранённые модели
(model_control.pkl, model_test.pkl)
        ↓
FastAPI-сервис
        ↓
Детерминированное A/B-разбиение по hash(user_id)
        ↓
Скоринг моделью через predict_proba
        ↓
Top-N рекомендованных постов
```

---

## Структура репозитория

```text
recommendation-system/
├─ app/
│  ├─ main.py                 # FastAPI-приложение, A/B-разбиение и рекомендации
│  ├─ database.py             # подключение к PostgreSQL через переменные окружения
│  ├─ schema.py               # Pydantic-схемы API
│  ├─ models.py               # dataclass-модели для baseline-сущностей
│  └─ helpers.py              # legacy/baseline функции для запросов к БД
│
├─ training/
│  ├─ config.py               # конфиг обучения и генерации признаков
│  ├─ prepare_features.py     # генерация признаков и подготовка train/test
│  ├─ model_fit.py            # обучение CatBoost для control/test моделей
│  └─ run_training_pipeline.py # запуск offline pipeline одной командой
│
├─ models/
│  ├─ model_control.pkl       # модель для control-группы
│  └─ model_test.pkl          # модель для test-группы
│
├─ experiments/
│  ├─ hitrate_analysis.py     # расчет Hitrate и bucket t-test
│  └─ ab_test_check.py        # проверка A/B-разбиения и user-level метрик
│
├─ scripts/
│  ├─ check_tables.py         # проверка feature-таблиц в PostgreSQL
│  └─ test_request.py         # тестовый запрос к локальному API
│
├─ data/
│  ├─ README.md               # описание локальных CSV для экспериментов
│  └─ .gitkeep                # сохраняет пустую папку в Git
│
├─ artifacts/
│  ├─ README.md               # описание локальных артефактов обучения
│  └─ .gitkeep                # сохраняет пустую папку в Git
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

### 1. Генерация признаков

`training/prepare_features.py`:
- загружает пользователей, посты и взаимодействия из PostgreSQL
- строит признаки пользователей
- строит признаки постов
- считает text embeddings для постов через Transformers-модель
- уменьшает размерность embeddings через `TruncatedSVD`
- строит similarity-признаки по истории пользователя
- сохраняет feature-таблицы обратно в PostgreSQL
- сохраняет локальные train/test datasets в `artifacts/`

Создаваемые таблицы PostgreSQL:

```text
<USERNAME>_user_features
<USERNAME>_post_features
<USERNAME>_user_similarity_features
<USERNAME>_user_last_k_liked_posts
```

Локальные файлы:

```text
artifacts/X_train.csv
artifacts/X_test.csv
artifacts/y_train.csv
artifacts/y_test.csv
```

### 2. Обучение моделей

`training/model_fit.py` обучает CatBoost-модели:

- `control` model: baseline-набор признаков без финальных similarity-score колонок
- `test` model: полный набор признаков с similarity-score колонками

Скрипт сохраняет:

```text
models/model_control.pkl
models/model_test.pkl
artifacts/feature_importance_control.csv
artifacts/feature_importance_test.csv
artifacts/metrics_control.txt
artifacts/metrics_test.txt
artifacts/metrics_summary.csv
```

### 3. Запуск полного pipeline

Запуск всего offline pipeline:

```bash
python -m training.run_training_pipeline
```

Или по шагам:

```bash
python -m training.prepare_features
python -m training.model_fit --version both
```

---

## Online inference

При старте `app/main.py` загружает:

- подготовленные feature-таблицы из PostgreSQL
- `model_control.pkl`
- `model_test.pkl`
- опциональную историю последних лайкнутых постов для `max_sim_to_liked_posts`
- fallback-популярность постов

Для каждого запроса сервис:

1. получает `user_id` и datetime
2. определяет группу `control` или `test`
3. строит признаки для candidate posts
4. скорит посты выбранной моделью
5. возвращает top-`limit` рекомендаций

---

## A/B-тестирование

Пользователи делятся на группы детерминированно через hash от `user_id`:

- `control` → `model_control.pkl`
- `test` → `model_test.pkl`

Такое разбиение стабильно: один и тот же пользователь всегда попадает в одну и ту же группу.

Offline-анализ A/B-теста лежит в `experiments/`:

- `ab_test_check.py` проверяет баланс групп и user-level метрики
- `hitrate_analysis.py` считает Hitrate и запускает bucket t-test

Скриптам нужны локальные файлы:

```text
data/views.csv
data/likes.csv
```

Эти CSV не включены в GitHub и игнорируются через `.gitignore`.

---

## Признаки

### Признаки пользователя

Примеры:
- возрастная группа
- пол
- страна
- группа города
- операционная система
- источник трафика

### Признаки постов

Примеры:
- тема
- длина текста
- количество слов
- статистика популярности поста
- reduced text embedding features

### Временные признаки

Генерируются из datetime запроса:
- час
- день недели
- флаг выходного дня

### User-history similarity features

Финальная версия использует:
- `sim_user_like_post`
- `sim_user_view_post`
- `max_sim_to_liked_posts`

---

## Модель

Основная модель ранжирования:

- `CatBoostClassifier`

Модель обучается на:
- признаках пользователя
- признаках поста
- временных признаках
- embedding-признаках текста
- similarity-признаках

API поддерживает выравнивание признаков через `feature_names_`. Отсутствующие колонки заполняются нулями, лишние колонки удаляются.

---

## Оценка качества

Offline-обучение считает:
- AUC
- F1
- feature importance

Offline A/B-скрипты считают:
- размеры A/B-групп
- долю пользователей хотя бы с одним лайком
- количество лайков на пользователя
- Hitrate по показам рекомендаций
- bucket-level Hitrate
- биномиальный тест на баланс групп
- Mann–Whitney тесты для user-level метрик
- Welch t-test для bucketed Hitrate

---

## Как запустить

### 1. Установить зависимости

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

На Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Настроить переменные окружения

Создай `.env` на основе `.env.example`:

```bash
cp .env.example .env
```

Пример:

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

### 3. Сгенерировать признаки и обучить модели

```bash
python -m training.run_training_pipeline
```

### 4. Проверить таблицы в базе

```bash
python -m scripts.check_tables
```

### 5. Запустить API

```bash
uvicorn app.main:app --reload
```

или:

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## API

### Получить рекомендации

```http
GET /post/recommendations/?user_id=123&dt=2024-01-01T12:00:00&limit=10
```

Также поддерживается формат:

```http
GET /post/recommendations/?id=123&time=2024-01-01T12:00:00&limit=10
```

Пример ответа:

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

### Проверка состояния сервиса

```http
GET /health
```

### Отладка пользователя

```http
GET /debug/{user_id}
```

---

## Тестовый запрос

Сначала запусти API:

```bash
uvicorn app.main:app --reload
```

Затем выполни:

```bash
python scripts/test_request.py
```

---

## Запуск A/B-анализа

Положи локальные файлы эксперимента в `data/`:

```text
data/views.csv
data/likes.csv
```

Затем запусти:

```bash
python experiments/ab_test_check.py
python experiments/hitrate_analysis.py
```

---

## Docker

Собрать образ:

```bash
docker build -t recommendation-system .
```

Запустить контейнер:

```bash
docker run --env-file .env -p 8000:8000 recommendation-system
```

---

## Примечания

Сырые CSV-файлы экспериментов и локальные артефакты обучения не включены в GitHub.
Они генерируются или хранятся локально и игнорируются через `.gitignore`.
