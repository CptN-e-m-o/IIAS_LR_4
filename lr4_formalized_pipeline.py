"""
ЛР4. Формализованный pipeline для автоматической маршрутизации helpdesk-заявок.

Задача: по subject, body и language предсказать queue (очередь обработки тикета).
Источник данных: https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets

Примеры запуска:
    python lr4_formalized_pipeline.py --data customer_support_tickets.csv
    python lr4_formalized_pipeline.py --data customer_support_tickets.csv --quick
    python lr4_formalized_pipeline.py --data customer_support_tickets.csv --quick --tune

Важно: поля answer, type, priority и tag_* не используются в базовой модели, чтобы
не допустить протечки данных: answer появляется после обработки тикета, а type/priority/tag
могут быть результатом уже выполненной разметки или маршрутизации.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, PredefinedSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
DATA_URL = "https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets/resolve/main/aa_dataset-tickets-multi-lang-5-2-50-version.csv"
TARGET = "queue"
REQUIRED_COLUMNS = ["subject", "body", "language", TARGET]


class TicketFeatureBuilder(BaseEstimator, TransformerMixin):
    """Создает признаки, доступные в момент регистрации обращения."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "TicketFeatureBuilder":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col in ["subject", "body", "language"]:
            if col not in X.columns:
                raise ValueError(f"В данных отсутствует обязательная колонка: {col}")

        subject = X["subject"].fillna("").astype(str)
        body = X["body"].fillna("").astype(str)
        language = X["language"].fillna("unknown").astype(str)
        text = (subject + " " + body).str.replace(r"\s+", " ", regex=True).str.strip()

        return pd.DataFrame(
            {
                "text": text,
                "language": language,
                "subject_len": subject.str.len().astype(float),
                "body_len": body.str.len().astype(float),
                "body_word_count": body.str.split().str.len().fillna(0).astype(float),
            },
            index=X.index,
        )


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Загружает CSV: сначала локальный путь, иначе открытый источник."""
    if path is not None and Path(path).exists():
        df = pd.read_csv(path)
    else:
        df = pd.read_csv(DATA_URL)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"В датасете нет обязательных колонок: {missing}")
    return df


def make_splits(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Стратифицированное разбиение 70/15/15 по queue."""
    train_val, test = train_test_split(
        df,
        test_size=0.15,
        stratify=df[TARGET],
        random_state=RANDOM_STATE,
    )
    val_size = 0.15 / 0.85
    train, val = train_test_split(
        train_val,
        test_size=val_size,
        stratify=train_val[TARGET],
        random_state=RANDOM_STATE,
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def make_quick_sample(df: pd.DataFrame, n_per_class: int = 300) -> pd.DataFrame:
    """Балансированная подвыборка для быстрой проверки работоспособности."""
    min_per_class = int(df[TARGET].value_counts().min())
    n = min(n_per_class, min_per_class)
    return (
        df.groupby(TARGET, group_keys=False)
        .sample(n=n, random_state=RANDOM_STATE)
        .reset_index(drop=True)
    )


def build_pipeline(
    max_features: int = 5000,
    min_df: int = 5,
    ngram_range: tuple[int, int] = (1, 1),
    alpha: float = 1e-5,
    max_iter: int = 20,
) -> Pipeline:
    """Создает sklearn Pipeline: признаки -> векторизация -> классификатор."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(
                    ngram_range=ngram_range,
                    min_df=min_df,
                    max_features=max_features,
                    sublinear_tf=True,
                ),
                "text",
            ),
            ("language", OneHotEncoder(handle_unknown="ignore"), ["language"]),
            ("numeric", StandardScaler(), ["subject_len", "body_len", "body_word_count"]),
        ],
        remainder="drop",
    )

    classifier = SGDClassifier(
        loss="log_loss",
        alpha=alpha,
        max_iter=max_iter,
        tol=1e-3,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    return Pipeline(
        steps=[
            ("feature_builder", TicketFeatureBuilder()),
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def tune_hyperparameters(train: pd.DataFrame, val: pd.DataFrame, quick: bool = False) -> GridSearchCV:
    """Подбор гиперпараметров по validation split через GridSearchCV + PredefinedSplit."""
    train_val = pd.concat([train, val], axis=0).reset_index(drop=True)
    y_train_val = train_val[TARGET]

    # -1 = используется для обучения, 0 = используется как validation fold.
    test_fold = np.array([-1] * len(train) + [0] * len(val))
    cv = PredefinedSplit(test_fold=test_fold)

    if quick:
        param_grid: dict[str, list[Any]] = {
            "preprocessor__text__max_features": [3000, 5000],
            "preprocessor__text__min_df": [3],
            "classifier__alpha": [1e-4, 1e-5],
        }
    else:
        param_grid = {
            "preprocessor__text__max_features": [5000, 10000],
            "preprocessor__text__min_df": [3, 5],
            "preprocessor__text__ngram_range": [(1, 1), (1, 2)],
            "classifier__alpha": [1e-4, 1e-5, 1e-6],
        }

    search = GridSearchCV(
        estimator=build_pipeline(),
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        refit=True,
        n_jobs=1,
        verbose=1,
    )
    search.fit(train_val, y_train_val)
    return search


def evaluate(model: Pipeline, data: pd.DataFrame, split_name: str) -> dict[str, Any]:
    y_true = data[TARGET]
    y_pred = model.predict(data)
    report = classification_report(y_true, y_pred, zero_division=0, output_dict=True)
    metrics = {
        "split": split_name,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "classification_report": report,
    }
    return metrics


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="customer_support_tickets.csv", help="Путь к CSV датасету")
    parser.add_argument("--output-dir", default="lr4_outputs", help="Папка для метрик и артефактов")
    parser.add_argument("--quick", action="store_true", help="Быстрая проверка на сбалансированной подвыборке")
    parser.add_argument("--tune", action="store_true", help="Выполнить подбор гиперпараметров по validation split")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_path = Path(args.data)
    df = load_data(data_path if data_path.exists() else None)
    if args.quick:
        df = make_quick_sample(df, n_per_class=120)
        print(f"QUICK mode: {len(df)} rows")

    train, val, test = make_splits(df)
    print(f"Split sizes: train={len(train)}, val={len(val)}, test={len(test)}")

    if args.tune:
        search = tune_hyperparameters(train, val, quick=args.quick)
        best_params = search.best_params_
        best_score = float(search.best_score_)
        print("Best params:", best_params)
        print("Best validation macro-F1 from GridSearchCV:", round(best_score, 4))

        # После выбора параметров обучаем модель только на train, чтобы validation
        # оставалась честной контрольной выборкой для отчета.
        model = build_pipeline()
        model.set_params(**best_params)
        model.fit(train, train[TARGET])
    else:
        model = build_pipeline()
        model.fit(train, train[TARGET])
        best_params = {
            "preprocessor__text__max_features": 5000,
            "preprocessor__text__min_df": 5,
            "preprocessor__text__ngram_range": [1, 1],
            "classifier__alpha": 1e-5,
            "classifier__max_iter": 20,
        }
        best_score = None

    val_metrics = evaluate(model, val, "validation")
    test_metrics = evaluate(model, test, "test")

    results = {
        "random_state": RANDOM_STATE,
        "target": TARGET,
        "n_rows": int(len(df)),
        "n_classes": int(df[TARGET].nunique()),
        "split_sizes": {"train": len(train), "validation": len(val), "test": len(test)},
        "tuning_enabled": bool(args.tune),
        "best_validation_macro_f1_from_search": best_score,
        "best_params": best_params,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    save_json(results, output_dir / "lr4_metrics.json")

    print("Validation metrics:", {k: v for k, v in val_metrics.items() if k != "classification_report"})
    print("Test metrics:", {k: v for k, v in test_metrics.items() if k != "classification_report"})
    print(f"Saved metrics to {output_dir / 'lr4_metrics.json'}")


if __name__ == "__main__":
    main()
