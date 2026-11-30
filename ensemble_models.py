"""Ансамбль для бинарной классификации кредитоспособности."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from grader_contracts.ensembles import EnsembleInput, EnsembleResult

GERMAN_COLUMNS = (
    "Account_Balance",
    "Duration_of_Credit_monthly",
    "Payment_Status_of_Previous_Credit",
    "Purpose",
    "Credit_Amount",
    "Value_Savings_Stocks",
    "Length_of_current_employment",
    "Instalment_per_cent",
    "Sex_Marital_Status",
    "Guarantors",
    "Duration_in_Current_address",
    "Most_valuable_available_asset",
    "Age_years",
    "Concurrent_Credits",
    "Type_of_apartment",
    "No_of_Credits_at_this_Bank",
    "Occupation",
    "No_of_dependents",
    "Telephone",
    "Foreign_Worker",
)
DURATION, AMOUNT, AGE = 1, 4, 12
GERMAN_NUMERIC_COLUMNS = (DURATION, AMOUNT, AGE)
GERMAN_CODE_COLUMNS = tuple(
    index for index in range(len(GERMAN_COLUMNS)) if index not in GERMAN_NUMERIC_COLUMNS
)
THRESHOLD = 0.5
MODEL_NAME = "Soft Voting (MLP + Gradient Boosting)"
MLP_ALPHA = 15
BOOSTING_DEPTH = 3
BOOSTING_TREES = 120
VOTING_WEIGHTS = (1, 1)


def _credit_features(matrix: np.ndarray) -> np.ndarray:
    """Добавить сумму за месяц и логарифмы суммы и срока."""
    duration = matrix[:, DURATION]
    amount = matrix[:, AMOUNT]
    missing = np.full(len(matrix), np.nan)
    monthly_amount = np.divide(
        amount, duration, out=missing.copy(), where=(amount > 0) & (duration > 0)
    )
    log_amount = np.log(amount, out=missing.copy(), where=amount > 0)
    log_duration = np.log(duration, out=missing, where=duration > 0)
    return np.column_stack((matrix, monthly_amount, log_amount, log_duration))


def _make_boosting(seed: int, *, depth: int, trees: int):
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        GradientBoostingClassifier(
            n_estimators=trees,
            learning_rate=0.04,
            max_depth=depth,
            min_samples_leaf=12,
            subsample=0.8,
            random_state=seed,
        ),
    )


def _make_mlp(seed: int, *, alpha: int, n_features: int, german_schema: bool):
    numeric = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
    )
    preprocessor = numeric
    if german_schema:
        categories = make_pipeline(
            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        )
        added_columns = tuple(range(len(GERMAN_COLUMNS), n_features))
        preprocessor = ColumnTransformer(
            [
                ("categories", categories, list(GERMAN_CODE_COLUMNS)),
                ("numeric", numeric, list(GERMAN_NUMERIC_COLUMNS + added_columns)),
            ]
        )
    return make_pipeline(
        preprocessor,
        MLPClassifier(
            hidden_layer_sizes=(12,),
            solver="lbfgs",
            alpha=alpha,
            max_iter=1000,
            random_state=seed,
        ),
    )


def _make_ensemble(seed: int, n_features: int, german_schema: bool) -> VotingClassifier:
    mlp = _make_mlp(seed, alpha=MLP_ALPHA, n_features=n_features, german_schema=german_schema)
    boosting = _make_boosting(seed, depth=BOOSTING_DEPTH, trees=BOOSTING_TREES)
    return VotingClassifier(
        estimators=[("mlp", mlp), ("boosting", boosting)],
        voting="soft",
        weights=VOTING_WEIGHTS,
    )


def _classification_metrics(target, probabilities, predictions) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "accuracy": float(accuracy_score(target, predictions)),
        "precision": float(precision_score(target, predictions, zero_division=0)),
        "recall": float(recall_score(target, predictions, zero_division=0)),
        "f1": float(f1_score(target, predictions, zero_division=0)),
    }


def run_ensemble_experiment(data: EnsembleInput) -> EnsembleResult:
    """Обучить ансамбль на train и оценить предсказания класса 1 на test."""
    train_features, test_features = data.train_features, data.test_features
    if isinstance(train_features, pd.DataFrame):
        columns = train_features.columns
        if set(columns) == set(GERMAN_COLUMNS):
            columns = list(GERMAN_COLUMNS)
            train_features = train_features.loc[:, columns]
        if isinstance(test_features, pd.DataFrame):
            test_features = test_features.loc[:, columns]

    train = np.asarray(train_features, dtype=float)
    test = np.asarray(test_features, dtype=float)
    german_schema = train.shape[1] == len(GERMAN_COLUMNS)
    if german_schema:
        train, test = _credit_features(train), _credit_features(test)

    model = _make_ensemble(data.random_seed, train.shape[1], german_schema)
    model.fit(train, np.asarray(data.train_target).ravel())
    positive_column = np.flatnonzero(model.classes_ == 1).item()
    probabilities = model.predict_proba(test)[:, positive_column]
    predictions = (probabilities >= THRESHOLD).astype(int)
    metrics = _classification_metrics(
        np.asarray(data.test_target).ravel(), probabilities, predictions
    )
    return EnsembleResult(MODEL_NAME, probabilities, predictions, **metrics)
