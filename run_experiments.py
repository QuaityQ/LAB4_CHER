"""Воспроизведение экспериментов на german.csv и запись итоговых метрик."""
import json
from dataclasses import fields
from pathlib import Path
from warnings import catch_warnings, simplefilter

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from ensemble_models import (
    BOOSTING_DEPTH,
    BOOSTING_TREES,
    MLP_ALPHA,
    THRESHOLD,
    VOTING_WEIGHTS,
    _classification_metrics,
    _credit_features,
    _make_boosting,
    _make_mlp,
    run_ensemble_experiment,
)
from grader_contracts.ensembles import EnsembleInput, EnsembleResult

ROOT = Path(__file__).resolve().parent
SEED = 42
TEST_SIZE = 0.2
CV_SPLITS = 5


def _boosting_name(depth, trees, features):
    return f"gb-{features}-d{depth}-n{trees}"


def _voting_name(mlp_name, boosting_name, weights):
    return f"vote-{mlp_name}+{boosting_name}-{weights[0]}:{weights[1]}"


def _cv_metrics(probabilities, target, folds):
    predictions = (probabilities >= THRESHOLD).astype(int)
    scores = [
        _classification_metrics(target[valid], probabilities[valid], predictions[valid])
        for _, valid in folds
    ]
    metrics = {name: float(np.mean([score[name] for score in scores])) for name in scores[0]}
    metrics["roc_auc_std"] = float(np.std([score["roc_auc"] for score in scores]))
    return metrics


def _evaluate_candidates(train, target, folds):
    engineered = _credit_features(train)
    ratio_only = engineered[:, : train.shape[1] + 1]
    probabilities = {}
    results = {}

    def evaluate(name, model, features):
        with catch_warnings(record=True) as emitted:
            simplefilter("always", ConvergenceWarning)
            prediction = cross_val_predict(
                model, features, target, cv=folds, method="predict_proba"
            )[:, 1]
        probabilities[name] = prediction
        results[name] = _cv_metrics(prediction, target, folds)
        warning_count = sum(issubclass(warning.category, ConvergenceWarning) for warning in emitted)
        if warning_count:
            results[name]["convergence_warnings"] = warning_count

    for encoding, features in (("raw", train), ("eng", engineered)):
        for alpha in (5, 10, 15, 25, 40):
            model = _make_mlp(SEED, alpha=alpha, n_features=features.shape[1], german_schema=True)
            evaluate(f"mlp-{encoding}-a{alpha}", model, features)

    boosting_configs = [(2, 120), (3, 120), (2, 180), (3, 180)]
    for encoding, features, configs in (
        ("raw", train, [(1, 120), (2, 120), (3, 120)]),
        ("ratio", ratio_only, [(2, 180), (3, 180), (4, 180)]),
        ("eng", engineered, [*boosting_configs, (1, 120), (5, 180)]),
    ):
        for depth, trees in configs:
            model = _make_boosting(SEED, depth=depth, trees=trees)
            evaluate(_boosting_name(depth, trees, encoding), model, features)

    for kind, classifier in (("rf", RandomForestClassifier), ("et", ExtraTreesClassifier)):
        for leaf in (3, 8, 16):
            model = classifier(
                n_estimators=400, min_samples_leaf=leaf, max_features=0.65, random_state=SEED
            )
            evaluate(f"{kind}-eng-leaf{leaf}", model, engineered)

    for leaves in (3, 7, 15):
        model = HistGradientBoostingClassifier(
            max_iter=150, max_leaf_nodes=leaves, learning_rate=0.045,
            min_samples_leaf=16, l2_regularization=4.0, random_state=SEED
        )
        evaluate(f"hgb-eng-leaves{leaves}", model, engineered)

    for mlp_name in ("mlp-eng-a10", "mlp-eng-a15", "mlp-eng-a25", "mlp-raw-a15"):
        for depth, trees in boosting_configs:
            boosting_name = _boosting_name(depth, trees, "eng")
            components = [probabilities[mlp_name], probabilities[boosting_name]]
            for weights in ((1, 3), (1, 1), (3, 1)):
                name = _voting_name(mlp_name, boosting_name, weights)
                prediction = np.average(components, weights=weights, axis=0)
                results[name] = _cv_metrics(prediction, target, folds)
    return results


def main():
    frame = pd.read_csv(ROOT / "german.csv", sep=";")
    target = frame.pop("Creditability").to_numpy(dtype=int)
    train, test, train_target, test_target = train_test_split(
        frame.to_numpy(dtype=float), target, test_size=TEST_SIZE, stratify=target, random_state=SEED
    )
    folds = list(
        StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=SEED).split(train, train_target)
    )
    cv_results = _evaluate_candidates(train, train_target, folds)
    winner = max(cv_results, key=lambda name: cv_results[name]["roc_auc"])
    selected = _voting_name(
        f"mlp-eng-a{MLP_ALPHA}",
        _boosting_name(BOOSTING_DEPTH, BOOSTING_TREES, "eng"),
        VOTING_WEIGHTS,
    )

    result = run_ensemble_experiment(EnsembleInput(train, train_target, test, test_target, SEED))
    test_metrics = {
        field.name: getattr(result, field.name)
        for field in fields(EnsembleResult)
        if field.name not in {"probabilities", "predictions"}
    }
    results = {
        **test_metrics,
        "selected_candidate": selected,
        "cv_winner": winner,
        "selection_metric": "mean_cv_roc_auc",
        "random_seed": SEED,
        "train_size": len(train),
        "test_size": len(test),
        "cv_splits": CV_SPLITS,
        "classification_threshold": THRESHOLD,
        "cv_results": cv_results,
    }
    (ROOT / "experiment_results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Best mean CV ROC-AUC: {cv_results[winner]['roc_auc']:.4f} ({winner})")
    print(json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()
