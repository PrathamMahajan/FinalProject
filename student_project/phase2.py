import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from .student_project import RandomForest, load_data, train_gb_pipeline


DATA_PATH = Path(__file__).resolve().parents[1] / "datasets" / "student-mat.csv"
SEED = 42
METRICS = ["f1", "roc_auc", "average_precision", "precision", "recall"]


class ForestClassifier(ClassifierMixin, RandomForest, BaseEstimator):
    def __init__(self, n_estimators=21, max_depth=5):
        super().__init__(n_estimators=n_estimators, max_depth=max_depth)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return super().fit(X, y)

    def predict_proba(self, X):
        votes = np.array([tree.predict(X) for tree in self.trees])
        return np.column_stack([(votes == label).mean(axis=0) for label in self.classes_])


def neural_network(preprocessor, selector=None):
    steps = [("preprocessor", clone(preprocessor))]
    if selector is not None:
        steps.append(("selection", selector))

    steps.append(("classifier", MLPClassifier(
        hidden_layer_sizes=(16,),
        activation="tanh",
        solver="lbfgs",
        alpha=5.0,
        max_iter=500,
        random_state=SEED,
    )))
    return Pipeline(steps)


def fit_models(X, y):
    boosting = train_gb_pipeline(X, y)
    preprocessor = boosting.named_steps["preprocessor"]
    forest = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", ForestClassifier()),
    ])
    boosting_selected = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("selection", SelectPercentile(f_classif, percentile=35)),
        ("classifier", clone(boosting.named_steps["classifier"])),
    ])
    neural_selected = neural_network(preprocessor, SelectPercentile(f_classif, percentile=35))
    return {
        "Random forest": forest.fit(X, y),
        "Gradient boosting": boosting,
        "Gradient boosting + selection": boosting_selected.fit(X, y),
        "Neural network": neural_network(preprocessor).fit(X, y),
        "Neural network + selection": neural_selected.fit(X, y),
    }


def choose_threshold(model, X, y):
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    scores = cross_val_predict(model, X, y, cv=inner_cv, method="predict_proba")[:, 1]

    precision, recall, thresholds = precision_recall_curve(y, scores)
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, np.finfo(float).eps)
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def evaluate(X, y):
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = []
    for fold, (train, test) in enumerate(outer_cv.split(X, y), start=1):
        X_train, X_test = X.iloc[train], X.iloc[test]
        y_train, y_test = y.iloc[train], y.iloc[test]

        for name, model in fit_models(X_train, y_train).items():
            threshold = choose_threshold(model, X_train, y_train)
            scores = model.predict_proba(X_test)[:, 1]
            predictions = scores >= threshold

            features = model.named_steps["preprocessor"].get_feature_names_out()
            selector = model.named_steps.get("selection")
            if selector is not None:
                features = features[selector.get_support()]

            results.append({
                "fold": fold,
                "model": name,
                "test_students": len(test),
                "test_at_risk": int(y_test.sum()),
                "features": len(features),
                "selected_features": " | ".join(features) if selector is not None else "",
                "threshold": threshold,
                "f1": f1_score(y_test, predictions, zero_division=0),
                "roc_auc": roc_auc_score(y_test, scores),
                "average_precision": average_precision_score(y_test, scores),
                "precision": precision_score(y_test, predictions, zero_division=0),
                "recall": recall_score(y_test, predictions, zero_division=0),
            })

    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Phase 2 models on the full math dataset.")
    parser.add_argument("--output", type=Path, help="Save the fold results as a CSV.")
    args = parser.parse_args()

    data = load_data(DATA_PATH)
    y = (data["G3"] < 10).astype(int)
    X = data.drop(columns=["G1", "G2", "G3"])

    print(f"Students: {len(data)} ({y.sum()} at risk)", flush=True)
    results = evaluate(X, y)
    summary = results.groupby("model", sort=False)[["features", *METRICS]].mean()
    print("Mean across five test folds")
    print(summary.to_string(float_format="{:.3f}".format))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
