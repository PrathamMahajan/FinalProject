# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    if path is None:
        repo_root = Path(__file__).resolve().parent.parent
        candidates = ["student-mat-mini.csv", "datasets/student-mat-mini.csv",
                      "datasets/student-mat.csv", "student-mat.csv"]
        for p in candidates:
            if (repo_root / p).exists():
                path = repo_root / p
                break
        else:
            raise FileNotFoundError(
                f"No dataset found in {repo_root}. Tried: {', '.join(candidates)}"
            )

    df = pd.read_csv(path, sep=";")
    if df.shape[1] == 1:
        df = pd.read_csv(path)
    return df


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().
    """
    df = load_data()
    return {
        "mean_G3": float(df["G3"].mean()),
        "median_absences": float(df["absences"].median()),
    }


def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """
    return load_data().corr(numeric_only=True)


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    df = df.copy()

    y = (df["G3"] < 10).astype(int)

    X = df.drop(columns=["G1", "G2", "G3", "at_risk"], errors="ignore")

    # Two-level categoricals (yes/no, F/M, ...) become a single 0/1 column;
    # the second column would only repeat the same information.
    cat_cols = X.select_dtypes(exclude="number").columns
    binary = [c for c in cat_cols if X[c].nunique() <= 2]
    multi = [c for c in cat_cols if c not in binary]
    X = pd.get_dummies(X, columns=binary, drop_first=True)
    X = pd.get_dummies(X, columns=multi).astype(float)

    X = X.fillna(X.median()).fillna(0)

    col_min, col_max = X.min(), X.max()
    X = (X - col_min) / (col_max - col_min).replace(0, 1)

    X["at_risk"] = y.values
    return X


# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
    except Exception:
        raise NotImplementedError("sklearn not available in the environment; install dependencies.")

    if X_train is None or y_train is None:
        df = load_data()
        y_train = (df["G3"] < 10).astype(int)
        X_train = df.drop(columns=["G1", "G2", "G3"])

    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    cat_cols = X_train.select_dtypes(exclude="number").columns.tolist()

    preprocessor = ColumnTransformer([
        ("num", numeric, num_cols),
        ("cat", categorical, cat_cols),
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", GradientBoostingClassifier(random_state=42)),
    ])
    model.fit(X_train, y_train)
    return model


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.tree = None

    def fit(self, X, y):
        """Student: implement recursive split building and store in self.tree"""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        self.tree = self._build(X, y, depth=0)
        return self

    def _gini(self, y):
        p = np.bincount(y) / len(y)
        return 1 - np.sum(p ** 2)

    def _build(self, X, y, depth):
        majority = Counter(y).most_common(1)[0][0]
        if len(set(y)) == 1 or (self.max_depth is not None and depth >= self.max_depth):
            return majority

        best_gini, best_split = self._gini(y), None
        for f in range(X.shape[1]):
            values = np.unique(X[:, f])
            for t in (values[:-1] + values[1:]) / 2:
                left = X[:, f] <= t
                g = (left.sum() * self._gini(y[left]) +
                     (~left).sum() * self._gini(y[~left])) / len(y)
                if g < best_gini:
                    best_gini, best_split = g, (f, t)

        if best_split is None:
            return majority

        f, t = best_split
        left = X[:, f] <= t
        return (f, t,
                self._build(X[left], y[left], depth + 1),
                self._build(X[~left], y[~left], depth + 1))

    def predict(self, X):
        """Student: implement prediction traversal using self.tree"""
        if self.tree is None:
            raise NotImplementedError("DecisionTree.predict called before fit(). Call fit(X, y) first.")
        X = np.asarray(X, dtype=float)
        preds = []
        for row in X:
            node = self.tree
            while isinstance(node, tuple):
                f, t, left, right = node
                node = left if row[f] <= t else right
            preds.append(node)
        return np.array(preds)


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        """Student: implement bagging + DecisionTree training"""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        rng = np.random.RandomState(self.random_state)

        n = len(X)
        if self.sample_size is None:
            size = n
        elif isinstance(self.sample_size, float) and self.sample_size <= 1:
            size = int(n * self.sample_size)
        else:
            size = int(self.sample_size)

        self.trees = []
        for _ in range(self.n_estimators):
            idx = rng.choice(n, size=size, replace=True)
            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)
        return self

    def predict(self, X):
        """Student: implement majority-vote across self.trees"""
        if not self.trees:
            raise NotImplementedError("RandomForest.predict called before fit(). Call fit(X, y) first.")
        all_preds = np.array([tree.predict(X) for tree in self.trees])
        return np.array([Counter(col).most_common(1)[0][0] for col in all_preds.T])