"""Step 5: the four matchers. All share the scikit-learn fit / predict_proba API.

Meal plan and refund rule can differ between suppliers of the same room, so they
get a smaller weight (config.OFFER_WEIGHT):
  Rule baseline   directly, as points in the score
  XGBoost         the feature is drawn less often when trees are built
Logistic regression and random forest learn the weight from the data. Shrinking
the column for logistic regression was tried and had no effect: the model simply
learns a larger coefficient. The weight it learns is small anyway (notebook 03).
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src import config as cfg
from src.features import FEATURES

WEIGHTS = np.array([weight for _, weight in FEATURES.values()])

# Rule baseline: a difference this large or larger counts as full disagreement.
MAX_DIFF = {"bed_count_diff": 1, "room_size_diff": 0.10, "price_diff": 0.40, "rating_diff": 1.0}


class RuleBaseline(ClassifierMixin, BaseEstimator):
    """Weighted average agreement, from 0 to 1. The weights are set by hand;
    only the decision threshold is chosen from the training pairs."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        agreement = X.copy()
        for name, limit in MAX_DIFF.items():
            agreement[name] = 1 - (X[name] / limit).clip(upper=1)
        # An unknown value is neutral: it speaks neither for nor against a match.
        score = agreement.fillna(0.5).to_numpy() @ WEIGHTS / WEIGHTS.sum()
        return np.column_stack([1 - score, score])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_models():
    """Return {name: (model, settings to try)}."""
    logistic = Pipeline([
        # Fill gaps with the median and add a column that says "was missing".
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000)),
    ])
    forest = RandomForestClassifier(n_estimators=300, random_state=cfg.SEED, n_jobs=1)
    boosting = XGBClassifier(
        n_estimators=300, subsample=0.8, colsample_bynode=0.5, feature_weights=WEIGHTS,
        eval_metric="aucpr", random_state=cfg.SEED, n_jobs=1)

    return {
        "Rule baseline": (RuleBaseline(), {}),
        "Logistic regression": (logistic, {"model__alpha": [0.01, 0.1, 1, 10, 100]}),
        "Random forest": (forest, {"min_samples_leaf": [2, 5, 15], "max_features": [3, 5]}),
        "XGBoost": (boosting, {"max_depth": [3, 5], "learning_rate": [0.03, 0.1]}),
    }
