"""Step 5: build the features, tune the models and choose their thresholds.

Run with:  python -m src.train

Hotels are split, not pairs: pairs of one hotel share listings, so a random
split of pairs would let the models see parts of the test data. All choices
(settings and thresholds) are made on the training hotels only.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import (GridSearchCV, GroupKFold, GroupShuffleSplit,
                                     cross_val_predict)

from src import config as cfg
from src.features import FEATURES, build_features, pair_labels
from src.models import make_models


def split_hotels(table):
    """Mark each pair as train or test, keeping every hotel on one side."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=cfg.TEST_SHARE, random_state=cfg.SEED)
    _, test = next(splitter.split(table, groups=table["hotel_id"]))
    split = np.full(len(table), "train", dtype=object)
    split[test] = "test"
    return split


def best_threshold(truth, scores):
    """The score limit with the highest F1."""
    precision, recall, thresholds = precision_recall_curve(truth, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])  # the last point has no threshold


def train_models(train):
    """Tune, refit and choose a threshold for every model."""
    X, y, hotels = train[list(FEATURES)], train["is_match"], train["hotel_id"]
    folds = GroupKFold(n_splits=cfg.CV_FOLDS)
    fitted, summary = {}, []
    for name, (model, settings) in make_models().items():
        search = GridSearchCV(model, settings, scoring="average_precision", cv=folds,
                              n_jobs=cfg.N_JOBS).fit(X, y, groups=hotels)
        # Scores for pairs the model did not see, used to choose the threshold.
        unseen_scores = cross_val_predict(search.best_estimator_, X, y, groups=hotels, cv=folds,
                                          method="predict_proba", n_jobs=cfg.N_JOBS)[:, 1]
        threshold = best_threshold(y, unseen_scores)
        fitted[name] = {"model": search.best_estimator_, "threshold": threshold}
        summary.append({
            "model": name, "cv_pr_auc": average_precision_score(y, unseen_scores),
            "threshold": threshold,
            "best_settings": ", ".join(f"{k.removeprefix('model__')}={v}"
                                       for k, v in search.best_params_.items()) or "none",
        })
    return fitted, pd.DataFrame(summary)


def score_all_hotels(table, fitted):
    """Score every candidate pair with models that never saw its hotel.

    Used for the business numbers, which cover all hotels. The final test of the
    models stays on the test hotels (src.evaluate).
    """
    scores = table[["listing_a", "listing_b", "hotel_id"]].copy()
    for name, item in fitted.items():
        scores[name] = cross_val_predict(
            item["model"], table[list(FEATURES)], table["is_match"], groups=table["hotel_id"],
            cv=GroupKFold(n_splits=cfg.CV_FOLDS), method="predict_proba", n_jobs=cfg.N_JOBS)[:, 1]
    return scores


def main():
    cfg.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    cfg.MODELS_FILE.parent.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(cfg.PAIRS_CSV)
    features = build_features(pairs, pd.read_csv(cfg.CLEAN_CSV))

    table = pd.concat([pairs[["listing_a", "listing_b", "hotel_id"]], features], axis=1)
    table["is_match"] = pair_labels(pairs, pd.read_csv(cfg.LABELS_CSV))
    table["split"] = split_hotels(table)

    fitted, summary = train_models(table[table["split"] == "train"])

    table.round(4).to_csv(cfg.FEATURES_CSV, index=False)
    score_all_hotels(table, fitted).round(4).to_csv(cfg.SCORES_CSV, index=False)
    joblib.dump(fitted, cfg.MODELS_FILE)
    summary.round(4).to_csv(cfg.TABLES_DIR / "18_model_tuning.csv", index=False)
    print(table.groupby("split").agg(hotels=("hotel_id", "nunique"), pairs=("is_match", "size"),
                                     matches=("is_match", "sum")).to_string())
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
