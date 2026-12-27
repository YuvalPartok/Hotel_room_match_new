"""Step 6: test the models on hotels they have never seen, and study the errors.

Run with:  python -m src.evaluate
"""

import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score

from src import config as cfg
from src import plots
from src.features import FEATURES

TIMING_REPEATS = 15
N_BOOTSTRAP = 1000
OUTCOMES = {(1, 1): "true match", (0, 0): "true non-match",
            (0, 1): "false match", (1, 0): "missed match"}
# Attributes that identify the room itself, not the offer.
ROOM_FEATURES = ["room_type_agree", "bed_type_agree", "view_agree", "bed_count_diff",
                 "room_size_diff"]


def inference_ms(model, X):
    """Median milliseconds to score 1,000 pairs, on one processor core."""
    model.predict_proba(X)  # warm-up, not measured
    seconds = []
    for _ in range(TIMING_REPEATS):
        began = time.perf_counter()
        model.predict_proba(X)
        seconds.append(time.perf_counter() - began)
    return 1000 * np.median(seconds) / len(X) * 1000


def score_model(truth, scores, threshold):
    """All quality metrics of one model."""
    tn, fp, fn, tp = confusion_matrix(truth, scores >= threshold, labels=[0, 1]).ravel()
    precision, recall = tp / (tp + fp), tp / (tp + fn)
    return {"specificity": tn / (tn + fp), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall),
            "pr_auc": average_precision_score(truth, scores),
            "true_match": tp, "false_match": fp, "missed_match": fn, "true_non_match": tn}


def f1_differences(test, decisions, best):
    """F1 of the selected model minus F1 of each other model, with a 95% interval.

    Whole hotels are resampled, because pairs from one hotel are not independent.
    """
    rng = np.random.default_rng(cfg.SEED)
    rows_by_hotel = list(test.groupby("hotel_id").indices.values())
    truth = test["is_match"].to_numpy()
    gaps = {name: [] for name in decisions if name != best}
    for _ in range(N_BOOTSTRAP):
        drawn = rng.integers(0, len(rows_by_hotel), len(rows_by_hotel))
        rows = np.concatenate([rows_by_hotel[i] for i in drawn])
        f1 = {name: f1_score(truth[rows], d[rows]) for name, d in decisions.items()}
        for name in gaps:
            gaps[name].append(f1[best] - f1[name])
    return pd.DataFrame([
        {"selected_model": best, "compared_with": name, "f1_difference": np.mean(values),
         "ci_low": np.percentile(values, 2.5), "ci_high": np.percentile(values, 97.5)}
        for name, values in gaps.items()])


def feature_importance(fitted, X, truth):
    """Drop in PR-AUC when one feature is shuffled: how much a model relies on it."""
    rows = []
    for name, item in fitted.items():
        result = permutation_importance(item["model"], X, truth, scoring="average_precision",
                                        n_repeats=5, random_state=cfg.SEED, n_jobs=cfg.N_JOBS)
        rows += [{"model": name, "feature": feature, "pr_auc_drop": drop}
                 for feature, drop in zip(FEATURES, result.importances_mean)]
    return pd.DataFrame(rows)


def errors_by_missing(test):
    """Error rates by how many room attributes cannot be compared."""
    known = test.assign(missing=test[ROOM_FEATURES].isna().sum(axis=1).clip(upper=3))
    counts = known.groupby("missing")["outcome"].value_counts().unstack(fill_value=0)
    counts = counts.reindex(columns=list(OUTCOMES.values()), fill_value=0)
    counts["recall"] = counts["true match"] / (counts["true match"] + counts["missed match"])
    counts["precision"] = counts["true match"] / (counts["true match"] + counts["false match"])
    counts = counts.reset_index(names="unknown_room_attributes")
    counts["unknown_room_attributes"] = counts["unknown_room_attributes"].map(
        lambda n: "3 or more" if n == 3 else str(n))
    return counts


def error_signals(test):
    """What do the pairs look like in each outcome? Shares in percent."""
    signals = pd.DataFrame({
        "room_type_differs": test["room_type_agree"] == 0,
        "bed_type_differs": test["bed_type_agree"] == 0,
        "bed_count_differs": test["bed_count_diff"] > 0,
        "view_differs": test["view_agree"] == 0,
        "size_differs_over_5pct": test["room_size_diff"] > cfg.SIZE_TOLERANCE,
        "view_unknown": test["view_agree"].isna(),
        "size_unknown": test["room_size_diff"].isna(),
    })
    table = (100 * signals.groupby(test["outcome"]).mean()).reindex(list(OUTCOMES.values()))
    table.insert(0, "pairs", test["outcome"].value_counts())
    return table.reset_index()


def count_true_matches(test_hotels):
    """All true cross-supplier matches in the test hotels, blocked or not."""
    clean = pd.read_csv(cfg.CLEAN_CSV, usecols=["listing_id", "supplier", "hotel_id"])
    clean = clean[clean["hotel_id"].isin(test_hotels)]
    clean = clean.merge(pd.read_csv(cfg.LABELS_CSV)[["listing_id", "canonical_room_id"]])
    both = clean.merge(clean, on="canonical_room_id", suffixes=("_a", "_b"))
    total = ((both["listing_id_a"] < both["listing_id_b"])
             & (both["supplier_a"] != both["supplier_b"])).sum()
    return int(total)


def main():
    cfg.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(cfg.FEATURES_CSV)
    test = table[table["split"] == "test"].drop(columns="split").reset_index(drop=True)
    X, truth = test[list(FEATURES)], test["is_match"]
    fitted = joblib.load(cfg.MODELS_FILE)

    # 1. Metrics. Recall is also given for all true matches, including those
    #    that blocking had already lost before any model could see them.
    all_matches = count_true_matches(test["hotel_id"].unique())
    rows, scores, decisions = [], {}, {}
    for name, item in fitted.items():
        scores[name] = item["model"].predict_proba(X)[:, 1]
        decisions[name] = (scores[name] >= item["threshold"]).astype(int)
        row = score_model(truth, scores[name], item["threshold"])
        rows.append({"model": name, **row, "recall_with_blocking": row["true_match"] / all_matches,
                     "ms_per_1000_pairs": inference_ms(item["model"], X)})
    metrics = pd.DataFrame(rows)

    # 2. The errors of the model with the best cross-validation score. Choosing
    #    by test score would make the test result look better than it is.
    tuning = pd.read_csv(cfg.TABLES_DIR / "18_model_tuning.csv")
    best = tuning.loc[tuning["cv_pr_auc"].idxmax(), "model"]
    test["score"], test["predicted"] = scores[best].round(4), decisions[best]
    test["outcome"] = [OUTCOMES[pair] for pair in zip(truth, test["predicted"])]

    tables = {
        "19_model_metrics": metrics,
        "20_f1_differences": f1_differences(test, decisions, best),
        "21_feature_importance": feature_importance(fitted, X, truth),
        "22_errors_by_missing": errors_by_missing(test),
        "23_error_signals": error_signals(test),
    }
    figures = {
        "11_confusion_matrices": plots.confusion_matrices(metrics),
        "12_model_metrics": plots.model_metrics(metrics),
        "13_feature_importance": plots.feature_importance(tables["21_feature_importance"], best),
    }

    # 3. Save.
    test.to_csv(cfg.PREDICTIONS_CSV, index=False)
    for name, result in tables.items():
        result.round(4).to_csv(cfg.TABLES_DIR / f"{name}.csv", index=False)
        print(f"\n{name}\n{result.round(3).to_string(index=False)}")
    for name, figure in figures.items():
        figure.savefig(cfg.FIGURES_DIR / f"{name}.png", dpi=150)
        plt.close(figure)


if __name__ == "__main__":
    main()
