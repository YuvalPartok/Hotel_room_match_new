"""Checks for blocking, pair features, models and the train/test split."""

import numpy as np
import pandas as pd
import pytest

from src import blocking, rules, validate
from src.features import FEATURES, build_features, pair_labels, supplier_rating_bias
from src.models import RuleBaseline
from src.schema import ATTRIBUTES
from src.train import best_threshold, split_hotels


@pytest.fixture(scope="module")
def clean(data):
    values = pd.DataFrame([rules.extract(text) for text in data.listings["description"]])
    values = values.assign(listing_id=data.listings["listing_id"])
    no_llm = pd.DataFrame(columns=["listing_id", *ATTRIBUTES])
    comparison = validate.compare(data.listings, values, no_llm)
    return validate.build_clean_listings(data.listings, comparison)


@pytest.fixture(scope="module")
def con(clean):
    # The nullable integer column is stored as a plain number, as in the CSV file.
    return blocking.connect(clean.assign(num_beds=clean["num_beds"].astype(float)))


@pytest.fixture(scope="module")
def pairs(con):
    return blocking.find_candidate_pairs(con)


def small_listings(**columns):
    """Two listings of one hotel from different suppliers."""
    base = {"listing_id": ["L1", "L2"], "supplier": ["A", "B"], "hotel_id": ["H1", "H1"],
            "room_type": ["Suite", "Suite"], "room_size_sqm": [50.0, 51.0],
            "num_beds": [1.0, 1.0], "bed_size": ["King", "King"], "view": ["Sea", "Sea"],
            "meals": ["Breakfast", "Half board"], "refundable": ["Refundable", "Refundable"],
            "rating": [8.0, 8.0], "price_usd": [200.0, 250.0]}
    return pd.DataFrame({**base, **columns})


# ---------------------------------------------------------------- standard values

def test_every_wording_has_a_standard_value(data):
    table = blocking.standard_value_table(data.listings)
    assert table["standard_value"].notna().all()
    for field, group in table.groupby("field"):
        assert set(group["standard_value"]) == set(ATTRIBUTES[field])
        assert group["listings"].sum() == data.listings[field].notna().sum()


# ---------------------------------------------------------------- blocking

def test_pairs_match_a_brute_force_search(clean, pairs):
    a = clean.merge(clean, on="hotel_id", suffixes=("_a", "_b"))
    a = a[(a["listing_id_a"] < a["listing_id_b"]) & (a["supplier_a"] != a["supplier_b"])]
    largest = a[["room_size_sqm_a", "room_size_sqm_b"]].max(axis=1)
    similar = (a["room_size_sqm_a"] - a["room_size_sqm_b"]).abs() <= 0.05 * largest
    expected = a[(a["room_type_a"] == a["room_type_b"]) | similar]
    assert set(zip(pairs["listing_a"], pairs["listing_b"])) == set(
        zip(expected["listing_id_a"], expected["listing_id_b"]))


def test_blocking_keeps_nearly_all_matches(con, data, pairs):
    quality = blocking.blocking_quality(con, data.labels).set_index("blocking_rule")
    chosen = quality.loc["Same type or similar size"]
    assert chosen["matches_kept_pct"] > 96
    assert chosen["pairs"] == len(pairs)
    assert chosen["true_matches"] == pair_labels(pairs, data.labels).sum()


@pytest.mark.parametrize("columns, expected", [
    ({}, 1),
    ({"room_type": ["Suite", "Studio"]}, 1),                                      # size only
    ({"room_type": ["Suite", "Studio"], "room_size_sqm": [50.0, 60.0]}, 0),
    ({"room_type": [None, None], "room_size_sqm": [np.nan, np.nan]}, 0),          # unknown
    ({"supplier": ["A", "A"]}, 0),
    ({"hotel_id": ["H1", "H2"]}, 0),
])
def test_blocking_rules(columns, expected):
    small = small_listings(**columns).astype({"room_type": "string"})
    assert len(blocking.find_candidate_pairs(blocking.connect(small))) == expected


# ---------------------------------------------------------------- features

def test_feature_values():
    pair = pd.DataFrame({"listing_a": ["L1"], "listing_b": ["L2"]})
    row = build_features(pair, small_listings(view=["Sea", None])).iloc[0]
    assert row["bed_type_agree"] == 1
    assert row["breakfast_agree"] == 1            # half board includes breakfast
    assert np.isnan(row["view_agree"])            # unknown is not a disagreement
    assert row["price_diff"] == pytest.approx(0.2)
    assert row["room_size_diff"] == pytest.approx(1 / 51)


def test_no_ids_or_ground_truth_among_the_features(clean, data, pairs):
    features = build_features(pairs, clean)
    assert list(features) == list(FEATURES)
    assert not set(features) & (set(data.labels) | {"listing_a", "listing_b", "hotel_id"})


def test_features_do_not_depend_on_pair_order(clean, pairs):
    swapped = pairs.rename(columns={"listing_a": "listing_b", "listing_b": "listing_a"})
    pd.testing.assert_frame_equal(build_features(pairs, clean), build_features(swapped, clean))


def test_rating_bias_is_recovered(clean):
    bias = supplier_rating_bias(clean)
    # Built-in bias is +0.5 and -0.4 with three neutral suppliers: average 0.02.
    assert bias["Staylio"] == pytest.approx(0.48, abs=0.08)
    assert bias["Tripvane"] == pytest.approx(-0.42, abs=0.08)


# ---------------------------------------------------------------- models

def test_hotels_never_cross_the_split(pairs):
    split = pd.Series(split_hotels(pairs))
    assert (split.groupby(pairs["hotel_id"].to_numpy()).nunique() == 1).all()
    assert set(split) == {"train", "test"}


def test_rule_baseline_scores():
    perfect = {name: 1.0 if name.endswith("_agree") else 0.0 for name in FEATURES}
    X = pd.DataFrame([perfect, dict.fromkeys(FEATURES, np.nan),
                      {**perfect, "breakfast_agree": 0.0}, {**perfect, "view_agree": 0.0}])
    scores = RuleBaseline().fit(X, None).predict_proba(X)[:, 1]
    assert scores[0] == pytest.approx(1)
    assert scores[1] == pytest.approx(0.5)
    assert scores[3] < scores[2] < scores[0]      # breakfast costs less than view


def test_best_threshold_separates_the_classes():
    assert best_threshold([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9]) == pytest.approx(0.6)
