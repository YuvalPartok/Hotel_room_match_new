"""Checks that the generated dataset meets the Step 1 requirements."""

from itertools import combinations

import pytest
from pandas.testing import assert_frame_equal

from src import config as cfg
from src import schema
from src.generate_data import MIN_SIZE_GAP_SQM, ROOM_ATTRIBUTES, generate


def test_dataset_size(data):
    assert 900 <= len(data.rooms) <= 1100
    assert 3000 <= len(data.listings) <= 5000


def test_same_seed_gives_same_data(data):
    rooms, listings, labels, issues = generate()
    assert_frame_equal(rooms, data.rooms)
    assert_frame_equal(listings, data.listings)
    assert_frame_equal(labels, data.labels)
    assert_frame_equal(issues, data.issues)


def test_ground_truth_is_not_in_listings(data):
    assert list(data.listings.columns) == list(schema.LISTINGS)
    text = data.listings.astype(object).fillna("").astype(str).agg(" ".join, axis=1)
    assert not text.str.contains(r"\bR\d{4}\b").any()


def test_every_listing_has_one_label(data):
    assert data.listings["listing_id"].is_unique
    assert data.labels["listing_id"].is_unique
    assert set(data.labels["listing_id"]) == set(data.listings["listing_id"])
    assert data.labels["canonical_room_id"].isin(data.rooms["canonical_room_id"]).all()


def test_listing_order_does_not_reveal_matches(data):
    """After shuffling, neighbours almost never describe the same room."""
    room = data.labels["canonical_room_id"]
    assert (room == room.shift()).mean() < 0.01


def test_every_room_has_several_suppliers(data):
    merged = data.listings.merge(data.labels, on="listing_id")
    assert merged.groupby("canonical_room_id")["supplier"].nunique().between(2, 5).all()
    assert merged["canonical_room_id"].nunique() == len(data.rooms)


@pytest.mark.parametrize("field", cfg.FIELD_PLACEMENT)
def test_values_appear_in_all_placements(data, field):
    placement = data.labels[f"placement_{field}"]
    assert set(placement) == set(cfg.PLACEMENTS)
    # The recorded placement must match what is actually in the structured field.
    filled = data.listings[field].notna()
    assert (filled == placement.isin(["both", "field_only"])).all()


def test_rooms_in_a_hotel_are_distinguishable(data):
    keys = ["hotel_id", "room_type", "num_beds", "bed_size", "view"]
    for _, group in data.rooms.groupby(keys):
        for a, b in combinations(group["room_size_sqm"], 2):
            assert abs(a - b) >= MIN_SIZE_GAP_SQM - 1e-6


def test_wrong_values_look_plausible(data):
    """About 3% of the room attributes are false, but never out of range."""
    wrong = data.issues[data.issues["issue_type"] == "wrong_value"]
    filled = data.listings[list(ROOM_ATTRIBUTES)].notna().sum().sum()
    assert len(wrong) / filled == pytest.approx(cfg.WRONG_VALUE_RATE, abs=0.006)
    assert (wrong["true_value"].astype(str) != wrong["injected_value"].astype(str)).all()
    sizes = wrong.loc[wrong["field"] == "room_size", "injected_value"].astype(float)
    assert sizes.between(*cfg.VALID_RANGES["room_size_sqm"]).all()
