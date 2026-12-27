"""Checks for grouping listings into rooms and for the business numbers."""

import pandas as pd
import pytest

from src.insights import duplicate_summary, match_rooms, price_tables


def make_clean(**columns):
    base = {"listing_id": ["L1", "L2", "L3", "L4"], "supplier": ["A", "B", "C", "D"],
            "hotel_id": ["H1"] * 4, "meals": ["Breakfast"] * 4, "refundable": ["Refundable"] * 4,
            "price_usd": [100.0, 110.0, 130.0, 500.0]}
    return pd.DataFrame({**base, **columns})


def make_pairs(*rows):
    return pd.DataFrame(rows, columns=["listing_a", "listing_b", "score"]).assign(hotel_id="H1")


ROOMS = pd.DataFrame({"listing_id": ["L1", "L2", "L3", "L4"],
                      "matched_room_id": ["R1", "R1", "R1", "R2"]})


def test_strong_matches_are_grouped():
    pairs = make_pairs(("L1", "L2", 0.9), ("L1", "L3", 0.9), ("L2", "L3", 0.9))
    rooms = match_rooms(make_clean(), pairs, 0.5)["matched_room_id"]
    assert rooms[0] == rooms[1] == rooms[2] != rooms[3]


def test_one_wrong_pair_does_not_merge_two_rooms():
    pairs = make_pairs(("L1", "L2", 0.95), ("L3", "L4", 0.95), ("L2", "L3", 0.6))
    rooms = match_rooms(make_clean(), pairs, 0.5)["matched_room_id"]
    assert rooms[0] == rooms[1] != rooms[2]
    assert rooms[2] == rooms[3]


def test_value_is_mean_gap_times_rooms():
    gaps, value = price_tables(make_clean(), ROOMS)
    # Gaps 10, 20 and 30 in one room with several listings.
    assert len(gaps) == 3
    assert value.loc[0, "mean_gap_usd"] == pytest.approx(20)
    assert value.loc[0, "rooms_with_several_listings"] == 1
    assert value.loc[0, "estimated_value_usd"] == pytest.approx(20)


@pytest.mark.parametrize("columns", [
    {"meals": ["Breakfast", "Breakfast", "Half board", "Breakfast"]},    # different offer
    {"refundable": ["Refundable", "Refundable", None, "Refundable"]},    # unknown offer
    {"price_usd": [100.0, 110.0, None, 500.0]},                          # no price
])
def test_only_like_for_like_prices_are_compared(columns):
    gaps, value = price_tables(make_clean(**columns), ROOMS)
    assert len(gaps) == 1
    assert value.loc[0, "mean_gap_usd"] == pytest.approx(10)


def test_duplicate_summary():
    labels = pd.DataFrame({"listing_id": ["L1", "L2", "L3", "L4"],
                           "canonical_room_id": ["T1", "T1", "T2", "T2"]})
    result = duplicate_summary(make_clean(), ROOMS, labels)
    assert result["duplicate_listings"] == 2
    assert result["pairs_correct_pct"] == pytest.approx(100 / 3)
    assert result["true_pairs_found_pct"] == pytest.approx(50)
