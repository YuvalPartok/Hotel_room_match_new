"""Checks that the quality rules find the injected problems, and only those."""

import pytest

from src import config as cfg
from src.quality_checks import connect, rating_bias, run_query

# Field name in the issue log -> field name in the quality checks.
CHECKED_NAME = {"room_size": "room_size_sqm", "price": "price_usd"}


@pytest.fixture(scope="module")
def con(data):
    return connect(data.listings, data.rooms)


def test_checks_find_exactly_the_injected_values(con, data):
    found = con.execute("SELECT listing_id, field FROM impossible_values").fetchall()
    injected = data.issues[data.issues["issue_type"] == "impossible_value"]

    # A size without a unit cannot be judged; it is reported separately.
    no_unit = set(data.listings.loc[data.listings["room_size_unit"].isna(), "listing_id"])
    expected = {
        (i.listing_id, CHECKED_NAME.get(i.field, i.field))
        for i in injected.itertuples()
        if not (i.field == "room_size" and i.listing_id in no_unit)
    }
    assert set(found) == expected  # also proves normal sqft sizes are not flagged


def test_missing_values_match_pandas(con, data):
    table = run_query(con, "01_missing_values")
    sql_counts = table.groupby("field")["missing"].sum()
    for field, count in sql_counts.items():
        assert count == data.listings[field].isna().sum()


def test_price_range_ignores_impossible_prices(con):
    table = run_query(con, "06_price_range_per_hotel")
    assert len(table) == cfg.N_HOTELS
    assert (table["min_price"] > 0).all()
    assert (table["min_price"] <= table["median_price"]).all()
    assert (table["median_price"] <= table["max_price"]).all()


def test_rating_bias_finds_the_biased_suppliers(con):
    bias = rating_bias(run_query(con, "08_rating_gap_by_hotel")).set_index("supplier")
    assert bias["rating_gap"].idxmax() == "Staylio"
    assert bias["rating_gap"].idxmin() == "Tripvane"
    assert bias.loc["Staylio", "ci_low"] > 0
    assert bias.loc["Tripvane", "ci_high"] < 0
    assert (bias["rating_gap"] - bias["expected_gap"]).abs().max() < 0.1
