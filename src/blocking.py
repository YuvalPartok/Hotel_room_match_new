"""Step 4: unify the wording of every field and choose which pairs to compare.

Run with:  python -m src.blocking

Flow:  raw wording -> standard value table -> candidate pairs -> blocking quality

The standardized listings themselves are data/processed/listings_clean.csv,
created in Step 3 with the same translation rules.
"""

import duckdb
import pandas as pd

from src import config as cfg
from src import schema
from src.quality_checks import read_table, run_query
from src.rules import standardize_field


def standard_value_table(listings):
    """One row per raw wording: which standard value does it stand for?"""
    parts = []
    for field, categories in schema.ATTRIBUTES.items():
        if not categories:
            continue  # numbers are unified by converting units, not by wording
        counts = listings.groupby(["supplier", field]).size().reset_index(name="listings")
        table = (counts.groupby(field)
                 .agg(suppliers=("supplier", "nunique"), listings=("listings", "sum"))
                 .reset_index(names="raw_value"))
        table.insert(0, "field", field)
        table.insert(1, "standard_value",
                     [standardize_field(field, value) for value in table["raw_value"]])
        parts.append(table)
    return pd.concat(parts, ignore_index=True).sort_values(
        ["field", "standard_value", "listings"], ascending=[True, True, False], ignore_index=True)


def wording_summary(standard_values):
    """How many different wordings were merged into how many standard values?"""
    return standard_values.groupby("field").agg(
        raw_wordings=("raw_value", "nunique"),
        standard_values=("standard_value", "nunique"),
        not_recognized=("standard_value", lambda values: values.isna().sum()),
    ).reset_index()


def connect(clean, size_tolerance=cfg.BLOCKING_SIZE_TOLERANCE):
    """Open an in-memory database with the clean listings and the settings."""
    con = duckdb.connect()
    con.register("clean_input", clean)
    con.execute("CREATE TABLE clean AS SELECT * FROM clean_input")
    con.execute("CREATE TABLE blocking_settings AS SELECT ?::DOUBLE AS size_tolerance",
                [size_tolerance])
    return con


def find_candidate_pairs(con):
    """Create the candidate pairs, and keep them as a table for later queries."""
    pairs = run_query(con, "13_candidate_pairs")
    con.register("pairs_input", pairs)
    con.execute("CREATE OR REPLACE TABLE candidate_pairs AS SELECT * FROM pairs_input")
    return pairs


def blocking_quality(con, labels):
    """Compare the blocking rules against the ground truth."""
    con.register("labels", labels[["listing_id", "canonical_room_id"]])
    return run_query(con, "14_blocking_quality")


def main():
    cfg.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    listings = read_table(cfg.LISTINGS_CSV, schema.LISTINGS)
    clean = pd.read_csv(cfg.CLEAN_CSV)

    # 1. One table with the standard value of every raw wording.
    standard_values = standard_value_table(listings)
    summary = wording_summary(standard_values)

    # 2. Candidate pairs, and what the blocking costs.
    con = connect(clean)
    pairs = find_candidate_pairs(con)
    quality = blocking_quality(con, pd.read_csv(cfg.LABELS_CSV))

    # 3. Save.
    standard_values.to_csv(cfg.STANDARD_VALUES_CSV, index=False)
    pairs.to_csv(cfg.PAIRS_CSV, index=False)
    summary.to_csv(cfg.TABLES_DIR / "16_standard_wording.csv", index=False)
    quality.to_csv(cfg.TABLES_DIR / "17_blocking_quality.csv", index=False)
    print(summary.to_string(index=False))
    print(quality.to_string(index=False))


if __name__ == "__main__":
    main()
