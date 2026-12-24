"""Step 2: load the data into DuckDB and run the quality checks.

The rules themselves live in sql/00_views.sql and the limits in config.py, so
each rule is defined exactly once.
"""

import duckdb
import numpy as np
import pandas as pd

from src import config as cfg
from src import schema


def read_table(path, columns):
    """Read a CSV using the declared schema instead of guessing the types."""
    # Only an empty cell means "missing"; text is otherwise kept as written.
    table = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    if list(table.columns) != list(columns):
        raise ValueError(f"{path.name} does not match the declared schema")
    for name, (sql_type, _) in columns.items():
        if sql_type == "DOUBLE":
            table[name] = table[name].astype(float)
        elif sql_type == "INTEGER":
            table[name] = pd.to_numeric(table[name]).astype("Int64")
    return table


def create_table(con, name, table, columns):
    """Copy a DataFrame into DuckDB with explicit column types."""
    con.register("incoming", table)
    select = ", ".join(f'CAST("{c}" AS {t}) AS "{c}"' for c, (t, _) in columns.items())
    con.execute(f"CREATE TABLE {name} AS SELECT {select} FROM incoming")
    con.unregister("incoming")


def connect(listings, rooms):
    """Create an in-memory database with the data, the settings and the views."""
    con = duckdb.connect()
    create_table(con, "listings", listings, schema.LISTINGS)
    create_table(con, "canonical_rooms", rooms, schema.CANONICAL_ROOMS)

    # Settings become small tables, so the SQL contains no hard-coded limits.
    con.execute("CREATE TABLE unit_factors (unit VARCHAR, to_sqm DOUBLE)")
    con.executemany("INSERT INTO unit_factors VALUES (?, ?)", list(cfg.UNIT_TO_SQM.items()))
    con.execute("CREATE TABLE currency_rates (currency VARCHAR, usd_per_unit DOUBLE)")
    con.executemany("INSERT INTO currency_rates VALUES (?, ?)", list(cfg.USD_PER_UNIT.items()))
    con.execute("CREATE TABLE valid_ranges (field VARCHAR, min_value DOUBLE, max_value DOUBLE)")
    con.executemany("INSERT INTO valid_ranges VALUES (?, ?, ?)",
                    [(field, *limits) for field, limits in cfg.VALID_RANGES.items()])

    con.execute((cfg.SQL_DIR / "00_views.sql").read_text())
    return con


def load_database():
    """Connect using the CSV files created in Step 1."""
    return connect(read_table(cfg.LISTINGS_CSV, schema.LISTINGS),
                   read_table(cfg.CANONICAL_CSV, schema.CANONICAL_ROOMS))


def run_query(con, name):
    """Run sql/<name>.sql and return a DataFrame."""
    return con.execute((cfg.SQL_DIR / f"{name}.sql").read_text()).df()


def quality_summary(con):
    """Headline data quality numbers, one row per check."""
    return con.execute("""
        SELECT 'Listings' AS check_name, COUNT(*) AS listings FROM listings
        UNION ALL
        SELECT 'With at least one missing attribute', COUNT(*) FROM listings
        WHERE room_type IS NULL OR room_size IS NULL OR num_beds IS NULL OR bed_size IS NULL
           OR "view" IS NULL OR meals IS NULL OR refundable IS NULL OR rating IS NULL
           OR price IS NULL
        UNION ALL
        SELECT 'With at least one impossible value', COUNT(DISTINCT listing_id)
        FROM impossible_values
        UNION ALL
        SELECT 'Size given without a unit', COUNT(*) FROM listings_std WHERE size_unit_unknown
    """).df()


def rating_bias(gaps, n_boot=2000, seed=cfg.SEED):
    """Average rating gap per supplier with a bootstrap 95% confidence interval.

    `gaps` is the result of 08_rating_gap_by_hotel. Whole hotels are resampled,
    because ratings within one hotel are not independent.

    The gap is RELATIVE to the other suppliers, some of which are biased too.
    `expected_gap` therefore converts the configured bias to the same basis.
    """
    rng = np.random.default_rng(seed)
    configured = {name: profile["rating_bias"] for name, profile in cfg.SUPPLIERS.items()}
    gaps = gaps.assign(expected=[
        configured[row.supplier] - np.mean([configured[s] for s in row.compared_with])
        for row in gaps.itertuples()
    ])

    wide = gaps.pivot(index="hotel_id", columns="supplier", values="gap")
    samples = rng.integers(0, len(wide), size=(n_boot, len(wide)))
    boot = np.nanmean(wide.to_numpy()[samples], axis=1)  # n_boot x suppliers
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)

    return pd.DataFrame({
        "supplier": wide.columns,
        "hotels": wide.notna().sum().to_numpy(),
        "rating_gap": wide.mean().to_numpy(),
        "ci_low": low,
        "ci_high": high,
        "configured_bias": [configured[s] for s in wide.columns],
        "expected_gap": gaps.groupby("supplier")["expected"].mean()[wide.columns].to_numpy(),
    }).round(3).sort_values("rating_gap", ascending=False, ignore_index=True)
