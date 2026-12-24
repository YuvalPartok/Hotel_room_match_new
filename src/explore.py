"""Step 2: run every query and check, then save the tables and figures.

Run with:  python -m src.explore
"""

import matplotlib.pyplot as plt

from src import config as cfg
from src import plots
from src.quality_checks import load_database, quality_summary, rating_bias, run_query

QUERIES = [
    "01_missing_values", "02_impossible_values", "03_hotels_per_country",
    "04_rooms_per_hotel", "05_room_types_per_hotel", "06_price_range_per_hotel",
    "07_rating_by_supplier", "08_rating_gap_by_hotel",
]


def main():
    cfg.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    cfg.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    con = load_database()
    tables = {name: run_query(con, name) for name in QUERIES}
    tables["00_quality_summary"] = quality_summary(con)
    tables["09_rating_bias"] = rating_bias(tables["08_rating_gap_by_hotel"])

    figures = {
        "01_missing_values": plots.missing_values(tables["01_missing_values"]),
        "02_impossible_values": plots.impossible_values(tables["02_impossible_values"]),
        "03_hotels_per_country": plots.hotels_per_country(tables["03_hotels_per_country"]),
        "04_rooms_per_hotel": plots.rooms_per_hotel(tables["04_rooms_per_hotel"]),
        "05_room_type_mix": plots.room_type_mix(tables["05_room_types_per_hotel"]),
        "06_price_range_per_hotel": plots.price_ranges(tables["06_price_range_per_hotel"]),
        "07_supplier_rating_bias": plots.supplier_rating_bias(tables["09_rating_bias"]),
    }

    for name, table in tables.items():
        # The list of compared suppliers is only needed in memory.
        table.drop(columns="compared_with", errors="ignore").round(3).to_csv(
            cfg.TABLES_DIR / f"{name}.csv", index=False)
    for name, figure in figures.items():
        figure.savefig(cfg.FIGURES_DIR / f"{name}.png", dpi=150)
        plt.close(figure)

    print(f"Saved {len(tables)} tables and {len(figures)} figures to {cfg.TABLES_DIR.parent}")
    print(tables["00_quality_summary"].to_string(index=False))


if __name__ == "__main__":
    main()
