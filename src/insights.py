"""Step 7: turn the matched pairs into rooms and into business numbers.

Run with:  python -m src.insights

Flow:  pair scores -> groups of listings (matched rooms) -> duplicates -> price gaps

The scores come from src.train and cover all hotels. Every hotel is scored by a
model that was trained on other hotels.
"""

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from src import config as cfg
from src import plots
from src.quality_checks import run_query


def group_hotel(ids, pairs, threshold):
    """Group the listings of one hotel. Returns one group number per listing.

    Simply chaining matched pairs is risky: one wrong pair would merge two rooms.
    Average linkage joins two groups only when their listings match on average.
    Pairs that were never scored (blocked, or same supplier) count as 0.
    """
    if len(ids) < 2:
        return np.ones(len(ids), dtype=int)
    position = {listing: i for i, listing in enumerate(ids)}
    distance = np.ones((len(ids), len(ids)))
    np.fill_diagonal(distance, 0)
    a, b = pairs["listing_a"].map(position), pairs["listing_b"].map(position)
    distance[a, b] = distance[b, a] = 1 - pairs["score"]
    return fcluster(linkage(squareform(distance), "average"), 1 - threshold, "distance")


def match_rooms(clean, pairs, threshold):
    """Give every listing the ID of the matched room it belongs to."""
    pairs_by_hotel = dict(list(pairs.groupby("hotel_id")))
    parts = []
    for hotel, group in clean.groupby("hotel_id"):
        ids = group["listing_id"].tolist()
        numbers = group_hotel(ids, pairs_by_hotel.get(hotel, pairs.iloc[:0]), threshold)
        parts.append(pd.DataFrame({
            "listing_id": ids, "matched_room_id": [f"{hotel}-{n:02d}" for n in numbers]}))
    return pd.concat(parts, ignore_index=True)


def cross_supplier_pairs(table, group):
    """All pairs of listings in the same group that come from different suppliers."""
    both = table.merge(table, on=group, suffixes=("_a", "_b"))
    return both[(both["listing_id_a"] < both["listing_id_b"])
                & (both["supplier_a"] != both["supplier_b"])]


def duplicate_summary(clean, matches, labels):
    """What one model found, and how much of it is right."""
    table = clean[["listing_id", "supplier"]].merge(matches, on="listing_id").merge(
        labels[["listing_id", "canonical_room_id"]], on="listing_id")
    size = table["matched_room_id"].value_counts()
    found = cross_supplier_pairs(table, "matched_room_id")
    correct = (found["canonical_room_id_a"] == found["canonical_room_id_b"]).sum()
    return {
        "listings": len(table), "rooms_found": len(size),
        "rooms_with_several_listings": (size > 1).sum(),
        # Listings beyond the first one of each room.
        "duplicate_listings": len(table) - len(size),
        "matched_pairs": len(found), "pairs_correct_pct": 100 * correct / len(found),
        "true_pairs_found_pct":
            100 * correct / len(cross_supplier_pairs(table, "canonical_room_id")),
    }


def price_tables(clean, matches):
    """Price gaps by supplier pair, and the headline value."""
    con = duckdb.connect()
    con.register("matched", clean.merge(matches, on="listing_id"))
    con.register("price_gaps", run_query(con, "15_price_gaps"))
    return run_query(con, "16_supplier_price_gaps"), run_query(con, "17_business_value")


def main():
    clean, labels = pd.read_csv(cfg.CLEAN_CSV), pd.read_csv(cfg.LABELS_CSV)
    scores = pd.read_csv(cfg.SCORES_CSV)
    tuning = pd.read_csv(cfg.TABLES_DIR / "18_model_tuning.csv").set_index("model")
    best = tuning["cv_pr_auc"].idxmax()

    # 1. Rooms and duplicates, for every model.
    matches = {name: match_rooms(clean, scores.rename(columns={name: "score"}), threshold)
               for name, threshold in tuning["threshold"].items()}
    duplicates = pd.DataFrame([{"model": name, **duplicate_summary(clean, found, labels)}
                               for name, found in matches.items()])

    # 2. Prices, for the selected model. The same calculation on the true rooms
    #    shows how much the matching errors change the result.
    supplier_gaps, value = price_tables(clean, matches[best])
    truth = labels.rename(columns={"canonical_room_id": "matched_room_id"})
    _, true_value = price_tables(clean, truth[["listing_id", "matched_room_id"]])
    value = pd.concat([value.assign(rooms_from=best), true_value.assign(rooms_from="Ground truth")])
    value.insert(0, "rooms_from", value.pop("rooms_from"))

    # 3. Save.
    matches[best].to_csv(cfg.MATCHES_CSV, index=False)
    tables = {"24_duplicates_found": duplicates, "25_supplier_price_gaps": supplier_gaps,
              "26_business_value": value}
    for name, table in tables.items():
        table.round(2).to_csv(cfg.TABLES_DIR / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.round(2).to_string(index=False)}")
    figures = {
        "14_wording_normalization": plots.wording(
            pd.read_csv(cfg.TABLES_DIR / "16_standard_wording.csv")),
        "15_price_gaps": plots.price_gaps(supplier_gaps, value.iloc[0]),
    }
    for name, figure in figures.items():
        figure.savefig(cfg.FIGURES_DIR / f"{name}.png", dpi=150)
        plt.close(figure)


if __name__ == "__main__":
    main()
