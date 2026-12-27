"""Step 5: describe each candidate pair with numbers a model can learn from.

  *_agree  1 = same value, 0 = different value, missing = unknown on one side
  *_diff   0 = identical, larger = further apart, missing = unknown on one side

"Unknown" is kept apart from "different": a supplier who does not mention the
view has not contradicted anybody. No ID and no ground truth is used here.
"""

import numpy as np
import pandas as pd

from src import config as cfg

# Feature -> (meaning, relative weight).
FEATURES = {
    "room_type_agree": ("Same room type", 1.0),
    "bed_type_agree": ("Same bed size (twin, double, queen, king)", 1.0),
    "view_agree": ("Same view", 1.0),
    "bed_count_diff": ("Difference in number of beds", 1.0),
    "room_size_diff": ("Size difference, as a share of the larger room", 1.0),
    "price_diff": ("USD price difference, as a share of the higher price", 1.0),
    "rating_diff": ("Rating difference, after removing supplier bias", 1.0),
    "breakfast_agree": ("Both include breakfast, or both do not", cfg.OFFER_WEIGHT),
    "refund_agree": ("Same refund rule", cfg.OFFER_WEIGHT),
}


def supplier_rating_bias(clean):
    """Points each supplier adds to ratings, compared with others in the same hotel.

    Uses only the public listings. Suppliers do not sell the same hotels, so
    hotel level and supplier bias are estimated in turns until both settle.
    """
    rated = clean.dropna(subset=["rating"])
    bias = pd.Series(0.0, index=clean["supplier"].unique())
    for _ in range(50):
        without_bias = rated["rating"] - rated["supplier"].map(bias)
        hotel_level = without_bias.groupby(rated["hotel_id"]).mean()
        gap = rated["rating"] - rated["hotel_id"].map(hotel_level)
        bias = gap.groupby(rated["supplier"]).mean()
        bias -= bias.mean()  # only differences between suppliers matter
    return bias


def agreement(left, right):
    """1 where equal, 0 where different, missing where either side is missing."""
    known = left.notna() & right.notna()
    return (left == right).astype(float).where(known)


def relative_difference(left, right):
    """Difference as a share of the larger value."""
    return (left - right).abs() / np.maximum(left, right)


def build_features(pairs, clean):
    """One row per candidate pair, one column per feature."""
    table = clean.assign(
        fair_rating=clean["rating"] - clean["supplier"].map(supplier_rating_bias(clean)),
        # Every meal plan except "Room only" includes breakfast.
        breakfast=clean["meals"].ne("Room only").astype(float).where(clean["meals"].notna()),
    ).set_index("listing_id")
    a = table.loc[pairs["listing_a"]].reset_index(drop=True)
    b = table.loc[pairs["listing_b"]].reset_index(drop=True)

    return pd.DataFrame({
        "room_type_agree": agreement(a["room_type"], b["room_type"]),
        "bed_type_agree": agreement(a["bed_size"], b["bed_size"]),
        "view_agree": agreement(a["view"], b["view"]),
        "bed_count_diff": (a["num_beds"] - b["num_beds"]).abs().astype(float),
        "room_size_diff": relative_difference(a["room_size_sqm"], b["room_size_sqm"]),
        "price_diff": relative_difference(a["price_usd"], b["price_usd"]),
        "rating_diff": (a["fair_rating"] - b["fair_rating"]).abs(),
        "breakfast_agree": agreement(a["breakfast"], b["breakfast"]),
        "refund_agree": agreement(a["refundable"], b["refundable"]),
    })[list(FEATURES)]


def pair_labels(pairs, labels):
    """Ground truth: 1 where both listings describe the same canonical room."""
    room = labels.set_index("listing_id")["canonical_room_id"]
    same = pairs["listing_a"].map(room).to_numpy() == pairs["listing_b"].map(room).to_numpy()
    return pd.Series(same.astype(int), name="is_match")
