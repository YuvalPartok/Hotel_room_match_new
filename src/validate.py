"""Step 3: compare structured fields with the text and build the clean dataset.

For every listing and attribute there are up to three values: the supplier's
field, the value found by the rules, and the value found by the LLM.

Decisions:
  - text value: rules first, the LLM only where the rules found nothing
  - field and text agree      -> keep
  - field and text disagree   -> keep the field and flag the conflict
  - field is impossible       -> use the text value, or set to missing
  - field is empty            -> fill from the text
"""

import numpy as np
import pandas as pd

from src import config as cfg
from src.rules import standardize_field
from src.schema import ATTRIBUTES

# Attribute -> name of its limits in config.VALID_RANGES.
RANGE_NAME = {"room_size": "room_size_sqm", "num_beds": "num_beds", "rating": "rating"}


def usual_units(listings):
    """The size unit each supplier normally uses, learned from the listings."""
    return listings.groupby("supplier")["room_size_unit"].agg(lambda unit: unit.mode().iloc[0])


def standardize_listings(listings):
    """Translate all structured fields to standard values, one column each.

    A size without a unit gets the supplier's usual unit, since every supplier
    in the data uses a single one.
    """
    table = pd.DataFrame({"listing_id": listings["listing_id"]})
    for field, categories in ATTRIBUTES.items():
        if categories:
            table[field] = listings[field].map(
                lambda value, f=field: standardize_field(f, value), na_action="ignore")
        else:
            table[field] = listings[field].astype(float)
    units = listings["room_size_unit"].fillna(listings["supplier"].map(usual_units(listings)))
    table["room_size"] = (table["room_size"] * units.map(cfg.UNIT_TO_SQM)).round(1)
    return table


def in_range(field, values):
    """True where a value is allowed. Text attributes have no limits."""
    if field not in RANGE_NAME:
        return pd.Series(True, index=values.index)
    low, high = cfg.VALID_RANGES[RANGE_NAME[field]]
    return values.astype(float).between(low, high)


def same_value(field, left, right):
    """True where both values exist and mean the same thing."""
    both = left.notna() & right.notna()
    if ATTRIBUTES[field]:
        return both & (left == right)
    left, right = left.astype(float), right.astype(float)
    if field == "room_size":  # suppliers round sizes, so compare relatively
        return both & ((left - right).abs() <= cfg.SIZE_TOLERANCE * right)
    tolerance = cfg.RATING_TOLERANCE if field == "rating" else 0
    return both & ((left - right).abs() <= tolerance + 1e-9)


def compare(listings, rules, llm):
    """Compare field and text. Returns one row per listing and attribute."""
    fields = standardize_listings(listings).set_index("listing_id")
    rules = rules.set_index("listing_id").reindex(fields.index)
    llm = llm.set_index("listing_id").reindex(fields.index)  # empty where the LLM did not run

    parts = []
    for name in ATTRIBUTES:
        field_value, rule_value, llm_value = fields[name], rules[name], llm[name]
        text_value = rule_value.where(rule_value.notna(), llm_value)
        text_value = text_value.where(in_range(name, text_value))

        has_field, has_text = field_value.notna(), text_value.notna()
        impossible = has_field & ~in_range(name, field_value)
        agree = same_value(name, field_value, text_value)
        status = np.select(
            [impossible & has_text, impossible, has_field & has_text & agree,
             has_field & has_text, has_field, has_text],
            ["impossible, replaced", "impossible, removed", "agree",
             "conflict", "field only", "filled from text"],
            default="missing",
        )
        keep_field = has_field & ~impossible
        parts.append(pd.DataFrame({
            "listing_id": fields.index, "supplier": listings["supplier"].to_numpy(),
            "field": name, "field_value": field_value.to_numpy(),
            "rule_value": rule_value.to_numpy(), "llm_value": llm_value.to_numpy(),
            "text_source": np.select([rule_value.notna(), has_text], ["rules", "llm"], ""),
            "status": status,
            "final_value": field_value.where(keep_field, text_value).to_numpy(),
        }))
    # Numbers and words share columns here, so everything is stored as objects.
    return pd.concat([part.astype(object) for part in parts], ignore_index=True)


def build_clean_listings(listings, comparison):
    """One row per listing with standard values, USD prices and conflict flags."""
    clean = listings[["listing_id", "supplier", "hotel_id", "hotel_name", "city", "country"]]
    final = comparison.pivot(index="listing_id", columns="field", values="final_value")
    final = final[list(ATTRIBUTES)].rename(columns={"room_size": "room_size_sqm"})
    for name in ("room_size_sqm", "num_beds", "rating"):
        final[name] = final[name].astype(float)
    final["num_beds"] = final["num_beds"].astype("Int64")

    conflicts = comparison[comparison["status"] == "conflict"]
    names = conflicts.groupby("listing_id")["field"].agg(", ".join).rename("conflict_fields")
    clean = clean.merge(final, on="listing_id").merge(names, on="listing_id", how="left")

    price = (listings["price"] * listings["currency"].map(cfg.USD_PER_UNIT)).round(2)
    clean["price_usd"] = price.where(price.between(*cfg.VALID_RANGES["price_usd"])).to_numpy()
    clean["description"] = listings["description"].to_numpy()
    return clean


def score(predicted, truth):
    """Compare extracted values with what the texts really say.

    Both tables have one column per attribute and the same row order.
      precision: of the values extracted, how many are right
      recall:    of the values in the text, how many were extracted correctly
    """
    rows = []
    for name in ATTRIBUTES:
        found, said = predicted[name].reset_index(drop=True), truth[name].reset_index(drop=True)
        correct = same_value(name, found, said)
        rows.append({
            "field": name, "in_text": said.notna().sum(), "extracted": found.notna().sum(),
            "correct": correct.sum(),
            "wrong": (found.notna() & said.notna() & ~correct).sum(),
            "invented": (found.notna() & said.isna()).sum(),
            "missed": (found.isna() & said.notna()).sum(),
        })
    table = pd.DataFrame(rows)
    table["precision"] = (table["correct"] / table["extracted"]).round(3)
    table["recall"] = (table["correct"] / table["in_text"]).round(3)
    return table
