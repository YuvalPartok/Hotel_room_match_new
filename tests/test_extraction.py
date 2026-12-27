"""Checks for the Step 3 rules, LLM answer handling and validation pipeline."""

import json

import pandas as pd
import pytest

from src import config as cfg
from src import llm, rules, validate
from src.schema import ATTRIBUTES


@pytest.fixture(scope="module")
def rule_values(data):
    table = pd.DataFrame([rules.extract(text) for text in data.listings["description"]])
    return table.assign(listing_id=data.listings["listing_id"])


@pytest.fixture(scope="module")
def comparison(data, rule_values):
    no_llm = pd.DataFrame(columns=["listing_id", *ATTRIBUTES])
    return validate.compare(data.listings, rule_values, no_llm)


# ---------------------------------------------------------------- rules

@pytest.mark.parametrize("text, field, expected", [
    ("28 m2", "room_size", 28), ("28sqm", "room_size", 28), ("30 square meters", "room_size", 30),
    ("301 sqft", "room_size", 27.96), ("301 sq. ft", "room_size", 27.96),
    ("meals not included", "meals", "Room only"), ("no meals", "meals", "Room only"),
    ("breakfast and dinner", "meals", "Half board"), ("full board", "bed_size", None),
    ("cannot be cancelled", "refundable", "Non-refundable"),
    ("NON-REF", "refundable", "Non-refundable"), ("fully refundable", "refundable", "Refundable"),
    ("two queen beds", "num_beds", 2), ("2 TWN", "bed_size", "Twin"), ("K BED", "num_beds", None),
    ("rated 8.4/10", "rating", 8.4), ("STD / 2 BED", "rating", None),
    ("dleuxe room", "room_type", "Deluxe"), ("jr. suite", "room_type", "Junior Suite"),
    ("for leisure and business travellers", "room_type", None),
    ("free wifi, comfy and quiet", "view", None),
])
def test_rules_on_single_texts(text, field, expected):
    assert rules.extract(text)[field] == expected


def test_every_structured_value_can_be_standardized(data):
    """No supplier wording may be silently lost."""
    table = validate.standardize_listings(data.listings)
    for field in ATTRIBUTES:
        assert (table[field].notna() == data.listings[field].notna().to_numpy()).all()


# ---------------------------------------------------------------- LLM answers

def answer(**values):
    return json.dumps({**dict.fromkeys(llm.Answer.model_fields), **values})


def test_llm_answer_is_converted_to_sqm():
    assert llm.parse(answer(size_value=301, size_unit="sqft"))["room_size"] == 27.96
    assert llm.parse(answer(size_value=28, size_unit="sqm"))["room_size"] == 28


def test_invalid_llm_answers_are_rejected():
    assert llm.parse('{"room_type": "Del') is None
    assert llm.parse(answer(room_type="Penthouse")) is None


def test_invented_numbers_are_removed():
    raw, removed = llm.drop_invented_numbers(answer(num_beds=2, rating=8.5), "two beds")
    assert removed == 1
    assert llm.parse(raw)["num_beds"] == 2
    assert llm.parse(raw)["rating"] is None


def test_llm_sample_is_balanced_and_unseen(data):
    sample = llm.choose_sample(data.listings)
    assert len(sample) == cfg.LLM_SAMPLE
    assert sample["supplier"].value_counts().nunique() == 1
    assert not sample["listing_id"].isin(data.listings["listing_id"][:cfg.N_TUNING_LISTINGS]).any()


# ---------------------------------------------------------------- validation

def test_conflicts_are_the_injected_errors(comparison, data):
    """A conflict appears when the text or the field was changed, and only then."""
    conflicts = comparison[comparison["status"] == "conflict"]
    found = set(zip(conflicts["listing_id"], conflicts["field"]))

    def injected(issue_type):
        issues = data.issues[data.issues["issue_type"] == issue_type]
        # A text size above the limit is impossible itself, so it is ignored
        # instead of being reported as a conflict.
        too_large = (issue_type == "contradiction") & (issues["field"] == "room_size") & (
            issues["injected_value"].astype(str).str.fullmatch(r"\d{3,}.*"))
        issues = issues[~too_large]
        return set(zip(issues["listing_id"], issues["field"]))

    placement = data.labels.set_index("listing_id")
    text_wrong = injected("contradiction")
    # A wrong field can only be noticed when the text also gives the value.
    field_wrong = {(listing, field) for listing, field in injected("wrong_value")
                   if placement.at[listing, f"placement_{field}"] == "both"}
    both_wrong = text_wrong & field_wrong  # these may agree by chance
    assert found - both_wrong == (text_wrong | field_wrong) - both_wrong


def test_clean_listings_are_valid(comparison, data):
    clean = validate.build_clean_listings(data.listings, comparison)
    assert len(clean) == len(data.listings)
    assert "canonical_room_id" not in clean
    for column, (low, high) in cfg.VALID_RANGES.items():
        assert clean[column].dropna().between(low, high).all()
    for field, categories in ATTRIBUTES.items():
        if categories:
            assert set(clean[field].dropna()) <= set(categories)


def test_llm_only_fills_what_the_rules_missed(data, rule_values):
    ids = rule_values.loc[rule_values["view"].notna(), "listing_id"].iloc[:1]
    fake = pd.DataFrame({"listing_id": ids, **{f: [None] for f in ATTRIBUTES}})
    fake["view"] = "Sea"
    result = validate.compare(data.listings, rule_values, fake)
    row = result[(result["listing_id"] == ids.iloc[0]) & (result["field"] == "view")].iloc[0]
    assert row["text_source"] == "rules"
