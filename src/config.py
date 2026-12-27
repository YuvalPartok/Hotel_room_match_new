"""Project settings: everything that can be tuned lives here.

The data is semi-synthetic, so these numbers are the "truth" the analysis is
expected to rediscover (for example the supplier rating bias).
"""

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
SQL_DIR = ROOT / "sql"
FIGURES_DIR = ROOT / "output" / "figures"
TABLES_DIR = ROOT / "output" / "tables"

LISTINGS_CSV = ROOT / "data" / "raw" / "listings.csv"
# Ground truth is kept in its own folder: it must never be used as a feature.
TRUTH_DIR = ROOT / "data" / "ground_truth"
CANONICAL_CSV = TRUTH_DIR / "canonical_rooms.csv"
LABELS_CSV = TRUTH_DIR / "listing_labels.csv"
ISSUES_CSV = TRUTH_DIR / "injected_issues.csv"

# Step 3 outputs: extracted attributes and the cleaned listings.
PROCESSED_DIR = ROOT / "data" / "processed"
RULES_CSV = PROCESSED_DIR / "extracted_rules.csv"
LLM_CSV = PROCESSED_DIR / "extracted_llm.csv"
LLM_CACHE = PROCESSED_DIR / "llm_cache.jsonl"  # lets a stopped run resume
COMPARISON_CSV = PROCESSED_DIR / "field_text_comparison.csv"
CLEAN_CSV = PROCESSED_DIR / "listings_clean.csv"

# Steps 4-7 outputs: standard wording, candidate pairs, features, predictions, rooms.
STANDARD_VALUES_CSV = PROCESSED_DIR / "standard_values.csv"
PAIRS_CSV = PROCESSED_DIR / "candidate_pairs.csv"
FEATURES_CSV = PROCESSED_DIR / "pair_features.csv"
PREDICTIONS_CSV = PROCESSED_DIR / "test_predictions.csv"
SCORES_CSV = PROCESSED_DIR / "pair_scores.csv"
MATCHES_CSV = PROCESSED_DIR / "matched_rooms.csv"
MODELS_FILE = ROOT / "models" / "matchers.joblib"  # rebuilt by src.train, not in git

# Hand-written descriptions with wording that never appears in the dataset.
UNSEEN_CSV = ROOT / "data" / "evaluation" / "unseen_wording.csv"

# --------------------------------------------------------------------------
# Dataset size
# --------------------------------------------------------------------------
SEED = 42
N_HOTELS = 80
ROOMS_PER_HOTEL = (8, 17)  # inclusive range, gives about 1,000 rooms
# Probability that a room is sold by this many suppliers.
SUPPLIERS_PER_ROOM = {2: 0.12, 3: 0.28, 4: 0.30, 5: 0.30}
DUPLICATE_RATE = 0.04  # a supplier lists the same room twice

# --------------------------------------------------------------------------
# Units and currencies
# --------------------------------------------------------------------------
SQFT_PER_SQM = 10.7639
# Raw unit label -> multiplier that converts the value to square meters.
UNIT_TO_SQM = {
    "sqm": 1.0,
    "m2": 1.0,
    "sqft": 1 / SQFT_PER_SQM,
    "sq ft": 1 / SQFT_PER_SQM,
}
# Fixed, illustrative rates (US dollars per 1 unit), not live market rates.
USD_PER_UNIT = {"USD": 1.0, "EUR": 1.08, "GBP": 1.27, "ILS": 0.27}

# --------------------------------------------------------------------------
# Valid ranges used by the quality checks (inclusive)
# --------------------------------------------------------------------------
VALID_RANGES = {
    "room_size_sqm": (5, 100),
    "num_beds": (1, 10),
    "rating": (0, 10),
    "price_usd": (1, 10_000),
}

# --------------------------------------------------------------------------
# Suppliers (all fictional)
#   style         wording used, see vocabulary.py
#   gap           >1 means more structured fields are left empty
#   star_weight   how strongly the supplier focuses on luxury hotels. This makes
#                 raw average ratings misleading, as they are in real life.
# --------------------------------------------------------------------------
SUPPLIERS = {
    "NorthBeds": dict(style="full", unit="sqm", currency="EUR",
                      rating_bias=0.0, markup=1.00, gap=0.7, star_weight=0.0),
    "Staylio": dict(style="abbr", unit="sqft", currency="USD",
                    rating_bias=0.5, markup=1.04, gap=1.0, star_weight=-0.5),
    "RoomQuill": dict(style="casual", unit="sq ft", currency="GBP",
                      rating_bias=0.0, markup=1.02, gap=1.5, star_weight=0.0),
    "Tripvane": dict(style="casual", unit="m2", currency="ILS",
                     rating_bias=-0.4, markup=0.96, gap=1.1, star_weight=0.5),
    "Lodgemark": dict(style="abbr", unit="sqm", currency="USD",
                      rating_bias=0.0, markup=0.98, gap=0.9, star_weight=0.0),
}

# --------------------------------------------------------------------------
# Where a value appears: (field and description, field only,
#                         description only, neither)
# --------------------------------------------------------------------------
PLACEMENTS = ("both", "field_only", "description_only", "neither")
FIELD_PLACEMENT = {
    "room_type": (0.60, 0.33, 0.05, 0.02),
    "room_size": (0.40, 0.30, 0.18, 0.12),
    "num_beds": (0.50, 0.28, 0.15, 0.07),
    "bed_size": (0.50, 0.22, 0.18, 0.10),
    "view": (0.35, 0.22, 0.25, 0.18),
    "meals": (0.42, 0.30, 0.18, 0.10),
    "refundable": (0.38, 0.35, 0.17, 0.10),
    "rating": (0.20, 0.55, 0.10, 0.15),
}

# --------------------------------------------------------------------------
# Noise rates
# --------------------------------------------------------------------------
PRICE_MISSING_RATE = 0.03
UNIT_MISSING_RATE = 0.05        # size is given, its unit is not
CONTRADICTION_RATE = 0.04       # description disagrees with the field
WRONG_VALUE_RATE = 0.03         # per room attribute: plausible, but not true
IMPOSSIBLE_RATE = 0.012         # per numeric field that has a value
OFFER_DEVIATION_RATE = 0.12     # supplier sells another meal plan / refund rule
WORD_TYPO_RATE = 0.015
SIZE_JITTER = 0.02              # suppliers measure rooms slightly differently
RATING_NOISE = 0.25
PRICE_NOISE = 0.05

# --------------------------------------------------------------------------
# Step 3: extracting attributes from descriptions
# --------------------------------------------------------------------------
LLM_MODEL = "qwen3.5:4b-q4_K_M"  # 4 billion parameters, 4-bit, about 3.3 GB
LLM_WORKERS = 8                  # parallel requests; start Ollama with OLLAMA_NUM_PARALLEL=8
LLM_CHUNK = 100                  # listings per saved chunk
LLM_SAMPLE = 400                 # listings the LLM reads, split evenly by supplier
# The prompt was tuned on the first listings, so they are left out of the sample.
N_TUNING_LISTINGS = 100

# Two values count as equal within these limits. Suppliers round sizes.
SIZE_TOLERANCE = 0.05     # relative
RATING_TOLERANCE = 0.05   # points

# --------------------------------------------------------------------------
# Step 4: blocking
# --------------------------------------------------------------------------
# Two sizes are "very similar" within this relative difference (same as Step 3).
BLOCKING_SIZE_TOLERANCE = SIZE_TOLERANCE

# --------------------------------------------------------------------------
# Steps 5-6: features, models and evaluation
# --------------------------------------------------------------------------
TEST_SHARE = 0.25     # share of hotels kept aside for the final test
CV_FOLDS = 5          # folds of whole hotels, inside the training part
N_JOBS = 4            # parallel workers, leaves the laptop usable

# Meal plan and refund rule belong to the offer, not to the room: suppliers may
# differ on them and still sell the same room. They get this relative weight.
OFFER_WEIGHT = 0.3
