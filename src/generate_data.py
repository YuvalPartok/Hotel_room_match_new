"""Step 1: generate the semi-synthetic hotel room dataset.

Run with:  python -m src.generate_data

Flow:  hotels -> canonical rooms -> supplier listings -> shuffle -> save
"""

import numpy as np
import pandas as pd

from src import config as cfg
from src import schema
from src.vocabulary import FILLER, VOCABULARY

# --------------------------------------------------------------------------
# Building blocks for realistic hotels and rooms
# --------------------------------------------------------------------------

# country -> (relative weight, cities as (name, by the sea?, mountains nearby?))
LOCATIONS = {
    "Spain": (14, [("Barcelona", True, False), ("Madrid", False, False), ("Malaga", True, True)]),
    "Italy": (13, [("Rome", False, False), ("Naples", True, True), ("Milan", False, False)]),
    "Israel": (11, [("Tel Aviv", True, False), ("Jerusalem", False, True), ("Eilat", True, True)]),
    "France": (11, [("Paris", False, False), ("Nice", True, True)]),
    "Greece": (9, [("Athens", False, True), ("Heraklion", True, True)]),
    "United Kingdom": (8, [("London", False, False), ("Brighton", True, False)]),
    "Portugal": (7, [("Lisbon", True, False), ("Porto", True, False)]),
    "Germany": (6, [("Berlin", False, False), ("Munich", False, True)]),
    "Austria": (5, [("Vienna", False, False), ("Innsbruck", False, True)]),
    "Netherlands": (4, [("Amsterdam", False, False)]),
}

# Invented words, so that no real hotel is described.
NAME_FIRST = ["Velorin", "Ambrelle", "Corvane", "Lumeska", "Ostrava Lane", "Peridale",
              "Quillhaven", "Solmira", "Tavenor", "Wrenfield", "Zephyrine", "Marrowby"]
NAME_LAST = ["Hotel", "Suites", "House", "Residence", "Grand Hotel", "Boutique Hotel", "Inn"]

# type -> weight, size range (sqm), price multiplier, bed options (count, size)
ROOM_TYPES = {
    "Standard": (24, (16, 27), 1.00, [(1, "Double"), (2, "Twin"), (1, "Queen")]),
    "Superior": (18, (20, 32), 1.20, [(1, "Queen"), (2, "Twin"), (1, "King")]),
    "Deluxe": (18, (25, 38), 1.45, [(1, "King"), (1, "Queen"), (2, "Queen")]),
    "Executive": (10, (28, 42), 1.70, [(1, "King"), (2, "Double")]),
    "Family": (10, (30, 50), 1.60, [(2, "Queen"), (3, "Twin"), (4, "Twin"), (2, "Double")]),
    "Studio": (8, (25, 40), 1.35, [(1, "Queen"), (1, "Double"), (2, "Twin")]),
    "Junior Suite": (7, (35, 52), 2.00, [(1, "King"), (2, "Queen")]),
    "Suite": (5, (48, 85), 2.80, [(1, "King"), (2, "King"), (3, "Queen")]),
}

STAR_PRICE = {3: 85, 4: 140, 5: 260}       # base nightly price, USD
STAR_RATING = {3: 7.2, 4: 8.0, 5: 8.7}     # average guest rating
VIEW_PRICE = {"Sea": 1.20, "Mountain": 1.08, "Pool": 1.07}
MEAL_PRICE = {"Room only": 1.00, "Breakfast": 1.10, "Half board": 1.25,
              "Full board": 1.38, "All inclusive": 1.55}
MEAL_WEIGHTS = [0.35, 0.40, 0.12, 0.05, 0.08]
REFUND_PRICE = {"Refundable": 1.10, "Non-refundable": 1.00}

# Two otherwise identical rooms in a hotel must differ by at least this size,
# or nobody could tell which one a listing refers to.
MIN_SIZE_GAP_SQM = 6

# Attributes of the room itself. Suppliers sometimes get them wrong in the field.
ROOM_ATTRIBUTES = ("room_type", "room_size", "num_beds", "bed_size", "view")

NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four"}


def pick(rng, options, weights=None):
    """Choose one element; unlike rng.choice it keeps the Python type."""
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        weights = weights / weights.sum()
    return options[rng.choice(len(options), p=weights)]


def pick_other(rng, options, current):
    """Choose any option except the current one."""
    return pick(rng, [option for option in options if option != current])


# --------------------------------------------------------------------------
# Canonical rooms
# --------------------------------------------------------------------------

def make_hotels(rng):
    """Create fictional hotels in real cities."""
    countries = list(LOCATIONS)
    weights = [LOCATIONS[c][0] for c in countries]
    names = [f"{first} {last}" for first in NAME_FIRST for last in NAME_LAST]
    names = [names[i] for i in rng.permutation(len(names))[:cfg.N_HOTELS]]

    hotels = []
    for i, name in enumerate(names):
        # The first hotels cover every country once; the rest are random.
        country = countries[i] if i < len(countries) else pick(rng, countries, weights)
        city, seaside, mountains = pick(rng, LOCATIONS[country][1])
        stars = pick(rng, [3, 4, 5], [0.35, 0.42, 0.23])
        views = ["City", "Garden", "Pool", "Courtyard"]
        views += ["Sea"] if seaside else []
        views += ["Mountain"] if mountains else []
        hotels.append({
            "hotel_id": f"H{i + 1:03d}", "hotel_name": name, "city": city,
            "country": country, "stars": stars, "views": views,
            "rating": rng.normal(STAR_RATING[stars], 0.35),
            "price": STAR_PRICE[stars] * rng.lognormal(0, 0.18),
        })
    return hotels


def is_distinguishable(room, existing_rooms):
    """True if the room differs clearly from every other room in the hotel."""
    keys = ("room_type", "num_beds", "bed_size", "view")
    return not any(
        all(room[k] == other[k] for k in keys)
        and abs(room["room_size_sqm"] - other["room_size_sqm"]) < MIN_SIZE_GAP_SQM
        for other in existing_rooms
    )


def make_room(rng, hotel):
    """Draw one room whose attributes fit its type and its hotel."""
    room_type = pick(rng, list(ROOM_TYPES), [v[0] for v in ROOM_TYPES.values()])
    _, (low, high), type_price, bed_options = ROOM_TYPES[room_type]
    size = round(rng.uniform(low, high), 1)
    num_beds, bed_size = pick(rng, bed_options)
    view = pick(rng, hotel["views"])
    # Larger rooms of the same type cost somewhat more.
    size_factor = 1 + 0.3 * (size - (low + high) / 2) / (high - low)
    price = hotel["price"] * type_price * size_factor * VIEW_PRICE.get(view, 1.0)
    return {
        "room_type": room_type, "room_size_sqm": size, "num_beds": num_beds,
        "bed_size": bed_size, "view": view,
        "meals": pick(rng, list(MEAL_PRICE), MEAL_WEIGHTS),
        "refundable": pick(rng, list(REFUND_PRICE), [0.6, 0.4]),
        "rating": round(float(np.clip(hotel["rating"] + rng.normal(0, 0.15), 1, 9.8)), 1),
        "base_price_usd": round(price, 2),
    }


def make_canonical_rooms(rng, hotels):
    """Create the true rooms of every hotel."""
    rooms = []
    for hotel in hotels:
        hotel_info = {k: hotel[k] for k in ("hotel_id", "hotel_name", "city", "country", "stars")}
        target = rng.integers(cfg.ROOMS_PER_HOTEL[0], cfg.ROOMS_PER_HOTEL[1] + 1)
        hotel_rooms = []
        while len(hotel_rooms) < target:
            room = make_room(rng, hotel)
            if is_distinguishable(room, hotel_rooms):
                hotel_rooms.append(room)
        rooms += [{**hotel_info, **room} for room in hotel_rooms]

    table = pd.DataFrame(rooms)
    table.insert(0, "canonical_room_id", [f"R{i + 1:04d}" for i in range(len(table))])
    return table[list(schema.CANONICAL_ROOMS)]


# --------------------------------------------------------------------------
# Supplier listings: noise helpers
# --------------------------------------------------------------------------

def add_typos(rng, text):
    """Swap two neighbouring letters in a few longer words."""
    words = text.split(" ")
    for i, word in enumerate(words):
        if len(word) >= 5 and word.isalpha() and rng.random() < cfg.WORD_TYPO_RATE:
            j = rng.integers(1, len(word) - 2)
            words[i] = word[:j] + word[j + 1] + word[j] + word[j + 2:]
    return " ".join(words)


def draw_placement(rng, field, gap):
    """Decide where a value appears. A larger gap empties more fields."""
    both, field_only, description_only, neither = cfg.FIELD_PLACEMENT[field]
    weights = [both, field_only, description_only * gap, neither * gap]
    return pick(rng, cfg.PLACEMENTS, weights)


def contradicting_value(rng, field, value):
    """Return a plausible but different value for the description."""
    if field == "room_size":
        return value * pick(rng, [0.65, 0.75, 1.3, 1.45])
    if field == "num_beds":
        return pick_other(rng, [1, 2, 3], value)
    if field == "rating":
        # Step towards the middle of the scale, so it stays within 0-10.
        step = pick(rng, [1.0, 1.5, 2.0])
        return round(value - step if value > 5 else value + step, 1)
    return pick_other(rng, list(VOCABULARY[field]), value)


def add_wrong_values(rng, listing, room, style, issues):
    """Replace some structured values by plausible but false ones.

    Unlike an impossible value, nothing in the field itself gives the error away.
    """
    already_changed = {field for issue, field, *_ in issues if issue == "impossible_value"}
    for field in ROOM_ATTRIBUTES:
        if field not in listing or field in already_changed:
            continue
        if rng.random() >= cfg.WRONG_VALUE_RATE:
            continue
        true_value = room["room_size_sqm"] if field == "room_size" else room[field]
        wrong = contradicting_value(rng, field, true_value)
        while field == "room_size" and wrong > cfg.VALID_RANGES["room_size_sqm"][1]:
            wrong = contradicting_value(rng, field, true_value)  # must stay plausible
        if field in VOCABULARY:
            listing[field] = pick(rng, VOCABULARY[field][wrong][style])
        elif field == "room_size":  # scale the listed number, whatever its unit
            listing[field] = round(listing[field] * wrong / true_value, 1)
        else:
            listing[field] = wrong
        issues.append(("wrong_value", field, true_value, wrong))


def impossible_value(rng, field):
    """Return a value outside the valid range (sizes are in sqm)."""
    if field == "room_size":
        return float(rng.uniform(150, 900)) if rng.random() < 0.8 else float(rng.uniform(0.5, 3))
    if field == "num_beds":
        return pick(rng, [0, 11, 12, 20, 22, 99])
    if field == "rating":
        return pick(rng, [-1.0, 11.0, 45.0, 87.0, 92.0])
    return pick(rng, [0.0, -1.0, -50.0, -120.0])  # price


# --------------------------------------------------------------------------
# Supplier listings: text
# --------------------------------------------------------------------------

def bed_phrase(rng, count, bed_word, style):
    """Describe beds when the count, the size, or both are known."""
    if count is None:
        return f"{bed_word} bed" if style != "abbr" else f"{bed_word} BED"
    if style == "abbr":
        return f"{count} {bed_word}" if bed_word else f"{count} BED"
    number = NUMBER_WORDS[count] if style == "casual" and rng.random() < 0.5 else str(count)
    noun = "bed" if count == 1 else "beds"
    return " ".join(part for part in (number, bed_word and bed_word.lower(), noun) if part)


def write_description(rng, values, style, unit):
    """Turn the attributes that belong in the text into a noisy description."""
    parts = []
    word = {f: pick(rng, VOCABULARY[f][v][style]) for f, v in values.items() if f in VOCABULARY}

    if "room_size" in values:
        size = values["room_size"] / cfg.UNIT_TO_SQM[unit]
        parts.append(f"{size:.0f}{pick(rng, [' ', ''])}{unit}")
    if "num_beds" in values or "bed_size" in values:
        parts.append(bed_phrase(rng, values.get("num_beds"), word.get("bed_size"), style))
    parts += [word[f] for f in ("view", "meals", "refundable") if f in word]
    if "rating" in values:
        parts.append(f"{values['rating']:.1f}/10" if style == "abbr"
                     else f"rated {values['rating']:.1f}/10")

    parts = [parts[i] for i in rng.permutation(len(parts))]
    filler = [FILLER[style][i] for i in rng.permutation(len(FILLER[style]))[:rng.integers(1, 3)]]

    room_name = [word["room_type"]] if "room_type" in word else []
    if style == "abbr":
        text = " / ".join(room_name + parts + filler)
    elif style == "casual":
        text = ", ".join(room_name + parts + filler).lower()
    else:
        opening = [name + "." for name in room_name]
        details = [", ".join(parts)[0].upper() + ", ".join(parts)[1:] + "."] if parts else []
        text = " ".join(opening + details + filler)
    return add_typos(rng, text)


# --------------------------------------------------------------------------
# Supplier listings: assembly
# --------------------------------------------------------------------------

def make_listing(rng, error_rng, room, supplier):
    """Create one supplier version of a room.

    Returns the public listing, its private label, and the injected issues.
    """
    profile = cfg.SUPPLIERS[supplier]
    style, unit = profile["style"], profile["unit"]
    issues = []

    # 1. What this supplier believes is true about the room. Meal plan and refund
    #    rule belong to the offer, so suppliers may legitimately differ on them.
    truth = {
        "room_type": room["room_type"],
        "room_size": room["room_size_sqm"] * (1 + rng.uniform(-cfg.SIZE_JITTER, cfg.SIZE_JITTER)),
        "num_beds": room["num_beds"], "bed_size": room["bed_size"], "view": room["view"],
        "meals": room["meals"], "refundable": room["refundable"],
        "rating": round(float(np.clip(
            room["rating"] + profile["rating_bias"] + rng.normal(0, cfg.RATING_NOISE), 0, 10)), 1),
    }
    for field in ("meals", "refundable"):
        if rng.random() < cfg.OFFER_DEVIATION_RATE:
            truth[field] = pick_other(rng, list(VOCABULARY[field]), truth[field])

    # 2. Decide where each value appears, and distort some of them.
    placement = {f: draw_placement(rng, f, profile["gap"]) for f in truth}
    in_field = {f: v for f, v in truth.items() if placement[f] in ("both", "field_only")}
    in_text = {f: v for f, v in truth.items() if placement[f] in ("both", "description_only")}

    price_usd = (room["base_price_usd"] * MEAL_PRICE[truth["meals"]]
                 * REFUND_PRICE[truth["refundable"]] * profile["markup"]
                 * rng.lognormal(0, cfg.PRICE_NOISE))
    if rng.random() >= cfg.PRICE_MISSING_RATE:
        in_field["price"] = price_usd

    for field in list(in_field):
        numeric = field in ("room_size", "num_beds", "rating", "price")
        if numeric and rng.random() < cfg.IMPOSSIBLE_RATE:
            true_value = in_field[field]
            in_field[field] = impossible_value(rng, field)
            issues.append(("impossible_value", field, true_value, in_field[field]))
        elif field in in_text and rng.random() < cfg.CONTRADICTION_RATE:
            in_text[field] = contradicting_value(rng, field, truth[field])
            issues.append(("contradiction", field, truth[field], in_text[field]))

    # 3. Express the values the way this supplier does.
    listing = {k: room[k] for k in ("hotel_id", "hotel_name", "city", "country")}
    listing.update(supplier=supplier, currency=profile["currency"])
    for field, value in in_field.items():
        if field in VOCABULARY:
            listing[field] = add_typos(rng, pick(rng, VOCABULARY[field][value][style]))
        elif field == "room_size":
            listing[field] = round(value / cfg.UNIT_TO_SQM[unit], 1)
            if rng.random() >= cfg.UNIT_MISSING_RATE:
                listing["room_size_unit"] = unit
        elif field == "price":
            listing[field] = round(value / cfg.USD_PER_UNIT[profile["currency"]], 2)
        else:
            listing[field] = value
    listing["description"] = write_description(rng, in_text, style, unit)
    add_wrong_values(error_rng, listing, room, style, issues)

    label = {
        "canonical_room_id": room["canonical_room_id"],
        "offer_meals": truth["meals"], "offer_refundable": truth["refundable"],
        **{f"placement_{f}": p for f, p in placement.items()},
        # What the description really says (sizes in sqm), to score Step 3.
        **{f"text_{f}": in_text.get(f) for f in placement},
    }
    return listing, label, issues


def choose_suppliers(rng, stars):
    """Pick the suppliers of a room; some prefer luxury hotels, some budget."""
    names = list(cfg.SUPPLIERS)
    count = pick(rng, list(cfg.SUPPLIERS_PER_ROOM), list(cfg.SUPPLIERS_PER_ROOM.values()))
    weights = np.exp([cfg.SUPPLIERS[s]["star_weight"] * (stars - 4) for s in names])
    chosen = rng.choice(len(names), size=count, replace=False, p=weights / weights.sum())
    return [names[i] for i in chosen]


def make_listings(rng, error_rng, rooms):
    """Create all listings, plus labels and an issue log (both private)."""
    records = []
    for room in rooms.to_dict("records"):
        for supplier in choose_suppliers(rng, room["stars"]):
            copies = 2 if rng.random() < cfg.DUPLICATE_RATE else 1
            records += [make_listing(rng, error_rng, room, supplier) for _ in range(copies)]

    # Shuffle BEFORE assigning IDs: otherwise neighbouring IDs would reveal
    # which listings describe the same room.
    records = [records[i] for i in rng.permutation(len(records))]

    listings, labels, issues = [], [], []
    for i, (listing, label, listing_issues) in enumerate(records):
        listing_id = f"L{i + 1:05d}"
        listings.append({"listing_id": listing_id, **listing})
        labels.append({"listing_id": listing_id, **label})
        issues += [(listing_id, *issue) for issue in listing_issues]

    listings = pd.DataFrame(listings)[list(schema.LISTINGS)]
    listings["num_beds"] = listings["num_beds"].astype("Int64")
    # Sizes are logged in sqm and prices in USD, whatever the listing uses.
    issues = pd.DataFrame(
        issues, columns=["listing_id", "issue_type", "field", "true_value", "injected_value"])
    return listings, pd.DataFrame(labels), issues


def generate(seed=cfg.SEED):
    """Generate every table in memory: rooms, listings, labels, issues."""
    rng = np.random.default_rng(seed)
    # Wrong values have their own random stream. Changing their rate leaves the
    # descriptions as they are, so the saved LLM answers stay valid.
    error_rng = np.random.default_rng([seed, 1])
    rooms = make_canonical_rooms(rng, make_hotels(rng))
    return (rooms, *make_listings(rng, error_rng, rooms))


def main():
    rooms, listings, labels, issues = generate()
    cfg.LISTINGS_CSV.parent.mkdir(parents=True, exist_ok=True)
    cfg.TRUTH_DIR.mkdir(parents=True, exist_ok=True)
    listings.to_csv(cfg.LISTINGS_CSV, index=False)
    rooms.to_csv(cfg.CANONICAL_CSV, index=False)
    labels.to_csv(cfg.LABELS_CSV, index=False)
    issues.to_csv(cfg.ISSUES_CSV, index=False)
    print(f"{len(rooms):,} rooms in {rooms.hotel_id.nunique()} hotels, {len(listings):,} listings")
    print(issues.groupby(["issue_type", "field"]).size().to_string())


if __name__ == "__main__":
    main()
