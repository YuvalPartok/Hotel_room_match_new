"""Step 3, method 1: extract attributes from text with hand-written rules.

Rule types:
  - units:          a number shortly before a size unit ("301 sqft", "28 m2")
  - keywords:       "breakfast", "garden view", ...
  - abbreviations:  "DLX", "NRF", "SV", ...
  - negation:       "meals not included" is checked before "meals"
  - number patterns: "two queen beds", "2 TWN", "8.4/10"
  - typo tolerance: long words one edit away from a known word are repaired

The wording was collected from the public listings only, never from the
generator's vocabulary, as an analyst would do with real supplier data.
"""

import re
from functools import lru_cache

from rapidfuzz.distance import OSA

from src.config import SQFT_PER_SQM

# --------------------------------------------------------------------------
# Keyword and abbreviation patterns. ORDER MATTERS: the first match wins, so
# specific or negated wordings come before general ones.
# --------------------------------------------------------------------------
PATTERNS = {
    "room_type": [
        ("Junior Suite", r"junior suite|jr\.? (suite|ste)|mini suite|js"),
        ("Studio", r"studio|stu"),
        ("Suite", r"suite|ste"),
        ("Family", r"family|families|fam"),
        # Not just "business": texts also mention "business travellers".
        ("Executive", r"executive|exec|business room"),
        ("Deluxe", r"de ?luxe|dlx"),
        ("Superior", r"superior|sup"),
        ("Standard", r"standard|std|classic"),
    ],
    "view": [
        ("Courtyard", r"courtyard|patio|ctyd|cyv"),
        ("Sea", r"(sea|ocean) (view|vw)|overlooking the (sea|ocean)|sv"),
        ("City", r"(city|urban|cty) (view|vw)|overlooking the city|cv"),
        ("Garden", r"(gardens?|gdn) (view|vw)|overlooking the gardens?|gv"),
        ("Pool", r"pool (view|vw)|overlooking the pool|poolside|pv"),
        ("Mountain", r"(mountains?|hills|mtn) (view|vw)|overlooking the mountains?|mv"),
    ],
    "meals": [
        ("Room only", r"room only|no meals|meals not included|ro"),
        ("All inclusive", r"all[- ]incl(usive)?|food and drinks included|ai"),
        ("Full board", r"full[- ]board|three meals a day|fb"),
        ("Half board", r"half[- ]board|breakfast and dinner|hb"),
        ("Breakfast", r"breakfast|b&b|bb"),
    ],
    "refundable": [
        ("Non-refundable", r"non[- ]ref(undable)?|nrf|no refund|cannot be cancell?ed"),
        ("Refundable", r"refundable|free cancell?ation|ref|rf"),
    ],
}
PATTERNS = {field: [(value, re.compile(rf"\b(?:{pattern})\b")) for value, pattern in options]
            for field, options in PATTERNS.items()}

BED_SIZES = {
    "king": "King", "kg": "King", "k": "King",
    "queen": "Queen", "qn": "Queen", "q": "Queen",
    "double": "Double", "dbl": "Double", "full": "Double",
    "twin": "Twin", "twn": "Twin", "tw": "Twin", "single": "Twin",
}
NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4}
COUNT = r"(?P<count>\d{1,2}|one|two|three|four)"
SIZE_WORD = rf"(?P<size>{'|'.join(BED_SIZES)})(?:[- ]size)?"
# A bed needs evidence: the word "bed", or a number before the bed size.
# Otherwise "full" in "full board" would become a double bed.
BED_PATTERNS = [
    re.compile(rf"\b{COUNT} {SIZE_WORD} beds?\b"),
    re.compile(rf"\b{COUNT} {SIZE_WORD}(?![\w-]| (?:board|suite|ste)\b)"),
    re.compile(rf"\b{SIZE_WORD} beds?\b"),
    re.compile(rf"\b{COUNT} beds?\b"),
]

# Up to three characters may separate the number from its unit.
NUMBER_THEN = r"(\d+(?:\.\d+)?)[\s-]{0,3}"
SQM = re.compile(NUMBER_THEN + r"(?:sq\.? ?m|m2|m²|square met(?:er|re)s?)(?![a-z])")
SQFT = re.compile(NUMBER_THEN + r"(?:sq\.? ?ft|ft2|ft²|square (?:feet|foot))(?![a-z])")

RATING = re.compile(r"\b(\d{1,2}(?:\.\d+)?) ?(?:/ ?10|out of 10)\b"
                    r"|\b(?:rated|rating|reviews?|score):? (\d{1,2}(?:\.\d+)?)\b")
PRICE = re.compile(r"(?:[$€£₪]|\b(?:price|cost|payment|pay|usd|eur|gbp|ils)\b:?) ?(\d+(?:\.\d+)?)"
                   r"|(\d+(?:\.\d+)?) ?(?:[$€£₪]|(?:usd|eur|gbp|ils)\b)")

# --------------------------------------------------------------------------
# Typo tolerance
# --------------------------------------------------------------------------
KEYWORDS = """
standard classic superior deluxe executive business family families studio junior suite
queen double single twin beds view ocean urban garden gardens poolside mountain mountains
hills courtyard patio overlooking inner meals included breakfast dinner board three drinks
inclusive refundable refund fully cancellation cancelled cannot rated
""".split()


@lru_cache(maxsize=None)
def repair_word(word):
    """Return the known word that is one edit away, or the word unchanged.

    A swap of two neighbouring letters counts as one edit. Short words are
    left alone, because too many real words are one edit apart.
    """
    if len(word) < 5 or word in KEYWORDS:
        return word
    for keyword in KEYWORDS:
        if keyword[0] == word[0] and len(keyword) >= 5 and OSA.distance(word, keyword) == 1:
            return keyword
    return word


def prepare(text):
    """Lower-case the text, tidy spaces and repair typos."""
    text = re.sub(r"\s+", " ", text.lower()).strip()
    return re.sub(r"[a-z]+", lambda match: repair_word(match.group()), text)


# --------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------

def find_category(field, text):
    """Return the first standard value whose pattern appears in the text."""
    for value, pattern in PATTERNS[field]:
        if pattern.search(text):
            return value
    return None


def find_beds(text):
    """Return (number of beds, bed size); either one can be None."""
    for pattern in BED_PATTERNS:
        match = pattern.search(text)
        if match:
            groups = match.groupdict()
            count, size = groups.get("count"), groups.get("size")
            if count is not None:
                count = NUMBERS.get(count) or int(count)
            return count, BED_SIZES.get(size)
    return None, None


def find_size(text):
    """Return the room size in square meters."""
    match = SQM.search(text)
    if match:
        return float(match.group(1))
    match = SQFT.search(text)
    return round(float(match.group(1)) / SQFT_PER_SQM, 2) if match else None


def find_number(pattern, text):
    """Return the number captured by a pattern with alternative groups."""
    match = pattern.search(text)
    return float(next(g for g in match.groups() if g is not None)) if match else None


def extract(description):
    """Extract every attribute from one description. Missing ones are None."""
    text = prepare(description)
    num_beds, bed_size = find_beds(text)
    return {
        "room_type": find_category("room_type", text),
        "room_size": find_size(text),
        "num_beds": num_beds,
        "bed_size": bed_size,
        "view": find_category("view", text),
        "meals": find_category("meals", text),
        "refundable": find_category("refundable", text),
        "rating": find_number(RATING, text),
    }


def find_price(description):
    """Return a price mentioned in the text, if any."""
    return find_number(PRICE, prepare(description))


def standardize_field(field, value):
    """Translate a supplier's structured field ("DLX RM") to a standard value."""
    text = prepare(value)
    if field == "bed_size":
        return BED_SIZES.get(re.sub(r"[- ]size$", "", text))
    return find_category(field, text)
