"""Step 3, method 2: extract attributes from text with a local LLM (Ollama).

The model sees only descriptions: no structured fields, no supplier name, no
rule results. Its answer must follow a JSON schema.

What was learned while tuning on the first N_TUNING_LISTINGS listings:
  - One description per request. Batches of 4 or 8 were faster, but the model
    mixed the texts up and invented values.
  - Every attribute is required, with null for "not mentioned". When the model
    could leave attributes out, it also skipped many that were in the text.
"""

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Literal, Optional

import ollama
import pandas as pd
from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from src import config as cfg
from src.schema import ATTRIBUTES

PROMPT = """You extract hotel room attributes from a supplier description.
Report only what the text says. Use null for every attribute it does not mention. Never guess.

room_type: Standard (classic, STD), Superior (SUP), Deluxe (DLX), Executive (business room, EXEC), \
Family (FAM), Studio (STU), Junior Suite (JR STE, JS, mini suite), Suite (STE).
size_value and size_unit: the number and unit as written, without converting. \
"m2" and "sqm" are both sqm. "sq ft" and "sqft" are both sqft.
num_beds: the number written before the bed, also when it is 1: "1 K" is 1 King bed, \
"one queen bed" is 1. Use null if no number is written: "king bed".
bed_size: Twin (single, TWN, TW), Double (full bed, DBL), Queen (QN, Q), King (KG, K).
view: Sea (ocean, SV), City (urban, CV, CTY VW), Garden (GV, GDN VW), Pool (poolside, PV), \
Mountain (hills, MV, MTN VW), Courtyard (patio, CYV, CTYD VW).
meals: Room only (RO, no meals, meals not included), Breakfast (BB, B&B), \
Half board (HB, breakfast and dinner), Full board (FB, three meals), \
All inclusive (AI, food and drinks).
refundable: Refundable (RF, REF, free cancellation), Non-refundable (NRF, NON-REF, no refund).
rating: the guest score out of 10."""

# Examples are sent as earlier chat turns. They were written by hand and are not
# taken from the dataset. Attributes that are not listed are null.
EXAMPLES = [
    ("DLX / 1 QN / 312 sqft / CV / WIFI",
     dict(room_type="Deluxe", size_value=312, size_unit="sqft", num_beds=1,
          bed_size="Queen", view="City")),
    ("king bed, no refund, 31 m2, meals not included, rated 8.4/10",
     dict(size_value=31, size_unit="sqm", bed_size="King", meals="Room only",
          refundable="Non-refundable", rating=8.4)),
    ("3 BED / SV / TV / SAFE", dict(num_beds=3, view="Sea")),
]


def build_answer_model():
    """Build the answer schema from the project's attribute list."""
    fields = {}
    for name, values in ATTRIBUTES.items():
        if name == "room_size":
            # The model copies the number and unit; Python does the conversion.
            fields["size_value"] = (Optional[float], ...)
            fields["size_unit"] = (Optional[Literal["sqm", "sqft"]], ...)
        elif values:
            fields[name] = (Optional[Literal[tuple(values)]], ...)
        else:
            fields[name] = (Optional[int if name == "num_beds" else float], ...)
    return create_model("Answer", __config__=ConfigDict(extra="forbid"), **fields)


Answer: type[BaseModel] = build_answer_model()
SETTINGS = {"temperature": 0, "seed": cfg.SEED, "num_predict": 200, "num_ctx": 2048}


def build_messages():
    """Instructions and examples: the part that is the same for every request."""
    messages = [{"role": "system", "content": PROMPT}]
    for text, values in EXAMPLES:
        answer = {name: values.get(name) for name in Answer.model_fields}
        messages += [{"role": "user", "content": text},
                     {"role": "assistant", "content": json.dumps(answer, separators=(",", ":"))}]
    return messages


MESSAGES = build_messages()


def run_version():
    """Fingerprint of model, prompt and settings, so old answers are not mixed in."""
    content = json.dumps([cfg.LLM_MODEL, MESSAGES, SETTINGS, Answer.model_json_schema()])
    return hashlib.sha256(content.encode()).hexdigest()[:12]


def ask(description):
    """Send one description to the model. Returns the raw answer text."""
    response = ollama.chat(
        model=cfg.LLM_MODEL,
        messages=[*MESSAGES, {"role": "user", "content": description}],
        format=Answer.model_json_schema(), think=False, options=SETTINGS, keep_alive="30m",
    )
    return response.message.content


def parse(raw):
    """Turn a raw answer into standard attributes. An invalid answer gives None."""
    try:
        answer = Answer.model_validate_json(raw).model_dump()
    except ValidationError:
        return None
    value, unit = answer.pop("size_value"), answer.pop("size_unit")
    if value is None or unit is None:
        answer["room_size"] = None
    else:
        answer["room_size"] = value if unit == "sqm" else round(value / cfg.SQFT_PER_SQM, 2)
    return {name: answer[name] for name in ATTRIBUTES}


def is_grounded(raw_value, description):
    """True if a number the model reports is really written in the text."""
    words = {"one": 1, "two": 2, "three": 3, "four": 4}
    numbers = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", description)}
    numbers |= {n for word, n in words.items() if re.search(rf"\b{word}\b", description.lower())}
    return float(raw_value) in numbers


def drop_invented_numbers(raw, description):
    """Validation: remove numbers that do not appear in the text.

    Returns the corrected answer and how many numbers were removed.
    """
    try:
        answer = json.loads(raw)
    except json.JSONDecodeError:  # for example, the answer was cut off
        return raw, 0
    invented = [name for name in ("size_value", "num_beds", "rating")
                if answer.get(name) is not None and not is_grounded(answer[name], description)]
    answer.update(dict.fromkeys(invented))
    return json.dumps(answer), len(invented)


def choose_sample(listings):
    """Pick the listings the LLM reads: the same number from every supplier."""
    unseen = listings.iloc[cfg.N_TUNING_LISTINGS:]
    per_supplier = cfg.LLM_SAMPLE // unseen["supplier"].nunique()
    return unseen.groupby("supplier").sample(per_supplier, random_state=cfg.SEED).sort_index()


def load_cache(version):
    """Read the answers saved by earlier runs of the same model and prompt."""
    if not cfg.LLM_CACHE.exists():
        return {}
    records = [json.loads(line) for line in cfg.LLM_CACHE.read_text().splitlines()]
    return {r["listing_id"]: r for r in records if r["version"] == version}


def run(listings):
    """Extract attributes from the given listings, saving progress after each chunk.

    `seconds` is the elapsed time of the chunk divided by its size. Requests run
    in parallel, so summing it gives the real waiting time, not compute time.
    """
    version = run_version()
    cache = load_cache(version)
    todo = listings[~listings["listing_id"].isin(cache)]
    if len(todo):
        ask("warm up")  # load the model first, so loading is not timed
    cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(cfg.LLM_WORKERS) as pool, open(cfg.LLM_CACHE, "a") as file:
        for start in range(0, len(todo), cfg.LLM_CHUNK):
            chunk = todo.iloc[start:start + cfg.LLM_CHUNK]
            began = time.perf_counter()
            answers = list(pool.map(ask, chunk["description"]))
            seconds = (time.perf_counter() - began) / len(chunk)
            for listing_id, raw in zip(chunk["listing_id"], answers):
                record = {"listing_id": listing_id, "version": version,
                          "seconds": round(seconds, 4), "raw": raw}
                cache[listing_id] = record
                file.write(json.dumps(record) + "\n")
            file.flush()
            print(f"LLM: {start + len(chunk):,}/{len(todo):,} ({seconds:.2f} s each)", flush=True)

    rows = []
    for listing in listings.itertuples():
        record = cache[listing.listing_id]
        raw, removed = drop_invented_numbers(record["raw"], listing.description)
        values = parse(raw)
        rows.append({"listing_id": listing.listing_id, **(values or dict.fromkeys(ATTRIBUTES)),
                     "valid_answer": values is not None, "invented_numbers": removed,
                     "seconds": record["seconds"]})
    return pd.DataFrame(rows)
