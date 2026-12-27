"""Step 3: extract attributes from descriptions, validate and save.

Run with:  python -m src.extract

The LLM part needs a running Ollama server and the model:
    ollama pull qwen3.5:4b-q4_K_M
    OLLAMA_NUM_PARALLEL=8 ollama serve
Saved answers in data/processed/llm_cache.jsonl are reused, so Ollama is only
needed when the model, the prompt or the sample changes.
"""

import time

import matplotlib.pyplot as plt
import pandas as pd

from src import config as cfg
from src import llm, plots, rules, schema, validate
from src.quality_checks import load_database, read_table, run_query

QUERIES = ["10_extraction_coverage", "11_field_text_status", "12_conflicts_by_supplier"]


def run_rules(listings):
    """Apply the rules to every listing. Returns the values and seconds used."""
    began = time.perf_counter()
    rows = [rules.extract(text) for text in listings["description"]]
    seconds = time.perf_counter() - began
    return pd.DataFrame(rows).assign(listing_id=listings["listing_id"].to_numpy()), seconds


def text_truth(sample_ids):
    """What the descriptions really say, in the order of the given listings."""
    labels = pd.read_csv(cfg.LABELS_CSV).set_index("listing_id").loc[list(sample_ids)]
    return labels[[f"text_{name}" for name in schema.ATTRIBUTES]].rename(
        columns=lambda name: name.removeprefix("text_"))


def score_methods(rule_values, llm_values, truth):
    """Accuracy of both methods on the same descriptions."""
    return pd.concat([
        validate.score(rule_values, truth).assign(method="Rules"),
        validate.score(llm_values, truth).assign(method="LLM"),
    ], ignore_index=True)


def timing_table(n_listings, rule_seconds, llm_values):
    """Time per method. The LLM total for all listings is an estimate."""
    llm_each = llm_values["seconds"].mean()
    return pd.DataFrame([
        {"method": "Rules", "listings": n_listings, "seconds": rule_seconds,
         "ms_per_listing": 1000 * rule_seconds / n_listings,
         "minutes_for_all_listings": rule_seconds / 60},
        {"method": "LLM", "listings": len(llm_values), "seconds": llm_values["seconds"].sum(),
         "ms_per_listing": 1000 * llm_each,
         "minutes_for_all_listings": n_listings * llm_each / 60},
    ]).round(4)


def main():
    for folder in (cfg.PROCESSED_DIR, cfg.TABLES_DIR, cfg.FIGURES_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    listings = read_table(cfg.LISTINGS_CSV, schema.LISTINGS)

    # 1. Extract: rules on everything, the LLM on a sample.
    rule_values, rule_seconds = run_rules(listings)
    sample = llm.choose_sample(listings)
    llm_values = llm.run(sample)

    # 2. Validate: compare field and text, then build the clean dataset.
    comparison = validate.compare(listings, rule_values, llm_values)
    clean = validate.build_clean_listings(listings, comparison)

    # 3. Analyse. Both methods are compared on the same sample.
    con = load_database()
    con.register("incoming", comparison.astype("string"))
    con.execute("CREATE TABLE comparison AS SELECT * FROM incoming")
    con.register("llm_sample", sample[["listing_id"]])
    tables = {name: run_query(con, name) for name in QUERIES}

    rules_on_sample = rule_values.set_index("listing_id").loc[sample["listing_id"]]
    tables["13_extraction_accuracy"] = score_methods(
        rules_on_sample, llm_values, text_truth(sample["listing_id"]))
    tables["14_extraction_timing"] = timing_table(len(listings), rule_seconds, llm_values)

    # 4. The same comparison on hand-written texts with wording new to the rules.
    unseen = pd.read_csv(cfg.UNSEEN_CSV)
    tables["15_accuracy_unseen_wording"] = score_methods(
        run_rules(unseen)[0], llm.run(unseen), unseen)

    # 5. Save.
    rule_values[["listing_id", *schema.ATTRIBUTES]].to_csv(cfg.RULES_CSV, index=False)
    llm_values.to_csv(cfg.LLM_CSV, index=False)
    comparison.to_csv(cfg.COMPARISON_CSV, index=False)
    clean.to_csv(cfg.CLEAN_CSV, index=False)
    figures = {
        "08_extraction_coverage": plots.extraction_coverage(tables["10_extraction_coverage"]),
        "09_extraction_accuracy": plots.extraction_accuracy(
            tables["13_extraction_accuracy"], tables["15_accuracy_unseen_wording"]),
        "10_conflicts_by_supplier": plots.conflicts(tables["12_conflicts_by_supplier"]),
    }
    for name, table in tables.items():
        table.to_csv(cfg.TABLES_DIR / f"{name}.csv", index=False)
    for name, figure in figures.items():
        figure.savefig(cfg.FIGURES_DIR / f"{name}.png", dpi=150)
        plt.close(figure)

    print(f"Rules: {len(listings):,} listings in {rule_seconds:.2f} s. "
          f"LLM: {len(sample):,} listings in {llm_values['seconds'].sum() / 60:.1f} min.")
    print(comparison["status"].value_counts().to_string())


if __name__ == "__main__":
    main()
