"""Rebuild the whole project, from data generation to business insights.

Run with:  python -m src.run_all

The LLM answers are saved in data/processed/llm_cache.jsonl, so Ollama is not
needed unless the descriptions, the prompt or the model change.
"""

import time

from src import blocking, evaluate, explore, extract, generate_data, insights, train

STEPS = [generate_data, explore, extract, blocking, train, evaluate, insights]


def main():
    for step in STEPS:
        name = step.__name__.removeprefix("src.")
        print(f"\n===== {name} =====", flush=True)
        began = time.perf_counter()
        step.main()
        print(f"({name}: {time.perf_counter() - began:.0f} s)")


if __name__ == "__main__":
    main()
