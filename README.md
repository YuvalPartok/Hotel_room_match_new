# Hotel room matching

[![tests](https://github.com/YuvalPartok/Hotel_room_match_new/actions/workflows/tests.yml/badge.svg)](https://github.com/YuvalPartok/Hotel_room_match_new/actions/workflows/tests.yml)

Hotel suppliers describe the same room in different ways: `DLX RM / 1 KG / 301 sqft` and *"De Luxe Room, one king bed, 28 m2"* can be the same product. This project cleans such listings, finds the ones that describe the same room, and estimates what that is worth.

**Main results**
- 3,952 listings from 5 suppliers describe only 1,016 real rooms.
- The best model (XGBoost) finds matching pairs with 92% precision and 92% recall, on hotels it has never seen.
- The same room and offer differs by $19.51 per night between suppliers on average: **an estimated $19,606 per night over 1,005 rooms**.

> The data is semi-synthetic. Hotels, rooms and suppliers are fictional, so the numbers illustrate the method and not the real market.

## How it works

### 1-2. Data and quality checks
A generator creates rooms and lets each supplier describe them in its own style, with missing values, typos, mixed units, impossible values and plain mistakes. SQL queries (DuckDB) then measure the damage.

![Missing values by field and supplier](output/figures/01_missing_values.png)

### 3. Reading the descriptions
Many empty fields are still mentioned in the free text. Two methods extract them: hand-written **rules**, and a small **language model** that runs locally (Qwen 3.5, 4B, through Ollama).

The rules are exact and almost instant on wording they know. On new wording, tested with 20 hand-written texts, the language model does much better.

![Accuracy of rules and LLM](output/figures/09_extraction_accuracy.png)

### 4. Standard wording and blocking
Every wording is translated to one standard value. Listings are then compared only within the same hotel, and only when the room type is equal or the size is similar. This skips 74% of the pairs and keeps 97% of the true matches.

![Raw wordings and standard values](output/figures/14_wording_normalization.png)

### 5-6. Matching models
Each pair is described by nine features, such as same view, size difference and price difference. Models are tested on 20 hotels that were not used for training.

![Model comparison](output/figures/12_model_metrics.png)

XGBoost is as accurate as the random forest and about 10 times faster. Its errors come mostly from attributes that are missing or wrong.

### 7. Business value
Matched pairs are grouped into rooms, and prices are compared between suppliers for the same meal plan and refund rule.

![Price gaps between suppliers](output/figures/15_price_gaps.png)

The estimate is the mean price gap times the number of rooms with more than one listing. It shows the size of the opportunity if each room is booked once for one night. It is not a profit forecast.

## Run it

Written with Python 3.13.

```bash
git clone https://github.com/YuvalPartok/Hotel_room_match_new.git
cd Hotel_room_match_new
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py        # open the dashboard
python -m src.run_all       # rebuild all results (under a minute)
python -m pytest            # run the tests
```

The language model's answers are saved in the repository, so Ollama is needed only if you change the descriptions, the prompt or the model (see `src/extract.py`).

## Project structure

| Path | Content |
|---|---|
| `app.py` | Streamlit dashboard: the problem, the solution, the business insights |
| `src/` | Python code, one module per step. Settings are in `config.py` |
| `sql/` | Analytical queries |
| `notebooks/` | Findings: exploration, text extraction, matching |
| `data/` | Raw, processed and ground-truth data |
| `output/` | Figures and result tables |
| `tests/` | Automatic tests |
| `docs/plan.md` | The original project plan |

The ground truth is used only to train and judge the models. It is never a feature.

## Limitations and next steps
- Real suppliers are messier than this generator, so expect lower scores on real data.
- When a field and its description disagree, the field is kept. Passing the conflict to the model as a feature could help.
- Hotels already share one ID here. Matching the hotels themselves would come first in practice.

## License
[MIT](LICENSE)
