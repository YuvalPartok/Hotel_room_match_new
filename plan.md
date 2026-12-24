# Creating a quick project to demonstrate data science abilities

Build a compact, data science project that simulates a hotel room inventory normalization and matching system, inspired by real-world challenges in travel technology.

## Business objective:

Hotel suppliers describe equivalent rooms using inconsistent terminology, formats, abbreviations and attributes. The objective is to normalize supplier listings, validate their data quality, and identify equivalent hotel rooms across suppliers.

The project should demonstrate:

Python-based data science and feature engineering.

Data quality validation.

Supervised machine learning and model evaluation.

SQL-based analytical workflows.

Business-oriented insights.

## Important notes
- Make sure this project has a readable code with remarks and consistent workflow.
- Use python and python packages to write this project
- If you have any uncertainty or decision that is needed, ask me

# Steps for implimentation 

## 1. Generate dataset and define schema
Create a reproducible semi-synthetic dataset containing:

Approximately 1,000 canonical hotel rooms.

3,000–5,000 supplier listings.

Multiple supplier representations of the same canonical rooms.

Include realistic variations, missing values, abbreviations, contradictory attributes, different units and noisy descriptions.
Make sure that some values will be missing from the fields but exist in the description and vice versa. Also, some values can be completely absant.

Keep canonical room IDs for ground-truth labeling, but never expose them as model features.

The fields to include in the data are:
- room size 
- number of beds
- bed size
- view
- meals eligable with the room
- refundable or non-refundable
- rating
- description

## 2. Data exploration, SQL queries and quality checks
Explore the generated data. Look for things like:

- Prevalance of missing fields
- Impossible values (e.g. room size above 100, number of beds above 10 etc.)
- Number of hotels, number of rooms in each hotel, types of room in each hotel, numbers of hotels in country, price ranges in each hotel.
- Look if there is a bias in rating at certain providers.

Finally, create some graphs to demonstrate these findings and save them in the output folder


## 3. Extracting attributes from text (LLM or fallback rules) and validation pipeline

## 4. Feature engineering, baselines and ML model

## 5. Evaluation and error analysis

## 6. Streamlit dashboard

## 7. README, visualizations and GitHub cleanup
