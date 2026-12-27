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


## 3. Extracting attributes from text (LLM or rules) and validation pipeline
Use two methods to extract field values from the description text:
- Use rules to extract the data, things like:
    - finding units and the number that came before them (if not too far in the text and make sure to look for a few variants of the units)
    - look for key words like beds, meals, payment, cost, rating, reviews etc.
    - if you have other rule types, ask me

- Use an trained local LLM (e.g. from ollama), make sure it can run on my machine easily (if compressed to 4-bit, make sure it's no more than 14B parameters). Use this model to extract the information from the descriptions to the fields.

Create a notebook 02_description_information.ipynb.
Mark values that are different between the field and the description and summarize them in a notebook.
In the notebook Show an analysis of the two methods of extracting information from the description, how much information each method extracted, in which fields etc.
Also write the amount of time it took each method


## 4. Standartize the fields and create blocking
Standartize the fields. Each field should have a standard writing so that the rows will be comparable. e.g. raw room type can be STD, standard, classic etc. I want you to create a table were each field has a unified standard values.

Then I want you to create blocking meaning that I want you to identify plausible candidates for duplicates by looking at the hotel ID and either room type or room size that are the same or very similar.


## 5. Feature engineering, baselines and ML model
Create the features to be used by the ML model:
- Bed type agreement.
- View agreement.
- Occupancy difference.
- Breakfast agreement (give this one a smaller weight because it my change by supplier and still be the same room).
- Room size difference.
- You can suggest other features as well

Train an XGBoost model, a logistic regression model and you can suggest another model or two that you think can preform well.
The models should compare all pairs from each blocking and decide whether they are duplicates.


## 6. Evaluation and error analysis
Test each model against the ground truth and look at:
- Specificity
- Precision 
- Recall
- F1
- PR-AUC
- Inference time

Create a confusion matrix and bar plots of the other metrics comparing the models.


## 7. Streamlit dashboard
Create a dashboard with 3 tabs:
- 'The Problem' tab
    - A pie plot of the listings number by each supplier and beneath it the accutal truth number of the rooms
    - Shows the parameters of each room (num of beds, view, price, etc.) and gives examples of the differences of the attributes on different suppliers. Can be a table where the title row shows the attributes and the rows beneath if shows the different ways they are written by different suppliers.

- 'The Solution' tab
    - Pipeline (normalization and LLM extraction from text) - Show the normalization of all the types of attributes writings into a single value, Show the extraction of values from the description text by rules and LLM and a single plot of a comparison between them.
    - Models - Show the table of the metrics of each model

- 'The Business Insights' tab
    - Show the mean difference of prices for the same room in different suppliers
    - Show the number of duplicated listings that the models found
    - Show the estimated value (mean difference of price times the number of rooms that had more than one listing). Make this one in bold

    

## 8. README, visualizations and GitHub cleanup
Create a README file for the git folder with an explanation of the steps that we go through in this project. Make sure it's not too long and understandable. Put about 4-5 plots in the file (Of the data generation, the normalization and value extraction from the description, the models training and the fianancial value of this work)
