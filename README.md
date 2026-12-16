# Fake News Detection System

BCA major project (IGNOU, BCSP-165). Classifies English news text as **FAKE** or **REAL** using
TF-IDF features and the best of Logistic Regression, Multinomial Naive Bayes and Random Forest,
with a Flask web interface and SQLite database.

## Features
- Register, login, logout (salted password hashes, CSRF protection)
- Check news and see the label with a confidence percentage
- Personal history and feedback
- Admin panel: upload a CSV, retrain, compare models, view versions and statistics

## Setup
Needs Python 3.10 or newer.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux:    source .venv/bin/activate
pip install -r requirements.txt
flask --app run make-admin                  # create the administrator
python -m ml.train data/demo_dataset.csv    # quick demo model
python run.py                               # open http://127.0.0.1:5000
```

## Real dataset (use this for the report)
`data/demo_dataset.csv` is **synthetic template text**, only for checking that the app runs.
Its scores are meaningless and must not be quoted as results.

1. Download the Kaggle "Fake and Real News Dataset" (`Fake.csv`, `True.csv`) into `data/`.
2. Run `python -m ml.prepare_kaggle`
3. Run `python -m ml.train data/news_dataset.csv` (Random Forest may take several minutes).

Train this large file from the command line; web upload is limited to 20 MB.

## Tests
`python -m pytest` runs test cases T1 to T12.

## Structure
```
app/        web routes and database
ml/         cleaning, training, prediction, dataset preparation
templates/  HTML pages
static/     CSS and JavaScript
data/       demo dataset (put Kaggle files here)
tests/      test cases
```

## Limitations
The model learns writing style from its training data (mostly US political news for the Kaggle
set). It does not check facts, and can be wrong on other topics or on Indian news.
