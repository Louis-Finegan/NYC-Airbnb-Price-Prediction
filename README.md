# NYC Airbnb Price Prediction

A Python machine-learning project that predicts nightly Airbnb listing prices in New York City using data from [Inside Airbnb](https://insideairbnb.com/).

The project covers data download and preparation, feature engineering, model comparison, holdout evaluation, reproducible analysis figures and prediction for new listings.

## Setup

Requires Python 3.11 or later.

From the project directory:

```bash
python -m pip install -r requirements.txt
```

The exact core package versions used for the included model evaluation are recorded in `requirements-tested.txt`. Retrain the model after changing the scikit-learn version.

## Run the project

From a fresh copy of the repository:

```bash
python download.py
python read.py --overwrite
python clean.py
python train.py
python analyse.py
python predict.py
```

The workflow is:

```text
Inside Airbnb
    ↓
download.py
    ↓
read.py
    ↓
clean.py
    ↓
train.py
    ├── models/airbnb_price_model.pkl
    └── reports/*.json / *.csv
             ↓
         analyse.py
             ↓
       reports/*.png

predict.py
    ↓
predictions for new listings
```

Downloaded and processed datasets, along with trained model files, are generated locally and excluded from version control.

## Project files

| File | Purpose |
| --- | --- |
| `download.py` | Downloads listing data and supporting files from Inside Airbnb |
| `read.py` | Extracts the compressed CSV files |
| `clean.py` | Selects valid listings and model inputs while preserving missing values for training-time preprocessing |
| `features.py` | Defines deterministic feature engineering shared by training and prediction |
| `train.py` | Compares candidate models, selects the best validation model, evaluates it on a reserved test set and saves the trained pipeline |
| `analyse.py` | Generates reproducible data and model-diagnostic figures from saved outputs |
| `predict.py` | Uses the saved model to predict nightly prices for new listings |
| `reports/` | Stores metrics, predictions, split assignments and figures |
| `tests/test_workflow.py` | Checks data handling, grouped splitting, feature generation and prediction behaviour |

## Features and models

The models use listing characteristics including location, property and room type, guest capacity, amenities, reviews and host information.

The engineered feature set adds quantities such as:

- distance to selected NYC landmarks;
- capacity ratios such as guests per bedroom;
- amenity indicators and amenity count;
- bathroom counts recovered from text;
- host and review age features;
- availability and review-frequency features.

Missing values are preserved during cleaning and handled inside the model pipeline so preprocessing statistics are learned only from the training data.

The project compares:

- a random forest using the original feature set;
- a random forest using engineered features;
- histogram gradient boosting variants using engineered features.

Where applicable, the target is modelled on a `log(1 + price)` scale and transformed back to USD automatically when predictions are produced.

## Evaluation

Listings are separated into training, validation and test partitions by `host_id`. This prevents listings belonging to the same host from appearing in multiple partitions.

Candidate models are selected using validation mean absolute error in dollars. The selected model is then refitted on the combined training and validation data and evaluated once on the reserved test set.

The numerical model record is stored in:

```text
reports/metrics.json
```

It contains the selected model, validation scores, test scores, split information, software versions and data hash.

Additional machine-readable outputs are:

- `reports/validation_scores.csv`
- `reports/test_scores.csv`
- `reports/holdout_predictions.csv`
- `reports/split_assignments.csv`

Performance is reported using:

- **MAE** — average absolute prediction error;
- **RMSE** — error measure that gives more weight to large misses;
- **$R^2$** — performance relative to a constant mean-price predictor.

Metrics are calculated in both dollar and log-price space.

## Generate figures

The figures are produced separately from training:

```bash
python analyse.py
```

The script reads:

- `data/processed/clean_New_York_listings.csv`;
- `reports/holdout_predictions.csv`.

It does **not** retrain the model.

The generated figures include:

### Dataset figures

- nightly-price distribution;
- median nightly price by borough;
- price distribution by room type;
- highest median-price neighbourhoods above a minimum listing-count threshold.

### Model diagnostics

- predicted versus actual nightly price;
- dollar residuals;
- distribution of log-price prediction errors.

By default, neighbourhood charts require at least 100 listings per neighbourhood. This can be changed with:

```bash
python analyse.py --min-neighbourhood-listings 200
```

The price-distribution and room-type figures limit their display to the central 99% of prices so a small number of extremely expensive listings do not dominate the axes. No rows are removed from model training or evaluation because of this plotting choice.

## Predict new listings

After training, supply a CSV containing listing fields in the same format as the source data:

```bash
python predict.py --input my_listings.csv --output predictions.csv
```

Predictions are returned in USD per night. Any target transformation used during training is reversed automatically by the saved pipeline.

## Run the checks

Install the development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Then run:

```bash
python -m pytest -q
```

## Data source

Data is provided by [Inside Airbnb](https://insideairbnb.com/).

This project estimates advertised nightly listing prices for educational and portfolio purposes. Predictions do not represent realised booking revenue or property valuations.
