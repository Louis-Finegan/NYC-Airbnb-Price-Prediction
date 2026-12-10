# NYC Airbnb Price Prediction

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Regression-F7931E?logo=scikitlearn&logoColor=white)
[![Data](https://img.shields.io/badge/Data-Inside%20Airbnb-008489)](https://insideairbnb.com/)

A reproducible machine learning project that predicts **advertised nightly Airbnb prices in New York City** from listing, location and host characteristics.

Using data from [Inside Airbnb](https://insideairbnb.com/), the project covers data preparation, feature engineering, model comparison, holdout evaluation, diagnostic figures and prediction for new listings. The workflow compares random forests with histogram gradient boosting, then evaluates the selected model on listings from hosts excluded from model development.

- [Quick start](#quick-start)
- [Features and models](#features-and-models)
- [Evaluation](#evaluation)
- [Figures](#analysis-and-figures)
- [Prediction](#predict-new-listings)
- [Project structure](#project-structure)

## Technical highlights

- **Host-separated evaluation:** listings from the same host stay within one partition, preventing overlap between training, validation and test hosts.
- **Training-time preprocessing:** missing values are retained during cleaning and handled within the fitted model pipeline.
- **Shared feature engineering:** training and prediction use the same deterministic transformations.
- **Reproducible outputs:** saved metrics, predictions, split assignments, software versions and a data hash document the model evaluation.

## Quick start

Requires **Python 3.11 or later**. Run the following commands from the project directory:

```bash
# Install dependencies
python -m pip install -r requirements.txt

# Download, extract and prepare the data
python download.py
python read.py --overwrite
python clean.py

# Compare models and evaluate the selected pipeline
python train.py

# Generate analysis figures and run prediction
python analyse.py
python predict.py
```

Downloaded datasets, processed data and trained model files are generated locally and excluded from version control.

The exact core package versions used for the included evaluation are recorded in `requirements-tested.txt`. Retrain the model after changing the scikit-learn version.

## Features and models

The original feature set includes location, property and room type, guest capacity, amenities, reviews and host information. Feature engineering adds:

| Feature group | Engineered inputs |
| --- | --- |
| Location | Distances to selected NYC landmarks |
| Capacity | Ratios such as guests per bedroom |
| Amenities | Individual amenity indicators and total amenity count |
| Bathrooms | Bathroom counts recovered from text |
| Host and review history | Host and review age features |
| Availability and activity | Availability and review-frequency features |

The project compares:

| Model | Feature set |
| --- | --- |
| Random forest | Original features |
| Random forest | Engineered features |
| Histogram gradient boosting variants | Engineered features |

Missing-value preprocessing is fitted within the model pipeline so its statistics are learned from the training data. Where applicable, models use a `log(1 + price)` target transformation; the saved pipeline automatically converts predictions back to **USD per night**.

## Evaluation

Evaluation is designed to measure performance on listings from **previously unseen hosts**:

1. Split listings into training, validation and test partitions by `host_id`.
2. Compare candidate models using **validation mean absolute error in dollars**.
3. Refit the selected model on the combined training and validation data.
4. Evaluate it once on the reserved test set.

Performance is reported in both dollar and log-price space:

| Metric | Interpretation |
| --- | --- |
| **MAE** | Average absolute prediction error; used for model selection in dollar space |
| **RMSE** | Prediction error with greater weight given to large misses |
| **$R^2$** | Performance relative to a constant mean-price predictor |

### Results and reproducibility

The numerical results are recorded in [`reports/metrics.json`](reports/metrics.json), alongside the selected model, validation and test scores, split information, software versions and data hash.

| Output | Contents |
| --- | --- |
| `reports/validation_scores.csv` | Candidate-model validation scores |
| `reports/test_scores.csv` | Reserved test-set scores |
| `reports/holdout_predictions.csv` | Actual and predicted prices for holdout listings |
| `reports/split_assignments.csv` | Training, validation and test assignments |

## Analysis and figures

Generate the figures independently of model training:

```bash
python analyse.py
```

The script reads `data/processed/clean_New_York_listings.csv` and `reports/holdout_predictions.csv` without retraining the model.

| Dataset analysis | Model diagnostics |
| --- | --- |
| Nightly-price distribution | Predicted versus actual nightly price |
| Median nightly price by borough | Dollar residuals |
| Price distribution by room type | Distribution of log-price prediction errors |
| Highest median-price neighbourhoods above a minimum listing count | |

Neighbourhood charts require **at least 100 listings** per neighbourhood by default. Change the threshold with:

```bash
python analyse.py --min-neighbourhood-listings 200
```

The price-distribution and room-type figures display the central **99% of prices** to keep their axes readable. This display limit does not remove any rows from model training or evaluation.

## Predict new listings

After training, provide a CSV containing listing fields in the same format as the source data:

```bash
python predict.py --input my_listings.csv --output predictions.csv
```

Predictions are returned in **USD per night**, with any target transformation reversed automatically by the saved pipeline.

## Project structure

| File or directory | Purpose |
| --- | --- |
| `download.py` | Download listing data and supporting files from Inside Airbnb |
| `read.py` | Extract compressed CSV files |
| `clean.py` | Select valid listings and model inputs while preserving missing values |
| `features.py` | Define deterministic feature engineering shared by training and prediction |
| `train.py` | Compare models, select by validation performance, evaluate on the test set and save the pipeline |
| `analyse.py` | Generate reproducible dataset and model-diagnostic figures |
| `predict.py` | Predict nightly prices for new listings using the saved pipeline |
| `reports/` | Store metrics, predictions, split assignments and figures |
| `tests/test_workflow.py` | Check data handling, grouped splitting, feature generation and prediction behaviour |

## Testing

Install the development dependencies and run the test suite:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Data source

Data is provided by [Inside Airbnb](https://insideairbnb.com/).

This project estimates **advertised nightly listing prices** for educational and portfolio purposes. Predictions do not represent realised booking revenue or property valuations.
