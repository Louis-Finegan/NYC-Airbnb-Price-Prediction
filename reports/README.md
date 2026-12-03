# Model Evaluation Reports

This directory contains the outputs produced by `train.py` and `analyse.py`.

## Numerical outputs from training

| File | Contents |
| --- | --- |
| `metrics.json` | Selected model, validation and test metrics, split information, software versions and dataset hash |
| `validation_scores.csv` | Validation performance for each candidate model |
| `test_scores.csv` | Reserved test-set results for the baseline and selected model |
| `holdout_predictions.csv` | Actual prices, predictions and residuals for test listings |
| `split_assignments.csv` | Train, validation and test assignment for each listing |

The numerical files are generated with:

```bash
python train.py
```

The test set is not used to select the model.

## Dataset figures

Generated with `python analyse.py`:

| Figure | Purpose |
| --- | --- |
| `price_distribution.png` | Distribution of nightly prices, displayed through the 99th percentile |
| `median_price_by_borough.png` | Median nightly price and listing count for each borough |
| `price_by_room_type.png` | Price distributions across room types |
| `neighbourhood_median_prices.png` | Highest median-price neighbourhoods subject to a minimum sample size |

These plots describe the dataset rather than model performance.

## Model-diagnostic figures

| Figure | Purpose |
| --- | --- |
| `predicted_vs_actual.png` | Compares model predictions with observed test prices |
| `residuals.png` | Dollar error, defined as actual minus predicted price, against predicted price |
| `log_residual_distribution.png` | Distribution of relative prediction error on the log-price scale |

A point above zero in the residual plot means the model underpredicted the listing. A point below zero means it overpredicted the listing.

For the log-price residual,

```text
log(1 + actual) - log(1 + prediction)
```

zero indicates an exact prediction, positive values indicate underprediction and negative values indicate overprediction.

## Regenerating the reports

After preparing the data:

```bash
python train.py
python analyse.py
```

`train.py` recreates the numerical model results and holdout predictions. `analyse.py` then recreates the figures from those saved outputs without retraining the model.
