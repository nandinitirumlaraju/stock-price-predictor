# Stock Price Predictor

Predict the next trading session's adjusted closing price for `RELIANCE.NS` using linear regression and historical Yahoo Finance data. The notebook engineers close, 5-day and 20-day moving averages, and daily return features. It evaluates a chronological 80/20 holdout against a last-close baseline.

## Setup and use

Use Python with Jupyter Notebook or Google Colab. From this project directory, install the listed dependencies:

```bash
python -m pip install -r requirements.txt
```

Open `project.ipynb` and run its cells. An internet connection is needed to retrieve price history from Yahoo Finance. The notebook downloads data for `RELIANCE.NS` from 2020-01-01 through 2025-12-31; the end date is exclusive. No dataset is bundled.

## Recorded results

The notebook's saved outputs report these chronological holdout metrics:

| Model | MAE (INR) | RMSE (INR) | R² |
|---|---:|---:|---:|
| Linear regression | 12.40 | 16.45 | 0.978 |
| Last-close baseline | 12.39 | 16.40 | 0.978 |

The saved forecast uses data through 2025-12-31 and estimates an adjusted close of INR 1,562.20 for the next trading session. These are the notebook's recorded outputs, not a current forecast. The notebook also contains the actual-versus-predicted chart. Results can differ when rerun because the price history is fetched from an external data provider.

## Disclaimer

For educational purposes only; not investment advice. A historical holdout result does not guarantee future performance.
