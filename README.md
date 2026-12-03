# Stock Price Predictor

An interactive Streamlit dashboard for exploring Yahoo Finance adjusted closing
prices and predicting the next trading session with the same Linear Regression
method used in `project.ipynb`.

The model uses the adjusted close, 5- and 20-session moving averages, and
one-session return to estimate the next adjusted close. Evaluation uses a
chronological 80/20 holdout and compares Linear Regression with a last-close
baseline. The application refits only on observations available before each
prediction; later holdout values are not used in training.

## Run locally

Python 3.10 or later is recommended. From this project directory:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

In the sidebar, enter a ticker (the default is `RELIANCE.NS`), choose a
historical date range, and select **Update dashboard**. Yahoo Finance data is
retrieved on demand and cached for up to six hours. An internet connection is
required; data is not bundled with the project.

The original notebook can still be run separately:

```powershell
jupyter notebook project.ipynb
```

## Deploy on Streamlit Community Cloud

1. Publish this project folder to a GitHub repository when ready.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app
   from the repository and select `app.py` as the entry point (or use the
   project-relative path if the project is nested in a larger repository).
3. Deploy. Cloud reads dependencies from this folder's `requirements.txt`.
   No credentials or local dataset files are needed.

The deployed app needs outbound network access to Yahoo Finance. Provider
availability, rate limits, and ticker coverage can affect data retrieval. The
dashboard reports unavailable or insufficient data rather than fabricating a
forecast.

## Results and interpretation

The dashboard displays two distinct kinds of results:

- **Current dashboard results:** fetched prices, selected-period holdout
  metrics, and the next-session estimate are calculated at runtime for the
  selected ticker and date range.
- **Saved notebook reference:** the recorded RELIANCE.NS results are MAE
  ₹12.40, RMSE ₹16.45, and R² 0.978 for Linear Regression; the last-close
  baseline scored MAE ₹12.39, RMSE ₹16.40, and R² 0.978. The saved forecast was
  ₹1,562.20 as of 2025-12-31. These are historical notebook outputs, not
  current predictions or guaranteed future performance.

Yahoo Finance's auto-adjusted `Close` is used as the adjusted closing price.
Prices and error metrics are in the quote currency returned for the ticker;
the app does not convert currencies.

## Disclaimer

For educational purposes only. Predictions are not financial advice, not a
recommendation to buy or sell, and are not a guarantee of future performance.
