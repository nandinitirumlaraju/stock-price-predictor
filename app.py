from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from yfinance.exceptions import YFException


DEFAULT_TICKER = "RELIANCE.NS"
DEFAULT_START = date(2020, 1, 1)
FEATURES = ["close", "ma5", "ma20", "return1"]
MIN_TRAIN_ROWS = 20
MIN_EVALUATION_ROWS = 30


class PriceDataError(ValueError):
    """Raised when Yahoo Finance returns no usable price data."""


@dataclass(frozen=True)
class PredictionAnalysis:
    history: pd.DataFrame
    holdout: pd.DataFrame
    metrics: dict[str, float]
    baseline_metrics: dict[str, float]
    training_rows: int
    test_rows: int
    as_of_date: pd.Timestamp
    as_of_price: float
    forecast_price: float


def normalize_ticker(value: str) -> str:
    ticker = value.strip().upper()
    if not ticker or len(ticker) > 20 or not re.fullmatch(r"[A-Z0-9.^=_&-]+", ticker):
        raise ValueError(
            "Enter a valid ticker symbol using letters, numbers, or common "
            "market-symbol characters (for example, RELIANCE.NS or AAPL)."
        )
    return ticker


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def fetch_price_history(
    ticker: str, download_start: str, download_end: str
) -> pd.DataFrame:
    try:
        prices = yf.download(
            ticker,
            start=download_start,
            end=download_end,
            auto_adjust=True,
            progress=False,
            threads=False,
        )
    except (ConnectionError, OSError, TimeoutError, ValueError, YFException) as error:
        raise PriceDataError(
            f"Yahoo Finance could not retrieve {ticker}: {error}"
        ) from error
    if prices.empty:
        raise PriceDataError(
            f"No price history was returned for {ticker}. Check the symbol, "
            "date range, and Yahoo Finance availability."
        )
    return prices


def extract_adjusted_close(prices: pd.DataFrame, ticker: str) -> pd.Series:
    has_close_column = (
        "Close" in prices.columns.get_level_values(0)
        if isinstance(prices.columns, pd.MultiIndex)
        else "Close" in prices.columns
    )
    if not has_close_column:
        raise PriceDataError("The downloaded data does not contain closing prices.")

    close = prices["Close"]
    if isinstance(close, pd.DataFrame):
        if ticker in close.columns:
            close = close[ticker]
        elif close.shape[1] == 1:
            close = close.iloc[:, 0]
        else:
            raise PriceDataError(
                f"Yahoo Finance returned ambiguous closing-price data for {ticker}."
            )

    close = pd.to_numeric(close, errors="coerce").dropna().astype(float)
    if close.empty:
        raise PriceDataError(
            f"No usable closing prices were returned for {ticker}."
        )
    close.index = pd.DatetimeIndex(pd.to_datetime(close.index))
    if close.index.tz is not None:
        close.index = close.index.tz_localize(None)
    close = close[~close.index.duplicated(keep="last")].sort_index()
    close.name = "close"
    return close


def build_feature_frame(close: pd.Series) -> pd.DataFrame:
    close = close.sort_index()
    frame = pd.DataFrame({"close": close})
    frame["ma5"] = close.rolling(5).mean()
    frame["ma20"] = close.rolling(20).mean()
    frame["return1"] = close.pct_change(fill_method=None)
    frame["target"] = close.shift(-1)
    frame["target_date"] = pd.Series(frame.index, index=frame.index).shift(-1)
    return frame


def analyze_price_history(
    close: pd.Series, start_date: date, end_date: date
) -> PredictionAnalysis:
    frame = build_feature_frame(close)
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    available_features = frame.dropna(subset=FEATURES)
    selected_features = available_features.loc[
        (available_features.index >= start) & (available_features.index <= end)
    ]
    if selected_features.empty:
        raise ValueError(
            "There are no usable prices in the selected range. Choose a longer "
            "range that includes at least 20 prior trading sessions."
        )

    as_of_date = pd.Timestamp(selected_features.index[-1])
    as_of_row = selected_features.tail(1)
    supervised = frame.dropna(subset=[*FEATURES, "target", "target_date"])
    selected = supervised.loc[
        (supervised.index >= start)
        & (supervised.index <= end)
        & (supervised["target_date"] <= end)
    ]
    if len(selected) < MIN_EVALUATION_ROWS:
        raise ValueError(
            f"Only {len(selected)} labeled observations are available in this "
            f"date range. Select a longer period (at least {MIN_EVALUATION_ROWS} "
            "observations are required for a useful chronological holdout)."
        )

    split_at = int(len(selected) * 0.8)
    train = selected.iloc[:split_at]
    test = selected.iloc[split_at:]
    if len(train) < MIN_TRAIN_ROWS or test.empty:
        raise ValueError(
            "The selected range is too short for a chronological training and "
            "evaluation split. Choose a longer period."
        )

    evaluation_model = LinearRegression()
    evaluation_model.fit(train[FEATURES], train["target"])
    predicted = evaluation_model.predict(test[FEATURES])
    actual = test["target"].to_numpy(dtype=float)
    baseline = test["close"].to_numpy(dtype=float)

    holdout = pd.DataFrame(
        {
            "Actual": actual,
            "Linear regression": predicted,
            "Last-close baseline": baseline,
        },
        index=pd.DatetimeIndex(pd.to_datetime(test["target_date"])),
    )
    holdout.index.name = "Target date"
    metrics = {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R²": float(r2_score(actual, predicted)),
    }
    baseline_metrics = {
        "MAE": float(mean_absolute_error(actual, baseline)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, baseline))),
        "R²": float(r2_score(actual, baseline)),
    }

    forecast_train = supervised.loc[
        (supervised.index >= start)
        & (supervised.index < as_of_date)
        & (supervised["target_date"] <= as_of_date)
    ]
    if len(forecast_train) < MIN_TRAIN_ROWS:
        raise ValueError(
            "There is not enough earlier data in this date range to train a "
            "next-session forecast. Choose a longer period."
        )
    forecast_model = LinearRegression()
    forecast_model.fit(forecast_train[FEATURES], forecast_train["target"])
    forecast_price = float(forecast_model.predict(as_of_row[FEATURES])[0])

    history = pd.DataFrame(
        {
            "Adjusted close": selected_features["close"],
            "20-day average": selected_features["ma20"],
        }
    )
    return PredictionAnalysis(
        history=history,
        holdout=holdout,
        metrics=metrics,
        baseline_metrics=baseline_metrics,
        training_rows=len(train),
        test_rows=len(test),
        as_of_date=as_of_date,
        as_of_price=float(as_of_row["close"].iloc[0]),
        forecast_price=forecast_price,
    )


def format_price(value: float, ticker: str) -> str:
    if ticker.endswith((".NS", ".BO")):
        return f"₹{value:,.2f}"
    return f"{value:,.2f}"


def main() -> None:
    st.set_page_config(
        page_title="Stock Price Predictor",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
        [data-testid="stMetric"] {
            background: rgba(31, 119, 180, 0.06);
            border: 1px solid rgba(31, 119, 180, 0.14);
            padding: 1rem; border-radius: 0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    today = date.today()
    default_end = today
    default_start = min(DEFAULT_START, today - timedelta(days=60))
    if "stock_query" not in st.session_state:
        st.session_state["stock_query"] = (
            DEFAULT_TICKER,
            default_start,
            default_end,
        )

    with st.sidebar:
        st.title("Stock Price Predictor")
        st.write(
            "Explore adjusted share prices and a next-session estimate from a "
            "linear regression model."
        )
        with st.form("stock_filters"):
            ticker_input = st.text_input(
                "Stock ticker",
                value=DEFAULT_TICKER,
                key="ticker_input",
                help="Examples: RELIANCE.NS, TCS.NS, AAPL, or MSFT.",
            )
            date_range = st.date_input(
                "Historical date range",
                value=(default_start, default_end),
                min_value=date(1990, 1, 1),
                max_value=today,
                format="YYYY-MM-DD",
                key="date_range",
            )
            submitted = st.form_submit_button(
                "Update dashboard", type="primary", width="stretch"
            )

        if submitted:
            try:
                ticker = normalize_ticker(ticker_input)
                if not isinstance(date_range, (tuple, list)) or len(date_range) != 2:
                    raise ValueError("Select both a start date and an end date.")
                start_date, end_date = date_range
                if start_date > end_date:
                    raise ValueError("The start date must be on or before the end date.")
                st.session_state["stock_query"] = (
                    ticker,
                    start_date,
                    end_date,
                )
                st.session_state["stock_query_error"] = ""
            except ValueError as error:
                st.session_state["stock_query_error"] = str(error)

        st.markdown("---")
        st.subheader("Methodology")
        st.write(
            "Yahoo Finance auto-adjusted closing prices feed a linear regression "
            "model using the close, 5- and 20-session moving averages, and "
            "one-session return. The target is the next trading session's close."
        )
        st.write(
            "Evaluation uses a chronological 80/20 split. The model is trained "
            "only on earlier rows; the last-close baseline carries the current "
            "close forward."
        )
        st.subheader("Limitations")
        st.write(
            "Prices are supplied by Yahoo Finance and can be delayed, incomplete, "
            "or unavailable. This simple model omits market events, fundamentals, "
            "and transaction costs. A historical holdout does not predict future "
            "performance."
        )
        st.warning(
            "For educational purposes only. This application is not financial "
            "advice and is not a recommendation to buy or sell."
        )

    st.title("Market overview")
    st.caption(
        "Historical prices, a leakage-aware holdout, and a next-session estimate "
        "for the selected ticker."
    )

    query_error = st.session_state.get("stock_query_error", "")
    if query_error:
        st.error(query_error)
        st.stop()

    ticker, start_date, end_date = st.session_state["stock_query"]
    download_start = start_date - timedelta(days=60)
    download_end = end_date + timedelta(days=1)
    try:
        with st.spinner(f"Loading {ticker} price history from Yahoo Finance..."):
            prices = fetch_price_history(
                ticker, download_start.isoformat(), download_end.isoformat()
            )
            close = extract_adjusted_close(prices, ticker)
    except (PriceDataError, ConnectionError, OSError, TimeoutError, ValueError) as error:
        st.error(
            f"Could not load usable price history for {ticker}. Check the ticker, "
            "date range, network connection, or Yahoo Finance availability."
        )
        st.caption(f"Details: {error}")
        st.stop()

    try:
        analysis = analyze_price_history(close, start_date, end_date)
    except ValueError as error:
        st.warning(str(error))
        st.stop()

    price_unit = (
        "Adjusted close (INR)"
        if ticker.endswith((".NS", ".BO"))
        else "Adjusted close (quote currency)"
    )
    st.markdown(
        f"**{ticker}** &nbsp; · &nbsp; {start_date:%b %d, %Y} – "
        f"{end_date:%b %d, %Y} &nbsp; · &nbsp; "
        f"Last available close: {analysis.as_of_date:%b %d, %Y}"
    )
    st.caption(
        f"Prices use Yahoo Finance auto-adjusted `Close` values, quoted in the "
        f"market's currency ({price_unit}). No currency conversion is applied."
    )

    metric_columns = st.columns(4)
    metric_columns[0].metric(
        f"{price_unit} · {analysis.as_of_date:%b %d}",
        format_price(analysis.as_of_price, ticker),
    )
    metric_columns[1].metric(
        "Next-session estimate",
        format_price(analysis.forecast_price, ticker),
        help=(
            f"New forecast generated from data through "
            f"{analysis.as_of_date:%Y-%m-%d}. It is not the saved notebook forecast."
        ),
    )
    metric_columns[2].metric("Holdout MAE", format_price(analysis.metrics["MAE"], ticker))
    metric_columns[3].metric("Holdout R²", f'{analysis.metrics["R²"]:.3f}')

    price_figure = go.Figure()
    price_figure.add_trace(
        go.Scatter(
            x=analysis.history.index,
            y=analysis.history["Adjusted close"],
            name="Adjusted close",
            mode="lines",
            line={"color": "#1769aa", "width": 2},
        )
    )
    price_figure.add_trace(
        go.Scatter(
            x=analysis.history.index,
            y=analysis.history["20-day average"],
            name="20-session average",
            mode="lines",
            line={"color": "#f59e0b", "width": 1.5},
        )
    )
    price_figure.update_layout(
        title=f"{ticker} · adjusted closing price",
        xaxis_title="Trading date",
        yaxis_title=price_unit,
        hovermode="x unified",
        legend_title="Series",
        template="plotly_white",
        margin={"l": 10, "r": 10, "t": 55, "b": 10},
    )
    st.plotly_chart(price_figure, width="stretch")

    st.subheader("Chronological holdout: actual vs predicted")
    st.caption(
        f"Linear Regression trained on {analysis.training_rows:,} earlier rows and "
        f"evaluated on {analysis.test_rows:,} later rows "
        f"({analysis.holdout.index.min():%Y-%m-%d} to "
        f"{analysis.holdout.index.max():%Y-%m-%d}). "
        "These metrics are newly calculated for the selected ticker and range."
    )
    prediction_figure = go.Figure()
    for column, color in (
        ("Actual", "#111827"),
        ("Linear regression", "#1769aa"),
        ("Last-close baseline", "#d97706"),
    ):
        prediction_figure.add_trace(
            go.Scatter(
                x=analysis.holdout.index,
                y=analysis.holdout[column],
                name=column,
                mode="lines",
                line={"color": color, "width": 1.8},
            )
        )
    prediction_figure.update_layout(
        title="Out-of-sample next-session prices",
        xaxis_title="Target trading date",
        yaxis_title=price_unit,
        hovermode="x unified",
        template="plotly_white",
        margin={"l": 10, "r": 10, "t": 55, "b": 10},
    )
    st.plotly_chart(prediction_figure, width="stretch")

    result_columns = st.columns(3)
    for column, name in zip(result_columns, ("MAE", "RMSE", "R²")):
        column.metric(name, f'{analysis.metrics[name]:.4f}')
    st.caption(
        "Last-close baseline on the same holdout: "
        f"MAE {analysis.baseline_metrics['MAE']:.4f}, "
        f"RMSE {analysis.baseline_metrics['RMSE']:.4f}, "
        f"R² {analysis.baseline_metrics['R²']:.4f}. "
        "MAE and RMSE are in the ticker's quote currency."
    )

    with st.expander("Saved notebook results · historical reference only"):
        st.info(
            "These are the notebook's recorded results for RELIANCE.NS, not "
            "metrics or a prediction generated by the current dashboard."
        )
        notebook_columns = st.columns(3)
        notebook_columns[0].metric("Notebook linear regression MAE", "₹12.40")
        notebook_columns[1].metric("Notebook linear regression RMSE", "₹16.45")
        notebook_columns[2].metric("Notebook linear regression R²", "0.978")
        st.write(
            "Saved last-close baseline: MAE ₹12.39, RMSE ₹16.40, R² 0.978. "
            "The notebook's saved next-session estimate was ₹1,562.20 as of "
            "2025-12-31. These values are preserved as historical outputs and "
            "are not current market data."
        )


if __name__ == "__main__":
    main()
