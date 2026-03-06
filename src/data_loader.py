"""
Data Loader Module
Fetches historical stock data from Yahoo Finance and preprocesses it.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import os
from datetime import datetime
from config import (
    TICKER, PERIOD, INTERVAL, WINDOW_SIZE, TRAIN_SPLIT, 
    VALIDATION_SPLIT, SEED, DATA_DIR
)


def fetch_stock_data(ticker: str = TICKER, period: str = PERIOD, interval: str = INTERVAL) -> pd.DataFrame:
    """
    Fetch historical OHLCV data from Yahoo Finance.
    
    Args:
        ticker: Stock ticker symbol (e.g., 'RELIANCE.NS', 'TCS.NS', 'AAPL')
        period: Time period to fetch ('1y', '2y', '5y', 'max')
        interval: Candle interval ('1d', '1h', '15m')
    
    Returns:
        DataFrame with OHLCV data, indexed by date
    """
    print(f"📥 Fetching {period} of {interval} data for {ticker}...")
    
    stock = yf.Ticker(ticker)
    df = stock.history(period=period, interval=interval)
    
    if df.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'. Check the symbol.")
    
    # Clean up columns
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.dropna()
    
    print(f"✅ Fetched {len(df)} rows | Range: {df.index[0].date()} → {df.index[-1].date()}")
    
    # Save raw data
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(f"{DATA_DIR}{ticker.replace('.', '_')}_raw.csv")
    
    return df


def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Add daily returns and log returns."""
    df = df.copy()
    df['Returns'] = df['Close'].pct_change()
    df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))
    df['High_Low_Range'] = df['High'] - df['Low']
    df['Open_Close_Range'] = df['Close'] - df['Open']
    return df


def create_sequences(features: np.ndarray, targets: np.ndarray, window: int = WINDOW_SIZE):
    """
    Create sliding window sequences for LSTM input.
    
    Args:
        features: Scaled feature matrix (n_samples, n_features)
        targets: Target values (n_samples, n_targets)
        window: Lookback window size
    
    Returns:
        X: (n_samples, window, n_features)
        y: (n_samples, n_targets)
    """
    X, y = [], []
    for i in range(window, len(features)):
        X.append(features[i - window:i])
        y.append(targets[i])
    return np.array(X), np.array(y)


def train_val_test_split(X: np.ndarray, y: np.ndarray):
    """
    Split into train / validation / test sets (no shuffle — respects time order).
    
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    n = len(X)
    train_end = int(n * TRAIN_SPLIT)
    val_end = int(n * (TRAIN_SPLIT + VALIDATION_SPLIT))
    
    return (
        X[:train_end], X[train_end:val_end], X[val_end:],
        y[:train_end], y[train_end:val_end], y[val_end:]
    )


if __name__ == "__main__":
    df = fetch_stock_data()
    df = add_returns(df)
    print(df.tail())
    print(f"\nShape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
