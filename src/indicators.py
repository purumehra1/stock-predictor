"""
Technical Indicators Module
Computes RSI, MACD, Bollinger Bands, EMA, ATR, OBV, Stochastic, VWAP.
"""

import pandas as pd
import numpy as np
import ta
from config import (
    RSI_PERIOD, MACD_FAST, MACD_SLOW, MACD_SIGNAL,
    BB_PERIOD, BB_STD, EMA_PERIODS, SMA_PERIOD, ATR_PERIOD
)


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute and add all technical indicators to the DataFrame.
    
    Args:
        df: OHLCV DataFrame with columns: Open, High, Low, Close, Volume
    
    Returns:
        DataFrame with all technical indicators added
    """
    df = df.copy()
    close = df['Close']
    high = df['High']
    low = df['Low']
    volume = df['Volume']

    # ─── Trend Indicators ────────────────────────────────────────────────────
    for period in EMA_PERIODS:
        df[f'EMA_{period}'] = ta.trend.EMAIndicator(close, window=period).ema_indicator()
    
    df[f'SMA_{SMA_PERIOD}'] = ta.trend.SMAIndicator(close, window=SMA_PERIOD).sma_indicator()

    # Price relative to moving averages (ratio — scale-invariant)
    df['Price_to_EMA9'] = close / df['EMA_9']
    df['Price_to_EMA21'] = close / df['EMA_21']
    df['Price_to_SMA200'] = close / df[f'SMA_{SMA_PERIOD}']
    
    # MACD
    macd_indicator = ta.trend.MACD(
        close, window_fast=MACD_FAST, window_slow=MACD_SLOW, window_sign=MACD_SIGNAL
    )
    df['MACD'] = macd_indicator.macd()
    df['MACD_Signal'] = macd_indicator.macd_signal()
    df['MACD_Histogram'] = macd_indicator.macd_diff()

    # ─── Momentum Indicators ─────────────────────────────────────────────────
    df['RSI'] = ta.momentum.RSIIndicator(close, window=RSI_PERIOD).rsi()
    
    stoch = ta.momentum.StochasticOscillator(high, low, close)
    df['Stoch_K'] = stoch.stoch()
    df['Stoch_D'] = stoch.stoch_signal()

    # ─── Volatility Indicators ───────────────────────────────────────────────
    bb = ta.volatility.BollingerBands(close, window=BB_PERIOD, window_dev=BB_STD)
    df['BB_High'] = bb.bollinger_hband()
    df['BB_Low'] = bb.bollinger_lband()
    df['BB_Mid'] = bb.bollinger_mavg()
    df['BB_Width'] = (df['BB_High'] - df['BB_Low']) / df['BB_Mid']  # Normalized bandwidth
    df['BB_Position'] = (close - df['BB_Low']) / (df['BB_High'] - df['BB_Low'])  # 0=bottom, 1=top
    
    df['ATR'] = ta.volatility.AverageTrueRange(high, low, close, window=ATR_PERIOD).average_true_range()
    df['ATR_Pct'] = df['ATR'] / close  # ATR as % of price

    # ─── Volume Indicators ───────────────────────────────────────────────────
    df['OBV'] = ta.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume()
    df['OBV_EMA'] = df['OBV'].ewm(span=9).mean()
    df['Volume_MA'] = volume.rolling(window=20).mean()
    df['Volume_Ratio'] = volume / df['Volume_MA']  # Volume vs 20-day average

    # ─── Price Action Features ───────────────────────────────────────────────
    df['High_Low_Pct'] = (high - low) / close   # Daily range as % of close
    df['Open_Close_Pct'] = (close - df['Open']) / df['Open']  # Day's move
    df['Returns'] = close.pct_change()
    df['Returns_5d'] = close.pct_change(5)
    df['Returns_20d'] = close.pct_change(20)
    
    # Volatility (rolling std of returns)
    df['Volatility_10d'] = df['Returns'].rolling(10).std()
    df['Volatility_20d'] = df['Returns'].rolling(20).std()

    # Drop NaN rows from indicator lookback periods
    df = df.dropna()
    
    print(f"✅ Added {len(df.columns) - 5} technical indicators | {len(df)} rows remaining")
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return list of feature column names (exclude raw OHLCV for modeling)."""
    exclude = ['Open', 'High', 'Low', 'Close', 'Volume']
    return [col for col in df.columns if col not in exclude]


if __name__ == "__main__":
    from data_loader import fetch_stock_data
    df = fetch_stock_data()
    df = add_all_indicators(df)
    print(f"\nFeatures: {get_feature_columns(df)}")
    print(f"Total features: {len(get_feature_columns(df))}")
