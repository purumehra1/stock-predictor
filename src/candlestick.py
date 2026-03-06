"""
Candlestick Pattern Detection Module
Detects common candlestick patterns from OHLCV data.
Uses mathematical definitions (no TA-Lib dependency).
"""

import pandas as pd
import numpy as np


def detect_doji(df: pd.DataFrame, threshold: float = 0.001) -> pd.Series:
    """
    Doji: Open ≈ Close (very small body relative to range).
    Signals indecision / potential reversal.
    """
    body = abs(df['Close'] - df['Open'])
    range_ = df['High'] - df['Low']
    return ((body / range_.replace(0, np.nan)) < threshold).astype(int)


def detect_hammer(df: pd.DataFrame) -> pd.Series:
    """
    Hammer: Small body at top, long lower shadow (2x body), tiny upper shadow.
    Bullish reversal signal at downtrend lows.
    """
    body = abs(df['Close'] - df['Open'])
    lower_shadow = df[['Open', 'Close']].min(axis=1) - df['Low']
    upper_shadow = df['High'] - df[['Open', 'Close']].max(axis=1)
    
    is_hammer = (
        (lower_shadow >= 2 * body) &
        (upper_shadow <= 0.1 * body.replace(0, np.nan)) &
        (body > 0)
    )
    return is_hammer.astype(int)


def detect_shooting_star(df: pd.DataFrame) -> pd.Series:
    """
    Shooting Star: Small body at bottom, long upper shadow (2x body), tiny lower shadow.
    Bearish reversal signal at uptrend highs.
    """
    body = abs(df['Close'] - df['Open'])
    upper_shadow = df['High'] - df[['Open', 'Close']].max(axis=1)
    lower_shadow = df[['Open', 'Close']].min(axis=1) - df['Low']
    
    is_shooting_star = (
        (upper_shadow >= 2 * body) &
        (lower_shadow <= 0.1 * body.replace(0, np.nan)) &
        (body > 0)
    )
    return is_shooting_star.astype(int)


def detect_bullish_engulfing(df: pd.DataFrame) -> pd.Series:
    """
    Bullish Engulfing: Current bullish candle body completely engulfs previous bearish body.
    Strong bullish reversal signal.
    """
    prev_open = df['Open'].shift(1)
    prev_close = df['Close'].shift(1)
    
    prev_bearish = prev_close < prev_open
    curr_bullish = df['Close'] > df['Open']
    engulfs = (df['Open'] < prev_close) & (df['Close'] > prev_open)
    
    return (prev_bearish & curr_bullish & engulfs).astype(int)


def detect_bearish_engulfing(df: pd.DataFrame) -> pd.Series:
    """
    Bearish Engulfing: Current bearish candle completely engulfs previous bullish body.
    Strong bearish reversal signal.
    """
    prev_open = df['Open'].shift(1)
    prev_close = df['Close'].shift(1)
    
    prev_bullish = prev_close > prev_open
    curr_bearish = df['Close'] < df['Open']
    engulfs = (df['Open'] > prev_close) & (df['Close'] < prev_open)
    
    return (prev_bullish & curr_bearish & engulfs).astype(int)


def detect_morning_star(df: pd.DataFrame) -> pd.Series:
    """
    Morning Star: 3-candle pattern — bearish, small body (gap down), bullish close > 50% of day 1.
    Strong bullish reversal.
    """
    d1_bearish = df['Close'].shift(2) < df['Open'].shift(2)
    d2_small = abs(df['Close'].shift(1) - df['Open'].shift(1)) < 0.003 * df['Close'].shift(1)
    d3_bullish = df['Close'] > df['Open']
    d3_recovers = df['Close'] > (df['Open'].shift(2) + df['Close'].shift(2)) / 2
    
    return (d1_bearish & d2_small & d3_bullish & d3_recovers).astype(int)


def detect_evening_star(df: pd.DataFrame) -> pd.Series:
    """
    Evening Star: 3-candle pattern — bullish, small body (gap up), bearish close < 50% of day 1.
    Strong bearish reversal.
    """
    d1_bullish = df['Close'].shift(2) > df['Open'].shift(2)
    d2_small = abs(df['Close'].shift(1) - df['Open'].shift(1)) < 0.003 * df['Close'].shift(1)
    d3_bearish = df['Close'] < df['Open']
    d3_drops = df['Close'] < (df['Open'].shift(2) + df['Close'].shift(2)) / 2
    
    return (d1_bullish & d2_small & d3_bearish & d3_drops).astype(int)


def add_candlestick_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add all candlestick pattern columns to the DataFrame.
    1 = pattern detected, 0 = not detected.
    """
    df = df.copy()
    
    df['Pattern_Doji'] = detect_doji(df)
    df['Pattern_Hammer'] = detect_hammer(df)
    df['Pattern_ShootingStar'] = detect_shooting_star(df)
    df['Pattern_BullEngulf'] = detect_bullish_engulfing(df)
    df['Pattern_BearEngulf'] = detect_bearish_engulfing(df)
    df['Pattern_MorningStar'] = detect_morning_star(df)
    df['Pattern_EveningStar'] = detect_evening_star(df)
    
    # Composite signal: +1 = bullish, -1 = bearish, 0 = neutral
    df['Candlestick_Signal'] = (
        df['Pattern_Hammer'] + 
        df['Pattern_BullEngulf'] + 
        df['Pattern_MorningStar'] -
        df['Pattern_ShootingStar'] - 
        df['Pattern_BearEngulf'] - 
        df['Pattern_EveningStar']
    )
    
    patterns_detected = {
        'Doji': df['Pattern_Doji'].sum(),
        'Hammer': df['Pattern_Hammer'].sum(),
        'ShootingStar': df['Pattern_ShootingStar'].sum(),
        'BullishEngulfing': df['Pattern_BullEngulf'].sum(),
        'BearishEngulfing': df['Pattern_BearEngulf'].sum(),
        'MorningStar': df['Pattern_MorningStar'].sum(),
        'EveningStar': df['Pattern_EveningStar'].sum(),
    }
    print("✅ Candlestick Patterns Detected:")
    for pattern, count in patterns_detected.items():
        print(f"   {pattern}: {count}")
    
    return df


if __name__ == "__main__":
    from data_loader import fetch_stock_data
    df = fetch_stock_data()
    df = add_candlestick_patterns(df)
    print(df[['Pattern_Doji', 'Pattern_Hammer', 'Pattern_BullEngulf', 'Candlestick_Signal']].tail(10))
