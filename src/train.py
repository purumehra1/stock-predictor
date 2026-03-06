"""
Training Pipeline
Preprocesses data, trains LSTM model, saves weights and scaler.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
import pickle
import os

from data_loader import fetch_stock_data, add_returns, create_sequences, train_val_test_split
from indicators import add_all_indicators, get_feature_columns
from candlestick import add_candlestick_patterns
from model import build_lstm_model, get_callbacks
from config import (
    TICKER, PERIOD, WINDOW_SIZE, PREDICT_DAYS,
    SCALER_SAVE_PATH, DATA_DIR, SEED
)


def prepare_data(ticker: str = TICKER, period: str = PERIOD):
    """
    Full data preparation pipeline.
    Returns scaled sequences ready for LSTM training.
    """
    print("=" * 60)
    print(f"📊 Preparing data for {ticker}")
    print("=" * 60)
    
    # Step 1: Fetch raw data
    df = fetch_stock_data(ticker, period)
    
    # Step 2: Add returns and price action features
    df = add_returns(df)
    
    # Step 3: Add technical indicators
    df = add_all_indicators(df)
    
    # Step 4: Add candlestick patterns
    df = add_candlestick_patterns(df)
    
    print(f"\n📐 Final dataset shape: {df.shape}")
    
    # Step 5: Create target — future close prices (1d, 3d, 5d ahead)
    targets = pd.DataFrame()
    for d in PREDICT_DAYS:
        targets[f'Target_{d}d'] = df['Close'].shift(-d)
    
    # Remove rows where target is NaN (last PREDICT_DAYS rows)
    max_horizon = max(PREDICT_DAYS)
    df = df.iloc[:-max_horizon]
    targets = targets.iloc[:-max_horizon]
    
    # Step 6: Select features (Close + all indicators)
    feature_cols = ['Close'] + get_feature_columns(df)
    features = df[feature_cols].values
    target_values = targets.values
    
    # Step 7: Scale features (RobustScaler handles outliers well)
    scaler = RobustScaler()
    features_scaled = scaler.fit_transform(features)
    
    # Scale targets separately (only Close price column)
    target_scaler = RobustScaler()
    target_scaled = target_scaler.fit_transform(target_values)
    
    # Save scalers
    os.makedirs(os.path.dirname(SCALER_SAVE_PATH), exist_ok=True)
    with open(SCALER_SAVE_PATH, 'wb') as f:
        pickle.dump({'feature_scaler': scaler, 'target_scaler': target_scaler}, f)
    print(f"💾 Scalers saved to {SCALER_SAVE_PATH}")
    
    # Step 8: Create sequences
    X, y = create_sequences(features_scaled, target_scaled, WINDOW_SIZE)
    print(f"\n📦 Sequence shapes: X={X.shape}, y={y.shape}")
    
    # Step 9: Train/val/test split
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(X, y)
    print(f"🔀 Split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test, target_scaler, df


def train(ticker: str = TICKER, period: str = PERIOD):
    """
    Full training pipeline.
    """
    np.random.seed(SEED)
    
    X_train, X_val, X_test, y_train, y_val, y_test, target_scaler, df = prepare_data(ticker, period)
    
    print("\n" + "=" * 60)
    print("🧠 Building LSTM Model")
    print("=" * 60)
    model = build_lstm_model(
        input_shape=(X_train.shape[1], X_train.shape[2]),
        output_size=len(PREDICT_DAYS)
    )
    model.summary()
    
    print("\n" + "=" * 60)
    print("🏋️ Training Started")
    print("=" * 60)
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=32,
        callbacks=get_callbacks(),
        verbose=1
    )
    
    print("\n✅ Training complete!")
    print(f"Best val_loss: {min(history.history['val_loss']):.6f}")
    
    return model, X_test, y_test, target_scaler, df, history


if __name__ == "__main__":
    import sys
    ticker = sys.argv[1] if len(sys.argv) > 1 else TICKER
    model, X_test, y_test, scaler, df, history = train(ticker)
    print(f"\n🎯 Model trained. Run evaluate.py to see results.")
