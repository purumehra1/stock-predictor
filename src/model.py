"""
LSTM Model Architecture
Multi-layer LSTM with dropout for stock price prediction.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
import os
from config import (
    LSTM_UNITS, DROPOUT_RATE, DENSE_UNITS, LEARNING_RATE,
    BATCH_SIZE, EPOCHS, EARLY_STOPPING_PATIENCE, REDUCE_LR_PATIENCE,
    REDUCE_LR_FACTOR, MODEL_SAVE_PATH, SEED
)

tf.random.set_seed(SEED)
np.random.seed(SEED)


def build_lstm_model(input_shape: tuple, output_size: int) -> keras.Model:
    """
    Build multi-layer LSTM model.
    
    Args:
        input_shape: (window_size, n_features)
        output_size: Number of forecast steps (e.g., 3 for 1d, 3d, 5d)
    
    Returns:
        Compiled Keras model
    """
    model = keras.Sequential(name="StockLSTM")
    
    # Input layer
    model.add(keras.Input(shape=input_shape))
    
    # LSTM Layer 1 - captures long-range dependencies
    model.add(layers.LSTM(
        LSTM_UNITS[0],
        return_sequences=True,
        kernel_regularizer=keras.regularizers.l2(1e-4),
        name="lstm_1"
    ))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(DROPOUT_RATE, name="drop_1"))
    
    # LSTM Layer 2 - medium-range patterns
    model.add(layers.LSTM(
        LSTM_UNITS[1],
        return_sequences=True,
        kernel_regularizer=keras.regularizers.l2(1e-4),
        name="lstm_2"
    ))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(DROPOUT_RATE, name="drop_2"))
    
    # LSTM Layer 3 - short-range signals
    model.add(layers.LSTM(
        LSTM_UNITS[2],
        return_sequences=False,
        kernel_regularizer=keras.regularizers.l2(1e-4),
        name="lstm_3"
    ))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(DROPOUT_RATE, name="drop_3"))
    
    # Dense layers
    model.add(layers.Dense(DENSE_UNITS, activation='relu', name="dense_1"))
    model.add(layers.Dropout(0.1))
    model.add(layers.Dense(output_size, activation='linear', name="output"))
    
    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='huber',              # Robust to outliers (better than MSE for stock data)
        metrics=['mae']
    )
    
    return model


def get_callbacks(model_path: str = MODEL_SAVE_PATH) -> list:
    """Return training callbacks."""
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    return [
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=REDUCE_LR_FACTOR,
            patience=REDUCE_LR_PATIENCE,
            min_lr=1e-6,
            verbose=1
        ),
        callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=0
        ),
    ]


def load_model(model_path: str = MODEL_SAVE_PATH) -> keras.Model:
    """Load a saved model."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Train first.")
    return keras.models.load_model(model_path)


if __name__ == "__main__":
    # Test model build
    from config import WINDOW_SIZE, PREDICT_DAYS
    model = build_lstm_model(
        input_shape=(WINDOW_SIZE, 30),
        output_size=len(PREDICT_DAYS)
    )
    model.summary()
