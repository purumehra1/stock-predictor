"""
Configuration file for Stock Price Predictor
All hyperparameters and settings in one place.
"""

# ─── Data Settings ───────────────────────────────────────────────────────────
TICKER = "RELIANCE.NS"         # Default stock ticker (NSE format)
PERIOD = "2y"                  # Data period: 1y, 2y, 5y, max
INTERVAL = "1d"                # Candle interval: 1d, 1h, 15m

# ─── Feature Settings ────────────────────────────────────────────────────────
WINDOW_SIZE = 60               # Lookback window (trading days)
PREDICT_DAYS = [1, 3, 5]       # Forecast horizons (days ahead)
TRAIN_SPLIT = 0.80             # 80% train, 20% test
VALIDATION_SPLIT = 0.10        # 10% of train as validation

# ─── Technical Indicator Settings ────────────────────────────────────────────
RSI_PERIOD = 14
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
BB_PERIOD = 20
BB_STD = 2
EMA_PERIODS = [9, 21, 50]
SMA_PERIOD = 200
ATR_PERIOD = 14

# ─── Model Hyperparameters ───────────────────────────────────────────────────
LSTM_UNITS = [128, 64, 32]     # Units per LSTM layer
DROPOUT_RATE = 0.2
DENSE_UNITS = 16
LEARNING_RATE = 0.001
BATCH_SIZE = 32
EPOCHS = 100
EARLY_STOPPING_PATIENCE = 10
REDUCE_LR_PATIENCE = 5
REDUCE_LR_FACTOR = 0.5

# ─── Paths ───────────────────────────────────────────────────────────────────
MODEL_SAVE_PATH = "models/lstm_model.keras"
SCALER_SAVE_PATH = "models/scaler.pkl"
RESULTS_DIR = "results/"
DATA_DIR = "data/"

# ─── Random Seed ─────────────────────────────────────────────────────────────
SEED = 42
