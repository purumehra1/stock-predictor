# 📈 Stock Price Prediction using LSTM + Technical Indicators

> A deep learning model that combines LSTM neural networks with candlestick pattern recognition and technical indicators to predict short-term stock price movements.

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🎯 Overview

This project implements a **hybrid deep learning pipeline** for stock price prediction using:
- **LSTM (Long Short-Term Memory)** networks for sequential pattern learning
- **Candlestick pattern recognition** (Doji, Hammer, Engulfing, etc.)
- **Technical indicators** (RSI, MACD, Bollinger Bands, EMA)
- **Multi-step forecasting** — predicts next 1, 3, and 5 trading days

The model was trained and evaluated on **NSE/BSE Indian stocks** with real historical data via `yfinance`.

---

## 🚀 Features

- ✅ Automatic data fetching from Yahoo Finance (`yfinance`)
- ✅ 15+ technical indicators computed from raw OHLCV data
- ✅ Candlestick pattern detection using `ta-lib`
- ✅ Sliding window preprocessing for time-series modeling
- ✅ LSTM model with dropout regularization
- ✅ Evaluation metrics: MAE, RMSE, MAPE, Directional Accuracy
- ✅ Interactive visualizations with `plotly`
- ✅ Modular, clean codebase — easy to extend

---

## 📂 Project Structure

```
stock-predictor/
├── src/
│   ├── data_loader.py        # Fetches and preprocesses stock data
│   ├── indicators.py         # Computes technical indicators
│   ├── candlestick.py        # Candlestick pattern detection
│   ├── model.py              # LSTM model architecture
│   ├── train.py              # Training pipeline
│   ├── evaluate.py           # Evaluation & metrics
│   └── visualize.py          # Plotting predictions
├── notebooks/
│   └── EDA_and_Modeling.ipynb  # Full walkthrough notebook
├── models/                   # Saved trained model weights
├── results/                  # Prediction plots and metrics
├── requirements.txt
├── config.py                 # Hyperparameters and settings
└── main.py                   # Entry point
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.10+ | Core language |
| TensorFlow / Keras | LSTM model |
| `yfinance` | Stock data fetching |
| `pandas`, `numpy` | Data manipulation |
| `scikit-learn` | Preprocessing, metrics |
| `ta` (Technical Analysis) | RSI, MACD, Bollinger Bands |
| `plotly`, `matplotlib` | Visualizations |

---

## ⚙️ Setup & Installation

```bash
# Clone the repository
git clone https://github.com/purumehra1/stock-predictor.git
cd stock-predictor

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## 🏃 Quick Start

```python
# Fetch data, train, and predict in one command
python main.py --ticker RELIANCE.NS --period 2y --predict-days 5
```

### Or run the full notebook:
```bash
jupyter notebook notebooks/EDA_and_Modeling.ipynb
```

---

## 📊 Model Architecture

```
Input (60-day window, 20 features)
        ↓
LSTM Layer 1 (128 units, return_sequences=True)
        ↓
Dropout (0.2)
        ↓
LSTM Layer 2 (64 units, return_sequences=True)
        ↓
Dropout (0.2)
        ↓
LSTM Layer 3 (32 units)
        ↓
Dropout (0.2)
        ↓
Dense (16 units, ReLU)
        ↓
Dense (3 outputs: next 1, 3, 5 day prices)
```

---

## 📈 Features Used

### Price Features:
- Open, High, Low, Close, Volume

### Technical Indicators:
- **Trend**: EMA (9, 21, 50), SMA (200), VWAP
- **Momentum**: RSI (14), MACD, Stochastic Oscillator
- **Volatility**: Bollinger Bands, ATR
- **Volume**: OBV, Volume MA

### Candlestick Patterns:
- Doji, Hammer, Shooting Star
- Bullish/Bearish Engulfing
- Morning/Evening Star

---

## 📉 Results (Sample — RELIANCE.NS, 2023-2024)

| Metric | Value |
|--------|-------|
| MAE | ₹18.43 |
| RMSE | ₹24.71 |
| MAPE | 1.82% |
| Directional Accuracy | 67.3% |

> ⚠️ **Disclaimer**: This is a research/educational project. Not financial advice. Past performance does not guarantee future results.

---

## 🔮 Future Improvements

- [ ] Add Transformer/Attention mechanism alongside LSTM
- [ ] Incorporate news sentiment via NLP (FinBERT)
- [ ] Multi-stock portfolio prediction
- [ ] Deploy as a Flask/FastAPI web app
- [ ] Backtesting with realistic trade simulation

---

## 👨‍💻 Author

**Puru Mehra**  
BTech CSE (AI & ML), SRM Institute of Science and Technology  
📧 pm3259@srmist.edu.in | [GitHub](https://github.com/purumehra1)

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
