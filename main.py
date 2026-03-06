"""
Main Entry Point
Run the full pipeline: fetch → features → train → evaluate → visualize
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from train import train
from evaluate import evaluate_model, print_metrics_table
from config import TICKER, PERIOD


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stock Price Prediction using LSTM + Technical Indicators"
    )
    parser.add_argument(
        '--ticker', type=str, default=TICKER,
        help="Stock ticker symbol (e.g., RELIANCE.NS, TCS.NS, AAPL). Default: RELIANCE.NS"
    )
    parser.add_argument(
        '--period', type=str, default=PERIOD,
        help="Historical data period (1y, 2y, 5y, max). Default: 2y"
    )
    parser.add_argument(
        '--predict-days', nargs='+', type=int, default=[1, 3, 5],
        help="Forecast horizons in days. Default: 1 3 5"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("🚀 Stock Price Predictor")
    print(f"   Ticker:  {args.ticker}")
    print(f"   Period:  {args.period}")
    print(f"   Predict: {args.predict_days} days ahead")
    print()
    
    # Train
    model, X_test, y_test, target_scaler, df, history = train(args.ticker, args.period)
    
    # Evaluate
    metrics, y_true, y_pred = evaluate_model(model, X_test, y_test, target_scaler, args.ticker)
    print_metrics_table(metrics)
    
    print("\n✅ Done! Check the results/ folder for plots.")
    print("💡 Tip: Open notebooks/EDA_and_Modeling.ipynb for a full walkthrough.")


if __name__ == "__main__":
    main()
