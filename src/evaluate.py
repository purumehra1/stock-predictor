"""
Evaluation Module
Computes MAE, RMSE, MAPE and Directional Accuracy on test set.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from config import PREDICT_DAYS


def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """MAPE: Average % error."""
    y_true = np.where(y_true == 0, 1e-8, y_true)  # Avoid division by zero
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray, y_prev: np.ndarray) -> float:
    """
    Directional Accuracy: % of times the model correctly predicts up/down direction.
    This is the most practically useful metric for trading signals.
    """
    actual_direction = np.sign(y_true - y_prev)
    pred_direction = np.sign(y_pred - y_prev)
    correct = np.sum(actual_direction == pred_direction)
    return correct / len(y_true) * 100


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray, target_scaler, ticker: str = ""):
    """
    Full evaluation on test set.
    
    Returns:
        metrics: dict with all evaluation metrics per forecast horizon
    """
    # Predict
    y_pred_scaled = model.predict(X_test, verbose=0)
    
    # Inverse transform to original price scale
    y_pred = target_scaler.inverse_transform(y_pred_scaled)
    y_true = target_scaler.inverse_transform(y_test)
    
    print("\n" + "=" * 60)
    print(f"📊 Evaluation Results{' for ' + ticker if ticker else ''}")
    print("=" * 60)
    
    metrics = {}
    for i, days in enumerate(PREDICT_DAYS):
        true = y_true[:, i]
        pred = y_pred[:, i]
        prev = np.roll(true, 1)
        prev[0] = true[0]  # Handle edge case
        
        mae = mean_absolute_error(true, pred)
        rmse = np.sqrt(mean_squared_error(true, pred))
        mape = mean_absolute_percentage_error(true, pred)
        dir_acc = directional_accuracy(true, pred, prev)
        
        metrics[f'{days}d'] = {
            'MAE': mae,
            'RMSE': rmse,
            'MAPE': mape,
            'Directional_Accuracy': dir_acc
        }
        
        print(f"\n📅 {days}-Day Ahead Forecast:")
        print(f"   MAE:                  {mae:.2f}")
        print(f"   RMSE:                 {rmse:.2f}")
        print(f"   MAPE:                 {mape:.2f}%")
        print(f"   Directional Accuracy: {dir_acc:.1f}%")
    
    print("\n" + "=" * 60)
    
    return metrics, y_true, y_pred


def print_metrics_table(metrics: dict):
    """Print a formatted metrics table."""
    print("\n📋 Summary Table:")
    print(f"{'Horizon':<12} {'MAE':>10} {'RMSE':>10} {'MAPE':>10} {'Dir Acc':>12}")
    print("-" * 56)
    for horizon, m in metrics.items():
        print(
            f"{horizon:<12} "
            f"{m['MAE']:>10.2f} "
            f"{m['RMSE']:>10.2f} "
            f"{m['MAPE']:>9.2f}% "
            f"{m['Directional_Accuracy']:>10.1f}%"
        )
