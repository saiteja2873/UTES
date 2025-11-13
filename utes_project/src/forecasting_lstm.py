import pandas as pd
import numpy as np
import math
import os
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.losses import Huber
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def make_sequences(values, lookback=30):
    """Convert a continuous time series into (X, y) sequences for supervised LSTM."""
    X, y = [], []
    for i in range(len(values) - lookback):
        X.append(values[i:i + lookback])
        y.append(values[i + lookback, 0])  
    return np.array(X), np.array(y)


def plot_training_loss(history, place_id):
    """Plot and save training vs validation loss curve."""
    plt.figure(figsize=(8, 5))
    plt.plot(history.history['loss'], label='Training Loss', color='blue', linewidth=2)
    plt.plot(history.history['val_loss'], label='Validation Loss', color='red', linestyle='--', linewidth=2)
    plt.title(f"Training Loss Curve — Place {place_id}")
    plt.xlabel("Epochs")
    plt.ylabel("Huber Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    os.makedirs("FinalPlots", exist_ok=True)
    plot_path = f"FinalPlots/place_{place_id}_loss.png"
    plt.savefig(plot_path)
    plt.close()
    print(f"Saved training loss plot for Place {place_id}: {plot_path}")


def plot_predictions(y_true, y_pred, place_id):
    """Visualize predicted vs actual visit counts."""
    plt.figure(figsize=(10, 5))
    plt.plot(y_true, label='Actual Visits', marker='o', alpha=0.7)
    plt.plot(y_pred, label='Predicted Visits', linestyle='--', marker='x', alpha=0.7)
    plt.title(f"LSTM Forecasting — Place {place_id}")
    plt.xlabel("Time Steps")
    plt.ylabel("Visits")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    os.makedirs("FinalPlots", exist_ok=True)
    plot_path = f"FinalPlots/place_{place_id}_forecast.png"
    plt.savefig(plot_path)
    plt.close()
    print(f"Saved forecast plot for Place {place_id}: {plot_path}")


def train_lstm_for_place(series_df, place_id, lookback=45, epochs=80):
    """
    Train an LSTM for a given place_id using recent visit data.
    - Uses robust scaling and Huber loss for better outlier handling.
    - Adds time-based and seasonal features automatically.
    """
    df = series_df[series_df['place_id'] == place_id].sort_values('date')

    if df.empty or len(df) < lookback + 1:
        print(f"Skipping place {place_id} — not enough data.")
        return None, None, {'rmse': np.nan, 'mae': np.nan, 'mape': np.nan, 'r2': np.nan, 'accuracy': np.nan}

    df['day_of_week'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['sin_month'] = np.sin(2 * np.pi * df['month'] / 12)
    df['cos_month'] = np.cos(2 * np.pi * df['month'] / 12)

    features = ['visits', 'day_of_week', 'month', 'is_weekend', 'sin_month', 'cos_month']
    vals = df[features].values.astype(float)

    # --- Log-transform to stabilize spikes ---
    vals[:, 0] = np.log1p(vals[:, 0])

    # --- Robust Scaling ---
    scaler = RobustScaler()
    vals_scaled = scaler.fit_transform(vals)

    # --- Sequence Generation ---
    X, y = make_sequences(vals_scaled, lookback=lookback)

    # --- Train/Validation Split ---
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # --- Reshape for LSTM ---
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], X_train.shape[2]))
    X_val = X_val.reshape((X_val.shape[0], X_val.shape[1], X_val.shape[2]))

    # --- Model Architecture ---
    model = Sequential([
        Input(shape=(lookback, X_train.shape[2])),
        LSTM(128, return_sequences=True, dropout=0.3, recurrent_dropout=0.2),
        LSTM(128, return_sequences=False, dropout=0.3),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss=Huber())

    # --- Early Stopping ---
    early_stop = EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True)

    # --- Training ---
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=32,
        verbose=2,
        callbacks=[early_stop]
    )

    # Save loss curve
    plot_training_loss(history, place_id)

    # --- Predictions ---
    preds = model.predict(X_val).flatten()

    # Inverse transform (undo scaling + log)
    inv_scale = np.zeros((len(preds), vals_scaled.shape[1]))
    inv_scale[:, 0] = preds
    preds_inv = scaler.inverse_transform(inv_scale)[:, 0]
    preds_inv = np.expm1(preds_inv)

    inv_y = np.zeros((len(y_val), vals_scaled.shape[1]))
    inv_y[:, 0] = y_val
    y_val_inv = scaler.inverse_transform(inv_y)[:, 0]
    y_val_inv = np.expm1(y_val_inv)

    # --- Metrics ---
    rmse = math.sqrt(mean_squared_error(y_val_inv, preds_inv))
    mae = mean_absolute_error(y_val_inv, preds_inv)

    non_zero_mask = y_val_inv != 0
    if np.any(non_zero_mask):
        mape = np.mean(np.abs((y_val_inv[non_zero_mask] - preds_inv[non_zero_mask]) / y_val_inv[non_zero_mask]))
    else:
        mape = np.nan

    r2 = r2_score(y_val_inv, preds_inv)

    # Normalized RMSE-based accuracy
    nrmse = rmse / (np.max(y_val_inv) - np.min(y_val_inv)) if (np.max(y_val_inv) - np.min(y_val_inv)) != 0 else np.nan
    accuracy = (1 - nrmse) * 100 if not np.isnan(nrmse) else np.nan

    # Save prediction visualization
    plot_predictions(y_val_inv, preds_inv, place_id)

    return model, scaler, {'rmse': rmse, 'mae': mae, 'mape': mape, 'r2': r2, 'accuracy': accuracy}


if __name__ == '__main__':
    # --- Load Dataset ---
    series = pd.read_csv('data/synthetic/daily_series.csv', parse_dates=['date'])
    summary = {}

    print("===== LSTM Forecasting per Place =====")
    for pid in series['place_id'].unique()[:8]:
        print(f"\nTraining for place {pid} ...")
        model, scaler, stats = train_lstm_for_place(series, pid, lookback=45, epochs=120)
        summary[pid] = stats

    # --- Summary Report ---
    print("\n===== Final Forecasting Summary =====")
    for pid, metrics in summary.items():
        print(
            f"Place {pid}: RMSE = {metrics['rmse']:.3f}, "
            f"MAE = {metrics['mae']:.3f}, "
            f"MAPE = {metrics['mape']*100 if not np.isnan(metrics['mape']) else float('nan'):.2f}%, "
            f"R² = {metrics['r2']:.3f}, "
            f"Accuracy ≈ {metrics['accuracy']:.2f}%"
        )
