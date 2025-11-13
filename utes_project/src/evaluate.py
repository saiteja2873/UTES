import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score
import joblib
import os

def evaluate_forecasting(true_values, predicted_values):
    """
    Evaluate LSTM forecasting model.
    """
    rmse = np.sqrt(mean_squared_error(true_values, predicted_values))
    mae = mean_absolute_error(true_values, predicted_values)
    print(f"LSTM Forecasting Results:")
    print(f"RMSE: {rmse:.3f}")
    print(f"MAE:  {mae:.3f}")
    return {"rmse": rmse, "mae": mae}


def evaluate_cf(results_path="data/cf_results.csv"):
    """
    Evaluate Collaborative Filtering results.
    Expects a CSV with columns: user_id, place_id, true_rating, predicted_rating
    """
    if not os.path.exists(results_path):
        print("CF results not found! Run recommender_cf.py first.")
        return None
    
    df = pd.read_csv(results_path)
    if not {"true_rating", "predicted_rating"}.issubset(df.columns):
        print("Missing required columns in CF results!")
        return None
    
    rmse = np.sqrt(mean_squared_error(df["true_rating"], df["predicted_rating"]))
    mae = mean_absolute_error(df["true_rating"], df["predicted_rating"])
    
    # Optional: define a rating threshold for 'liked' places
    threshold = 3.5
    true_binary = (df["true_rating"] >= threshold).astype(int)
    pred_binary = (df["predicted_rating"] >= threshold).astype(int)
    
    acc = accuracy_score(true_binary, pred_binary)
    
    print("\nCollaborative Filtering Results:")
    print(f"RMSE: {rmse:.3f}")
    print(f"MAE:  {mae:.3f}")
    print(f"Accuracy: {acc:.3f}")
    
    return {"rmse": rmse, "mae": mae, "accuracy": acc}


if __name__ == "__main__":
    print("Evaluating models...\n")

    # Example: Load sample LSTM predictions
    if os.path.exists("data/lstm_forecast.csv"):
        df_forecast = pd.read_csv("data/lstm_forecast.csv")
        y_true = df_forecast["actual"]
        y_pred = df_forecast["predicted"]
        evaluate_forecasting(y_true, y_pred)
    else:
        print("LSTM forecast data not found!")

    # Evaluate CF model
    evaluate_cf("data/cf_results.csv")

    print("\nEvaluation complete.")
