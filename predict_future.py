#C:\Users\kairu\AppData\Local\Programs\Python\Python313\python.exe predict_future.py

import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta

# File paths
FUTURE_CSV = "futuresp500.csv"
MODEL_PATH = "best_egg_price_model.joblib"
SCALER_PATH = "scaler.joblib"
OUTPUT_PATH = "future_egg_price_predictions.csv"

def clean_future_data(future_data):
    """
    Clean and reshape the future S&P 500 data with correct dates (Sep 2025 - Sep 2030)
    """
    scenario_columns = [col for col in future_data.columns if any(x in str(col) for x in ['18%', '24%', '30%', '34%'])]
    
    print(f"Found scenario columns: {scenario_columns}")
    
    month_column = future_data.columns[0]
    
    # Create clean dataframe
    clean_data = future_data[[month_column] + scenario_columns].copy()
    clean_data = clean_data.rename(columns={month_column: "Month"})
    
    # Drop rows with all NaN values
    clean_data = clean_data.dropna(how='all')
    clean_data = clean_data.reset_index(drop=True)
    
    start_date = datetime(2025, 9, 1)
    dates = []
    for i in range(len(clean_data)):
        # Add months properly
        year = start_date.year + (start_date.month + i - 1) // 12
        month = (start_date.month + i - 1) % 12 + 1
        day = start_date.day
        dates.append(datetime(year, month, day))
    
    clean_data["Date"] = dates
    
    df_long = clean_data.melt(
        id_vars=["Date"], 
        var_name="Scenario", 
        value_name="S&P500"
    )
    
    # Convert S&P500 to numeric
    df_long["S&P500"] = pd.to_numeric(df_long["S&P500"], errors='coerce')
    df_long = df_long.dropna(subset=["S&P500"])
    
    print(f"Date range: {df_long['Date'].min()} to {df_long['Date'].max()}")
    print(f"Total months: {df_long['Date'].nunique()}")
    
    return df_long

def main():
    # Load model and scaler
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    
    train_features = list(scaler.feature_names_in_)
    print("Model was trained on features:", train_features)
    
    # Load and clean future data
    future_data = pd.read_csv(FUTURE_CSV)
    df_long = clean_future_data(future_data)
    
    print(f"\nCleaned future data: {len(df_long)} rows")
    print("First few rows:")
    print(df_long.head(10))
    
    # Add time features
    df_long["month"] = df_long["Date"].dt.month
    df_long["year"] = df_long["Date"].dt.year
    df_long["month_sin"] = np.sin(2 * np.pi * df_long["month"] / 12)
    df_long["month_cos"] = np.cos(2 * np.pi * df_long["month"] / 12)
    
    feature_means = pd.Series(scaler.mean_, index=scaler.feature_names_in_)
    
    X_future = pd.DataFrame(
        np.tile(feature_means.values, (len(df_long), 1)),
        columns=train_features
    )
    
    sp500_col = 'sp500 - sp500'
    
    # Replace values
    X_future[sp500_col] = df_long["S&P500"].values
    
    for time_feat in ["year", "month_sin", "month_cos"]:
        if time_feat in X_future.columns:
            X_future[time_feat] = df_long[time_feat].values
    
    # Scale and predict
    X_future_scaled = scaler.transform(X_future)
    df_long["Predicted_Egg_Price"] = model.predict(X_future_scaled)
    
    # Save results
    df_long.to_csv(OUTPUT_PATH, index=False)
    print(f"\nPredictions saved to {OUTPUT_PATH}")
    
    # Detailed analysis
    print("\n=== DETAILED ANALYSIS ===")
    print("\nAverage predictions by scenario:")
    scenario_summary = df_long.groupby("Scenario")["Predicted_Egg_Price"].agg(['mean', 'min', 'max'])
    print(scenario_summary)
    
    print("\nPredictions by year:")
    yearly_summary = df_long.groupby(["year", "Scenario"])["Predicted_Egg_Price"].mean().unstack()
    print(yearly_summary)
    
    print("\nS&P 500 range by scenario:")
    sp500_range = df_long.groupby("Scenario")["S&P500"].agg(['min', 'max'])
    print(sp500_range)
    
    return df_long

if __name__ == "__main__":
    results = main()