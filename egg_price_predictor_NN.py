#C:\Users\kairu\AppData\Local\Programs\Python\Python313\python.exe eggprices_predictor.py
from typing import List, Optional
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
import numpy as np
import pandas as pd
import math
import joblib
import os

# ------------------ USER PARAMETERS ------------------
CSV_PATH = "datafile_extended.csv" 
VAL_FRACTION = 0.2
RANDOM_SEED = 42
MODEL_OUTPATH = "best_egg_price_model.joblib"
SCALER_OUTPATH = "scaler.joblib"
PREDICTIONS_OUTPATH = "val_predictions.csv"

# ------------------ LOAD AND PROCESS THE TAB-SEPARATED DATA ------------------
print("Loading tab-separated data file...")

# Read as tab-separated file
df = pd.read_csv(CSV_PATH, sep='\t', encoding='utf-8')

print(f"Original data shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print("\nFirst few rows:")
print(df.head(10))

# The data appears to have a hierarchical structure
# Let's identify the egg price data
print("\nLooking for egg price data...")

# Based on your data sample, the egg price is in the row with:
# "cents per dozen" and "Farm price of eggs sold for consumption 5"
egg_price_mask = (df.iloc[:, 0] == "cents per dozen") & (df.iloc[:, 1] == "Farm price of eggs sold for consumption 5")

if egg_price_mask.any():
    print("Found egg price row!")
    egg_price_row = df[egg_price_mask].iloc[0]
    print(egg_price_row)
else:
    print("Could not find egg price row. Searching for alternatives...")
    # Look for any rows containing "egg" in the second column
    egg_related = df[df.iloc[:, 1].str.contains('egg', case=False, na=False)]
    if not egg_related.empty:
        print("Found egg-related rows:")
        print(egg_related.iloc[:, :5])  # Show first 5 columns
    else:
        print("No egg-related data found. Using last row as target.")
        egg_related = df.tail(1)

# ------------------ RESHAPE THE DATA ------------------
print("\nReshaping data for time series modeling...")

# The data is in wide format, we need to convert to long format
# Columns 0 and 1 are descriptors, columns 2+ are time periods

# First, let's identify all the time series in the data
time_columns = df.columns[2:]  # Skip the first two descriptive columns
print(f"Time periods: {list(time_columns)}")

# Create a new dataframe for modeling
model_data = []

# Extract each time series
for idx, row in df.iterrows():
    category = row[0] if pd.notna(row[0]) else ""
    series_name = row[1] if pd.notna(row[1]) else ""
    
    for time_col in time_columns:
        if pd.notna(row[time_col]):
            # Convert value to numeric, handling commas
            value_str = str(row[time_col]).replace(',', '')
            try:
                value = float(value_str)
                model_data.append({
                    'date': time_col,
                    'category': category,
                    'series_name': series_name,
                    'value': value
                })
            except ValueError:
                continue

# Create the modeling dataframe
model_df = pd.DataFrame(model_data)
print(f"\nReshaped data: {model_df.shape}")
print(model_df.head())

# ------------------ IDENTIFY TARGET AND FEATURES ------------------
print("\nIdentifying target variable...")

# Find the egg price series
target_series_name = "Farm price of eggs sold for consumption 5"
target_category = "cents per dozen"

target_mask = (model_df['series_name'] == target_series_name) & (model_df['category'] == target_category)

if target_mask.any():
    print(f"Found target series: {target_series_name}")
    
    # Create target dataframe
    target_df = model_df[target_mask][['date', 'value']].copy()
    target_df = target_df.rename(columns={'value': 'egg_price'})
    target_df = target_df.sort_values('date').reset_index(drop=True)
    
    print("Target series:")
    print(target_df.head())
else:
    print("Target series not found. Using first available series.")
    # Fallback: use the first series that has numeric data
    first_series = model_df['series_name'].iloc[0]
    first_category = model_df['category'].iloc[0]
    target_mask = (model_df['series_name'] == first_series) & (model_df['category'] == first_category)
    target_df = model_df[target_mask][['date', 'value']].copy()
    target_df = target_df.rename(columns={'value': 'egg_price'})
    target_df = target_df.sort_values('date').reset_index(drop=True)

# ------------------ CREATE FEATURE MATRIX ------------------
print("\nCreating feature matrix...")

# Pivot the data to create features (each series becomes a column)
feature_df = model_df.pivot_table(
    index='date', 
    columns=['category', 'series_name'], 
    values='value',
    aggfunc='first'  # Take first value if duplicates
).reset_index()

print(f"Feature matrix shape: {feature_df.shape}")
print("Feature columns:")
for col in feature_df.columns:
    print(f"  {col}")

# Merge target with features
final_df = pd.merge(target_df, feature_df, on='date', how='left')

# Drop the date column for modeling (or you could engineer features from it)
modeling_df = final_df.drop(columns=['date'])

# Handle missing values
modeling_df = modeling_df.fillna(method='ffill').fillna(method='bfill')

print(f"\nFinal modeling dataset: {modeling_df.shape}")
print(f"Target variable: egg_price")
print(f"Number of features: {modeling_df.shape[1] - 1}")

# ------------------ SPLIT DATA ------------------
val_size = int(len(modeling_df) * VAL_FRACTION)
if val_size == 0:
    val_size = 1
    
train_df = modeling_df.iloc[:-val_size]
val_df = modeling_df.iloc[-val_size:]

print(f"Training set: {len(train_df)} rows")
print(f"Validation set: {len(val_df)} rows")

# Prepare features and target
feature_cols = [col for col in modeling_df.columns if col != 'egg_price']
train_X = train_df[feature_cols].values
val_X = val_df[feature_cols].values
train_y = train_df['egg_price'].values
val_y = val_df['egg_price'].values

print(f"Using {len(feature_cols)} features")

# ------------------ SCALING ------------------
print("Scaling features...")
scaler = RobustScaler()
train_X_scaled = scaler.fit_transform(train_X)
val_X_scaled = scaler.transform(val_X)
joblib.dump(scaler, SCALER_OUTPATH)

# ------------------ MODEL TRAINING ------------------
# Adjust hyperparameters based on data size
RF_N_ESTIMATORS = min(500, len(train_df))
RF_MAX_DEPTH = 12
RF_RANDOM_STATE = RANDOM_SEED

GB_N_ESTIMATORS = min(300, len(train_df))
GB_MAX_DEPTH = 6
GB_RANDOM_STATE = RANDOM_SEED

print("\nTraining models...")

# ------------------ RANDOM FOREST ------------------
rf = RandomForestRegressor(
    n_estimators=RF_N_ESTIMATORS,
    max_depth=RF_MAX_DEPTH,
    random_state=RF_RANDOM_STATE
)
rf.fit(train_X_scaled, train_y)
rf_val_pred = rf.predict(val_X_scaled)

rf_rmse = math.sqrt(mean_squared_error(val_y, rf_val_pred))
rf_mape = np.mean(np.abs((val_y - rf_val_pred) / np.maximum(val_y, 1e-6))) * 100
print(f"RandomForest Validation RMSE: {rf_rmse:.6f}; MAPE: {rf_mape:.2f}%")

# ------------------ GRADIENT BOOSTING ------------------
gb = GradientBoostingRegressor(
    n_estimators=GB_N_ESTIMATORS,
    max_depth=GB_MAX_DEPTH,
    random_state=GB_RANDOM_STATE
)
gb.fit(train_X_scaled, train_y)
gb_val_pred = gb.predict(val_X_scaled)

gb_rmse = math.sqrt(mean_squared_error(val_y, gb_val_pred))
gb_mape = np.mean(np.abs((val_y - gb_val_pred) / np.maximum(val_y, 1e-6))) * 100
print(f"GradientBoosting Validation RMSE: {gb_rmse:.6f}; MAPE: {gb_mape:.2f}%")

# ------------------ SAVE PREDICTIONS ------------------
predictions_df = pd.DataFrame({
    'actual': val_y,
    'rf_pred': rf_val_pred,
    'gb_pred': gb_val_pred
})
predictions_df.to_csv(PREDICTIONS_OUTPATH, index=False)
print(f"Predictions saved to: {PREDICTIONS_OUTPATH}")

# ------------------ SAVE BEST MODEL ------------------
if rf_rmse <= gb_rmse:
    print("Saving RandomForest as the best model")
    joblib.dump(rf, MODEL_OUTPATH)
else:
    print("Saving GradientBoosting as the best model")
    joblib.dump(gb, MODEL_OUTPATH)

print(f"Best model saved to: {MODEL_OUTPATH}")
print("Model training completed successfully!")

# ------------------ FEATURE IMPORTANCE ------------------
if hasattr(rf, 'feature_importances_'):
    print("\nTop 10 Most Important Features:")
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': rf.feature_importances_
    })
    feature_importance = feature_importance.sort_values('importance', ascending=False)
    print(feature_importance.head(10))