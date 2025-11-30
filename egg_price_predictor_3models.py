
import os
import math
import random
import re
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.feature_selection import SelectFromModel, RFE
from sklearn.model_selection import TimeSeriesSplit
import joblib
import matplotlib.pyplot as plt
import xgboost as xgb
import lightgbm as lgb

# ------------------ USER PARAMETERS ------------------
CSV_PATH = "datafile_extended.csv"
VAL_FRACTION = 0.2
RANDOM_SEED = 42
MODEL_OUTPATH = "best_egg_price_model.joblib"
SCALER_OUTPATH = "scaler.joblib"
PREDICTIONS_OUTPATH = "val_predictions.csv"

# ------------------ DATA LOADING & CLEANING ------------------
def _clean_cell_to_float(x):
    """cleaning of data cells"""
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    if s == "":
        return np.nan
    # Remove common formatting issues
    s = s.replace(",", "").replace("\u2009", "").replace("\xa0", "").replace('"', '')
    # Handle negative values in parentheses
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1].strip()
    # Extract first valid number
    m = re.search(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', s)
    if not m:
        return np.nan
    try:
        val = float(m.group(0))
    except Exception:
        return np.nan
    return -val if neg else val

def load_and_clean_data(csv_path: str) -> pd.DataFrame:
    
    raw = pd.read_csv(csv_path, header=None, dtype=str)
    
    meta_cols = raw.iloc[:, 0:2].fillna("")
    values = raw.iloc[:, 2:].copy()
    
    print("Cleaning numeric values...")
    values_clean = values.applymap(_clean_cell_to_float)
    
    # Create proper column names
    row_labels = []
    for idx in range(len(meta_cols)):
        cat = str(meta_cols.iloc[idx, 0]).strip()
        item = str(meta_cols.iloc[idx, 1]).strip()
        if cat and item:
            label = f"{cat} - {item}"
        elif cat:
            label = cat
        elif item:
            label = item
        else:
            label = f"Indicator_{idx}"
        row_labels.append(label)
    
    # Transpose to get time series format
    df = values_clean.T
    df.columns = row_labels
    df.index.name = "Date"
    
    # Parse dates
    try:
        df.index = pd.to_datetime(df.index, errors='coerce')
        print(f"Date range: {df.index.min()} to {df.index.max()}")
    except Exception as e:
        print(f"Could not parse dates: {e}")
    
    # Remove completely empty columns
    initial_cols = len(df.columns)
    df = df.dropna(axis=1, how='all')
    
    df = df.replace([np.inf, -np.inf], np.nan)
    
    for col in df.columns:
        print(f"  - {col}")
    
    return df

def create_core_features(df, target_col=None):

    print("Creating features...")

    # --- Target column ---
    if target_col is None:
        # Look for "farm price" and "egg" in the row label
        candidates = [col for col in df.columns if "farm price" in col.lower() and "egg" in col.lower()]
        if candidates:
            target_col = candidates[0]
            print(f"Using detected target: {target_col}")
        else:
            raise ValueError("Could not find target column for egg price")
    else:
        print(f"Using provided target: {target_col}")

    # --- Candidate features ---
    feature_candidates = {
        "production": [col for col in df.columns if "production" in col.lower() and "egg" in col.lower()],
        "layers": [col for col in df.columns if "average number of layers" in col.lower()],
        "eggs_per_layer": [col for col in df.columns if "eggs in shell per 100 layers" in col.lower()],
        "ratio": [col for col in df.columns if "feed ratio" in col.lower()],
        "pullets": [col for col in df.columns if "pullets" in col.lower()],
        "sp500": [col for col in df.columns if "s&p" in col.lower() or "sp500" in col.lower()],
    }

    selected_features = []
    for key, cols in feature_candidates.items():
        if cols:
            selected_features.append(cols[0])  # take the first match
            print(f"{key.capitalize()}: {cols[0]}")


    if isinstance(df.index, pd.DatetimeIndex):
        df["month"] = df.index.month
        df["year"] = df.index.year
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
        selected_features.extend(["month_sin", "month_cos", "year"])

    print(f"Selected {len(selected_features)} features")
    return selected_features, target_col


def prepare_model_data(df, features, target_col, val_fraction=0.2):
    """Prepare data for modeling with proper validation"""
    
    X = df[features].copy()
    y = df[target_col].copy()
        
    # Remove rows where target is missing
    valid_mask = y.notna()
    X = X[valid_mask]
    y = y[valid_mask]
        
    # Handle missing values in features
    for col in X.columns:
        if X[col].isna().any():
            # Use forward fill for time series, then median
            X[col] = X[col].fillna(method='ffill').fillna(X[col].median())
    
    # Remove any remaining NaN
    X = X.fillna(0)
    y = y.fillna(y.median())
    
    # Time-based split
    n_val = max(1, int(len(X) * val_fraction))
    X_train = X.iloc[:-n_val]
    y_train = y.iloc[:-n_val]
    X_val = X.iloc[-n_val:]
    y_val = y.iloc[-n_val:]
        
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    return X_train_scaled, X_val_scaled, y_train.values, y_val.values, X_train.index, X_val.index, scaler

def train_simple_models(X_train, y_train, X_val, y_val):
    
    models = {
        'Linear Regression': Ridge(alpha=1.0, random_state=RANDOM_SEED),
        'Random Forest': RandomForestRegressor(
            n_estimators=100,
            max_depth=5,
            random_state=RANDOM_SEED,
            n_jobs=-1
        ),
        'XGBoost': xgb.XGBRegressor(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            random_state=RANDOM_SEED,
            n_jobs=-1
        )
    }
    
    results = {}
    for name, model in models.items():
        print(f"  Training {name}...")
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            
            rmse = np.sqrt(mean_squared_error(y_val, y_pred))
            mae = mean_absolute_error(y_val, y_pred)
            mape = np.mean(np.abs((y_val - y_pred) / np.clip(np.abs(y_val), 1e-6, None))) * 100
            
            results[name] = {
                'model': model,
                'predictions': y_pred,
                'rmse': rmse,
                'mae': mae,
                'mape': mape
            }
            
            print(f"    {name} - RMSE: {rmse:.4f}, MAE: {mae:.4f}, MAPE: {mape:.1f}%")
            
        except Exception as e:
            print(f"    Error training {name}: {e}")
    
    return results

def create_diagnostic_plots(results, y_val, val_dates, model_name):
    try:
        plt.figure(figsize=(15, 10))
        
        # Plot 1: Predictions vs Actual
        plt.subplot(2, 3, 1)
        y_pred = results[model_name]['predictions']
        plt.plot(val_dates, y_val, 'b-', label='Actual', linewidth=2)
        plt.plot(val_dates, y_pred, 'r--', label='Predicted', linewidth=2)
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.title(f'{model_name} - Actual vs Predicted')
        plt.legend()
        plt.xticks(rotation=45)
        
        # Plot 2: Residuals
        plt.subplot(2, 3, 2)
        residuals = y_val - y_pred
        plt.plot(val_dates, residuals, 'g-', alpha=0.7)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Date')
        plt.ylabel('Residuals')
        plt.title('Residuals Over Time')
        plt.xticks(rotation=45)
        
        # Plot 3: Residuals histogram
        plt.subplot(2, 3, 3)
        plt.hist(residuals, bins=20, alpha=0.7, edgecolor='black')
        plt.xlabel('Residuals')
        plt.ylabel('Frequency')
        plt.title('Residuals Distribution')
        
        # Plot 4: Actual vs Predicted scatter
        plt.subplot(2, 3, 4)
        plt.scatter(y_val, y_pred, alpha=0.6)
        min_val = min(y_val.min(), y_pred.min())
        max_val = max(y_val.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--')
        plt.xlabel('Actual')
        plt.ylabel('Predicted')
        plt.title('Actual vs Predicted')
        
        # Plot 5: Feature importance (if available)
        plt.subplot(2, 3, 5)
        model = results[model_name]['model']
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            if len(importances) > 0:
                indices = np.argsort(importances)[-10:]  # Top 10 features
                plt.barh(range(len(indices)), importances[indices])
                # We can't show feature names here without the original X dataframe
                plt.xlabel('Feature Importance')
                plt.title('Top Feature Importances')
        
        # Plot 6: Prediction error
        plt.subplot(2, 3, 6)
        error = y_pred - y_val
        plt.plot(val_dates, error, 'orange', alpha=0.7)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Date')
        plt.ylabel('Prediction Error')
        plt.title('Prediction Error Over Time')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig('model_diagnostics.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Saved diagnostic plots to model_diagnostics.png")
        
    except Exception as e:
        print(f"Could not create plots: {e}")

def main():
    print("=== Egg Price Prediction Model ===\n")
    
    # Set random seeds
    np.random.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    
    try:
        # 1. Load and clean data
        df = load_and_clean_data(CSV_PATH)
        
        # 2. Create features and identify target
        features, target_col = create_core_features(df, None)
        
        # 3. Prepare data for modeling
        X_train, X_val, y_train, y_val, train_dates, val_dates, scaler = prepare_model_data(
            df, features, target_col, VAL_FRACTION
        )
        
        print(f"\nTarget statistics:")
        print(f"  Train - Mean: {y_train.mean():.2f}, Std: {y_train.std():.2f}")
        print(f"  Val   - Mean: {y_val.mean():.2f}, Std: {y_val.std():.2f}")
        
        # 4. Train models
        results = train_simple_models(X_train, y_train, X_val, y_val)
        
        if not results:
            print("No models trained successfully!")
            return
        
        # 5. Find best model
        best_model_name = min(results.items(), key=lambda x: x[1]['rmse'])[0]
        best_result = results[best_model_name]
        
        print(f"\n=== BEST MODEL: {best_model_name} ===")
        print(f"RMSE: {best_result['rmse']:.6f}")
        print(f"MAE: {best_result['mae']:.6f}")
        print(f"MAPE: {best_result['mape']:.2f}%")
        
        # 6. Baseline comparison
        persistence_pred = np.full_like(y_val, y_train[-1])
        persistence_rmse = np.sqrt(mean_squared_error(y_val, persistence_pred))
        print(f"\nPersistence baseline RMSE: {persistence_rmse:.6f}")
        
        improvement = ((persistence_rmse - best_result['rmse']) / persistence_rmse) * 100
        print(f"Improvement over baseline: {improvement:.1f}%")
        
        # 7. Create visualizations
        create_diagnostic_plots(results, y_val, val_dates, best_model_name)
        
        # 8. Save results
        best_model = best_result['model']
        joblib.dump(best_model, MODEL_OUTPATH)
        joblib.dump(scaler, SCALER_OUTPATH)
        
        # Save predictions
        pred_df = pd.DataFrame({
            'date': val_dates,
            'actual': y_val,
            'predicted': best_result['predictions'],
            'persistence_baseline': persistence_pred
        })
        pred_df.to_csv(PREDICTIONS_OUTPATH, index=False)
        
        print(f"\nSaved model to {MODEL_OUTPATH}")
        print(f"Saved scaler to {SCALER_OUTPATH}")
        print(f"Saved predictions to {PREDICTIONS_OUTPATH}")
        
        # 9. Feature analysis
        if hasattr(best_model, 'feature_importances_'):
            print(f"\nFeature importances:")
            importances = best_model.feature_importances_
            for idx, imp in enumerate(importances):
                if imp > 0.01:  # Only show meaningful importances
                    feature_name = features[idx] if idx < len(features) else f"Feature_{idx}"
                    print(f"  {feature_name}: {imp:.4f}")
        
        print("\n=== COMPLETED SUCCESSFULLY ===")
        
    except Exception as e:
        print(f"\n=== ERROR: {e} ===")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()