
import os
import math
import random
import re
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.decomposition import PCA
import joblib
import matplotlib.pyplot as plt

# ------------------ USER PARAMETERS ------------------
CSV_PATH = "datafile_extended.csv"
VAL_FRACTION = 0.2
RANDOM_SEED = 42
MODEL_OUTPATH = "linear_egg_price_model.joblib"
SCALER_OUTPATH = "scaler.joblib"
PREDICTIONS_OUTPATH = "val_predictions.csv"

# ------------------ DATA LOADING & CLEANING ------------------
def _clean_cell_to_float(x):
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
    """Load and properly clean the dataset"""
    print("Loading and cleaning data...")
    
    # Read raw data
    raw = pd.read_csv(csv_path, header=None, dtype=str)
    
    # Extract metadata and values
    meta_cols = raw.iloc[:, 0:2].fillna("")
    values = raw.iloc[:, 2:].copy()
    
    # Clean all values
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
    
    df = values_clean.T
    df.columns = row_labels
    df.index.name = "Date"
    
    try:
        df.index = pd.to_datetime(df.index, errors='coerce')
        print(f"Date range: {df.index.min()} to {df.index.max()}")
    except Exception as e:
        print(f"Could not parse dates: {e}")
    
    # Remove completely empty columns
    initial_cols = len(df.columns)
    df = df.dropna(axis=1, how='all')
    print(f"Removed {initial_cols - len(df.columns)} completely empty columns")
    
    df = df.replace([np.inf, -np.inf], np.nan)
    
    print(f"Final dataset shape: {df.shape}")
    print("Available columns:")
    for col in df.columns:
        print(f"  - {col}")
    
    return df

def create_core_features(df, target_col=None):

    if target_col is None:
        candidates = [col for col in df.columns if "farm price" in col.lower() and "egg" in col.lower()]
        if candidates:
            target_col = candidates[0]
            print(f"Using detected target: {target_col}")
        else:
            raise ValueError("Could not find target column for egg price")
    else:
        print(f"Using provided target: {target_col}")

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

    # --- Add time features ---
    if isinstance(df.index, pd.DatetimeIndex):
        df["month"] = df.index.month
        df["year"] = df.index.year
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
        selected_features.extend(["month_sin", "month_cos", "year"])

    print(f"Selected {len(selected_features)} features")
    return selected_features, target_col

def prepare_model_data(df, features, target_col, val_fraction=0.2):
    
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
    
    X = X.fillna(0)
    y = y.fillna(y.median())
    
    # Time-based split
    n_val = max(1, int(len(X) * val_fraction))
    X_train = X.iloc[:-n_val]
    y_train = y.iloc[:-n_val]
    X_val = X.iloc[-n_val:]
    y_val = y.iloc[-n_val:]
    
    print(f"Train: {X_train.shape}, Validation: {X_val.shape}")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    return X_train_scaled, X_val_scaled, y_train.values, y_val.values, X_train.index, X_val.index, scaler, X_train.columns

def perform_pca_analysis(X_train, X_val, feature_names, train_dates, val_dates):
    
    # Fit PCA on training data
    pca = PCA(n_components=2)
    X_train_pca = pca.fit_transform(X_train)
    X_val_pca = pca.transform(X_val)
    
    explained_variance = pca.explained_variance_ratio_
    print(f"PCA Explained variance: PC1: {explained_variance[0]:.3f}, PC2: {explained_variance[1]:.3f}")
    
    # Create PCA visualization
    plt.figure(figsize=(12, 5))
    
    # Plot 1: PCA scatter plot
    plt.subplot(1, 2, 1)
    plt.scatter(X_train_pca[:, 0], X_train_pca[:, 1], alpha=0.7, c='blue', label='Train', s=50)
    plt.scatter(X_val_pca[:, 0], X_val_pca[:, 1], alpha=0.7, c='red', label='Validation', s=50)
    plt.xlabel(f'PC1 ({explained_variance[0]:.2%} variance)')
    plt.ylabel(f'PC2 ({explained_variance[1]:.2%} variance)')
    plt.title('PCA: Train vs Validation Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Time series of first principal component
    plt.subplot(1, 2, 2)
    plt.plot(train_dates, X_train_pca[:, 0], 'b-', alpha=0.7, label='Train PC1')
    plt.plot(val_dates, X_val_pca[:, 0], 'r-', alpha=0.7, label='Validation PC1')
    plt.xlabel('Date')
    plt.ylabel('First Principal Component')
    plt.title('PC1 Over Time')
    plt.legend()
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig('pca_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved PCA analysis to pca_analysis.png")
    
    # Calculate distribution similarity (Mahalanobis distance approximation)
    train_mean = np.mean(X_train_pca, axis=0)
    train_cov = np.cov(X_train_pca.T)
    
    try:
        # Calculate Mahalanobis distance for validation points
        diff = X_val_pca - train_mean
        inv_cov = np.linalg.pinv(train_cov)
        mahalanobis_dist = np.sqrt(np.sum(diff @ inv_cov * diff, axis=1))
        
        print(f"Mahalanobis distance stats - Mean: {mahalanobis_dist.mean():.3f}, "
              f"Std: {mahalanobis_dist.std():.3f}, Max: {mahalanobis_dist.max():.3f}")
        
        if mahalanobis_dist.mean() > 3:  # Threshold for distribution shift
            print("WARNING: Potential distribution shift detected between train and validation sets!")
        else:
            print("Train and validation sets appear to be from similar distributions.")
            
    except Exception as e:
        print(f"Could not calculate Mahalanobis distance: {e}")
    
    return pca, X_train_pca, X_val_pca

def train_linear_model_with_analysis(X_train, y_train, X_val, y_val, feature_names):
    """Train linear regression model with detailed feature analysis"""
    print("\nTraining Linear Regression model...")
    
    # Train model
    model = Ridge(alpha=1.0, random_state=RANDOM_SEED)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    
    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
    mae = mean_absolute_error(y_val, y_pred)
    mape = np.mean(np.abs((y_val - y_pred) / np.clip(np.abs(y_val), 1e-6, None))) * 100
    
    coefficients = model.coef_
    feature_importance = np.abs(coefficients)
    
    feature_rank = list(zip(feature_names, coefficients, feature_importance))
    feature_rank.sort(key=lambda x: x[2], reverse=True)
    
    print("\n=== FEATURE IMPORTANCE RANKING ===")
    print("Rank | Feature | Coefficient | Importance")
    print("-" * 50)
    for i, (name, coef, importance) in enumerate(feature_rank, 1):
        sign = "+" if coef >= 0 else "-"
        print(f"{i:2d}.  | {name[:30]:30} | {sign} {abs(coef):.4f}  | {importance:.4f}")
    
    # Create feature importance plot
    plt.figure(figsize=(10, 6))
    top_features = feature_rank[:10]  # Top 10 features
    names = [f[0] for f in top_features]
    importances = [f[2] for f in top_features]
    colors = ['green' if f[1] > 0 else 'red' for f in top_features]
    
    y_pos = np.arange(len(names))
    plt.barh(y_pos, importances, color=colors, alpha=0.7)
    plt.yticks(y_pos, names)
    plt.xlabel('Absolute Coefficient Value')
    plt.title('Top 10 Feature Importances (Green=Positive, Red=Negative)')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\nSaved feature importance plot to feature_importance.png")
    
    results = {
        'model': model,
        'predictions': y_pred,
        'rmse': rmse,
        'mae': mae,
        'mape': mape,
        'feature_importance': feature_rank,
        'coefficients': coefficients
    }
    
    print(f"\nLinear Regression Results:")
    print(f"RMSE: {rmse:.6f}")
    print(f"MAE: {mae:.6f}")
    print(f"MAPE: {mape:.2f}%")
    
    return results

def create_diagnostic_plots(results, y_val, val_dates, feature_names):
    """Create diagnostic plots for linear regression"""
    try:
        plt.figure(figsize=(15, 10))
        
        # Plot 1: Predictions vs Actual
        plt.subplot(2, 3, 1)
        y_pred = results['predictions']
        plt.plot(val_dates, y_val, 'b-', label='Actual', linewidth=2)
        plt.plot(val_dates, y_pred, 'r--', label='Predicted', linewidth=2)
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.title('Linear Regression - Actual vs Predicted')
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
        
        # Plot 5: Top feature coefficients
        plt.subplot(2, 3, 5)
        top_features = results['feature_importance'][:8]  # Top 8 features
        feature_names_short = [f[0][:25] + '...' if len(f[0]) > 25 else f[0] for f in top_features]
        coefficients = [f[1] for f in top_features]
        colors = ['green' if c > 0 else 'red' for c in coefficients]
        
        y_pos = np.arange(len(feature_names_short))
        plt.barh(y_pos, coefficients, color=colors, alpha=0.7)
        plt.yticks(y_pos, feature_names_short)
        plt.xlabel('Coefficient Value')
        plt.title('Top Feature Coefficients')
        plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
        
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
        plt.savefig('linear_model_diagnostics.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("Saved diagnostic plots to linear_model_diagnostics.png")
        
    except Exception as e:
        print(f"Could not create plots: {e}")

def main():
    print("=== Egg Price Prediction Model (Linear Regression + PCA) ===\n")
    
    np.random.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    
    try:
        df = load_and_clean_data(CSV_PATH)
        
        features, target_col = create_core_features(df, None)
        
        X_train, X_val, y_train, y_val, train_dates, val_dates, scaler, feature_names = prepare_model_data(
            df, features, target_col, VAL_FRACTION
        )
        
        print(f"\nTarget statistics:")
        print(f"  Train - Mean: {y_train.mean():.2f}, Std: {y_train.std():.2f}")
        print(f"  Val   - Mean: {y_val.mean():.2f}, Std: {y_val.std():.2f}")
        
        pca, X_train_pca, X_val_pca = perform_pca_analysis(
            X_train, X_val, feature_names, train_dates, val_dates
        )
        
        results = train_linear_model_with_analysis(
            X_train, y_train, X_val, y_val, feature_names
        )
        
        persistence_pred = np.full_like(y_val, y_train[-1])
        persistence_rmse = np.sqrt(mean_squared_error(y_val, persistence_pred))
        print(f"\nPersistence baseline RMSE: {persistence_rmse:.6f}")
        
        improvement = ((persistence_rmse - results['rmse']) / persistence_rmse) * 100
        print(f"Improvement over baseline: {improvement:.1f}%")
        
        create_diagnostic_plots(results, y_val, val_dates, feature_names)
        
        best_model = results['model']
        joblib.dump(best_model, MODEL_OUTPATH)
        joblib.dump(scaler, SCALER_OUTPATH)
        joblib.dump(pca, "pca_model.joblib")
        
        pred_df = pd.DataFrame({
            'date': val_dates,
            'actual': y_val,
            'predicted': results['predictions'],
            'persistence_baseline': persistence_pred
        })
        pred_df.to_csv(PREDICTIONS_OUTPATH, index=False)
        
        feature_df = pd.DataFrame(results['feature_importance'], 
                                columns=['feature', 'coefficient', 'importance'])
        feature_df.to_csv('feature_importance_ranking.csv', index=False)
        
        print(f"\nSaved model to {MODEL_OUTPATH}")
        print(f"Saved scaler to {SCALER_OUTPATH}")
        print(f"Saved PCA model to pca_model.joblib")
        print(f"Saved predictions to {PREDICTIONS_OUTPATH}")
        print(f"Saved feature importance to feature_importance_ranking.csv")
        
        print("\n=== COMPLETED SUCCESSFULLY ===")
        
    except Exception as e:
        print(f"\n=== ERROR: {e} ===")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()