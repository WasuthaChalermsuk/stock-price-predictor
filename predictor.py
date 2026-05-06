"""
Stock Price Predictor using Random Forest Regressor
====================================================
ML model to predict next-day stock prices using historical data.
Features: past prices, moving averages, volume, price change %
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Configuration
TICKER = "AAPL"  # Apple Inc.
PERIOD = "3y"    # 3 years of data
TEST_SIZE = 0.2  # 80/20 train-test split
RANDOM_STATE = 42


def download_data(ticker=TICKER, period=PERIOD):
    """
    Download historical stock data using yfinance.
    """
    print(f"Downloading {ticker} stock data for {period}...")
    data = yf.download(ticker, period=period, progress=False)
    
    if data.empty:
        raise ValueError(f"No data found for ticker {ticker}")
    
    # Flatten column names if multi-level
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    
    print(f"Downloaded {len(data)} days of data")
    print(f"Date range: {data.index[0].date()} to {data.index[-1].date()}")
    return data


def create_features(df):
    """
    Create features for ML model:
    - Past prices (1-5 days ago)
    - Moving averages (5, 10, 20 days)
    - Volume
    - Price change %
    """
    data = df.copy()
    
    # Ensure we have the required columns
    if 'Close' not in data.columns:
        raise ValueError("Data must contain 'Close' column")
    
    # Past prices (1-5 days ago)
    for i in range(1, 6):
        data[f'Close_lag_{i}'] = data['Close'].shift(i)
    
    # Moving averages
    data['MA_5'] = data['Close'].rolling(window=5).mean()
    data['MA_10'] = data['Close'].rolling(window=10).mean()
    data['MA_20'] = data['Close'].rolling(window=20).mean()
    
    # Price change percentage
    data['Price_change_pct'] = data['Close'].pct_change() * 100
    
    # Volume (if available)
    if 'Volume' in data.columns:
        data['Volume'] = data['Volume']
        # Volume moving average
        data['Volume_MA_5'] = data['Volume'].rolling(window=5).mean()
    else:
        data['Volume'] = 0
        data['Volume_MA_5'] = 0
    
    # Target: next day's closing price
    data['Target'] = data['Close'].shift(-1)
    
    return data


def prepare_data(data):
    """
    Prepare feature matrix X and target vector y.
    """
    feature_cols = [
        'Close_lag_1', 'Close_lag_2', 'Close_lag_3', 'Close_lag_4', 'Close_lag_5',
        'MA_5', 'MA_10', 'MA_20',
        'Price_change_pct',
        'Volume', 'Volume_MA_5'
    ]
    
    # Drop rows with NaN values
    data_clean = data.dropna()
    
    X = data_clean[feature_cols]
    y = data_clean['Target']
    dates = data_clean.index
    
    return X, y, dates, feature_cols


def train_model(X, y, dates):
    """
    Train Random Forest Regressor model.
    """
    print("\n" + "="*50)
    print("TRAINING MODEL")
    print("="*50)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=False
    )
    
    # Split dates correspondingly
    split_idx = len(X_train)
    dates_train = dates[:split_idx]
    dates_test = dates[split_idx:]
    
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    
    print("\nTraining Random Forest Regressor...")
    model.fit(X_train_scaled, y_train)
    
    # Predictions
    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)
    
    return model, scaler, X_train, X_test, y_train, y_test, y_train_pred, y_test_pred, dates_test


def evaluate_model(y_train, y_test, y_train_pred, y_test_pred, feature_names, model):
    """
    Calculate and display evaluation metrics.
    """
    print("\n" + "="*50)
    print("EVALUATION METRICS")
    print("="*50)
    
    # RMSE
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    
    # MAE
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    
    # MAPE
    train_mape = np.mean(np.abs((y_train - y_train_pred) / y_train)) * 100
    test_mape = np.mean(np.abs((y_test - y_test_pred) / y_test)) * 100
    
    print(f"\nTraining Set:")
    print(f"  RMSE: ${train_rmse:.2f}")
    print(f"  MAE:  ${train_mae:.2f}")
    print(f"  MAPE: {train_mape:.2f}%")
    
    print(f"\nTest Set:")
    print(f"  RMSE: ${test_rmse:.2f}")
    print(f"  MAE:  ${test_mae:.2f}")
    print(f"  MAPE: {test_mape:.2f}%")
    
    # Feature importance
    print("\n" + "="*50)
    print("FEATURE IMPORTANCE")
    print("="*50)
    
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print()
    for _, row in importance_df.iterrows():
        print(f"  {row['Feature']:20s}: {row['Importance']:.4f}")
    
    return {
        'train_rmse': train_rmse,
        'test_rmse': test_rmse,
        'train_mae': train_mae,
        'test_mae': test_mae,
        'train_mape': train_mape,
        'test_mape': test_mape,
        'feature_importance': importance_df
    }


def plot_results(y_test, y_test_pred, dates_test, metrics, feature_importance):
    """
    Generate and save visualization plots.
    """
    print("\n" + "="*50)
    print("GENERATING PLOTS")
    print("="*50)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'{TICKER} Stock Price Prediction - Random Forest', fontsize=16, fontweight='bold')
    
    # Plot 1: Actual vs Predicted Prices
    ax1 = axes[0, 0]
    y_test_arr = np.array(y_test).flatten()
    ax1.plot(dates_test[:len(y_test_arr)], y_test_arr, label='Actual', color='blue', linewidth=2)
    ax1.plot(dates_test[:len(y_test_pred)], y_test_pred, label='Predicted', color='red', linewidth=2, alpha=0.8)
    ax1.set_title('Actual vs Predicted Stock Prices (Test Set)', fontweight='bold')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Price ($)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # Plot 2: Scatter plot - Actual vs Predicted
    ax2 = axes[0, 1]
    ax2.scatter(y_test, y_test_pred, alpha=0.6, color='green', edgecolors='black', linewidth=0.5)
    ax2.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
             'r--', lw=2, label='Perfect Prediction')
    ax2.set_title('Actual vs Predicted (Scatter)', fontweight='bold')
    ax2.set_xlabel('Actual Price ($)')
    ax2.set_ylabel('Predicted Price ($)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Prediction Error Distribution
    ax3 = axes[1, 0]
    errors = y_test_arr - y_test_pred
    ax3.hist(errors, bins=30, color='orange', edgecolor='black', alpha=0.7)
    ax3.axvline(x=0, color='red', linestyle='--', linewidth=2)
    ax3.set_title('Prediction Error Distribution', fontweight='bold')
    ax3.set_xlabel('Error ($)')
    ax3.set_ylabel('Frequency')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Feature Importance
    ax4 = axes[1, 1]
    top_features = feature_importance.head(10)
    bars = ax4.barh(top_features['Feature'], top_features['Importance'], color='purple', alpha=0.7)
    ax4.set_title('Top 10 Feature Importance', fontweight='bold')
    ax4.set_xlabel('Importance')
    ax4.invert_yaxis()
    ax4.grid(True, alpha=0.3, axis='x')
    
    # Add values on bars
    for bar, value in zip(bars, top_features['Importance']):
        ax4.text(value + 0.005, bar.get_y() + bar.get_height()/2, 
                f'{value:.3f}', va='center', fontsize=9)
    
    plt.tight_layout()
    
    # Save plots
    plot_path = 'results/prediction_analysis.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {plot_path}")
    
    # Save individual plots for README
    # Plot 1: Price prediction
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(dates_test[:len(y_test_arr)], y_test_arr, label='Actual', color='blue', linewidth=2)
    ax1.plot(dates_test[:len(y_test_pred)], y_test_pred, label='Predicted', color='red', linewidth=2, alpha=0.8)
    ax1.set_title(f'{TICKER} Stock Price Prediction - Test Set Results', fontweight='bold')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Price ($)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('results/actual_vs_predicted.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: results/actual_vs_predicted.png")
    plt.close()
    
    # Plot 2: Feature importance
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    bars = ax2.barh(top_features['Feature'], top_features['Importance'], 
                    color='steelblue', alpha=0.8)
    ax2.set_title('Feature Importance - Random Forest Model', fontweight='bold')
    ax2.set_xlabel('Importance Score')
    ax2.invert_yaxis()
    ax2.grid(True, alpha=0.3, axis='x')
    for bar, value in zip(bars, top_features['Importance']):
        ax2.text(value + 0.005, bar.get_y() + bar.get_height()/2, 
                f'{value:.3f}', va='center', fontsize=10)
    plt.tight_layout()
    plt.savefig('results/feature_importance.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: results/feature_importance.png")
    plt.close()
    
    return fig


def save_results(metrics, feature_importance):
    """
    Save results to text file.
    """
    results_path = 'results/metrics.txt'
    with open(results_path, 'w') as f:
        f.write("="*50 + "\n")
        f.write("STOCK PRICE PREDICTOR - RESULTS\n")
        f.write("="*50 + "\n\n")
        f.write(f"Ticker: {TICKER}\n")
        f.write(f"Period: {PERIOD}\n")
        f.write(f"Model: Random Forest Regressor\n\n")
        
        f.write("EVALUATION METRICS\n")
        f.write("-"*50 + "\n")
        f.write(f"Test RMSE: ${metrics['test_rmse']:.2f}\n")
        f.write(f"Test MAE:  ${metrics['test_mae']:.2f}\n")
        f.write(f"Test MAPE: {metrics['test_mape']:.2f}%\n\n")
        
        f.write("FEATURE IMPORTANCE\n")
        f.write("-"*50 + "\n")
        for _, row in feature_importance.iterrows():
            f.write(f"{row['Feature']:20s}: {row['Importance']:.4f}\n")
    
    print(f"  Saved: {results_path}")


def main():
    """
    Main execution function.
    """
    print("="*50)
    print("STOCK PRICE PREDICTOR")
    print("="*50)
    print(f"\nTicker: {TICKER}")
    print(f"Analysis Period: {PERIOD}")
    print(f"Model: Random Forest Regressor")
    
    # Step 1: Download data
    print("\n" + "="*50)
    print("STEP 1: DATA COLLECTION")
    print("="*50)
    raw_data = download_data()
    
    # Step 2: Feature engineering
    print("\n" + "="*50)
    print("STEP 2: FEATURE ENGINEERING")
    print("="*50)
    data_with_features = create_features(raw_data)
    print("Features created:")
    print("  - Past prices (1-5 days lag)")
    print("  - Moving averages (5, 10, 20 days)")
    print("  - Price change %")
    print("  - Volume and volume MA")
    
    # Step 3: Prepare data
    X, y, dates, feature_cols = prepare_data(data_with_features)
    print(f"\nTotal samples after cleaning: {len(X)}")
    print(f"Features: {len(feature_cols)}")
    
    # Step 4: Train model
    model, scaler, X_train, X_test, y_train, y_test, y_train_pred, y_test_pred, dates_test = train_model(X, y, dates)
    
    # Step 5: Evaluate
    metrics = evaluate_model(y_train, y_test, y_train_pred, y_test_pred, feature_cols, model)
    
    # Step 6: Plot results
    fig = plot_results(y_test, y_test_pred, dates_test, metrics, metrics['feature_importance'])
    
    # Step 7: Save results
    save_results(metrics, metrics['feature_importance'])
    
    print("\n" + "="*50)
    print("COMPLETED SUCCESSFULLY!")
    print("="*50)
    print("\nGenerated files:")
    print("  - results/actual_vs_predicted.png")
    print("  - results/feature_importance.png")
    print("  - results/prediction_analysis.png")
    print("  - results/metrics.txt")
    
    return model, scaler, metrics


if __name__ == "__main__":
    main()
