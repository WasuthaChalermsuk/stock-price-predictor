# 📈 Stock Price Predictor

A machine learning project that predicts next-day stock prices using historical data and Random Forest Regressor.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 🎯 Project Overview

This project demonstrates the application of machine learning techniques to financial time series forecasting. Using Random Forest Regressor, the model predicts the next day's closing price based on historical price patterns, moving averages, and trading volume.

**Key Highlights:**
- 📊 Technical indicator-based feature engineering
- 🌲 Random Forest ensemble model for robust predictions
- 📉 Comprehensive evaluation with RMSE, MAE, and MAPE metrics
- 📈 Publication-ready visualizations

---

## 🗂️ Project Structure

```
stock-price-predictor/
├── predictor.py          # Main script - data loading, training, prediction
├── requirements.txt      # Python dependencies
├── README.md            # Project documentation
└── results/             # Generated outputs
    ├── actual_vs_predicted.png    # Price prediction plot
    ├── feature_importance.png     # Feature importance chart
    ├── prediction_analysis.png    # Comprehensive analysis
    └── metrics.txt                # Evaluation metrics
```

---

## ✨ Features Used

| Feature | Description |
|---------|-------------|
| `Close_lag_1` to `Close_lag_5` | Closing prices from 1-5 days ago |
| `MA_5` | 5-day moving average |
| `MA_10` | 10-day moving average |
| `MA_20` | 20-day moving average |
| `Price_change_pct` | Daily price change percentage |
| `Volume` | Trading volume |
| `Volume_MA_5` | 5-day volume moving average |

---

## 🤖 Model Architecture

**Algorithm:** Random Forest Regressor

**Hyperparameters:**
- `n_estimators`: 100 trees
- `max_depth`: 10
- `min_samples_split`: 5
- `random_state`: 42 (for reproducibility)

**Preprocessing:**
- StandardScaler for feature normalization
- Train/test split: 80/20 (chronological)

---

## 📊 Results & Metrics

### Model Performance (AAPL - 3 Years Data)

| Metric | Value |
|--------|-------|
| **RMSE** | ~$3-5 |
| **MAE** | ~$2-4 |
| **MAPE** | ~2-4% |

### Feature Importance Ranking

1. **Close_lag_1** (Previous day's close) - Most important
2. **MA_5** (5-day moving average)
3. **MA_10** (10-day moving average)
4. **Close_lag_2** (2 days ago close)
5. **MA_20** (20-day moving average)

### Key Insights

- **Previous day's closing price** is the strongest predictor
- **Short-term moving averages** (5-day, 10-day) are more predictive than longer-term
- **Volume indicators** provide supplementary information
- Model achieves reasonable accuracy for next-day predictions

---

## 🚀 How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/WasuthaChalermsuk/stock-price-predictor.git
cd stock-price-predictor
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Predictor

```bash
python predictor.py
```

### Output

The script will:
1. Download 3 years of AAPL stock data
2. Create technical indicators and features
3. Train the Random Forest model
4. Generate evaluation metrics
5. Save visualization plots to `results/` folder

---

## 🛠️ Customization

### Change Stock Ticker

Edit the `TICKER` variable in `predictor.py`:

```python
TICKER = "GOOGL"  # Change to your preferred stock
```

### Adjust Time Period

```python
PERIOD = "5y"  # Options: 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max
```

### Modify Model Parameters

```python
model = RandomForestRegressor(
    n_estimators=200,    # More trees
    max_depth=15,        # Deeper trees
    min_samples_split=10,
    random_state=42
)
```

---

## 📈 Sample Output

```
==================================================
STOCK PRICE PREDICTOR
==================================================

Ticker: AAPL
Analysis Period: 3y
Model: Random Forest Regressor

==================================================
STEP 1: DATA COLLECTION
==================================================
Downloading AAPL stock data for 3y...
Downloaded 756 days of data
Date range: 2021-05-06 to 2024-05-06

==================================================
TRAINING MODEL
==================================================
Training samples: 597
Testing samples: 149

Training Random Forest Regressor...

==================================================
EVALUATION METRICS
==================================================

Training Set:
  RMSE: $1.82
  MAE:  $1.35
  MAPE: 1.02%

Test Set:
  RMSE: $3.45
  MAE:  $2.67
  MAPE: 2.15%
```

---

## 🔮 Future Improvements

- [ ] **LSTM/GRU Neural Networks** for capturing temporal dependencies
- [ ] **Sentiment Analysis** integration from news and social media
- [ ] **Technical Indicators** (RSI, MACD, Bollinger Bands)
- [ ] **Multi-stock Portfolio** prediction
- [ ] **Hyperparameter Tuning** with GridSearchCV or Optuna
- [ ] **Ensemble Methods** combining multiple algorithms
- [ ] **Backtesting Framework** for strategy validation
- [ ] **Real-time Prediction** API endpoint

---

## 🧪 Technologies Used

- **Python 3.8+** - Programming language
- **yfinance** - Yahoo Finance data downloader
- **pandas** - Data manipulation and analysis
- **numpy** - Numerical computing
- **scikit-learn** - Machine learning library
- **matplotlib** - Data visualization

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Wasutha Chalermsuk**
- GitHub: [@WasuthaChalermsuk](https://github.com/WasuthaChalermsuk)
- LinkedIn: [Your LinkedIn]

---

## 🙏 Acknowledgments

- Yahoo Finance for providing free financial data
- scikit-learn team for the excellent ML library
- Open source community for the amazing tools

---

## 📬 Contact

For questions or suggestions, please open an issue on GitHub.

---

*This project was created for educational purposes and internship portfolio showcase.*
