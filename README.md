# NSE Stocks Analysis - AI Price Prediction

An AI-powered machine learning project to predict next-day stock prices for NSE (National Stock Exchange) listed companies using Python.

## Project Overview

This project leverages artificial intelligence and machine learning techniques to analyze historical stock data and predict stock prices for the next trading day. By combining data analysis, feature engineering, and advanced ML models, we aim to provide data-driven insights for stock market analysis.

## Features

- Historical stock data analysis
- Data preprocessing and feature engineering
- Multiple ML model implementations (Linear Regression, LSTM, Random Forest, etc.)
- Next-day price prediction
- Model performance evaluation and metrics
- Data visualization and insights

## Technology Stack

- **Python** - Core programming language
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computations
- **Scikit-learn** - Machine learning algorithms
- **TensorFlow/Keras** - Deep learning models
- **Matplotlib/Seaborn** - Data visualization
- **Jupyter Notebook** - Interactive development

## Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Virtual environment (recommended)

## Installation Steps

### 1. Clone the Repository

```bash
git clone https://github.com/sumit1030643/nse_stocks_analysis.git
cd nse_stocks_analysis
```

### 2. Create a Virtual Environment

```bash
# On Windows
python -m venv venv
venv\Scripts\activate

# On macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Required Dependencies

```bash
pip install -r requirements.txt
```

**Key packages to install:**
```bash
pip install pandas numpy scikit-learn tensorflow keras matplotlib seaborn jupyter
```

### 4. Data Collection

Obtain NSE stock data using:
- Yahoo Finance API
- Alpha Vantage
- NSE official data
- Kaggle datasets

```bash
# Example using yfinance
pip install yfinance
```

## Project Workflow

### Step 1: Data Collection & Preparation

- Download historical stock data (OHLC - Open, High, Low, Close)
- Include volume data for better analysis
- Ensure data quality and handle missing values

```python
import yfinance as yf

# Fetch stock data
ticker = "SBIN.NS"  # State Bank of India
data = yf.download(ticker, start="2022-01-01", end="2024-12-31")
```

### Step 2: Exploratory Data Analysis (EDA)

- Analyze data distribution
- Identify trends and patterns
- Visualize stock price movements
- Calculate basic statistics

```python
import pandas as pd
import matplotlib.pyplot as plt

# Plot stock prices
plt.figure(figsize=(12, 6))
plt.plot(data['Close'])
plt.title('Stock Price History')
plt.xlabel('Date')
plt.ylabel('Price')
plt.show()
```

### Step 3: Feature Engineering

Create meaningful features for the model:

```python
# Technical Indicators
data['MA_20'] = data['Close'].rolling(window=20).mean()
data['MA_50'] = data['Close'].rolling(window=50).mean()
data['RSI'] = calculate_rsi(data['Close'])
data['MACD'] = calculate_macd(data['Close'])

# Price movements
data['Daily_Return'] = data['Close'].pct_change()
data['Price_Change'] = data['Close'].diff()
data['Volatility'] = data['Daily_Return'].rolling(window=20).std()
```

### Step 4: Data Preprocessing

- Normalize/Standardize features
- Handle missing values
- Split data into train/test sets
- Prepare sequences for time-series models

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data[['Close']])

# Train-Test Split
train_size = int(len(data) * 0.8)
train_data = scaled_data[:train_size]
test_data = scaled_data[train_size:]
```

### Step 5: Model Development

#### Option A: Linear Regression (Baseline)

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

#### Option B: LSTM (Deep Learning)

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

model = Sequential([
    LSTM(50, activation='relu', input_shape=(lookback, 1)),
    LSTM(50, activation='relu'),
    Dense(25, activation='relu'),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X_train, y_train, epochs=50, batch_size=32)
```

#### Option C: Random Forest Regressor

```python
from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

### Step 6: Model Evaluation

```python
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print(f"RMSE: {rmse}")
print(f"MAE: {mae}")
print(f"R² Score: {r2}")
```

### Step 7: Next-Day Price Prediction

```python
# Make prediction for tomorrow
last_sequence = scaled_data[-lookback:]
next_day_prediction = model.predict(last_sequence.reshape(1, lookback, 1))
next_day_price = scaler.inverse_transform(next_day_prediction)

print(f"Predicted Price for Tomorrow: ₹{next_day_price[0][0]:.2f}")
```

## How This Helps in Predicting Next-Day Stock Prices

### 1. **Pattern Recognition**
- ML models learn historical patterns and market behavior
- Identify recurring trends in stock movements
- Recognize seasonal and cyclical patterns

### 2. **Feature Relationships**
- Discover correlations between different technical indicators
- Understand impact of volume, volatility, and momentum
- Capture non-linear relationships humans might miss

### 3. **Time-Series Analysis**
- LSTM models excel at capturing temporal dependencies
- Predict based on sequential patterns in historical data
- Account for autoregressive relationships in stock prices

### 4. **Statistical Accuracy**
- Reduce bias through data-driven predictions
- Provide confidence intervals for predictions
- Evaluate model reliability through multiple metrics

### 5. **Adaptive Learning**
- Models can be retrained with new data
- Adapt to changing market conditions
- Improve predictions over time

### 6. **Risk Management**
- Quantify prediction uncertainty
- Support investment decision-making
- Help in portfolio optimization

### 7. **Multiple Model Comparison**
- Ensemble methods combine multiple models
- Improve prediction accuracy
- Reduce overfitting risks

## Usage Example

```bash
# Run prediction script
python predict_stock.py --ticker "SBIN.NS" --days 1

# Run Jupyter notebook
jupyter notebook analysis.ipynb
```

## File Structure

```
nse_stocks_analysis/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Feature_Engineering.ipynb
│   └── 03_Model_Training.ipynb
├── src/
│   ├── data_collection.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   └── prediction.py
├── models/
│   └── trained_models/
└── output/
    └── predictions/
```

## Important Considerations

⚠️ **Disclaimer:**
- Stock market predictions are inherently uncertain
- Past performance does not guarantee future results
- Always combine AI predictions with fundamental analysis
- Use this tool for educational and analytical purposes
- Consult financial advisors before making investment decisions

## Best Practices

1. **Regular Model Retraining** - Update models with recent data
2. **Cross-Validation** - Use time-series cross-validation
3. **Avoid Overfitting** - Monitor validation metrics closely
4. **Feature Scaling** - Normalize all input features
5. **Data Quality** - Ensure clean, accurate historical data
6. **Performance Monitoring** - Track prediction accuracy over time

## Troubleshooting

### Common Issues

**Issue:** Model predictions are too far off
- **Solution:** Increase training data, engineer better features, try different model architectures

**Issue:** High training loss
- **Solution:** Adjust learning rate, increase model complexity, check data quality

**Issue:** Memory errors with large datasets
- **Solution:** Use data generators, reduce batch size, implement data chunking

## Future Enhancements

- [ ] Add sentiment analysis from news/social media
- [ ] Implement ensemble models
- [ ] Create real-time prediction API
- [ ] Add web dashboard for visualization
- [ ] Support for multiple stock screening
- [ ] Advanced anomaly detection

## Resources & References

- [scikit-learn Documentation](https://scikit-learn.org/)
- [TensorFlow/Keras Guide](https://www.tensorflow.org/)
- [Time Series Forecasting](https://pandas.pydata.org/docs/user_guide/timeseries.html)
- [Technical Analysis Indicators](https://en.wikipedia.org/wiki/Technical_analysis)

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -am 'Add improvement'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Create a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contact & Support

For questions, issues, or suggestions:
- Open an issue on GitHub
- Contact the maintainer

---

**Last Updated:** May 5, 2026

**Happy Predicting! 📈**
