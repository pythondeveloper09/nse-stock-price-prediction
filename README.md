# NSE Top 10 Stock Price Prediction

A machine learning project and Streamlit web application that predicts the next trading day's closing price for the top 10 NSE stocks using 1 year of historical market data.

## Stocks Covered
RELIANCE, HDFCBANK, BHARTIARTL, ICICIBANK, SBIN, TCS, BAJFINANCE, LT, KOTAKBANK, and HINDUNILVR.

## Project Structure
```text
nse-stock-price-prediction/
├── data/
│   └── nse_top10_1year.csv
├── models/
│   ├── nse_price_model.pkl
│   ├── nse_scaler.pkl
│   └── feature_cols.pkl
├── train_model.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
