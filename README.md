# NSE Top 10 Stock Price Prediction

Machine learning project and Streamlit web app for predicting next-day closing prices across 10 NSE stocks using 1 year of daily trading data (`2025-12-04` to `2026-12-04`).

## Stocks Included
- `RELIANCE`
- `HDFCBANK`
- `BHARTIARTL`
- `ICICIBANK`
- `SBIN`
- `TCS`
- `BAJFINANCE`
- `LT`
- `KOTAKBANK`
- `HINDUNILVR`

## Pipeline Overview
1. Load `data/nse_top10_1year.csv` (or download 1 year of daily data with `yfinance` if the CSV is missing).
2. Parse `Date` with `dayfirst=True` and sort by `Symbol` and `Date`.
3. Engineer features per stock: `Prev_Close`, `MA_5`, `MA_20`, `Daily_Return`, `High_Low_Diff`, and `Target_Next_Close`.
4. Drop null rows and remove redundant price columns (`Open`, `High`, `Low`, `Prev_Close`).
5. Cap `Volume`, `High_Low_Diff`, and `Daily_Return` at the 1st and 99th percentiles.
6. One-hot encode `Symbol` (`drop_first=True`) and split chronologically (80% train / 20% test, split date `2026-09-25`).
7. Fit `StandardScaler` on `X_train` only and compare four regression models.

## Model Results (Test Set: 460 Rows)

| Model | MAE (₹) | RMSE (₹) | R² |
|---|---:|---:|---:|
| Linear Regression | 21.235 | 31.352 | 0.9989 |
| Ridge Regression | 22.990 | 33.542 | 0.9988 |
| Random Forest | 28.771 | 42.836 | 0.9980 |
| Gradient Boosting | 31.078 | 45.171 | 0.9978 |

Linear Regression performed best and is saved in `models/nse_price_model.pkl` along with `models/nse_scaler.pkl` and `models/feature_cols.pkl`.

## Tech Stack
- Python
- Streamlit
- pandas, numpy
- scikit-learn, joblib
- plotly, matplotlib, seaborn
- yfinance

## Project Structure

```text
.
├── data/
│   └── nse_top10_1year.csv
├── models/
│   ├── nse_price_model.pkl
│   ├── nse_scaler.pkl
│   ├── feature_cols.pkl
│   ├── model_metrics.json
│   └── model_metadata.json
├── train_model.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup and Run

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell
pip install -r requirements.txt
```

Train the models (uses `data/nse_top10_1year.csv`, or pass `--fetch` to download fresh data from Yahoo Finance):

```bash
python train_model.py
```

Run the Streamlit app:

```bash
streamlit run app.py
```

## Disclaimer
This is an academic machine learning project for educational use only and is not financial advice.
