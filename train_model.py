import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "nse_top10_1year.csv"
MODELS_DIR = BASE_DIR / "models"

MODEL_PATH = MODELS_DIR / "nse_price_model.pkl"
SCALER_PATH = MODELS_DIR / "nse_scaler.pkl"
FEATURE_COLS_PATH = MODELS_DIR / "feature_cols.pkl"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

STOCKS = [
    "RELIANCE",
    "HDFCBANK",
    "BHARTIARTL",
    "ICICIBANK",
    "SBIN",
    "TCS",
    "BAJFINANCE",
    "LT",
    "KOTAKBANK",
    "HINDUNILVR",
]

DROP_COLS = ["Open", "High", "Low", "Prev_Close"]
CLIP_COLS = ["Volume", "High_Low_Diff", "Daily_Return"]
BASE_FEATURES = ["Close", "Volume", "MA_5", "MA_20", "Daily_Return", "High_Low_Diff"]


def fetch_nse_data(output_path=DATA_PATH, period="1y"):
    """Download 1 year of daily NSE data via yfinance if the CSV is missing."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("yfinance is not installed. Run: pip install yfinance") from exc

    frames = []
    for symbol in STOCKS:
        df_sym = yf.Ticker(f"{symbol}.NS").history(period=period, interval="1d", auto_adjust=True)
        if df_sym.empty:
            continue

        if isinstance(df_sym.columns, pd.MultiIndex):
            df_sym.columns = df_sym.columns.get_level_values(0)

        df_sym = df_sym.reset_index()
        date_col = "Date" if "Date" in df_sym.columns else df_sym.columns[0]
        df_sym["Date"] = pd.to_datetime(df_sym[date_col]).dt.tz_localize(None).dt.strftime("%d-%m-%Y")
        df_sym["Symbol"] = symbol
        frames.append(df_sym[["Date", "Close", "High", "Low", "Open", "Volume", "Symbol"]])

    if not frames:
        raise RuntimeError("Could not download stock data from yfinance.")

    data = pd.concat(frames, ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)
    return data


def load_and_engineer(data_path=DATA_PATH, force_fetch=False):
    if force_fetch or not data_path.exists():
        fetch_nse_data(output_path=data_path)

    df = pd.read_csv(data_path)
    df = df[df["Symbol"].isin(STOCKS)].copy()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

    # Group by Symbol so rolling windows and shifts don't leak across stocks
    df["Prev_Close"] = df.groupby("Symbol")["Close"].shift(1)
    df["MA_5"] = df.groupby("Symbol")["Close"].transform(lambda x: x.rolling(5).mean())
    df["MA_20"] = df.groupby("Symbol")["Close"].transform(lambda x: x.rolling(20).mean())
    df["Daily_Return"] = df.groupby("Symbol")["Close"].pct_change()
    df["High_Low_Diff"] = df["High"] - df["Low"]
    df["Target_Next_Close"] = df.groupby("Symbol")["Close"].shift(-1)
    return df


def prepare_features(df):
    df_clean = df.dropna().reset_index(drop=True)
    df_sel = df_clean.drop(columns=DROP_COLS).copy()

    clip_bounds = {}
    for col in CLIP_COLS:
        low = float(df_sel[col].quantile(0.01))
        high = float(df_sel[col].quantile(0.99))
        df_sel[col] = df_sel[col].clip(lower=low, upper=high)
        clip_bounds[col] = [low, high]

    df_enc = pd.get_dummies(df_sel, columns=["Symbol"], drop_first=True)
    feature_cols = [c for c in df_enc.columns if c not in ["Date", "Target_Next_Close"]]
    return df_sel, df_enc, feature_cols, clip_bounds


def encode_rows(rows, feature_cols, clip_bounds=None):
    # Skip drop_first=True during inference so single-stock inputs map to the exact training columns
    df_tmp = rows.drop(columns=DROP_COLS, errors="ignore").copy()
    if clip_bounds:
        for col, (low, high) in clip_bounds.items():
            if col in df_tmp.columns:
                df_tmp[col] = df_tmp[col].clip(lower=low, upper=high)

    df_enc = pd.get_dummies(df_tmp, columns=["Symbol"], drop_first=False)
    return df_enc.reindex(columns=feature_cols, fill_value=0)


def train_pipeline(data_path=DATA_PATH, models_dir=MODELS_DIR, force_fetch=False):
    df = load_and_engineer(data_path=data_path, force_fetch=force_fetch)
    df_sel, df_enc, feature_cols, clip_bounds = prepare_features(df)

    dates = sorted(df_enc["Date"].unique())
    split_date = pd.Timestamp(dates[int(len(dates) * 0.8)])

    train = df_enc[df_enc["Date"] < split_date]
    test = df_enc[df_enc["Date"] >= split_date]

    X_train, y_train = train[feature_cols], train["Target_Next_Close"]
    X_test, y_test = test[feature_cols], test["Target_Next_Close"]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    candidates = {
        "Linear Regression": (LinearRegression(), True),
        "Ridge Regression": (Ridge(alpha=1.0), True),
        "Random Forest": (RandomForestRegressor(n_estimators=100, random_state=42), False),
        "Gradient Boosting": (GradientBoostingRegressor(random_state=42), False),
    }

    results = []
    fitted = {}
    for name, (model, use_scaled) in candidates.items():
        if use_scaled:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        results.append(
            {
                "Model": name,
                "MAE": round(float(mae), 3),
                "RMSE": round(float(rmse), 3),
                "R2": round(float(r2), 4),
                "Uses_Scaler": use_scaled,
            }
        )
        fitted[name] = (model, use_scaled)

    results_df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    best_name = results_df.iloc[0]["Model"]
    best_model, best_scaled = fitted[best_name]
    results_df["Is_Best"] = results_df["Model"] == best_name

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, models_dir / "nse_price_model.pkl")
    joblib.dump(scaler, models_dir / "nse_scaler.pkl")
    joblib.dump(feature_cols, models_dir / "feature_cols.pkl")

    with (models_dir / "model_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results_df.to_dict(orient="records"), f, indent=2)

    meta = {
        "best_model": best_name,
        "uses_scaler": best_scaled,
        "split_date": split_date.strftime("%Y-%m-%d"),
        "data_start": df["Date"].min().strftime("%Y-%m-%d"),
        "data_end": df["Date"].max().strftime("%Y-%m-%d"),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "clip_bounds": clip_bounds,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
    with (models_dir / "model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return results_df, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train NSE Top 10 stock price models.")
    parser.add_argument("--fetch", action="store_true", help="Fetch fresh 1Y data from yfinance.")
    args = parser.parse_args()

    metrics_df, meta = train_pipeline(force_fetch=args.fetch)
    print(f"Data: {meta['data_start']} to {meta['data_end']}")
    print(f"Split Date: {meta['split_date']} | Train: {meta['train_rows']} | Test: {meta['test_rows']}")
    print(f"Best Model: {meta['best_model']}\n")
    print(metrics_df.to_string(index=False))
