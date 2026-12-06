import json

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from train_model import (
    BASE_FEATURES,
    DATA_PATH,
    FEATURE_COLS_PATH,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    SCALER_PATH,
    STOCKS,
    encode_rows,
    load_and_engineer,
    prepare_features,
    train_pipeline,
)

st.set_page_config(
    page_title="NSE Top 10 Stock Price Prediction",
    layout="wide",
)


def fmt_inr(val):
    return f"₹{val:,.2f}"


def fmt_change(val):
    sign = "+" if val >= 0 else "-"
    return f"{sign}₹{abs(val):,.2f}"


def style_chart(fig, title, x_label="", y_label="", height=430):
    fig.update_layout(
        title=title,
        xaxis_title=x_label,
        yaxis_title=y_label,
        height=height,
        hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=15, r=15, t=50, b=15),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(showgrid=True, gridcolor="rgba(128,128,128,0.18)"),
        yaxis=dict(showgrid=True, gridcolor="rgba(128,128,128,0.18)"),
    )
    return fig


@st.cache_resource
def load_artifacts():
    paths = [MODEL_PATH, SCALER_PATH, FEATURE_COLS_PATH, METRICS_PATH, METADATA_PATH]
    if any(not p.exists() for p in paths):
        train_pipeline()

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_cols = joblib.load(FEATURE_COLS_PATH)

    with METRICS_PATH.open("r", encoding="utf-8") as f:
        metrics_df = pd.DataFrame(json.load(f))
    with METADATA_PATH.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    return model, scaler, feature_cols, metrics_df, meta


@st.cache_data
def load_dataset(cache_key):
    _ = cache_key
    df = load_and_engineer(data_path=DATA_PATH)
    df_sel, df_enc, feature_cols, clip_bounds = prepare_features(df)

    dates = sorted(df_enc["Date"].unique())
    split_date = pd.Timestamp(dates[int(len(dates) * 0.8)])
    test_enc = df_enc[df_enc["Date"] >= split_date].copy()

    test_view = test_enc[["Date", "Close", "MA_5", "MA_20", "Target_Next_Close"]].copy()
    test_view["Symbol"] = df_sel.loc[test_enc.index, "Symbol"].values

    # Use the most recent row per stock that has all input features, even if Target_Next_Close is NaN
    latest_df = (
        df.dropna(subset=BASE_FEATURES)
        .sort_values(["Symbol", "Date"])
        .groupby("Symbol")
        .tail(1)
        .reset_index(drop=True)
    )

    clean_df = df.dropna().reset_index(drop=True)
    sel_num_cols = ["Close", "Volume", "MA_5", "MA_20", "Daily_Return", "High_Low_Diff", "Target_Next_Close"]
    all_num_cols = [
        "Close", "High", "Low", "Open", "Volume", "Prev_Close",
        "MA_5", "MA_20", "Daily_Return", "High_Low_Diff", "Target_Next_Close",
    ]

    return {
        "X_test": test_enc[feature_cols],
        "test_view": test_view,
        "latest_df": latest_df,
        "clip_bounds": clip_bounds,
        "corr_selected": df_sel[sel_num_cols].corr(),
        "corr_all": clean_df[all_num_cols].corr(),
    }


@st.cache_data
def build_predictions(_model, _scaler, uses_scaler, feature_cols, clip_bounds, X_test, test_view, latest_df, cache_key):
    _ = cache_key
    X_test_in = _scaler.transform(X_test) if uses_scaler else X_test
    test_preds = test_view.copy()
    test_preds["Predicted_Close"] = _model.predict(X_test_in)

    X_latest = encode_rows(latest_df, feature_cols, clip_bounds=clip_bounds)
    X_latest_in = _scaler.transform(X_latest) if uses_scaler else X_latest

    forecasts = latest_df[["Symbol", "Date", "Close", "Volume", "MA_5", "MA_20", "Daily_Return", "High_Low_Diff"]].copy()
    forecasts["Predicted_Next_Close"] = _model.predict(X_latest_in)
    forecasts["Expected_Change"] = forecasts["Predicted_Next_Close"] - forecasts["Close"]
    forecasts["Expected_Pct"] = (forecasts["Expected_Change"] / forecasts["Close"]) * 100.0
    return test_preds, forecasts


model, scaler, feature_cols, metrics_df, meta = load_artifacts()
cache_key = meta.get("trained_at", "init")
data = load_dataset(cache_key)
clip_bounds = meta.get("clip_bounds", data["clip_bounds"])
uses_scaler = bool(meta.get("uses_scaler", True))

test_preds, forecasts = build_predictions(
    model,
    scaler,
    uses_scaler,
    feature_cols,
    clip_bounds,
    data["X_test"],
    data["test_view"],
    data["latest_df"],
    cache_key,
)

# Sidebar
st.sidebar.header("Controls")
selected_stock = st.sidebar.selectbox("Select NSE Stock", STOCKS)
fetch_fresh = st.sidebar.checkbox("Download fresh 1Y data via yfinance", value=False)

if st.sidebar.button("Refresh / Retrain Model", width="stretch", type="primary"):
    with st.spinner("Retraining models..."):
        try:
            train_pipeline(force_fetch=fetch_fresh)
            st.cache_data.clear()
            st.cache_resource.clear()
            st.session_state["retrain_ok"] = True
            st.rerun()
        except Exception as exc:
            st.sidebar.error(f"Error: {exc}")

if st.session_state.pop("retrain_ok", False):
    st.sidebar.success("Model retrained successfully.")

st.sidebar.divider()
st.sidebar.markdown(
    f"""
    **Model:** {meta['best_model']}  
    **Test R²:** {metrics_df.iloc[0]['R2']:.4f}  
    **Test RMSE:** {fmt_inr(float(metrics_df.iloc[0]['RMSE']))}  
    **Data:** {meta['data_start']} to {meta['data_end']}  
    **Split Date:** {meta['split_date']} ({meta['train_rows']} train / {meta['test_rows']} test)
    """
)

# Header
st.title("NSE Top 10 Stock Price Prediction")
st.caption("Next-day closing price forecasts for top NSE stocks using chronological ML validation.")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Next-Day Price Prediction",
        "All 10 Stocks Forecast",
        "Model Performance & EDA",
        "Custom What-If Predictor",
    ]
)

with tab1:
    row = forecasts[forecasts["Symbol"] == selected_stock].iloc[0]
    stock_test = test_preds[test_preds["Symbol"] == selected_stock].sort_values("Date")

    latest_close = float(row["Close"])
    pred_close = float(row["Predicted_Next_Close"])
    chg = float(row["Expected_Change"])
    chg_pct = float(row["Expected_Pct"])
    best_r2 = float(metrics_df.iloc[0]["R2"])
    latest_date = pd.Timestamp(row["Date"]).strftime("%d %b %Y")

    st.subheader(f"{selected_stock} (as of {latest_date})")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest Closing Price", fmt_inr(latest_close), border=True)
    c2.metric("Predicted Next-Day Close", fmt_inr(pred_close), border=True)
    c3.metric("Expected Change", fmt_change(chg), delta=f"{chg_pct:+.2f}%", border=True)
    c4.metric("Model R² Score", f"{best_r2:.4f}", border=True)

    show_ma = st.checkbox("Overlay MA_5 and MA_20", value=False)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=stock_test["Date"],
            y=stock_test["Target_Next_Close"],
            mode="lines+markers",
            name="Actual Price",
            line=dict(color="#2563eb", width=2.2),
            marker=dict(size=5),
            hovertemplate="Actual: ₹%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=stock_test["Date"],
            y=stock_test["Predicted_Close"],
            mode="lines+markers",
            name="Predicted Price",
            line=dict(color="#f97316", width=2.2, dash="dash"),
            marker=dict(size=5, symbol="x"),
            hovertemplate="Predicted: ₹%{y:,.2f}<extra></extra>",
        )
    )

    if show_ma:
        fig.add_trace(
            go.Scatter(
                x=stock_test["Date"],
                y=stock_test["MA_5"],
                mode="lines",
                name="MA_5",
                line=dict(color="#10b981", width=1.6, dash="dot"),
                hovertemplate="MA_5: ₹%{y:,.2f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=stock_test["Date"],
                y=stock_test["MA_20"],
                mode="lines",
                name="MA_20",
                line=dict(color="#a855f7", width=1.6, dash="dashdot"),
                hovertemplate="MA_20: ₹%{y:,.2f}<extra></extra>",
            )
        )

    style_chart(fig, f"{selected_stock}: Actual vs. Predicted Price (Test Set)", "Date", "Price (₹)", height=440)
    st.plotly_chart(fig, width="stretch")

    s_mae = mean_absolute_error(stock_test["Target_Next_Close"], stock_test["Predicted_Close"])
    s_rmse = float(np.sqrt(mean_squared_error(stock_test["Target_Next_Close"], stock_test["Predicted_Close"])))
    s_r2 = r2_score(stock_test["Target_Next_Close"], stock_test["Predicted_Close"])

    m1, m2, m3 = st.columns(3)
    m1.metric(f"{selected_stock} Test MAE", fmt_inr(s_mae), border=True)
    m2.metric(f"{selected_stock} Test RMSE", fmt_inr(s_rmse), border=True)
    m3.metric(f"{selected_stock} Test R²", f"{s_r2:.4f}", border=True)

with tab2:
    st.subheader("All 10 Stocks Forecast")
    summary = forecasts[["Symbol", "Date", "Close", "Predicted_Next_Close", "Expected_Change", "Expected_Pct"]].copy()
    summary["Date"] = pd.to_datetime(summary["Date"]).dt.strftime("%d %b %Y")
    summary = summary.sort_values("Expected_Pct", ascending=False).reset_index(drop=True)

    table_df = pd.DataFrame(
        {
            "Symbol": summary["Symbol"],
            "Latest Date": summary["Date"],
            "Latest Close (₹)": summary["Close"].round(2),
            "Predicted Next Close (₹)": summary["Predicted_Next_Close"].round(2),
            "Expected Change (₹)": summary["Expected_Change"].round(2),
            "Expected % Move": summary["Expected_Pct"].round(2),
        }
    )

    styled_table = table_df.style.format(
        {
            "Latest Close (₹)": "₹{:,.2f}",
            "Predicted Next Close (₹)": "₹{:,.2f}",
            "Expected Change (₹)": fmt_change,
            "Expected % Move": "{:+.2f}%",
        }
    )
    st.dataframe(styled_table, width="stretch", hide_index=True)

    bar_df = summary.sort_values("Expected_Pct", ascending=True)
    colors = ["#10b981" if v >= 0 else "#ef4444" for v in bar_df["Expected_Pct"]]
    bar_fig = go.Figure(
        go.Bar(
            x=bar_df["Expected_Pct"],
            y=bar_df["Symbol"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.2f}%" for v in bar_df["Expected_Pct"]],
            textposition="outside",
            hovertemplate="%{y}: %{x:+.2f}%<extra></extra>",
        )
    )
    style_chart(bar_fig, "Expected Next-Day % Move by Stock", "Expected Move (%)", "Symbol", height=390)
    bar_fig.update_layout(hovermode="y unified")
    bar_fig.add_vline(x=0, line_width=1, line_dash="dash", line_color="rgba(128,128,128,0.6)")
    st.plotly_chart(bar_fig, width="stretch")

with tab3:
    st.subheader("Model Performance Comparison")
    col_tbl, col_plot = st.columns([1, 1.2], gap="large")

    with col_tbl:
        comp_df = metrics_df[["Model", "MAE", "RMSE", "R2"]].rename(
            columns={"MAE": "MAE (₹)", "RMSE": "RMSE (₹)", "R2": "R²"}
        )
        st.dataframe(
            comp_df.style.format({"MAE (₹)": "₹{:,.3f}", "RMSE (₹)": "₹{:,.3f}", "R²": "{:.4f}"}),
            width="stretch",
            hide_index=True,
        )

    with col_plot:
        err_fig = go.Figure()
        err_fig.add_trace(go.Bar(name="MAE (₹)", x=metrics_df["Model"], y=metrics_df["MAE"], marker_color="#38bdf8"))
        err_fig.add_trace(go.Bar(name="RMSE (₹)", x=metrics_df["Model"], y=metrics_df["RMSE"], marker_color="#f97316"))
        err_fig.update_layout(barmode="group")
        style_chart(err_fig, "Test Error by Model", "Model", "Error (₹)", height=320)
        st.plotly_chart(err_fig, width="stretch")

    st.divider()
    st.subheader("Feature Correlation Heatmap")

    scope = st.radio(
        "Features to display",
        ["Model Features", "All Engineered Features"],
        horizontal=True,
    )
    corr = data["corr_selected"] if scope == "Model Features" else data["corr_all"]

    corr_fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            zmin=-1,
            zmax=1,
            colorscale="RdBu_r",
            text=np.round(corr.values, 2),
            texttemplate="%{text:.2f}",
            hovertemplate="%{y} vs %{x}: %{z:.3f}<extra></extra>",
        )
    )
    style_chart(corr_fig, f"Correlation Matrix ({scope})", height=500)
    corr_fig.update_layout(
        hovermode="closest",
        yaxis=dict(autorange="reversed", showgrid=False),
        xaxis=dict(showgrid=False),
    )
    st.plotly_chart(corr_fig, width="stretch")

with tab4:
    st.subheader(f"Custom What-If Predictor ({selected_stock})")
    defaults = forecasts[forecasts["Symbol"] == selected_stock].iloc[0]

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        close_in = st.number_input(
            "Close (₹)",
            min_value=1.0,
            value=float(round(defaults["Close"], 2)),
            step=5.0,
            format="%.2f",
            key=f"{selected_stock}_close",
        )
        ma5_in = st.number_input(
            "MA_5 (₹)",
            min_value=1.0,
            value=float(round(defaults["MA_5"], 2)),
            step=5.0,
            format="%.2f",
            key=f"{selected_stock}_ma5",
        )
    with col_b:
        ma20_in = st.number_input(
            "MA_20 (₹)",
            min_value=1.0,
            value=float(round(defaults["MA_20"], 2)),
            step=5.0,
            format="%.2f",
            key=f"{selected_stock}_ma20",
        )
        vol_in = st.number_input(
            "Volume",
            min_value=0.0,
            value=float(round(defaults["Volume"], 0)),
            step=100000.0,
            format="%.0f",
            key=f"{selected_stock}_vol",
        )
    with col_c:
        hl_in = st.number_input(
            "High_Low_Diff (₹)",
            min_value=0.0,
            value=float(round(defaults["High_Low_Diff"], 2)),
            step=1.0,
            format="%.2f",
            key=f"{selected_stock}_hl",
        )
        ret_in = st.number_input(
            "Daily_Return (e.g. 0.015 = +1.5%)",
            min_value=-0.50,
            max_value=0.50,
            value=float(round(defaults["Daily_Return"], 5)),
            step=0.0025,
            format="%.5f",
            key=f"{selected_stock}_ret",
        )

    apply_clip = st.checkbox("Apply training 1st–99th percentile bounds", value=True)

    sample = pd.DataFrame(
        [
            {
                "Symbol": selected_stock,
                "Close": close_in,
                "Volume": vol_in,
                "MA_5": ma5_in,
                "MA_20": ma20_in,
                "Daily_Return": ret_in,
                "High_Low_Diff": hl_in,
            }
        ]
    )
    encoded = encode_rows(sample, feature_cols, clip_bounds=clip_bounds if apply_clip else None)
    X_in = scaler.transform(encoded) if uses_scaler else encoded
    pred_val = float(model.predict(X_in)[0])
    diff_val = pred_val - close_in
    diff_pct = (diff_val / close_in) * 100.0 if close_in else 0.0

    r1, r2, r3 = st.columns(3)
    r1.metric("Input Close", fmt_inr(close_in), border=True)
    r2.metric("Predicted Next-Day Close", fmt_inr(pred_val), border=True)
    r3.metric("Expected Change", fmt_change(diff_val), delta=f"{diff_pct:+.2f}%", border=True)

st.divider()
st.caption("Disclaimer: This is an academic machine learning project built for learning purposes and is not financial advice.")
