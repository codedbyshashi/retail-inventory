from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SALES_FILE = BASE_DIR / "sales_data.csv"
DEFAULT_INVENTORY_FILE = BASE_DIR / "inventory_data.csv"


st.set_page_config(
    page_title="Retail Inventory Management Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    .stApp {
        background: #f6f8fb;
        color: #1f2937;
    }
    .main .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
    }
    .hero-panel {
        background: linear-gradient(135deg, #143d59 0%, #1f7a6b 100%);
        border-radius: 20px;
        padding: 1.5rem 1.6rem;
        margin-bottom: 1rem;
        color: #ffffff;
        box-shadow: 0 16px 40px rgba(20, 61, 89, 0.14);
    }
    .hero-panel h1 {
        margin: 0 0 0.45rem 0;
        color: #ffffff;
        font-size: 3rem;
        line-height: 1.1;
    }
    .hero-panel p {
        margin: 0;
        color: rgba(255, 255, 255, 0.92);
        font-size: 1.02rem;
    }
    .info-box {
        background: #ffffff;
        border: 1px solid #d8e1ea;
        border-radius: 16px;
        padding: 1rem 1rem 0.85rem 1rem;
        box-shadow: 0 8px 24px rgba(31, 41, 55, 0.06);
        margin-bottom: 1rem;
    }
    .insight-box {
        background: #ffffff;
        border-left: 5px solid #1f7a6b;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.7rem;
        color: #1f2937;
        box-shadow: 0 6px 16px rgba(31, 41, 55, 0.05);
    }
    h1, h2, h3, h4, h5, h6, p, span, label, div {
        color: inherit;
    }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #d8e1ea;
        border-radius: 16px;
        padding: 0.8rem 0.9rem;
        box-shadow: 0 8px 20px rgba(31, 41, 55, 0.05);
    }
    [data-testid="stMetricLabel"] {
        color: #4b5563 !important;
    }
    [data-testid="stMetricValue"] {
        color: #143d59 !important;
    }
    [data-testid="stSidebar"] {
        background: #ffffff;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }
    .stTabs [data-baseweb="tab"] {
        background: #ffffff;
        border: 1px solid #d8e1ea;
        border-radius: 12px;
        padding: 0.55rem 0.95rem;
    }
    .stTabs [aria-selected="true"] {
        background: #143d59 !important;
        color: #ffffff !important;
        border-color: #143d59 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def read_csv_input(uploaded_file, fallback_path: Path, label: str) -> pd.DataFrame:
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    if fallback_path.exists():
        return pd.read_csv(fallback_path)
    raise FileNotFoundError(f"{label} not found. Upload a file or place it at {fallback_path}.")


def clean_sales_data(df: pd.DataFrame) -> pd.DataFrame:
    sales = df.copy()
    sales.columns = sales.columns.str.strip()
    sales = sales.drop_duplicates()

    required_cols = {"Product_ID", "Date", "Units_Sold", "Revenue"}
    missing_cols = required_cols - set(sales.columns)
    if missing_cols:
        raise ValueError(f"sales_data.csv is missing columns: {sorted(missing_cols)}")

    sales["Product_ID"] = sales["Product_ID"].astype(str).str.strip()
    sales["Product_ID"] = sales["Product_ID"].replace({"nan": pd.NA, "None": pd.NA, "": pd.NA})
    sales = sales.dropna(subset=["Product_ID"])
    sales["Date"] = pd.to_datetime(sales["Date"], errors="coerce")
    sales["Units_Sold"] = pd.to_numeric(sales["Units_Sold"], errors="coerce")
    sales["Revenue"] = pd.to_numeric(sales["Revenue"], errors="coerce")

    if sales["Date"].notna().any():
        valid_dates = sales.loc[sales["Date"].notna(), "Date"].sort_values().reset_index(drop=True)
        sales["Date"] = sales["Date"].fillna(valid_dates.iloc[len(valid_dates) // 2])

    sales["Units_Sold"] = sales["Units_Sold"].fillna(sales["Units_Sold"].median())
    sales["Revenue"] = sales["Revenue"].fillna(sales["Revenue"].median())
    sales["Units_Sold"] = sales["Units_Sold"].clip(lower=0).round().astype(int)
    sales["Revenue"] = sales["Revenue"].clip(lower=0).round(2)
    return sales.sort_values(["Date", "Product_ID"]).reset_index(drop=True)


def clean_inventory_data(df: pd.DataFrame) -> pd.DataFrame:
    inventory = df.copy()
    inventory.columns = inventory.columns.str.strip()
    inventory = inventory.drop_duplicates()

    required_cols = {"Product_ID", "Stock_Level", "Reorder_Point", "Warehouse_Location"}
    missing_cols = required_cols - set(inventory.columns)
    if missing_cols:
        raise ValueError(f"inventory_data.csv is missing columns: {sorted(missing_cols)}")

    inventory["Product_ID"] = inventory["Product_ID"].astype(str).str.strip()
    inventory["Product_ID"] = inventory["Product_ID"].replace({"nan": pd.NA, "None": pd.NA, "": pd.NA})
    inventory = inventory.dropna(subset=["Product_ID"])
    inventory["Stock_Level"] = pd.to_numeric(inventory["Stock_Level"], errors="coerce")
    inventory["Reorder_Point"] = pd.to_numeric(inventory["Reorder_Point"], errors="coerce")
    inventory["Warehouse_Location"] = inventory["Warehouse_Location"].astype(str).str.strip()

    stock_fill = inventory["Stock_Level"].median()
    reorder_fill = inventory["Reorder_Point"].median()
    inventory["Stock_Level"] = inventory["Stock_Level"].fillna(0 if pd.isna(stock_fill) else stock_fill)
    inventory["Reorder_Point"] = inventory["Reorder_Point"].fillna(0 if pd.isna(reorder_fill) else reorder_fill)
    inventory["Warehouse_Location"] = inventory["Warehouse_Location"].replace({"nan": "Unknown", "None": "Unknown", "": "Unknown"})
    inventory["Stock_Level"] = inventory["Stock_Level"].clip(lower=0).round().astype(int)
    inventory["Reorder_Point"] = inventory["Reorder_Point"].clip(lower=1).round().astype(int)
    return inventory.reset_index(drop=True)


def build_summary_statistics(sales: pd.DataFrame, inventory: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset_name, frame in {"sales": sales, "inventory": inventory}.items():
        for column in frame.select_dtypes(include="number").columns:
            series = frame[column].dropna()
            mode_value = series.mode().iloc[0] if not series.mode().empty else np.nan
            rows.append(
                {
                    "Dataset": dataset_name,
                    "Column": column,
                    "Mean": round(float(series.mean()), 2),
                    "Median": round(float(series.median()), 2),
                    "Mode": round(float(mode_value), 2) if pd.notna(mode_value) else np.nan,
                    "Std Dev": round(float(series.std()), 2),
                    "Min": round(float(series.min()), 2),
                    "Max": round(float(series.max()), 2),
                }
            )
    return pd.DataFrame(rows)


def aggregate_inventory(inventory: pd.DataFrame) -> pd.DataFrame:
    summary = (
        inventory.groupby("Product_ID", as_index=False)
        .agg(
            Stock_Level=("Stock_Level", "mean"),
            Reorder_Point=("Reorder_Point", "mean"),
            Warehouse_Location=(
                "Warehouse_Location",
                lambda values: values.mode().iloc[0] if not values.mode().empty else "Unknown",
            ),
            Inventory_Records=("Product_ID", "count"),
        )
    )
    summary["Stock_Level"] = summary["Stock_Level"].round().astype(int)
    summary["Reorder_Point"] = summary["Reorder_Point"].round().astype(int)
    return summary


def add_forecast_features(sales: pd.DataFrame) -> pd.DataFrame:
    enriched = sales.sort_values(["Product_ID", "Date"]).copy()
    enriched["MA_7_Demand_Forecast"] = enriched.groupby("Product_ID")["Units_Sold"].transform(
        lambda series: series.rolling(7, min_periods=1).mean()
    )
    enriched["MA_30_Demand_Forecast"] = enriched.groupby("Product_ID")["Units_Sold"].transform(
        lambda series: series.rolling(30, min_periods=1).mean()
    )
    return enriched


def analyze_inventory(sales: pd.DataFrame, inventory: pd.DataFrame) -> dict[str, pd.DataFrame]:
    sales_forecast = add_forecast_features(sales)
    inventory_summary = aggregate_inventory(inventory)

    sales_by_product = (
        sales_forecast.groupby("Product_ID", as_index=False)
        .agg(
            Total_Units_Sold=("Units_Sold", "sum"),
            Total_Revenue=("Revenue", "sum"),
            Avg_Daily_Units_Sold=("Units_Sold", "mean"),
            Peak_Daily_Units_Sold=("Units_Sold", "max"),
            Sales_Transactions=("Date", "count"),
            MA_7_Demand_Forecast=("MA_7_Demand_Forecast", "last"),
            MA_30_Demand_Forecast=("MA_30_Demand_Forecast", "last"),
            First_Sale_Date=("Date", "min"),
            Last_Sale_Date=("Date", "max"),
        )
    )

    merged = inventory_summary.merge(sales_by_product, on="Product_ID", how="left")
    numeric_cols = [
        "Total_Units_Sold",
        "Total_Revenue",
        "Avg_Daily_Units_Sold",
        "Peak_Daily_Units_Sold",
        "Sales_Transactions",
        "MA_7_Demand_Forecast",
        "MA_30_Demand_Forecast",
    ]
    merged[numeric_cols] = merged[numeric_cols].fillna(0)
    merged["Inventory_Gap"] = merged["Stock_Level"] - merged["Reorder_Point"]
    merged["Needs_Restocking"] = merged["Stock_Level"] <= merged["Reorder_Point"]
    merged["Overstocked"] = merged["Stock_Level"] >= merged["Reorder_Point"] * 1.8
    merged["Inventory_Turnover_Ratio"] = (
        merged["Total_Units_Sold"] / merged["Stock_Level"].replace(0, np.nan)
    ).round(2)
    merged["Stockout_Risk_Percentage"] = (
        (merged["MA_7_Demand_Forecast"] * 7) / merged["Stock_Level"].replace(0, np.nan) * 100
    ).clip(upper=999).round(2).fillna(100.0)
    total_revenue = merged["Total_Revenue"].sum()
    merged["Revenue_Contribution_Percentage"] = (
        merged["Total_Revenue"] / total_revenue * 100 if total_revenue else 0
    ).round(2)

    fast_threshold = merged["Total_Units_Sold"].quantile(0.75)
    slow_threshold = merged["Total_Units_Sold"].quantile(0.25)

    forecast_snapshot = (
        sales_forecast.groupby("Product_ID", as_index=False)
        .tail(1)[["Product_ID", "Date", "Units_Sold", "MA_7_Demand_Forecast", "MA_30_Demand_Forecast"]]
        .sort_values("MA_7_Demand_Forecast", ascending=False)
    )

    return {
        "sales_with_forecast": sales_forecast,
        "merged_analysis": merged.sort_values("Total_Revenue", ascending=False),
        "fast_moving": merged[merged["Total_Units_Sold"] >= fast_threshold].sort_values("Total_Units_Sold", ascending=False),
        "slow_moving": merged[merged["Total_Units_Sold"] <= slow_threshold].sort_values("Total_Units_Sold", ascending=True),
        "dead_stock": merged[(merged["Total_Units_Sold"] <= slow_threshold) & (merged["Overstocked"])].sort_values(
            ["Stock_Level", "Total_Units_Sold"], ascending=[False, True]
        ),
        "urgent_restock": merged[
            (merged["Needs_Restocking"]) | (merged["Stockout_Risk_Percentage"] >= 80)
        ].sort_values(["Stockout_Risk_Percentage", "Inventory_Gap"], ascending=[False, True]),
        "top_revenue": merged.sort_values("Total_Revenue", ascending=False).head(10),
        "forecast_snapshot": forecast_snapshot,
    }


def build_kpis(merged: pd.DataFrame) -> dict[str, float]:
    turnover = float(merged["Inventory_Turnover_Ratio"].replace([np.inf, -np.inf], np.nan).fillna(0).mean())
    stockout_rate = float(merged["Needs_Restocking"].mean() * 100)
    overstock_percentage = float(merged["Overstocked"].mean() * 100)
    high_risk_share = float((merged["Stockout_Risk_Percentage"] >= 80).mean() * 100)
    return {
        "Inventory Turnover": round(turnover, 2),
        "Stockout Rate": round(stockout_rate, 2),
        "Overstock Percentage": round(overstock_percentage, 2),
        "High Stockout Risk": round(high_risk_share, 2),
    }


def build_recommendations(results: dict[str, pd.DataFrame]) -> list[str]:
    top_ids = ", ".join(results["top_revenue"]["Product_ID"].head(5).astype(str))
    urgent_ids = ", ".join(results["urgent_restock"]["Product_ID"].head(5).astype(str))
    recommendations = [
        f"Protect high-revenue products such as {top_ids} with tighter review cycles and stronger safety stock coverage.",
        f"Prioritize replenishment planning for {urgent_ids}, where stock pressure and demand risk are highest.",
        "Use the 7-day moving average as a short-horizon replenishment signal and the 30-day moving average for broader inventory planning.",
        "Reduce ordering pace or redistribute inventory for slow-moving and overstocked products to improve working capital efficiency.",
        "Segment SKUs into fast-moving, stable, and slow-moving categories so reorder rules reflect actual demand behavior.",
    ]
    if not results["dead_stock"].empty:
        recommendations.append(
            "Create markdown, bundling, or liquidation plans for dead stock candidates to release blocked inventory value."
        )
    return recommendations


def filter_sales_by_inputs(
    sales: pd.DataFrame,
    selected_products: list[str],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> pd.DataFrame:
    filtered = sales.copy()
    if selected_products:
        filtered = filtered[filtered["Product_ID"].isin(selected_products)]
    filtered = filtered[(filtered["Date"] >= start_date) & (filtered["Date"] <= end_date)]
    return filtered


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


st.markdown(
    """
    <div class="hero-panel">
        <h1>Retail Inventory Management Analysis</h1>
        <p>
            Interactive dashboard for data preprocessing, KPI tracking, inventory diagnostics,
            exploratory analysis, and moving-average demand forecasting.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


with st.sidebar:
    st.header("Controls")
    st.caption("Upload your own CSV files or use the local project files.")
    sales_upload = st.file_uploader("Upload sales_data.csv", type="csv")
    inventory_upload = st.file_uploader("Upload inventory_data.csv", type="csv")
    st.divider()


try:
    sales_raw = read_csv_input(sales_upload, DEFAULT_SALES_FILE, "sales_data.csv")
    inventory_raw = read_csv_input(inventory_upload, DEFAULT_INVENTORY_FILE, "inventory_data.csv")
    sales_clean = clean_sales_data(sales_raw)
    inventory_clean = clean_inventory_data(inventory_raw)
except Exception as exc:
    st.error(f"Data loading failed: {exc}")
    st.stop()


available_products = sorted(sales_clean["Product_ID"].dropna().unique().tolist())
min_date = sales_clean["Date"].min().date()
max_date = sales_clean["Date"].max().date()

with st.sidebar:
    selected_products = st.multiselect("Select product(s)", available_products)
    selected_dates = st.date_input(
        "Select date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    reset_filters = st.button("Reset Filters", use_container_width=True)


if reset_filters:
    selected_products = []
    selected_dates = (min_date, max_date)

if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
    start_date = pd.to_datetime(selected_dates[0])
    end_date = pd.to_datetime(selected_dates[1])
else:
    start_date = pd.to_datetime(min_date)
    end_date = pd.to_datetime(max_date)


sales_filtered = filter_sales_by_inputs(sales_clean, selected_products, start_date, end_date)
inventory_filtered = (
    inventory_clean[inventory_clean["Product_ID"].isin(selected_products)].copy()
    if selected_products
    else inventory_clean.copy()
)

if sales_filtered.empty:
    st.warning("No records match the selected filters. Reset the filters or choose a wider date range.")
    st.stop()


summary_stats = build_summary_statistics(sales_filtered, inventory_filtered)
results = analyze_inventory(sales_filtered, inventory_filtered)
kpis = build_kpis(results["merged_analysis"])
recommendations = build_recommendations(results)


tab_overview, tab_analysis, tab_forecast, tab_downloads = st.tabs(
    ["Overview", "Inventory Analysis", "Forecasting", "Downloads"]
)


with tab_overview:
    col_left, col_right = st.columns([1.2, 0.8], gap="large")

    with col_left:
        st.subheader("Dataset Preview")
        st.caption("First five rows after preprocessing.")
        preview_left, preview_right = st.columns(2, gap="large")
        with preview_left:
            st.markdown("**Sales Data**")
            st.dataframe(sales_filtered.head(5), use_container_width=True)
        with preview_right:
            st.markdown("**Inventory Data**")
            st.dataframe(inventory_filtered.head(5), use_container_width=True)

        st.subheader("Summary Statistics")
        st.dataframe(summary_stats, use_container_width=True, hide_index=True)

    with col_right:
        st.subheader("Key Performance Indicators")
        metric1, metric2 = st.columns(2)
        metric3, metric4 = st.columns(2)
        metric1.metric("Stockout Rate", f"{kpis['Stockout Rate']:.2f}%")
        metric2.metric("Overstock Percentage", f"{kpis['Overstock Percentage']:.2f}%")
        metric3.metric("Inventory Turnover", f"{kpis['Inventory Turnover']:.2f}")
        metric4.metric("High Stockout Risk", f"{kpis['High Stockout Risk']:.2f}%")

        st.subheader("Recommendations")
        for item in recommendations:
            st.markdown(f'<div class="insight-box">{item}</div>', unsafe_allow_html=True)

    chart_left, chart_right = st.columns(2, gap="large")
    with chart_left:
        st.subheader("Top 10 Products by Revenue")
        fig, ax = plt.subplots(figsize=(10, 5))
        top_revenue = results["top_revenue"]
        ax.bar(top_revenue["Product_ID"], top_revenue["Total_Revenue"], color="#1f7a6b")
        ax.set_xlabel("Product ID")
        ax.set_ylabel("Revenue")
        ax.set_title("Revenue Contribution by Product")
        plt.xticks(rotation=45)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with chart_right:
        st.subheader("Stock Level Distribution")
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(inventory_filtered["Stock_Level"], bins=20, color="#d97706", edgecolor="black")
        ax.set_xlabel("Stock Level")
        ax.set_ylabel("Frequency")
        ax.set_title("Inventory Stock Histogram")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.subheader("Sales Trend")
    sales_trend = sales_filtered.groupby("Date", as_index=False)["Revenue"].sum().sort_values("Date")
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(sales_trend["Date"], sales_trend["Revenue"], color="#143d59", linewidth=2)
    ax.set_xlabel("Date")
    ax.set_ylabel("Revenue")
    ax.set_title("Revenue Trend Over Time")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


with tab_analysis:
    st.subheader("Urgent Restocking Products")
    st.dataframe(results["urgent_restock"].head(20), use_container_width=True)

    analysis_left, analysis_right = st.columns(2, gap="large")
    with analysis_left:
        st.subheader("Fast-Moving Products")
        st.dataframe(results["fast_moving"].head(20), use_container_width=True)

    with analysis_right:
        st.subheader("Dead Stock Items")
        st.dataframe(results["dead_stock"].head(20), use_container_width=True)

    st.subheader("Merged Analysis Table")
    st.dataframe(results["merged_analysis"], use_container_width=True)


with tab_forecast:
    st.subheader("Moving Average Demand Forecast")
    forecast_products = sorted(results["sales_with_forecast"]["Product_ID"].unique().tolist())
    default_product = selected_products[0] if selected_products else forecast_products[0]
    forecast_product = st.selectbox("Select product for forecast", forecast_products, index=forecast_products.index(default_product))

    product_forecast = results["sales_with_forecast"][results["sales_with_forecast"]["Product_ID"] == forecast_product].copy()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(product_forecast["Date"], product_forecast["Units_Sold"], label="Actual Units Sold", color="#111827", linewidth=1.5)
    ax.plot(product_forecast["Date"], product_forecast["MA_7_Demand_Forecast"], label="7-Day Moving Average", color="#0284c7", linewidth=2)
    ax.plot(product_forecast["Date"], product_forecast["MA_30_Demand_Forecast"], label="30-Day Moving Average", color="#16a34a", linewidth=2)
    ax.set_xlabel("Date")
    ax.set_ylabel("Units Sold")
    ax.set_title(f"Demand Forecast for {forecast_product}")
    ax.legend()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    latest = product_forecast.tail(1)
    if not latest.empty:
        row = latest.iloc[0]
        st.info(
            f"Latest forecast for {forecast_product}: 7-day average = {row['MA_7_Demand_Forecast']:.2f} units, "
            f"30-day average = {row['MA_30_Demand_Forecast']:.2f} units."
        )

    st.subheader("Forecast Snapshot")
    st.dataframe(results["forecast_snapshot"], use_container_width=True)


with tab_downloads:
    st.subheader("Download Analysis Outputs")
    download1, download2, download3 = st.columns(3, gap="large")

    with download1:
        st.markdown('<div class="info-box"><strong>Core Tables</strong><br>Export the primary merged analysis and fast-moving products.</div>', unsafe_allow_html=True)
        st.download_button(
            "Download Merged Analysis CSV",
            data=to_csv_bytes(results["merged_analysis"]),
            file_name="merged_analysis.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.download_button(
            "Download Fast-Moving CSV",
            data=to_csv_bytes(results["fast_moving"]),
            file_name="fast_moving_products.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with download2:
        st.markdown('<div class="info-box"><strong>Risk Tables</strong><br>Export restocking and dead-stock outputs for action planning.</div>', unsafe_allow_html=True)
        st.download_button(
            "Download Urgent Restock CSV",
            data=to_csv_bytes(results["urgent_restock"]),
            file_name="urgent_restock_products.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.download_button(
            "Download Dead Stock CSV",
            data=to_csv_bytes(results["dead_stock"]),
            file_name="dead_stock_products.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with download3:
        st.markdown('<div class="info-box"><strong>Summary Tables</strong><br>Export statistics and KPI outputs for reporting and presentation.</div>', unsafe_allow_html=True)
        st.download_button(
            "Download Summary Statistics CSV",
            data=to_csv_bytes(summary_stats),
            file_name="summary_statistics.csv",
            mime="text/csv",
            use_container_width=True,
        )
        kpi_df = pd.DataFrame([{"KPI": key, "Value": value} for key, value in kpis.items()])
        st.download_button(
            "Download KPI CSV",
            data=to_csv_bytes(kpi_df),
            file_name="kpi_metrics.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.subheader("Presentation Notes")
    note_left, note_right = st.columns([1.2, 0.8], gap="large")
    with note_left:
        st.write(
            "This dashboard is designed for professional Data Science project presentation with interactive filtering, "
            "inventory diagnostics, KPI monitoring, and forecast-based decision support."
        )
    with note_right:
        st.info("Use the tabs at the top to move between sections. The sidebar filters stay available across the whole app.")
