from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
SALES_FILE = BASE_DIR / "sales_data.csv"
INVENTORY_FILE = BASE_DIR / "inventory_data.csv"
OUTPUT_DIR = BASE_DIR / "analysis_output"

RNG = np.random.default_rng(42)


def ensure_output_dir() -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    return OUTPUT_DIR


def generate_large_realistic_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create realistic multi-month sales and inventory datasets."""
    products = [
        ("P001", "Laptop", 1200, 16, "premium"),
        ("P002", "Smartphone", 900, 24, "fast"),
        ("P003", "Headphones", 120, 20, "fast"),
        ("P004", "Keyboard", 80, 12, "stable"),
        ("P005", "Mouse", 45, 11, "stable"),
        ("P006", "Monitor", 260, 10, "premium"),
        ("P007", "Printer", 220, 5, "slow"),
        ("P008", "Router", 150, 8, "stable"),
        ("P009", "Tablet", 500, 9, "stable"),
        ("P010", "Webcam", 95, 7, "stable"),
        ("P011", "External SSD", 180, 14, "fast"),
        ("P012", "USB Hub", 35, 6, "slow"),
        ("P013", "Projector", 750, 4, "slow"),
        ("P014", "Desk Chair", 320, 3, "slow"),
        ("P015", "Office Desk", 540, 2, "slow"),
        ("P016", "POS Scanner", 410, 5, "stable"),
        ("P017", "Barcode Labels", 25, 28, "fast"),
        ("P018", "Power Bank", 65, 13, "fast"),
    ]
    warehouses = ["North_Hub", "South_Depot", "East_Center", "West_Warehouse"]
    sales_dates = pd.date_range("2025-10-01", "2026-03-31", freq="D")
    inventory_dates = pd.date_range("2025-10-01", "2026-03-31", freq="3D")

    sales_rows: list[dict[str, object]] = []
    inventory_rows: list[dict[str, object]] = []

    for day_index, date in enumerate(sales_dates):
        seasonal_wave = 1 + 0.15 * np.sin(2 * np.pi * day_index / 30)
        weekend_boost = 1.10 if date.dayofweek >= 5 else 0.95
        month_end_boost = 1.20 if date.day >= 25 else 1.00

        for product_id, product_name, unit_price, base_demand, segment in products:
            trend_boost = 1 + (0.0015 * day_index if segment in {"fast", "premium"} else -0.0004 * day_index)
            demand_lambda = max(base_demand * seasonal_wave * weekend_boost * month_end_boost * trend_boost, 0.4)
            units_sold = int(RNG.poisson(demand_lambda))

            if product_id in {"P013", "P015"} and RNG.random() < 0.15:
                units_sold = 0
            if product_id in {"P007", "P012"} and RNG.random() < 0.08:
                units_sold = max(units_sold - RNG.integers(1, 3), 0)

            discount_factor = 1 - float(RNG.choice([0.0, 0.03, 0.05, 0.08], p=[0.55, 0.20, 0.15, 0.10]))
            revenue = round(units_sold * unit_price * discount_factor, 2)

            sales_rows.append(
                {
                    "Product_ID": product_id,
                    "Date": date.strftime("%Y-%m-%d"),
                    "Units_Sold": units_sold,
                    "Revenue": revenue,
                }
            )

    sales_df = pd.DataFrame(sales_rows)

    # Inject a few quality issues so preprocessing has meaningful work to do.
    sales_df.loc[sales_df.sample(frac=0.015, random_state=11).index, "Revenue"] = np.nan
    sales_df.loc[sales_df.sample(frac=0.010, random_state=12).index, "Units_Sold"] = np.nan
    sales_df.loc[sales_df.sample(frac=0.008, random_state=13).index, "Date"] = None
    sales_df = pd.concat([sales_df, sales_df.sample(30, random_state=14)], ignore_index=True)

    for snapshot_idx, snapshot_date in enumerate(inventory_dates):
        replenishment_cycle = 1 + 0.08 * np.cos(2 * np.pi * snapshot_idx / 8)

        for position, (product_id, product_name, unit_price, base_demand, segment) in enumerate(products):
            warehouse = warehouses[(position + snapshot_idx) % len(warehouses)]

            if segment == "fast":
                reorder_point = int(base_demand * 4 + RNG.integers(8, 15))
                stock_level = int(reorder_point + RNG.integers(-8, 32))
            elif segment == "premium":
                reorder_point = int(base_demand * 5 + RNG.integers(5, 12))
                stock_level = int(reorder_point + RNG.integers(-10, 20))
            else:
                reorder_point = int(base_demand * 3 + RNG.integers(4, 10))
                stock_level = int(reorder_point * replenishment_cycle + RNG.integers(-5, 40))

            if product_id in {"P013", "P015"}:
                stock_level += 30
            if product_id in {"P002", "P011", "P017"}:
                stock_level -= 8

            inventory_rows.append(
                {
                    "Product_ID": product_id,
                    "Stock_Level": max(stock_level, 0),
                    "Reorder_Point": max(reorder_point, 1),
                    "Warehouse_Location": warehouse,
                }
            )

    inventory_df = pd.DataFrame(inventory_rows)
    inventory_df.loc[inventory_df.sample(frac=0.020, random_state=21).index, "Stock_Level"] = np.nan
    inventory_df.loc[inventory_df.sample(frac=0.015, random_state=22).index, "Reorder_Point"] = np.nan
    inventory_df.loc[inventory_df.sample(frac=0.010, random_state=23).index, "Warehouse_Location"] = None
    inventory_df = pd.concat([inventory_df, inventory_df.sample(20, random_state=24)], ignore_index=True)

    sales_df.to_csv(SALES_FILE, index=False)
    inventory_df.to_csv(INVENTORY_FILE, index=False)
    return sales_df, inventory_df


def load_csv(path: Path, name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{name} file not found: {path}")
    return pd.read_csv(path)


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
        median_date = sales.loc[sales["Date"].notna(), "Date"].sort_values().iloc[len(sales.loc[sales["Date"].notna()]) // 2]
        sales["Date"] = sales["Date"].fillna(median_date)

    sales["Units_Sold"] = sales["Units_Sold"].fillna(sales["Units_Sold"].median())
    sales["Revenue"] = sales["Revenue"].fillna(sales["Revenue"].median())
    sales["Units_Sold"] = sales["Units_Sold"].clip(lower=0).round().astype(int)
    sales["Revenue"] = sales["Revenue"].clip(lower=0).round(2)
    sales = sales.sort_values(["Date", "Product_ID"]).reset_index(drop=True)
    return sales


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
    inventory = inventory.reset_index(drop=True)
    return inventory


def build_summary_statistics(sales: pd.DataFrame, inventory: pd.DataFrame) -> pd.DataFrame:
    stats_rows = []
    datasets = {"sales": sales, "inventory": inventory}

    for dataset_name, frame in datasets.items():
        numeric_cols = frame.select_dtypes(include="number").columns
        for column in numeric_cols:
            series = frame[column].dropna()
            mode_value = series.mode().iloc[0] if not series.mode().empty else np.nan
            stats_rows.append(
                {
                    "Dataset": dataset_name,
                    "Column": column,
                    "Mean": round(float(series.mean()), 2),
                    "Median": round(float(series.median()), 2),
                    "Mode": round(float(mode_value), 2) if pd.notna(mode_value) else np.nan,
                    "Std_Dev": round(float(series.std()), 2),
                    "Min": round(float(series.min()), 2),
                    "Max": round(float(series.max()), 2),
                }
            )

    return pd.DataFrame(stats_rows)


def aggregate_inventory(inventory: pd.DataFrame) -> pd.DataFrame:
    inventory_summary = (
        inventory.groupby("Product_ID", as_index=False)
        .agg(
            Stock_Level=("Stock_Level", "mean"),
            Reorder_Point=("Reorder_Point", "mean"),
            Warehouse_Location=("Warehouse_Location", lambda values: values.mode().iloc[0] if not values.mode().empty else "Unknown"),
            Inventory_Records=("Product_ID", "count"),
        )
    )

    inventory_summary["Stock_Level"] = inventory_summary["Stock_Level"].round(0).astype(int)
    inventory_summary["Reorder_Point"] = inventory_summary["Reorder_Point"].round(0).astype(int)
    return inventory_summary


def add_forecast_features(sales: pd.DataFrame) -> pd.DataFrame:
    sales_sorted = sales.sort_values(["Product_ID", "Date"]).copy()
    sales_sorted["MA_7_Demand_Forecast"] = (
        sales_sorted.groupby("Product_ID")["Units_Sold"].transform(lambda values: values.rolling(7, min_periods=1).mean())
    )
    sales_sorted["MA_30_Demand_Forecast"] = (
        sales_sorted.groupby("Product_ID")["Units_Sold"].transform(lambda values: values.rolling(30, min_periods=1).mean())
    )
    sales_sorted["Forecasted_Next_Day_Demand"] = sales_sorted["MA_7_Demand_Forecast"].round(2)
    return sales_sorted


def analyze_products(sales: pd.DataFrame, inventory: pd.DataFrame) -> dict[str, pd.DataFrame]:
    sales_with_forecast = add_forecast_features(sales)
    inventory_summary = aggregate_inventory(inventory)

    sales_by_product = (
        sales_with_forecast.groupby("Product_ID", as_index=False)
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
    metric_columns = [
        "Total_Units_Sold",
        "Total_Revenue",
        "Avg_Daily_Units_Sold",
        "Peak_Daily_Units_Sold",
        "Sales_Transactions",
        "MA_7_Demand_Forecast",
        "MA_30_Demand_Forecast",
    ]
    merged[metric_columns] = merged[metric_columns].fillna(0)

    merged["Inventory_Gap"] = merged["Stock_Level"] - merged["Reorder_Point"]
    merged["Needs_Restocking"] = merged["Stock_Level"] <= merged["Reorder_Point"]
    merged["Overstocked"] = merged["Stock_Level"] >= merged["Reorder_Point"] * 1.8
    merged["Estimated_Days_of_Stock"] = (
        merged["Stock_Level"] / merged["Avg_Daily_Units_Sold"].replace(0, np.nan)
    ).round(2)
    merged["Stockout_Risk_Percentage"] = (
        (merged["MA_7_Demand_Forecast"] * 7) / merged["Stock_Level"].replace(0, np.nan) * 100
    ).clip(upper=999).round(2)
    merged["Stockout_Risk_Percentage"] = merged["Stockout_Risk_Percentage"].fillna(100.0)
    merged["Revenue_Contribution_Percentage"] = (
        merged["Total_Revenue"] / merged["Total_Revenue"].sum() * 100
    ).round(2)
    merged["Inventory_Turnover_Ratio"] = (
        merged["Total_Units_Sold"] / merged["Stock_Level"].replace(0, np.nan)
    ).round(2)

    fast_threshold = merged["Total_Units_Sold"].quantile(0.75)
    slow_threshold = merged["Total_Units_Sold"].quantile(0.25)

    fast_moving = merged[merged["Total_Units_Sold"] >= fast_threshold].sort_values(
        ["Total_Units_Sold", "Total_Revenue"], ascending=[False, False]
    )
    slow_moving = merged[merged["Total_Units_Sold"] <= slow_threshold].sort_values(
        ["Total_Units_Sold", "Stock_Level"], ascending=[True, False]
    )
    dead_stock = merged[(merged["Total_Units_Sold"] <= slow_threshold) & (merged["Overstocked"])].sort_values(
        ["Stock_Level", "Total_Units_Sold"], ascending=[False, True]
    )
    below_reorder = merged[merged["Needs_Restocking"]].sort_values(
        ["Inventory_Gap", "Revenue_Contribution_Percentage"], ascending=[True, False]
    )
    overstocked = merged[merged["Overstocked"]].sort_values(
        ["Stock_Level", "Total_Units_Sold"], ascending=[False, True]
    )
    top_revenue = merged.sort_values("Total_Revenue", ascending=False).head(10)
    urgent_restock = merged[
        (merged["Needs_Restocking"]) | (merged["Stockout_Risk_Percentage"] >= 80)
    ].sort_values(["Stockout_Risk_Percentage", "Inventory_Gap"], ascending=[False, True])

    forecast_snapshot = sales_with_forecast.groupby("Product_ID", as_index=False).tail(1)
    forecast_snapshot = forecast_snapshot[
        ["Product_ID", "Date", "Units_Sold", "MA_7_Demand_Forecast", "MA_30_Demand_Forecast", "Forecasted_Next_Day_Demand"]
    ].sort_values("MA_7_Demand_Forecast", ascending=False)

    return {
        "sales_with_forecast": sales_with_forecast,
        "inventory_summary": inventory_summary,
        "sales_by_product": sales_by_product,
        "merged_analysis": merged,
        "fast_moving": fast_moving,
        "slow_moving": slow_moving,
        "dead_stock": dead_stock,
        "below_reorder": below_reorder,
        "overstocked": overstocked,
        "top_revenue": top_revenue,
        "urgent_restock": urgent_restock,
        "forecast_snapshot": forecast_snapshot,
    }


def build_kpis(merged: pd.DataFrame) -> pd.DataFrame:
    stockout_rate = round(float((merged["Needs_Restocking"].mean()) * 100), 2)
    overstock_percentage = round(float((merged["Overstocked"].mean()) * 100), 2)
    average_turnover = round(float(merged["Inventory_Turnover_Ratio"].replace([np.inf, -np.inf], np.nan).fillna(0).mean()), 2)
    high_risk_share = round(float((merged["Stockout_Risk_Percentage"] >= 80).mean() * 100), 2)
    total_revenue = round(float(merged["Total_Revenue"].sum()), 2)
    total_units = int(merged["Total_Units_Sold"].sum())

    return pd.DataFrame(
        [
            {"KPI": "Inventory Turnover Ratio", "Value": average_turnover, "Interpretation": "Average units sold per unit of stock held"},
            {"KPI": "Stockout Rate (%)", "Value": stockout_rate, "Interpretation": "Share of products at or below reorder point"},
            {"KPI": "Overstock Percentage (%)", "Value": overstock_percentage, "Interpretation": "Share of products carrying excess stock"},
            {"KPI": "High Stockout Risk Share (%)", "Value": high_risk_share, "Interpretation": "Products with near-term stockout risk above 80%"},
            {"KPI": "Total Revenue", "Value": total_revenue, "Interpretation": "Aggregate revenue from the sales dataset"},
            {"KPI": "Total Units Sold", "Value": total_units, "Interpretation": "Aggregate units sold across all products"},
        ]
    )


def create_visualizations(output_dir: Path, tables: dict[str, pd.DataFrame], sales: pd.DataFrame, inventory: pd.DataFrame) -> None:
    plt.style.use("ggplot")

    top_revenue = tables["top_revenue"].head(10)
    plt.figure(figsize=(12, 6))
    plt.bar(top_revenue["Product_ID"], top_revenue["Total_Revenue"], color="#1f5aa6")
    plt.title("Top 10 Products by Revenue")
    plt.xlabel("Product ID")
    plt.ylabel("Revenue")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "top_10_products_by_revenue.png", dpi=300)
    plt.close()

    sales_trend = sales.groupby("Date", as_index=False)["Revenue"].sum().sort_values("Date")
    plt.figure(figsize=(12, 6))
    plt.plot(sales_trend["Date"], sales_trend["Revenue"], color="#0a7b83", linewidth=2)
    plt.title("Sales Revenue Trend Over Time")
    plt.xlabel("Date")
    plt.ylabel("Revenue")
    plt.tight_layout()
    plt.savefig(output_dir / "sales_trend_over_time.png", dpi=300)
    plt.close()

    plt.figure(figsize=(12, 6))
    plt.hist(inventory["Stock_Level"], bins=25, color="#c7641a", edgecolor="black")
    plt.title("Stock Level Distribution")
    plt.xlabel("Stock Level")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(output_dir / "stock_level_distribution.png", dpi=300)
    plt.close()


def save_tables(output_dir: Path, tables: dict[str, pd.DataFrame], summary_stats: pd.DataFrame, kpis: pd.DataFrame) -> None:
    export_tables = {
        "summary_statistics": summary_stats,
        "kpi_metrics": kpis,
        **tables,
    }
    for name, table in export_tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)


def build_business_insights(merged: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> list[str]:
    top_revenue_ids = ", ".join(tables["top_revenue"]["Product_ID"].head(5).tolist())
    urgent_ids = ", ".join(tables["urgent_restock"]["Product_ID"].head(5).tolist())
    dead_stock_count = len(tables["dead_stock"])
    overstock_count = len(tables["overstocked"])
    highest_stockout = merged.sort_values("Stockout_Risk_Percentage", ascending=False).head(3)["Product_ID"].tolist()
    critical_ids = ", ".join(highest_stockout)

    insights = [
        f"Critical revenue-driving products are {top_revenue_ids}; protecting availability for these items should be the highest operational priority.",
        f"Urgent replenishment attention is needed for {urgent_ids}, where low inventory and elevated short-term demand create the strongest stockout risk.",
        f"{dead_stock_count} products behave like slow-moving or near-dead stock, suggesting a need for markdowns, bundling, or procurement reduction.",
        f"{overstock_count} products are currently overstocked, which ties up working capital and increases holding cost exposure.",
        f"Products with the highest stockout-risk percentage include {critical_ids}; these should be monitored with tighter reorder triggers and shorter review cycles.",
    ]
    return insights


def build_recommendations(merged: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> list[str]:
    recommendations = [
        "Adopt demand-based replenishment using the 7-day moving average forecast for short-cycle ordering decisions.",
        "Increase reorder points for high-revenue, high-velocity products with repeated stockout exposure.",
        "Reduce purchase frequency or transfer stock for overstocked and slow-moving items to prevent excess holding costs.",
        "Segment products into fast-moving, stable, and slow-moving classes so service levels and safety stock rules can be tailored.",
        "Review supplier lead times and set exception alerts when stockout risk exceeds 80% for any product.",
    ]

    if not tables["dead_stock"].empty:
        recommendations.append("Launch a liquidation plan for dead stock through discounts, bundles, or cross-warehouse redistribution.")

    if (merged["Revenue_Contribution_Percentage"] >= 8).any():
        recommendations.append("Protect the highest-revenue products with stricter service-level targets and more frequent inventory reviews.")

    return recommendations


def write_report(
    output_dir: Path,
    summary_stats: pd.DataFrame,
    kpis: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    insights: list[str],
    recommendations: list[str],
) -> None:
    report_path = output_dir / "inventory_analysis_report.txt"

    with report_path.open("w", encoding="utf-8") as report:
        report.write("Retail Inventory Management Analysis\n")
        report.write("=" * 50 + "\n\n")
        report.write("Project Scope\n")
        report.write("-" * 13 + "\n")
        report.write("This analysis evaluates multi-month sales and inventory performance using synthetic enterprise-scale retail datasets.\n")
        report.write("The workflow includes data generation, preprocessing, EDA, KPI measurement, demand forecasting, visualization, and business recommendations.\n\n")

        report.write("Summary Statistics\n")
        report.write("-" * 18 + "\n")
        report.write(summary_stats.to_string(index=False))
        report.write("\n\n")

        report.write("KPI Metrics\n")
        report.write("-" * 11 + "\n")
        report.write(kpis.to_string(index=False))
        report.write("\n\n")

        section_map = [
            ("Top-Selling Products", tables["fast_moving"].head(10)),
            ("Slow-Moving Products", tables["slow_moving"].head(10)),
            ("Dead Stock Candidates", tables["dead_stock"].head(10)),
            ("Urgent Restocking", tables["urgent_restock"].head(10)),
            ("Overstocked Products", tables["overstocked"].head(10)),
            ("Top Revenue Contributors", tables["top_revenue"].head(10)),
            ("Demand Forecast Snapshot", tables["forecast_snapshot"].head(10)),
        ]

        for title, section_df in section_map:
            report.write(f"{title}\n")
            report.write("-" * len(title) + "\n")
            report.write(section_df.to_string(index=False))
            report.write("\n\n")

        report.write("Business Insights\n")
        report.write("-" * 17 + "\n")
        for insight in insights:
            report.write(f"- {insight}\n")
        report.write("\n")

        report.write("Recommendations\n")
        report.write("-" * 15 + "\n")
        for recommendation in recommendations:
            report.write(f"- {recommendation}\n")


def print_console_summary(kpis: pd.DataFrame, tables: dict[str, pd.DataFrame], output_dir: Path) -> None:
    print("\nRetail Inventory Management Analysis complete.\n")
    print("Key KPIs:")
    print(kpis.to_string(index=False))

    print("\nTop revenue products:")
    print(tables["top_revenue"][["Product_ID", "Total_Revenue", "Revenue_Contribution_Percentage"]].head(5).to_string(index=False))

    print("\nUrgent restocking products:")
    print(tables["urgent_restock"][["Product_ID", "Stock_Level", "Reorder_Point", "Stockout_Risk_Percentage"]].head(5).to_string(index=False))

    print(f"\nOutputs saved in: {output_dir}")


def main() -> None:
    output_dir = ensure_output_dir()

    generate_large_realistic_datasets()
    sales_raw = load_csv(SALES_FILE, "sales_data.csv")
    inventory_raw = load_csv(INVENTORY_FILE, "inventory_data.csv")

    sales = clean_sales_data(sales_raw)
    inventory = clean_inventory_data(inventory_raw)

    summary_stats = build_summary_statistics(sales, inventory)
    tables = analyze_products(sales, inventory)
    kpis = build_kpis(tables["merged_analysis"])
    insights = build_business_insights(tables["merged_analysis"], tables)
    recommendations = build_recommendations(tables["merged_analysis"], tables)

    save_tables(output_dir, tables, summary_stats, kpis)
    create_visualizations(output_dir, tables, sales, inventory)
    write_report(output_dir, summary_stats, kpis, tables, insights, recommendations)
    print_console_summary(kpis, tables, output_dir)


if __name__ == "__main__":
    main()
