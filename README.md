# Retail Inventory Management Analysis

Retail Inventory Management Analysis is a Data Science project built with Python, Pandas, Matplotlib, and Streamlit. The project studies sales and inventory behavior using large realistic retail datasets and turns the results into both a script-based analysis pipeline and an interactive web dashboard.

## Project Highlights

- Large realistic datasets with 1000+ rows
- Data cleaning and preprocessing
- Merging of sales and inventory data using `Product_ID`
- Exploratory Data Analysis (EDA)
- KPI tracking for stockout and overstock risk
- Fast-moving, slow-moving, and dead stock detection
- Moving-average demand forecasting
- Exportable reports, CSV outputs, and visualizations
- Interactive Streamlit dashboard for project presentation

## Project Files

- `inventory_analysis.py`
  Main analysis script. Generates or uses datasets, preprocesses data, performs EDA, calculates KPIs, forecasts demand, and saves outputs to `analysis_output`.

- `app.py`
  Streamlit dashboard for interactive exploration, filtering, KPI viewing, forecasting, and CSV downloads.

- `sales_data.csv`
  Sales dataset containing:
  `Product_ID`, `Date`, `Units_Sold`, `Revenue`

- `inventory_data.csv`
  Inventory dataset containing:
  `Product_ID`, `Stock_Level`, `Reorder_Point`, `Warehouse_Location`

- `analysis_output/`
  Folder containing generated CSV outputs, charts, and project reports.

- `PROJECT_DETAILS.txt`
  Detailed explanation of the complete project, including workflow, KPIs, methodology, and outputs.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Streamlit

## Installation

1. Open a terminal in the project folder:

```powershell
cd "C:\retail inventory"
```

2. Create a virtual environment if needed:

```powershell
python -m venv venv
```

3. Activate the environment:

```powershell
venv\Scripts\activate
```

4. Install dependencies:

```powershell
pip install -r requirements.txt
pip install streamlit
```

## Running the Analysis Script

Run the full script-based analysis:

```powershell
python inventory_analysis.py
```

This script:

- loads and cleans the datasets
- computes summary statistics
- identifies inventory risks
- calculates KPIs
- generates forecasts
- saves reports and charts into `analysis_output`

## Running the Streamlit Dashboard

Launch the interactive UI:

```powershell
streamlit run app.py
```

## Dashboard Features

- Upload custom `sales_data.csv` and `inventory_data.csv`
- Preview cleaned datasets
- View summary statistics
- Monitor KPIs:
  - Stockout Rate
  - Overstock Percentage
  - Inventory Turnover
  - High Stockout Risk
- Analyze:
  - Urgent restocking products
  - Fast-moving products
  - Dead stock items
- Visualize:
  - Top 10 products by revenue
  - Sales trend over time
  - Stock level distribution
- Forecast demand using:
  - 7-day moving average
  - 30-day moving average
- Download analysis results as CSV

## Analysis Workflow

### 1. Data Generation and Collection

The project uses two retail datasets:

- Sales data with product-level daily sales and revenue
- Inventory data with stock level, reorder point, and warehouse location

The analysis script is designed to work with realistic large-scale records covering multiple months and multiple products.

### 2. Data Preprocessing

The preprocessing pipeline:

- removes duplicate rows
- handles missing values
- converts date columns to datetime
- converts numeric columns to proper numeric formats
- standardizes product identifiers

### 3. Data Merging

The cleaned sales and inventory datasets are merged through `Product_ID` after inventory aggregation.

### 4. Exploratory Data Analysis

The project computes:

- mean
- median
- mode
- standard deviation
- minimum and maximum values

It also identifies:

- top-selling products
- slow-moving products
- dead stock candidates

### 5. Inventory Analysis

The project detects:

- products below reorder point
- overstocked products
- stockout-risk products
- revenue-critical items

### 6. KPI Metrics

Key KPIs include:

- Inventory Turnover Ratio
- Stockout Rate
- Overstock Percentage
- High Stockout Risk Share
- Revenue Contribution per Product

### 7. Demand Forecasting

The forecasting logic uses moving averages:

- 7-day moving average for short-term demand planning
- 30-day moving average for broader trend estimation

### 8. Outputs

The project saves:

- merged analysis tables
- KPI CSV files
- summary statistics CSV
- urgent restock and dead stock tables
- revenue and inventory charts
- detailed report text files

## Example Output Files

Some key files in `analysis_output`:

- `merged_analysis.csv`
- `summary_statistics.csv`
- `kpi_metrics.csv`
- `urgent_restock.csv`
- `dead_stock.csv`
- `top_10_products_by_revenue.png`
- `sales_trend_over_time.png`
- `stock_level_distribution.png`
- `inventory_analysis_report.txt`

## Business Use Case

This project can help retailers:

- detect low-stock items before stockouts happen
- identify products tying up excess capital
- prioritize high-revenue products
- optimize reorder strategies
- improve inventory turnover
- support data-driven decisions with forecasting

## Presentation Value

This project is suitable for:

- academic Data Science submissions
- final-year mini projects
- portfolio projects
- inventory analytics demonstrations
- professional dashboard presentations

## Author Notes

The project combines analytics and presentation readiness:

- `inventory_analysis.py` supports structured reporting and export
- `app.py` provides a clean dashboard for interactive demonstration

For a full technical explanation, check this file `PROJECT_DETAILS.txt`.
