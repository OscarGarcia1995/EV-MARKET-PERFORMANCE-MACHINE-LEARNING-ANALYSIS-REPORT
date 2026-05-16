# 🔋 EV Market Performance & Machine Learning Analysis

> A comprehensive Data Science pipeline for analyzing global Electric Vehicle market dynamics using multi-source time-series data, ensemble ML models, and SHAP-based explainability.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Datasets](#datasets)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Methodology](#methodology)
- [Machine Learning Models](#machine-learning-models)
- [Key Results](#key-results)
- [ML-Driven Recommendations](#ml-driven-recommendations)
- [Output Files](#output-files)

---

## Overview

This project performs an end-to-end Data Science analysis of the global EV market across **8 countries**, **4 brands**, and **35+ months** of data. It integrates sales figures, charging infrastructure, fuel prices, and Google search trends into a unified ML pipeline to predict EV demand and surface actionable improvement opportunities.

**Core goals:**
- Assess market performance by brand, country, and time period
- Identify the key drivers of EV adoption using SHAP explainability
- Compare three ensemble ML models (XGBoost, Random Forest, Gradient Boosting)
- Surface data-driven recommendations for market growth

---

## Datasets

| File | Rows | Description |
|---|---|---|
| `ev_sales_brands.csv` | 420 | Monthly EV unit sales by brand and country |
| `ev_market_master.csv` | 420 | Master dataset with lag features, rolling stats, and joined signals |
| `ev_trends_monthly.csv` | 2,850 | Google Trends scores by keyword (BYD, Tesla, electric car, etc.) |
| `ev_charging_monthly.csv` | 456 | Cumulative public charging station counts by country |
| `fuel_prices_monthly.csv` | 480 | Monthly gasoline prices in USD/liter by country |

**Countries covered:** China, USA, Germany, France, Norway, Netherlands, United Kingdom, India

**Brands covered:** BYD, Tesla, Volkswagen (VW), All Others (aggregated)

**Data quality:** 0% nulls in 4/5 datasets; 3.3% nulls in master (lag/rolling features at series start — expected and handled via `dropna()` before modeling).

---

## Project Structure

```
ev-market-analysis/
│
├── ev_analysis.py                          # Main analysis script
│
├── data/
│   ├── ev_sales_brands.csv
│   ├── ev_market_master.csv
│   ├── ev_trends_monthly.csv
│   ├── ev_charging_monthly.csv
│   └── fuel_prices_monthly.csv
│
└── outputs/
    ├── ev_report_page1_performance.png     # Performance dashboard
    ├── ev_report_page2_ml.png              # ML analysis report
    └── ev_report_page3_recommendations.png # Recommendations
```

---

## Requirements

- Python 3.8+
- Libraries:

```
pandas
numpy
matplotlib
seaborn
scipy
scikit-learn
xgboost
shap
```

---

## Installation

```bash
# Clone or download the project
git clone https://github.com/your-org/ev-market-analysis.git
cd ev-market-analysis

# Install dependencies
pip install pandas numpy matplotlib seaborn scipy scikit-learn xgboost shap
```

---

## Usage

Place the five CSV files in `data/` (or update the `BASE` path in the script), then run:

```bash
python ev_analysis.py
```

Three high-resolution PNG report pages will be saved to `outputs/`.

---

## Methodology

The pipeline runs in six sequential stages:

### 1. Data Loading & Quality Check
All five datasets are loaded and audited for shape, null counts, and null percentage. A unified `date` column is synthesized from `year` + `month` fields across all datasets.

### 2. Performance Analysis
- Total and monthly sales aggregated by brand and country
- Year-over-year growth rates computed per country
- Market share calculated over the trailing 12 months
- Charger-to-EV ratio (chargers per 1,000 units sold) computed per country

### 3. Correlation Analysis
A Pearson correlation matrix is computed across key numeric features: units sold, fuel price, total chargers, search trends, rolling averages, and YoY growth.

### 4. Feature Engineering
New features added to the master dataset before modeling:

| Feature | Description |
|---|---|
| `month_sin` / `month_cos` | Cyclic encoding of month to capture seasonality |
| `country_enc` | Label-encoded country |
| `brand_enc` | Label-encoded brand |
| `drive_enc` | Label-encoded drivetrain type |

Combined with existing lag/rolling features from the master dataset (`lag1`, `lag3`, `lag12`, `rolling3`).

### 5. ML Modeling
Three ensemble regressors are trained on an 80/20 train-test split with 5-fold cross-validation. SHAP values are computed on the best model (XGBoost) to explain feature contributions.

### 6. Improvement Recommendations
Residual analysis identifies systematically under-predicted segments (growth opportunities). Charger gap, trend sensitivity, and fuel price elasticity are quantified and visualized.

---

## Machine Learning Models

### Feature Set (15 features)

```python
FEATURES = [
    "country_enc", "brand_enc", "drive_enc",
    "year", "month_sin", "month_cos",
    "gasoline_price_usd_per_liter",
    "total_chargers_cumulative",
    "trend_byd", "trend_tesla", "trend_electric_car",
    "units_sold_lag1", "units_sold_lag3", "units_sold_lag12",
    "units_sold_rolling3",
]
```

### Model Configurations

**XGBoost**
```python
XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
             subsample=0.8, colsample_bytree=0.8)
```

**Random Forest**
```python
RandomForestRegressor(n_estimators=200, max_depth=10)
```

**Gradient Boosting**
```python
GradientBoostingRegressor(n_estimators=200, max_depth=5, learning_rate=0.1)
```

### Results

| Model | MAE | RMSE | R² | CV-R² (5-fold) |
|---|---|---|---|---|
| **XGBoost** ✅ | **11,689** | **39,365** | **0.8707** | **0.4731** |
| Random Forest | 11,343 | 39,170 | 0.8720 | -0.4714 |
| Gradient Boosting | 12,284 | 46,996 | 0.8157 | -0.3413 |

**XGBoost is selected as the best model** due to its positive cross-validation R², indicating better generalization. Random Forest and Gradient Boosting overfit the training data (negative CV-R²).

---

## Key Results

### SHAP Feature Importance (XGBoost)

| Rank | Feature | Mean \|SHAP\| | Interpretation |
|---|---|---|---|
| 1 | `units_sold_rolling3` | 30,298 | 3-month momentum is the dominant signal |
| 2 | `units_sold_lag3` | 28,248 | Sales 3 months prior drive current demand |
| 3 | `units_sold_lag1` | 10,613 | Short-term continuity effect |
| 4 | `trend_byd` | 3,695 | BYD search interest as leading indicator |
| 5 | `units_sold_lag12` | 2,578 | Seasonal yearly baseline |
| 6 | `gasoline_price_usd_per_liter` | 2,499 | Price substitution effect |

### Market Share (Last 12 Months)
- **BYD:** 63.9%
- **Tesla:** 24.5%
- **Other:** 11.6%

### YoY Growth by Country
- **Norway:** +465% (base effect + policy)
- **India:** +88% (rapid adoption)
- **USA:** +44%
- **China:** +31%
- **Germany:** -100% (data gap — requires investigation)

### Charging Infrastructure Gap

| Country | Chargers per 1,000 units |
|---|---|
| Norway | 1,335 ✅ |
| Netherlands | 359 |
| China | 251 |
| Germany | 202 |
| France | 93 |
| India | 88 |
| USA | 47 ⚠️ |
| United Kingdom | 43 ⚠️ |

### Under-Predicted Segments (Growth Opportunity)

| Country | Brand | Mean Residual |
|---|---|---|
| China | BYD | +45,593 units |
| China | Tesla | +18,195 units |
| USA | Tesla | +13,351 units |
| France | All | +7,861 units |
| India | All | +2,520 units |

Positive residuals indicate the model consistently underestimates these segments — a signal of accelerating adoption beyond historical patterns.

---

## ML-Driven Recommendations

### 1. Embed Temporal Momentum in Forecasting Systems
The 3-month rolling average and 3-month lag together account for ~80% of SHAP importance. Any demand planning or inventory system should incorporate these signals as primary inputs rather than relying on static annual forecasts.

### 2. Prioritize Charging Infrastructure in USA and UK
With only 43–47 chargers per 1,000 units sold, the USA and UK are infrastructure-constrained markets. Charger deployment is both a bottleneck and the highest-leverage infrastructure investment available to accelerate adoption.

### 3. Use Search Trends as a 2–4 Week Leading Indicator
BYD search trend (r = 0.48 with sales) and Tesla trend (r = 0.21) provide a measurable demand signal ahead of actual purchase activity. Integrating Google Trends via API into supply-chain planning models can improve short-term forecast accuracy.

### 4. Segment Fuel Price Elasticity by Market
Higher fuel prices correlate with EV sales uplift, but elasticity varies significantly. European markets (Norway, Germany) respond 4–6× more strongly than China. Pricing strategy and marketing messaging should be localized accordingly.

### 5. Recalibrate Models Quarterly for Hyper-Growth Segments
BYD in China and Tesla in the USA are systematically under-predicted by the current model, suggesting these markets are growing faster than historical patterns imply. Models should be retrained on a rolling 6-month window for these segments.

### 6. Investigate Germany's Data Anomaly
Germany shows -100% YoY growth — almost certainly a data quality issue rather than a market collapse. Audit and backfill this series before including Germany in forecasting pipelines.

---

## Output Files

| File | Description |
|---|---|
| `ev_report_page1_performance.png` | KPI cards, monthly trends, brand/country breakdown, fuel vs sales |
| `ev_report_page2_ml.png` | Model comparison, SHAP importance, actual vs predicted, residual diagnostics, correlation heatmap |
| `ev_report_page3_recommendations.png` | Search trends, charger gap, brand rivalry, brand × country heatmap, recommendations panel |

---

*Built with Python · scikit-learn · XGBoost · SHAP · Matplotlib · Seaborn*
