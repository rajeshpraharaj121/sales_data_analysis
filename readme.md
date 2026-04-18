# Customer Sales Analysis & Revenue Forecasting

A comprehensive end-to-end data science project analyzing customer sales data across 
multiple cities and product categories. Includes data cleaning, exploratory data 
analysis (EDA), interactive dashboard, machine learning for purchase prediction, 
and time series forecasting using Facebook Prophet.

---

## Project Overview

This project analyzes retail customer sales data to uncover business insights and 
build predictive models. The goal is to answer key business questions:

- Which product categories and cities drive the most revenue?
- Which customer segments (age, gender) spend the most?
- Can we predict individual purchase amounts?
- What will revenue look like over the next 6 months?

---

## Features

- **Data Cleaning & Preprocessing** — Missing value handling, duplicate removal, 
  datetime parsing, age group binning, and feature engineering
- **Exploratory Data Analysis (EDA)** — KPI summary, category analysis, 
  monthly trends, customer segmentation by age, gender, and city
- **Interactive Dashboard** — 5-chart combined dashboard with KPI summary box
- **Business Insights** — HTML-rendered actionable recommendations based on findings
- **Machine Learning — Purchase Prediction** — Random Forest Regressor with 
  feature importance analysis and cross-validation
- **Time Series Forecasting** — Facebook Prophet for 6-month revenue prediction

---

## Tech Stack

- Python 3.8+
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- Prophet (Facebook)
- Jupyter Notebook

---

## Installation

1. Clone the repository:
```bash
   git clone https://github.com/rajeshpraharaj121/customer-sales-analysis.git
   cd customer-sales-analysis
```

2. Install dependencies:
```bash
   pip install pandas numpy matplotlib seaborn scikit-learn prophet
```

3. Ensure `sales_data_clean.csv` is in the same directory as the notebook.

4. Open the notebook:
```bash
   jupyter notebook "sales_data analysis.ipynb"
```

---

## Dataset

- **File:** `sales_data_clean.csv`
- **Records:** ~120 transactions
- **Columns:** Customer_ID, Age, Gender, City, Purchase_Amount, 
  Purchase_Date, Product_Category, Month, Year, Month_Year

---

## Results

### KPI Summary
| Metric | Value |
|---|---|
| Total Revenue | ₹3,62,100 |
| Average Purchase | ₹3,017 |
| Total Customers | 120 |
| Top Category | Electronics |

### EDA Findings
- **Electronics** dominates with ~71% of total revenue (₹2,57,000)
- **Bangalore** leads city-wise revenue at ₹79,300
- **December** is peak sales month — Q4 seasonality confirmed
- **Age group 26–35** generates highest revenue (₹1,64,750)
- **Gender split** is near equal (Male 52.4% vs Female 47.6%)

### Machine Learning — Purchase Prediction
| Metric | Value |
|---|---|
| Algorithm | Random Forest Regressor |
| R² Score | 0.79 |
| MAE | ₹684 |
| Cross-Validation R² | 0.68 ± 0.08 |
| Top Feature | Product Category |

### Revenue Forecasting (Prophet)
| Month | Predicted Revenue |
|---|---|
| Jan 2025 | ₹37,685 |
| Feb 2025 | ₹38,741 |
| Mar 2025 | ₹39,911 |
| Apr 2025 | ₹41,042 |
| May 2025 | ₹42,211 |
| Jun 2025 | ₹43,343 |

---

## Business Insights

1. **Electronics Dominance** — Focus inventory depth and seasonal promotions 
   on Electronics which contributes over 70% of revenue
2. **Q4 Is Peak Season** — Ramp up supply chain and ad budgets 6–8 weeks 
   before October
3. **City-Level Opportunity** — All 5 cities are within ₹13K of each other — 
   strong case for city-specific targeted campaigns
4. **26–35 Age Group** — Highest revenue bracket — target with EMI offers, 
   app-first UX, and loyalty programs
5. **Grocery Needs Upsell Strategy** — Lowest average purchase (₹807) — 
   introduce bundles or subscription plans

---

## Project Structure
customer-sales-analysis/
│
├── README.md                         # Project documentation
├──  sales_data analysis.ipynb        #Main analysis notebook
└── sales_data_clean.csv              # Dataset   













