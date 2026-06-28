# 🏆 ArenaX — Sports Brand Dashboard

A business-validation dashboard for **ArenaX**, a multi-sport merchandise and fan-engagement brand covering **F1 🏎️, Cricket 🏏, Football ⚽, Basketball 🏀, and Tennis 🎾**.

Built with **Streamlit + Plotly** using fully synthetic data generated to simulate an end-to-end business validation and sales pipeline.

---

## 📁 Project Structure

```
sports_brand_dashboard/
├── app.py                  # Main Streamlit dashboard
├── data_generation.py      # Synthetic raw data generator
├── data_cleaning.py        # Data cleaning & transformation pipeline
├── requirements.txt
├── README.md
└── data/
    ├── raw/                # Generated raw CSVs (with intentional dirt)
    │   ├── customers.csv
    │   ├── sales_pipeline.csv
    │   ├── market_analysis.csv
    │   ├── products.csv
    │   ├── transactions.csv
    │   └── events.csv
    └── processed/          # Cleaned & feature-engineered CSVs
        ├── customers_clean.csv
        ├── sales_pipeline_clean.csv
        ├── market_analysis_clean.csv
        ├── products_clean.csv
        ├── transactions_clean.csv
        └── events_clean.csv
```

---

## 🚀 Quick Start

### 1. Clone / unzip the project

```bash
unzip sports_brand_dashboard.zip
cd sports_brand_dashboard
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate & clean the data

```bash
python data_generation.py
python data_cleaning.py
```

> The dashboard also auto-generates data on first launch if the processed files are missing.

### 4. Run the dashboard

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📊 Dashboard Sections

| Section | What it covers |
|---|---|
| 🏠 Overview & KPIs | Revenue, customers, orders, win rate, NPS at a glance |
| 📊 Market Analysis | TAM / SAM / SOM by sport & region, growth trends, opportunity score |
| 🛒 Sales Pipeline | CRM funnel, deal-size bands, rep performance, open deals |
| 👥 Customer Analytics | Demographics, acquisition channels, segments, loyalty |
| 💰 Revenue & Merchandise | Category & channel revenue, top products, margin analysis |
| 🎪 Events & Partnerships | Attendance, merch revenue, sponsor tiers, NPS |

---

## 📝 Data Generation Details

Six synthetic datasets are created:

- **customers.csv** — 2,000 fan profiles with demographics, spend, loyalty
- **sales_pipeline.csv** — 600 B2B deals across all pipeline stages
- **market_analysis.csv** — TAM/SAM/SOM across 5 sports × 5 regions × 4 years
- **products.csv** — 80 merchandise SKUs with margin data
- **transactions.csv** — 5,000 purchase transactions
- **events.csv** — 120 sporting events with attendance & merch sales

Raw data includes intentional data quality issues (missing values, outliers, mixed case) to demonstrate the cleaning pipeline.

## 🧹 Cleaning Steps Applied

- Dropped duplicate rows
- Standardised string columns (strip / title-case)
- Imputed missing values (median for numerics, group-mean for market data)
- Capped outliers using IQR fence method
- Enforced correct dtypes (dates, booleans, categories)
- Feature engineering: RFM segments, deal size bands, opportunity scores, NPS categories

---

## ☁️ Deploy to Streamlit Cloud

1. Push this folder to a public GitHub repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo, set **main file** to `app.py`
4. Click **Deploy**

---

*Assignment: Business Idea Validation Dashboard — ArenaX Sports Brand*
