"""
data_cleaning.py
================
Loads raw CSVs from data/raw/, applies data cleaning and transformation,
then saves processed CSVs to data/processed/.

Cleaning steps applied per dataset:
  • Drop full duplicates
  • Standardise string columns (strip whitespace, title-case names)
  • Handle missing values (impute or drop based on column importance)
  • Detect and cap outliers using IQR / z-score methods
  • Enforce correct dtypes (dates, booleans, numerics)
  • Feature engineering: new derived columns useful for the dashboard

Run:  python data_cleaning.py
"""

import os
import numpy as np
import pandas as pd

RAW_DIR  = os.path.join(os.path.dirname(__file__), "data", "raw")
PROC_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")
os.makedirs(PROC_DIR, exist_ok=True)


# ── helpers ───────────────────────────────────────────────────────────────────

def log(msg: str) -> None:
    print(f"  {msg}")


def cap_outliers_iqr(df: pd.DataFrame, col: str, factor: float = 3.0) -> pd.DataFrame:
    """Cap values beyond factor * IQR at the fence values."""
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr     = q3 - q1
    lower   = q1 - factor * iqr
    upper   = q3 + factor * iqr
    before  = df[col].copy()
    df[col] = df[col].clip(lower=lower, upper=upper)
    capped  = (before != df[col]).sum()
    if capped:
        log(f"    ↳ {col}: capped {capped} outlier(s) → [{lower:.2f}, {upper:.2f}]")
    return df


def drop_duplicates_report(df: pd.DataFrame, label: str) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates()
    dropped = before - len(df)
    if dropped:
        log(f"  [{label}] Dropped {dropped} duplicate row(s)")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 1. CUSTOMERS
# ══════════════════════════════════════════════════════════════════════════════
def clean_customers() -> pd.DataFrame:
    print("\n[1/5] Cleaning customers.csv …")
    df = pd.read_csv(os.path.join(RAW_DIR, "customers.csv"))
    log(f"Raw shape: {df.shape}")

    # --- Duplicates ---
    df = drop_duplicates_report(df, "customers")

    # --- Standardise strings ---
    for col in ["first_name", "last_name"]:
        df[col] = df[col].str.strip().str.title()
    df["email"] = df["email"].str.strip().str.lower()

    # --- Missing values ---
    missing_email = df["email"].isna().sum()
    log(f"  Missing email: {missing_email} → dropped rows")
    df = df.dropna(subset=["email"])

    median_age = df["age"].median()
    log(f"  Missing age: {df['age'].isna().sum()} → imputed with median ({median_age:.0f})")
    df["age"] = df["age"].fillna(median_age).astype(int)

    # --- Outliers ---
    df = cap_outliers_iqr(df, "total_spend_usd", factor=3.0)

    # --- Dtypes ---
    df["join_date"]         = pd.to_datetime(df["join_date"])
    df["last_active_date"]  = pd.to_datetime(df["last_active_date"])
    df["newsletter_optin"]  = df["newsletter_optin"].astype(bool)

    # --- Feature Engineering ---
    df["full_name"]            = df["first_name"] + " " + df["last_name"]
    df["days_since_join"]      = (pd.Timestamp("2025-06-01") - df["join_date"]).dt.days
    df["avg_order_value_usd"]  = (df["total_spend_usd"] / df["num_orders"]).round(2)
    df["is_high_value"]        = df["total_spend_usd"] > df["total_spend_usd"].quantile(0.80)

    # RFM-style segmentation
    spend_q = df["total_spend_usd"].quantile([0.33, 0.67])
    def rfm_segment(row):
        if row["total_spend_usd"] >= spend_q[0.67] and row["num_orders"] >= 3:
            return "Champions"
        elif row["total_spend_usd"] >= spend_q[0.33]:
            return "Loyal Fans"
        elif row["days_since_join"] < 180:
            return "New Fans"
        else:
            return "At Risk"
    df["customer_segment"] = df.apply(rfm_segment, axis=1)

    df["join_year"]  = df["join_date"].dt.year
    df["join_month"] = df["join_date"].dt.month

    log(f"  Clean shape: {df.shape}")
    df.to_csv(os.path.join(PROC_DIR, "customers_clean.csv"), index=False)
    log("  ✓ Saved customers_clean.csv")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2. SALES PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
def clean_sales_pipeline() -> pd.DataFrame:
    print("\n[2/5] Cleaning sales_pipeline.csv …")
    df = pd.read_csv(os.path.join(RAW_DIR, "sales_pipeline.csv"))
    log(f"Raw shape: {df.shape}")

    df = drop_duplicates_report(df, "sales_pipeline")

    # --- Strings ---
    df["company_name"] = df["company_name"].str.strip()
    df["notes"]        = df["notes"].fillna("").str.strip()

    # --- Missing values ---
    missing_followups = df["num_followups"].isna().sum()
    log(f"  Missing num_followups: {missing_followups} → imputed with median")
    df["num_followups"] = df["num_followups"].fillna(df["num_followups"].median()).astype(int)

    # close_date is legitimately missing for open deals → keep as-is
    df["created_date"] = pd.to_datetime(df["created_date"])
    df["close_date"]   = pd.to_datetime(df["close_date"], errors="coerce")

    # --- Outliers ---
    df = cap_outliers_iqr(df, "deal_value_usd", factor=3.0)
    df["expected_revenue"] = (df["deal_value_usd"] * df["probability"]).round(2)

    # --- Feature Engineering ---
    df["is_closed"]      = df["pipeline_stage"].isin(["Closed Won", "Closed Lost"])
    df["is_won"]         = df["pipeline_stage"] == "Closed Won"
    df["days_in_pipe"]   = (
        df["close_date"].fillna(pd.Timestamp("2025-06-01")) - df["created_date"]
    ).dt.days
    df["deal_size_band"] = pd.cut(
        df["deal_value_usd"],
        bins=[0, 5000, 25000, 100000, np.inf],
        labels=["Small (<5k)", "Mid (5-25k)", "Large (25-100k)", "Enterprise (>100k)"]
    )
    df["quarter_created"] = df["created_date"].dt.to_period("Q").astype(str)

    log(f"  Clean shape: {df.shape}")
    df.to_csv(os.path.join(PROC_DIR, "sales_pipeline_clean.csv"), index=False)
    log("  ✓ Saved sales_pipeline_clean.csv")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 3. MARKET ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
def clean_market_analysis() -> pd.DataFrame:
    print("\n[3/5] Cleaning market_analysis.csv …")
    df = pd.read_csv(os.path.join(RAW_DIR, "market_analysis.csv"))
    log(f"Raw shape: {df.shape}")

    df = drop_duplicates_report(df, "market_analysis")

    missing_aware = df["brand_awareness_pct"].isna().sum()
    log(f"  Missing brand_awareness_pct: {missing_aware} → group-imputed by sport+region mean")
    df["brand_awareness_pct"] = df.groupby(["sport","region"])["brand_awareness_pct"].transform(
        lambda x: x.fillna(x.mean())
    )
    df["brand_awareness_pct"] = df["brand_awareness_pct"].fillna(df["brand_awareness_pct"].mean())

    # --- Feature Engineering ---
    df["revenue_potential_usd_mn"] = (
        df["som_usd_mn"] * df["avg_fan_spend_usd"] / 1000
    ).round(3)
    df["market_opportunity_score"] = (
        (df["yoy_growth_rate_pct"] * 0.4) +
        (df["brand_penetration_pct"] * 0.3) +
        (df["brand_awareness_pct"] * 0.3)
    ).round(2)

    log(f"  Clean shape: {df.shape}")
    df.to_csv(os.path.join(PROC_DIR, "market_analysis_clean.csv"), index=False)
    log("  ✓ Saved market_analysis_clean.csv")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 4. PRODUCTS & TRANSACTIONS
# ══════════════════════════════════════════════════════════════════════════════
def clean_merchandise() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n[4/5] Cleaning products.csv & transactions.csv …")

    prod_df = pd.read_csv(os.path.join(RAW_DIR, "products.csv"))
    txn_df  = pd.read_csv(os.path.join(RAW_DIR, "transactions.csv"))
    log(f"Raw products shape: {prod_df.shape} | Raw transactions shape: {txn_df.shape}")

    prod_df = drop_duplicates_report(prod_df, "products")
    txn_df  = drop_duplicates_report(txn_df, "transactions")

    # --- Products ---
    median_rating = prod_df["rating"].median()
    log(f"  Missing rating: {prod_df['rating'].isna().sum()} → imputed with median ({median_rating:.1f})")
    prod_df["rating"] = prod_df["rating"].fillna(median_rating).round(1)
    prod_df["is_limited_edition"] = prod_df["is_limited_edition"].astype(bool)
    prod_df = cap_outliers_iqr(prod_df, "unit_price_usd")

    # --- Transactions ---
    log(f"  Missing discount_pct: {txn_df['discount_pct'].isna().sum()} → filled with 0 (no discount)")
    txn_df["discount_pct"]    = txn_df["discount_pct"].fillna(0)
    txn_df["transaction_date"]= pd.to_datetime(txn_df["transaction_date"])
    txn_df["is_returned"]     = txn_df["is_returned"].astype(bool)

    # cap negative revenues (shouldn't exist but defensive)
    txn_df["total_revenue_usd"] = txn_df["total_revenue_usd"].clip(lower=0)
    txn_df = cap_outliers_iqr(txn_df, "total_revenue_usd", factor=4.0)

    # --- Feature Engineering (transactions) ---
    txn_df["month"]            = txn_df["transaction_date"].dt.to_period("M").astype(str)
    txn_df["quarter"]          = txn_df["transaction_date"].dt.to_period("Q").astype(str)
    txn_df["year"]             = txn_df["transaction_date"].dt.year
    txn_df["net_revenue_usd"]  = txn_df["total_revenue_usd"] * (~txn_df["is_returned"]).astype(int)
    txn_df["is_discounted"]    = txn_df["discount_pct"] > 0

    # join product info
    txn_enriched = txn_df.merge(
        prod_df[["product_id","product_name","unit_cost_usd","gross_margin_pct","team_or_athlete"]],
        on="product_id", how="left"
    )
    txn_enriched["profit_usd"] = (
        txn_enriched["net_revenue_usd"] *
        (txn_enriched["gross_margin_pct"].fillna(40) / 100)
    ).round(2)

    prod_df.to_csv(os.path.join(PROC_DIR, "products_clean.csv"), index=False)
    txn_enriched.to_csv(os.path.join(PROC_DIR, "transactions_clean.csv"), index=False)
    log(f"  Clean products: {prod_df.shape} | Clean transactions: {txn_enriched.shape}")
    log("  ✓ Saved products_clean.csv & transactions_clean.csv")
    return prod_df, txn_enriched


# ══════════════════════════════════════════════════════════════════════════════
# 5. EVENTS
# ══════════════════════════════════════════════════════════════════════════════
def clean_events() -> pd.DataFrame:
    print("\n[5/5] Cleaning events.csv …")
    df = pd.read_csv(os.path.join(RAW_DIR, "events.csv"))
    log(f"Raw shape: {df.shape}")

    df = drop_duplicates_report(df, "events")

    missing_nps = df["nps_score"].isna().sum()
    log(f"  Missing nps_score: {missing_nps} → imputed with overall median")
    df["nps_score"] = df["nps_score"].fillna(df["nps_score"].median()).round(1)

    df["event_date"] = pd.to_datetime(df["event_date"])
    df = cap_outliers_iqr(df, "attendance", factor=3.5)
    df = cap_outliers_iqr(df, "on_site_merch_rev_usd", factor=3.5)

    # --- Feature Engineering ---
    df["rev_per_attendee_usd"]  = (df["on_site_merch_rev_usd"] / df["attendance"]).round(2)
    df["event_year"]            = df["event_date"].dt.year
    df["event_quarter"]         = df["event_date"].dt.to_period("Q").astype(str)
    df["is_premium_sponsor"]    = df["sponsor_tier"].isin(["Presenting", "Gold"])
    df["nps_category"]          = pd.cut(
        df["nps_score"],
        bins=[-np.inf, 0, 30, 70, np.inf],
        labels=["Detractor", "Passive-Low", "Passive-High", "Promoter"]
    )
    df["total_reach_mn"]        = (
        df["digital_viewers_mn"] + df["social_impressions_mn"]
    ).round(2)

    log(f"  Clean shape: {df.shape}")
    df.to_csv(os.path.join(PROC_DIR, "events_clean.csv"), index=False)
    log("  ✓ Saved events_clean.csv")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  ArenaX — Data Cleaning & Transformation Pipeline")
    print("=" * 60)

    c_df  = clean_customers()
    sp_df = clean_sales_pipeline()
    m_df  = clean_market_analysis()
    p_df, t_df = clean_merchandise()
    e_df  = clean_events()

    print("\n" + "=" * 60)
    print("  Summary of Processed Datasets")
    print("=" * 60)
    for name, df in [
        ("customers_clean",      c_df),
        ("sales_pipeline_clean", sp_df),
        ("market_analysis_clean",m_df),
        ("products_clean",       p_df),
        ("transactions_clean",   t_df),
        ("events_clean",         e_df),
    ]:
        null_pct = df.isnull().mean().mean() * 100
        print(f"  {name:<28} {df.shape[0]:>6} rows × {df.shape[1]:>3} cols | nulls: {null_pct:.2f}%")

    print("\nAll processed datasets saved to data/processed/  ✓")
