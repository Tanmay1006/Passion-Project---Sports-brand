"""
data_generation.py
==================
Generates synthetic raw data for ArenaX 🇦🇪 — a multi-sport merchandise and
fan-engagement brand launching in the UAE, covering F1, Cricket, Football,
Basketball and Tennis.

UAE launch context:
  • ~88 % of UAE residents are expats → large Indian/South Asian fan base (Cricket)
  • Abu Dhabi GP (Yas Marina) — biggest F1 event in the region
  • Dubai Tennis Championships (WTA/ATP) — world-class tennis
  • UAE Pro League + growing football popularity
  • Rapidly growing basketball scene

Datasets produced (saved to data/raw/):
  1. customers.csv          – Fan / customer profiles (UAE-centric)
  2. sales_pipeline.csv     – Lead-to-close CRM pipeline
  3. market_analysis.csv    – Market-size & growth by sport & region
  4. merchandise.csv        – Product catalogue + sales transactions
  5. events.csv             – Sporting events with UAE flagship events
"""

import os
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# ── reproducibility ────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

RAW_DIR = os.path.join(os.path.dirname(__file__), "data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)

# ── shared constants ───────────────────────────────────────────────────────────
SPORTS        = ["F1", "Cricket", "Football", "Basketball", "Tennis"]
REGIONS       = ["North America", "Europe", "Asia-Pacific", "Middle East", "South America"]
CHANNELS      = ["Social Media", "Search Ads", "Influencer", "Email", "Event", "Referral", "Organic"]
GENDERS       = ["Male", "Female", "Non-binary", "Prefer not to say"]
PIPELINE_STAGES = ["Lead", "Prospect", "Qualified", "Proposal", "Negotiation", "Closed Won", "Closed Lost"]
MERCH_CATEGORIES = ["Jersey", "Cap", "Jacket", "Tracksuit", "Sneakers", "Accessories", "Collectibles"]

# UAE constants
AED_RATE      = 3.67          # 1 USD = 3.67 AED (pegged)
UAE_CITIES    = ["Dubai", "Abu Dhabi", "Sharjah", "Ras Al Khaimah", "Ajman", "Fujairah"]
# Nationality mix reflecting real UAE expat demographics
UAE_NATIONALITIES = (
    ["Indian"] * 30 + ["Pakistani"] * 12 + ["Bangladeshi"] * 7 +
    ["Filipino"] * 9 + ["Egyptian"] * 5 + ["Emirati"] * 11 +
    ["British"] * 5 + ["American"] * 3 + ["Chinese"] * 4 +
    ["Sri Lankan"] * 6 + ["Nepalese"] * 4 + ["Other"] * 4
)


def random_date(start: datetime, end: datetime) -> datetime:
    delta = end - start
    return start + timedelta(seconds=random.randint(0, int(delta.total_seconds())))


# ══════════════════════════════════════════════════════════════════════════════
# 1. CUSTOMERS
# ══════════════════════════════════════════════════════════════════════════════
def generate_customers(n: int = 2000) -> pd.DataFrame:
    # UAE-weighted name pool reflecting expat demographics
    first_names = [
        "Mohammed","Ahmed","Priya","Raj","Arjun","Aisha","Fatima","Omar","Sara","Liam",
        "Vikram","Deepa","Hassan","Zara","Rohit","Noor","James","Daniel","Mei","Carlos",
        "Siddharth","Layla","Jack","Emma","Ali","Ananya","Rayan","Sofia","Yusuf","Tanvir"
    ]
    last_names = [
        "Al Maktoum","Sharma","Patel","Singh","Khan","Al Nahyan","Williams","Johnson",
        "Kumar","Rao","Ahmed","Ali","Hassan","Fernandez","Santos","Lee","Chen",
        "Malik","Chaudhry","Nair","Menon","Al Rashidi","Brown","Thomas","Rossi"
    ]

    # UAE sport preference: Cricket dominant (Indian expats), F1 huge (Abu Dhabi GP),
    # Football popular, Tennis (Dubai Open), Basketball growing
    purchase_sport_weights = [0.20, 0.35, 0.22, 0.12, 0.11]   # F1, Cricket, Football, Basketball, Tennis

    records = []
    for i in range(1, n + 1):
        join_date    = random_date(datetime(2022, 1, 1), datetime(2024, 12, 31))
        last_active  = random_date(join_date, datetime(2025, 6, 1))
        age          = int(np.clip(np.random.normal(30, 9), 18, 60))
        fav_sport    = random.choices(SPORTS, weights=purchase_sport_weights)[0]
        channel      = random.choices(CHANNELS, weights=[30,15,22,8,10,10,5])[0]
        # 65 % UAE-based, rest spread across globe for online reach
        is_uae       = random.random() < 0.65
        region       = "Middle East" if is_uae else random.choices(
            ["Europe","Asia-Pacific","North America","South America"], weights=[25,35,30,10])[0]
        uae_city     = random.choice(UAE_CITIES) if is_uae else None
        nationality  = random.choice(UAE_NATIONALITIES) if is_uae else _pick_country(region)
        # UAE consumers spend higher on premium sports merch
        spend_mean   = 260 if is_uae else 160
        total_spend  = round(max(0, np.random.exponential(spend_mean)), 2)
        num_orders   = max(1, int(total_spend / random.uniform(50, 140)))
        loyalty_pts  = int(total_spend * random.uniform(8, 12))
        total_spend_aed = round(total_spend * AED_RATE, 2)

        # intentional dirt for cleaning
        name_first = random.choice(first_names)
        name_last  = random.choice(last_names)
        if random.random() < 0.04:
            email = np.nan
        else:
            email = f"{name_first.lower()}.{name_last.lower()}{random.randint(1,999)}@{'gmail' if random.random()<0.6 else 'yahoo'}.com"
        if random.random() < 0.03:
            name_first = name_first.upper()

        records.append({
            "customer_id":         f"CUST{i:05d}",
            "first_name":          name_first,
            "last_name":           name_last,
            "email":               email,
            "age":                 age if random.random() > 0.02 else np.nan,
            "gender":              random.choices(GENDERS, weights=[62,32,3,3])[0],
            "region":              region,
            "uae_city":            uae_city,
            "nationality":         nationality,
            "is_uae_based":        is_uae,
            "favourite_sport":     fav_sport,
            "acquisition_channel": channel,
            "join_date":           join_date.strftime("%Y-%m-%d"),
            "last_active_date":    last_active.strftime("%Y-%m-%d"),
            "total_spend_usd":     total_spend,
            "total_spend_aed":     total_spend_aed,
            "num_orders":          num_orders,
            "loyalty_points":      loyalty_pts,
            "newsletter_optin":    random.choice([True, False]),
            "subscription_tier":   random.choices(["Free","Silver","Gold","Platinum"],
                                                   weights=[45,25,18,12])[0],
        })

    df = pd.DataFrame(records)
    outlier_idx = random.sample(range(n), 15)
    df.loc[outlier_idx, "total_spend_usd"] = [round(random.uniform(5000, 20000), 2) for _ in outlier_idx]
    df.loc[outlier_idx, "total_spend_aed"] = (df.loc[outlier_idx, "total_spend_usd"] * AED_RATE).round(2)
    return df


def _pick_country(region: str) -> str:
    mapping = {
        "North America":  ["USA","USA","USA","Canada","Mexico"],
        "Europe":         ["UK","Germany","France","Spain","Italy","Netherlands"],
        "Asia-Pacific":   ["India","India","Australia","Japan","China","South Korea"],
        "Middle East":    ["UAE","UAE","UAE","Saudi Arabia","Qatar","Kuwait","Bahrain"],
        "South America":  ["Brazil","Argentina","Colombia"],
    }
    return random.choice(mapping.get(region, ["Unknown"]))


# ══════════════════════════════════════════════════════════════════════════════
# 2. SALES PIPELINE (B2B & partnerships)
# ══════════════════════════════════════════════════════════════════════════════
def generate_sales_pipeline(n: int = 600) -> pd.DataFrame:
    companies = [
        # UAE & GCC companies
        "Noon Sports UAE","Dubai Mall Sports Zone","Majid Al Futtaim Retail",
        "Al Futtaim Athletics","Emaar Entertainment","Yas Marina Circuit Store",
        "Dubai Duty Free","Etihad Airways Merchandise","Emirates Fan Store",
        "Abu Dhabi Sports Council","Al Ain FC Merchandise","Dubai Expo Sports Hub",
        # International with UAE presence
        "SportsPro Ltd","FanGear Inc","AthleteHub","Grand Prix Collectibles",
        "WicketWorld GCC","NetZone Sports","CourtKing Dubai","GoalPost Group MENA"
    ]
    deal_types = ["Wholesale Distribution","Brand Licensing","Event Sponsorship",
                  "Retail Partnership","Digital Affiliate","White-label Merch"]

    records = []
    for i in range(1, n + 1):
        sport        = random.choice(SPORTS)
        # UAE launch: Middle East is primary market (55 %), then Europe & Asia
        region       = random.choices(REGIONS, weights=[8,20,17,55,0])[0]
        stage        = random.choices(PIPELINE_STAGES, weights=[20,18,16,15,10,12,9])[0]
        created_date = random_date(datetime(2023, 1, 1), datetime(2025, 3, 1))
        deal_value   = round(max(500, np.random.lognormal(mean=9.5, sigma=1.2)), 2)
        probability  = {
            "Lead": 0.10, "Prospect": 0.20, "Qualified": 0.35,
            "Proposal": 0.55, "Negotiation": 0.75,
            "Closed Won": 1.0, "Closed Lost": 0.0
        }[stage]
        close_date = (created_date + timedelta(days=int(np.random.exponential(60)))).strftime("%Y-%m-%d") \
                     if stage in ("Closed Won","Closed Lost") else np.nan

        records.append({
            "deal_id":         f"DEAL{i:04d}",
            "company_name":    random.choice(companies),
            "deal_type":       random.choice(deal_types),
            "sport_focus":     sport,
            "region":          region,
            "pipeline_stage":  stage,
            "deal_value_usd":  deal_value,
            "probability":     probability,
            "expected_revenue":round(deal_value * probability, 2),
            "created_date":    created_date.strftime("%Y-%m-%d"),
            "close_date":      close_date,
            "sales_rep":       random.choice(["Alice M.","Bob T.","Carla R.","Dev S.","Elena K."]),
            "num_followups":   random.randint(0, 20) if random.random() > 0.05 else np.nan,
            "notes":           random.choice(["", "Needs legal review", "Price sensitive",
                                              "High interest", "Competitor shortlisted", ""]),
        })

    return pd.DataFrame(records)


# ══════════════════════════════════════════════════════════════════════════════
# 3. MARKET ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
def generate_market_analysis() -> pd.DataFrame:
    # Market size estimates (USD billion) per sport per region — loosely inspired
    # by industry reports; scaled for a niche brand's addressable slice
    # UAE/Middle East values boosted to reflect:
    # - High-income expat population with disposable spending
    # - Government investment in sports tourism (Vision 2030, UAE Strategy 2031)
    # - F1 Abu Dhabi GP is a global marquee event
    # - Cricket massive due to South Asian diaspora
    base_market = {
        "F1":          {"North America":1.2, "Europe":3.5, "Asia-Pacific":1.8, "Middle East":2.4, "South America":0.4},
        "Cricket":     {"North America":0.3, "Europe":0.5, "Asia-Pacific":8.0, "Middle East":3.1, "South America":0.1},
        "Football":    {"North America":2.0, "Europe":9.0, "Asia-Pacific":4.0, "Middle East":2.8, "South America":3.5},
        "Basketball":  {"North America":5.5, "Europe":1.8, "Asia-Pacific":3.2, "Middle East":1.2, "South America":0.7},
        "Tennis":      {"North America":0.9, "Europe":1.4, "Asia-Pacific":1.1, "Middle East":0.9, "South America":0.2},
    }
    growth_rate = {
        # Middle East has highest growth rates — sports tourism boom, Vision 2031
        "F1":         {"North America":0.12,"Europe":0.08,"Asia-Pacific":0.18,"Middle East":0.28,"South America":0.10},
        "Cricket":    {"North America":0.15,"Europe":0.10,"Asia-Pacific":0.09,"Middle East":0.25,"South America":0.07},
        "Football":   {"North America":0.14,"Europe":0.07,"Asia-Pacific":0.11,"Middle East":0.22,"South America":0.09},
        "Basketball": {"North America":0.06,"Europe":0.12,"Asia-Pacific":0.16,"Middle East":0.24,"South America":0.13},
        "Tennis":     {"North America":0.05,"Europe":0.06,"Asia-Pacific":0.09,"Middle East":0.20,"South America":0.08},
    }

    records = []
    for year in [2022, 2023, 2024, 2025]:
        for sport in SPORTS:
            for region in REGIONS:
                base  = base_market[sport][region]
                gr    = growth_rate[sport][region]
                yrs   = year - 2022
                size  = round(base * ((1 + gr) ** yrs) * random.uniform(0.97, 1.03), 3)
                penetration = round(random.uniform(0.01, 0.08), 4)   # brand's addressable %
                records.append({
                    "year":                     year,
                    "sport":                    sport,
                    "region":                   region,
                    "total_market_size_bn_usd": size,
                    "yoy_growth_rate_pct":      round(gr * 100, 2),
                    "brand_penetration_pct":    round(penetration * 100, 2),
                    "tam_usd_mn":               round(size * 1000, 2),
                    "sam_usd_mn":               round(size * 1000 * 0.15, 2),
                    "som_usd_mn":               round(size * 1000 * penetration, 2),
                    "avg_fan_spend_usd":        round(random.uniform(80, 350), 2),
                    "digital_audience_mn":      round(random.uniform(5, 200), 1),
                    "brand_awareness_pct":      round(random.uniform(5, 65), 1),
                })

    df = pd.DataFrame(records)
    # inject a few NaN rows for cleaning exercise
    nan_idx = random.sample(range(len(df)), 5)
    df.loc[nan_idx, "brand_awareness_pct"] = np.nan
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 4. MERCHANDISE / TRANSACTIONS
# ══════════════════════════════════════════════════════════════════════════════
def generate_merchandise(n_products: int = 80, n_transactions: int = 5000) -> tuple[pd.DataFrame, pd.DataFrame]:
    sport_teams = {
        "F1":         ["Red Bull","Ferrari","Mercedes","McLaren","Aston Martin"],
        "Cricket":    ["India","Australia","England","Pakistan","West Indies"],
        "Football":   ["Real Madrid","Barcelona","Man City","Bayern","Liverpool","PSG"],
        "Basketball": ["Lakers","Warriors","Bulls","Heat","Celtics"],
        "Tennis":     ["Federer Edition","Nadal Edition","Djokovic Edition","Generic Tour"],
    }

    products = []
    for i in range(1, n_products + 1):
        sport    = random.choice(SPORTS)
        category = random.choice(MERCH_CATEGORIES)
        team     = random.choice(sport_teams[sport])
        price    = round(random.uniform(15, 250), 2)
        cost     = round(price * random.uniform(0.30, 0.55), 2)
        products.append({
            "product_id":      f"PROD{i:04d}",
            "product_name":    f"{team} {category}",
            "sport":           sport,
            "category":        category,
            "team_or_athlete": team,
            "unit_price_usd":  price,
            "unit_cost_usd":   cost,
            "gross_margin_pct":round((price - cost) / price * 100, 2),
            "stock_qty":       random.randint(0, 500),
            "rating":          round(random.uniform(3.0, 5.0), 1) if random.random() > 0.05 else np.nan,
            "is_limited_edition": random.random() < 0.15,
        })
    prod_df = pd.DataFrame(products)

    # Transactions
    txn_records = []
    for j in range(1, n_transactions + 1):
        prod       = prod_df.sample(1).iloc[0]
        qty        = random.choices([1,2,3,4,5], weights=[50,25,12,8,5])[0]
        discount   = random.choices([0, 0.05, 0.10, 0.15, 0.20], weights=[55,15,15,10,5])[0]
        revenue    = round(prod["unit_price_usd"] * qty * (1 - discount), 2)
        txn_date   = random_date(datetime(2023, 1, 1), datetime(2025, 5, 31))
        returned   = random.random() < 0.07   # 7 % return rate
        rev_usd = revenue if not returned else 0
        txn_records.append({
            "txn_id":            f"TXN{j:06d}",
            "product_id":        prod["product_id"],
            "sport":             prod["sport"],
            "category":          prod["category"],
            "quantity":          qty,
            "unit_price_usd":    prod["unit_price_usd"],
            "unit_price_aed":    round(prod["unit_price_usd"] * AED_RATE, 2),
            "discount_pct":      discount * 100,
            "total_revenue_usd": rev_usd,
            "total_revenue_aed": round(rev_usd * AED_RATE, 2),
            "is_returned":       returned,
            "transaction_date":  txn_date.strftime("%Y-%m-%d"),
            "channel":           random.choices(["Online","In-Store","Event","App"], weights=[45,25,20,10])[0],
            "customer_id":       f"CUST{random.randint(1,2000):05d}",
            "market":            random.choices(["UAE","KSA","Qatar","Kuwait","Other"],
                                                weights=[60,15,10,8,7])[0],
        })

    txn_df = pd.DataFrame(txn_records)
    # inject nulls
    txn_df.loc[random.sample(range(n_transactions), 30), "discount_pct"] = np.nan
    return prod_df, txn_df


# ══════════════════════════════════════════════════════════════════════════════
# 5. EVENTS
# ══════════════════════════════════════════════════════════════════════════════
def generate_events(n: int = 120) -> pd.DataFrame:
    event_names = {
        # UAE flagship events listed first (higher probability via weighting)
        "F1":         ["Abu Dhabi GP – Yas Marina","Abu Dhabi GP Fan Zone","Saudi Arabia GP",
                       "Bahrain GP","Singapore GP","Monaco GP"],
        "Cricket":    ["ICC T20 World Cup – Dubai","Pakistan vs India – Dubai",
                       "IPL Watch Party – Dubai","Desert T20 Challenge","Asia Cup – Sharjah",
                       "UAE Pro Cricket League"],
        "Football":   ["UAE Pro League Final","ADNOC Pro League Derby","AFC Champions League – Dubai",
                       "FIFA World Cup Fan Zone – Abu Dhabi","Al Ain vs Al Hilal",
                       "Premier League Live – Dubai"],
        "Basketball": ["NBA Global Games Promo – UAE","3x3 Basketball Dubai","UAE Basketball League",
                       "NBA All-Star Watch Party – Dubai","EuroLeague Showcase – Abu Dhabi"],
        "Tennis":     ["Dubai Duty Free Tennis Championships (WTA)","Dubai Duty Free Tennis (ATP)",
                       "Abu Dhabi Exhibition Matches","Mubadala World Tennis Championship",
                       "Roland Garros Watch Party – Dubai"],
    }

    records = []
    for i in range(1, n + 1):
        sport      = random.choice(SPORTS)
        name       = random.choice(event_names[sport])
        # 70 % of events are in UAE/Middle East for the launch year
        region     = random.choices(REGIONS, weights=[5,12,13,70,0])[0]
        date       = random_date(datetime(2023, 1, 1), datetime(2025, 12, 31))
        attendance = int(np.clip(np.random.lognormal(mean=9.5, sigma=0.9), 1000, 120000))
        merch_rev  = round(attendance * random.uniform(4, 25), 2)
        digital_v  = int(attendance * random.uniform(3, 20))
        records.append({
            "event_id":            f"EVT{i:04d}",
            "event_name":          name,
            "sport":               sport,
            "region":              region,
            "country":             _pick_country(region),
            "event_date":          date.strftime("%Y-%m-%d"),
            "attendance":          attendance,
            "on_site_merch_rev_usd": merch_rev,
            "digital_viewers_mn":  round(digital_v / 1e6, 3),
            "brand_booths":        random.randint(1, 8),
            "social_impressions_mn": round(random.uniform(0.1, 50), 2),
            "new_customers_acquired": int(attendance * random.uniform(0.01, 0.06)),
            "sponsor_tier":        random.choices(["Presenting","Gold","Silver","Bronze"],
                                                   weights=[5,15,30,50])[0],
            "nps_score":           round(random.uniform(20, 85), 1) if random.random() > 0.08 else np.nan,
        })

    return pd.DataFrame(records)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("Generating synthetic data for ArenaX Sports Brand…")

    cust_df = generate_customers(2000)
    cust_df.to_csv(os.path.join(RAW_DIR, "customers.csv"), index=False)
    print(f"  ✓ customers.csv          — {len(cust_df):,} rows")

    pipeline_df = generate_sales_pipeline(600)
    pipeline_df.to_csv(os.path.join(RAW_DIR, "sales_pipeline.csv"), index=False)
    print(f"  ✓ sales_pipeline.csv     — {len(pipeline_df):,} rows")

    market_df = generate_market_analysis()
    market_df.to_csv(os.path.join(RAW_DIR, "market_analysis.csv"), index=False)
    print(f"  ✓ market_analysis.csv    — {len(market_df):,} rows")

    prod_df, txn_df = generate_merchandise(80, 5000)
    prod_df.to_csv(os.path.join(RAW_DIR, "products.csv"), index=False)
    txn_df.to_csv(os.path.join(RAW_DIR, "transactions.csv"), index=False)
    print(f"  ✓ products.csv           — {len(prod_df):,} rows")
    print(f"  ✓ transactions.csv       — {len(txn_df):,} rows")

    events_df = generate_events(120)
    events_df.to_csv(os.path.join(RAW_DIR, "events.csv"), index=False)
    print(f"  ✓ events.csv             — {len(events_df):,} rows")

    print("\nAll raw datasets saved to data/raw/")
