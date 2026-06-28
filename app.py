"""
app.py  –  ArenaX Sports Brand Dashboard 🇦🇪
=============================================
Multi-section Streamlit dashboard validating the ArenaX business idea
for a UAE market launch.

Sections:
  🏠 Overview & KPIs
  🇦🇪 UAE Market Focus
  📊 Market Analysis
  🛒 Sales Pipeline
  👥 Customer Analytics
  💰 Revenue & Merchandise
  🎪 Events & Partnerships

Run:  streamlit run app.py
"""

import os
import subprocess
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# ─── page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ArenaX 🇦🇪 – UAE Sports Brand Dashboard",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded",
)

AED_RATE = 3.67   # 1 USD = 3.67 AED (pegged)

# ─── colour palette (sport → hex) ─────────────────────────────────────────────
SPORT_COLORS = {
    "F1":         "#E8002D",
    "Cricket":    "#1C7ED6",
    "Football":   "#2F9E44",
    "Basketball": "#E67700",
    "Tennis":     "#7950F2",
}
SPORT_EMOJIS = {"F1":"🏎️","Cricket":"🏏","Football":"⚽","Basketball":"🏀","Tennis":"🎾"}

# ─── data loader ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading data…")
def load_data():
    base = os.path.dirname(__file__)
    raw  = os.path.join(base, "data", "raw")
    proc = os.path.join(base, "data", "processed")

    # auto-generate + clean if processed files don't exist
    if not os.path.exists(os.path.join(proc, "customers_clean.csv")):
        st.info("First launch: generating & cleaning data (takes ~5 s)…")
        subprocess.run([sys.executable, os.path.join(base, "data_generation.py")], check=True)
        subprocess.run([sys.executable, os.path.join(base, "data_cleaning.py")],   check=True)
        st.rerun()

    customers = pd.read_csv(os.path.join(proc, "customers_clean.csv"),
                            parse_dates=["join_date","last_active_date"])
    pipeline  = pd.read_csv(os.path.join(proc, "sales_pipeline_clean.csv"),
                            parse_dates=["created_date","close_date"])
    market    = pd.read_csv(os.path.join(proc, "market_analysis_clean.csv"))
    products  = pd.read_csv(os.path.join(proc, "products_clean.csv"))
    txns      = pd.read_csv(os.path.join(proc, "transactions_clean.csv"),
                            parse_dates=["transaction_date"])
    events    = pd.read_csv(os.path.join(proc, "events_clean.csv"),
                            parse_dates=["event_date"])
    return customers, pipeline, market, products, txns, events


customers, pipeline, market, products, txns, events = load_data()

# ─── sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/trophy.png", width=64)
    st.title("ArenaX 🇦🇪")
    st.caption("Sports Merchandise & Fan Engagement Brand — UAE Launch")
    st.divider()

    section = st.radio(
        "Navigate to",
        ["🏠 Overview & KPIs",
         "🇦🇪 UAE Market Focus",
         "📊 Market Analysis",
         "🛒 Sales Pipeline",
         "👥 Customer Analytics",
         "💰 Revenue & Merchandise",
         "🎪 Events & Partnerships"],
    )

    st.divider()
    currency = st.radio("Currency display", ["USD ($)", "AED (د.إ)"])
    CURR_SYMBOL = "د.إ" if "AED" in currency else "$"
    CURR_MULT   = AED_RATE if "AED" in currency else 1.0

    st.divider()
    st.subheader("Filters")
    sports_filter = st.multiselect(
        "Sport", ["F1","Cricket","Football","Basketball","Tennis"],
        default=["F1","Cricket","Football","Basketball","Tennis"]
    )
    region_filter = st.multiselect(
        "Region", customers["region"].unique().tolist(),
        default=customers["region"].unique().tolist()
    )

    year_min = int(txns["year"].min())
    year_max = int(txns["year"].max())
    year_range = st.slider("Year range", year_min, year_max, (year_min, year_max))

    st.divider()
    st.markdown("**Launch Market:** 🇦🇪 UAE")
    st.caption("Data: synthetic — ArenaX business validation exercise")

# ─── apply filters ────────────────────────────────────────────────────────────
cust_f  = customers[customers["favourite_sport"].isin(sports_filter) &
                    customers["region"].isin(region_filter)]
txns_f  = txns[txns["sport"].isin(sports_filter) &
               txns["year"].between(*year_range)]
pipe_f  = pipeline[pipeline["sport_focus"].isin(sports_filter) &
                   pipeline["region"].isin(region_filter)]
market_f= market[market["sport"].isin(sports_filter) &
                 market["region"].isin(region_filter)]
events_f= events[events["sport"].isin(sports_filter) &
                 events["region"].isin(region_filter)]


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1: Overview & KPIs
# ══════════════════════════════════════════════════════════════════════════════
if section == "🏠 Overview & KPIs":
    st.title("🏆 ArenaX 🇦🇪 — UAE Business Validation Dashboard")
    st.markdown(
        "**ArenaX** is a multi-sport merchandise and fan-engagement brand **launching in the UAE**, "
        "covering F1 🏎️, Cricket 🏏, Football ⚽, Basketball 🏀, and Tennis 🎾. "
        "The UAE's high-income, sports-passionate, expat-majority population makes it the "
        "ideal launch market. This dashboard validates the business idea through synthetic end-to-end data."
    )
    st.divider()

    # KPI row 1
    k1, k2, k3, k4, k5 = st.columns(5)
    total_rev   = txns_f["net_revenue_usd"].sum()
    total_cust  = cust_f["customer_id"].nunique()
    total_orders= txns_f["txn_id"].nunique()
    avg_order   = txns_f[txns_f["net_revenue_usd"]>0]["net_revenue_usd"].mean()
    pipeline_val= pipe_f[pipe_f["pipeline_stage"]=="Closed Won"]["deal_value_usd"].sum()

    k1.metric("💵 Total Revenue",        f"{CURR_SYMBOL}{total_rev * CURR_MULT:,.0f}")
    k2.metric("👥 Total Customers",      f"{total_cust:,}")
    k3.metric("🛒 Orders Placed",        f"{total_orders:,}")
    k4.metric("🧾 Avg Order Value",      f"{CURR_SYMBOL}{avg_order * CURR_MULT:,.2f}")
    k5.metric("🤝 B2B Pipeline Won",     f"{CURR_SYMBOL}{pipeline_val * CURR_MULT:,.0f}")

    st.divider()

    # KPI row 2
    k6, k7, k8, k9, k10 = st.columns(5)
    win_rate   = (pipe_f["is_won"].sum() / max(pipe_f["is_closed"].sum(), 1)) * 100
    return_rate= txns_f["is_returned"].mean() * 100
    nps_avg    = events_f["nps_score"].mean()
    top_sport  = txns_f.groupby("sport")["net_revenue_usd"].sum().idxmax()
    loyalty_avg= cust_f["loyalty_points"].mean()

    k6.metric("🏆 Deal Win Rate",         f"{win_rate:.1f}%")
    k7.metric("↩️ Return Rate",           f"{return_rate:.1f}%")
    k8.metric("😊 Avg Event NPS",         f"{nps_avg:.1f}")
    k9.metric("🥇 Top Revenue Sport",     f"{SPORT_EMOJIS.get(top_sport,'')} {top_sport}")
    k10.metric("⭐ Avg Loyalty Points",   f"{loyalty_avg:,.0f}")

    st.divider()

    # Revenue trend
    st.subheader("📈 Monthly Revenue Trend")
    rev_monthly = (
        txns_f.groupby("month")["net_revenue_usd"].sum().reset_index()
        .sort_values("month")
    )
    fig = px.area(
        rev_monthly, x="month", y="net_revenue_usd",
        labels={"net_revenue_usd": "Net Revenue (USD)", "month": "Month"},
        color_discrete_sequence=["#1C7ED6"],
        template="plotly_white"
    )
    fig.update_layout(hovermode="x unified", height=320)
    st.plotly_chart(fig, use_container_width=True)

    # Sport revenue split + customer segments
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🏅 Revenue by Sport")
        sport_rev = txns_f.groupby("sport")["net_revenue_usd"].sum().reset_index()
        fig2 = px.pie(
            sport_rev, values="net_revenue_usd", names="sport",
            color="sport",
            color_discrete_map=SPORT_COLORS,
            hole=0.4, template="plotly_white"
        )
        fig2.update_traces(textposition="inside", textinfo="percent+label")
        fig2.update_layout(height=320, showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        st.subheader("👥 Customer Segments")
        seg_counts = cust_f["customer_segment"].value_counts().reset_index()
        seg_counts.columns = ["segment","count"]
        fig3 = px.bar(
            seg_counts, x="segment", y="count",
            color="segment", template="plotly_white",
            color_discrete_sequence=px.colors.qualitative.Bold
        )
        fig3.update_layout(height=320, showlegend=False,
                           xaxis_title="Segment", yaxis_title="Customers")
        st.plotly_chart(fig3, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1b: UAE Market Focus
# ══════════════════════════════════════════════════════════════════════════════
elif section == "🇦🇪 UAE Market Focus":
    st.title("🇦🇪 UAE Market Focus")
    st.markdown(
        "The **UAE** is ArenaX's primary launch market. With over **10 million residents** "
        "(88% expats), world-class sporting events, and high consumer spending power, the UAE "
        "offers a uniquely concentrated multi-sport audience."
    )
    st.divider()

    # UAE customer subset
    uae_cust = customers[customers["is_uae_based"] == True] if "is_uae_based" in customers.columns else cust_f
    uae_txns = txns_f[txns_f["market"] == "UAE"] if "market" in txns_f.columns else txns_f

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("🇦🇪 UAE-Based Fans",        f"{len(uae_cust):,}")
    k2.metric("💰 UAE Revenue",             f"{CURR_SYMBOL}{uae_txns['net_revenue_usd'].sum() * CURR_MULT:,.0f}")
    k3.metric("🏙️ Top UAE City",           uae_cust['uae_city'].mode()[0] if 'uae_city' in uae_cust.columns and uae_cust['uae_city'].notna().any() else "Dubai")
    k4.metric("🏅 Top Sport (UAE)",         uae_cust['favourite_sport'].mode()[0] if len(uae_cust) > 0 else "Cricket")
    k5.metric("💎 UAE Avg Spend",           f"{CURR_SYMBOL}{uae_cust['total_spend_usd'].mean() * CURR_MULT:,.0f}")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🏙️ Fans by UAE City")
        if "uae_city" in uae_cust.columns:
            city_data = uae_cust["uae_city"].dropna().value_counts().reset_index()
            city_data.columns = ["city","fans"]
            fig = px.bar(
                city_data, x="fans", y="city", orientation="h",
                color="fans", color_continuous_scale="Blues",
                template="plotly_white",
                labels={"fans":"# Fans","city":"City"}
            )
            fig.update_layout(height=300, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("🌍 Fan Nationality Mix (UAE)")
        if "nationality" in uae_cust.columns:
            nat_data = uae_cust["nationality"].dropna().value_counts().head(8).reset_index()
            nat_data.columns = ["nationality","count"]
            fig2 = px.pie(
                nat_data, values="count", names="nationality",
                hole=0.4, template="plotly_white",
                color_discrete_sequence=px.colors.qualitative.Bold
            )
            fig2.update_traces(textposition="inside", textinfo="percent+label")
            fig2.update_layout(height=300, showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)

    st.subheader("🏅 UAE Fan Sport Preferences")
    sport_uae = uae_cust["favourite_sport"].value_counts().reset_index()
    sport_uae.columns = ["sport","fans"]
    fig3 = px.bar(
        sport_uae, x="sport", y="fans",
        color="sport", color_discrete_map=SPORT_COLORS,
        template="plotly_white",
        labels={"fans":"UAE Fans","sport":"Sport"},
        text="fans"
    )
    fig3.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig3.update_layout(height=320, showlegend=False)
    st.plotly_chart(fig3, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("💳 Subscription Tiers — UAE vs Global")
        tier_order = ["Free","Silver","Gold","Platinum"]
        uae_tiers    = uae_cust["subscription_tier"].value_counts().reindex(tier_order).fillna(0)
        global_tiers = customers["subscription_tier"].value_counts().reindex(tier_order).fillna(0)
        fig4 = go.Figure()
        fig4.add_bar(name="UAE", x=tier_order, y=uae_tiers.values,
                     marker_color="#009639")
        fig4.add_bar(name="Global", x=tier_order, y=global_tiers.values,
                     marker_color="#C8102E")
        fig4.update_layout(barmode="group", template="plotly_white",
                           height=300, xaxis_title="Tier", yaxis_title="Count")
        st.plotly_chart(fig4, use_container_width=True)

    with col4:
        st.subheader("📱 UAE Acquisition Channels")
        uae_ch = uae_cust["acquisition_channel"].value_counts().reset_index()
        uae_ch.columns = ["channel","count"]
        fig5 = px.pie(uae_ch, values="count", names="channel", hole=0.4,
                      template="plotly_white",
                      color_discrete_sequence=px.colors.qualitative.Set2)
        fig5.update_traces(textposition="inside", textinfo="percent+label")
        fig5.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig5, use_container_width=True)

    st.subheader("🗺️ GCC Market Revenue Split")
    if "market" in txns_f.columns:
        gcc_rev = txns_f.groupby("market")["net_revenue_usd"].sum().reset_index()
        gcc_rev["revenue_display"] = gcc_rev["net_revenue_usd"] * CURR_MULT
        fig6 = px.pie(
            gcc_rev, values="revenue_display", names="market",
            hole=0.45, template="plotly_white",
            color_discrete_sequence=["#009639","#C8102E","#000000","#4B0082","#ADB5BD"],
            labels={"revenue_display":f"Revenue ({CURR_SYMBOL})"}
        )
        fig6.update_traces(textposition="inside", textinfo="percent+label")
        fig6.update_layout(height=300, showlegend=True)
        st.plotly_chart(fig6, use_container_width=True)

    st.info(
        "**💡 UAE Launch Insight:** Cricket dominates due to the large South Asian expat base "
        "(India, Pakistan, Sri Lanka). F1 is the premium segment thanks to the Abu Dhabi GP at "
        "Yas Marina. Dubai's retail infrastructure (malls, duty-free) offers strong in-store channels. "
        "Influencer marketing on Instagram/TikTok is the top digital acquisition channel."
    )


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2: Market Analysis
# ══════════════════════════════════════════════════════════════════════════════
elif section == "📊 Market Analysis":
    st.title("📊 Market Analysis")
    st.markdown(
        "TAM / SAM / SOM breakdown with growth trends across sports and regions. "
        "The **Middle East** (UAE-led) shows the highest growth rates across all sports — "
        "driven by sports tourism investment and a high-income fan base."
    )
    st.divider()

    latest = market_f[market_f["year"] == market_f["year"].max()]

    # TAM by sport
    tam_sport = latest.groupby("sport")[["tam_usd_mn","sam_usd_mn","som_usd_mn"]].sum().reset_index()
    fig = go.Figure()
    for col, name, clr in [("tam_usd_mn","TAM","#ADB5BD"),
                            ("sam_usd_mn","SAM","#74C0FC"),
                            ("som_usd_mn","SOM","#1971C2")]:
        fig.add_bar(x=tam_sport["sport"], y=tam_sport[col], name=name,
                    marker_color=clr)
    fig.update_layout(
        title="Total Addressable Market by Sport (Latest Year, USD Mn)",
        barmode="group", template="plotly_white", height=380,
        xaxis_title="Sport", yaxis_title="USD Million"
    )
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🌍 Market Size by Region")
        reg_tam = latest.groupby("region")["tam_usd_mn"].sum().reset_index()
        fig4 = px.bar(
            reg_tam.sort_values("tam_usd_mn", ascending=True),
            x="tam_usd_mn", y="region", orientation="h",
            color="tam_usd_mn", color_continuous_scale="Blues",
            labels={"tam_usd_mn":"TAM (USD Mn)","region":"Region"},
            template="plotly_white"
        )
        fig4.update_layout(height=320, coloraxis_showscale=False)
        st.plotly_chart(fig4, use_container_width=True)

    with col2:
        st.subheader("📈 YoY Growth Rate by Sport")
        growth = latest.groupby("sport")["yoy_growth_rate_pct"].mean().reset_index()
        fig5 = px.bar(
            growth.sort_values("yoy_growth_rate_pct", ascending=True),
            x="yoy_growth_rate_pct", y="sport", orientation="h",
            color="sport", color_discrete_map=SPORT_COLORS,
            labels={"yoy_growth_rate_pct":"Growth Rate (%)","sport":"Sport"},
            template="plotly_white"
        )
        fig5.update_layout(height=320, showlegend=False)
        st.plotly_chart(fig5, use_container_width=True)

    # Market growth over years
    st.subheader("📅 Total Market Growth Over Time")
    yr_sport = market_f.groupby(["year","sport"])["tam_usd_mn"].sum().reset_index()
    fig6 = px.line(
        yr_sport, x="year", y="tam_usd_mn",
        color="sport", color_discrete_map=SPORT_COLORS,
        markers=True, template="plotly_white",
        labels={"tam_usd_mn":"TAM (USD Mn)","year":"Year"}
    )
    fig6.update_layout(height=360)
    st.plotly_chart(fig6, use_container_width=True)

    # Market Opportunity Score
    st.subheader("🎯 Market Opportunity Score (Latest Year)")
    opp = latest.groupby(["sport","region"])["market_opportunity_score"].mean().reset_index()
    fig7 = px.density_heatmap(
        opp, x="region", y="sport", z="market_opportunity_score",
        color_continuous_scale="Viridis", template="plotly_white",
        labels={"market_opportunity_score":"Opportunity Score"}
    )
    fig7.update_layout(height=350)
    st.plotly_chart(fig7, use_container_width=True)

    st.subheader("📋 Raw Market Data Table")
    st.dataframe(
        latest[["sport","region","tam_usd_mn","sam_usd_mn","som_usd_mn",
                "yoy_growth_rate_pct","brand_awareness_pct","market_opportunity_score"]]
        .sort_values("market_opportunity_score", ascending=False)
        .reset_index(drop=True)
        .style.background_gradient(subset=["market_opportunity_score"], cmap="YlGn"),
        use_container_width=True
    )


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3: Sales Pipeline
# ══════════════════════════════════════════════════════════════════════════════
elif section == "🛒 Sales Pipeline":
    st.title("🛒 B2B Sales Pipeline")
    st.markdown("End-to-end CRM pipeline from Lead to Closed Won / Lost.")
    st.divider()

    # Funnel
    stage_order = ["Lead","Prospect","Qualified","Proposal","Negotiation","Closed Won","Closed Lost"]
    funnel_data = pipe_f["pipeline_stage"].value_counts().reindex(stage_order, fill_value=0).reset_index()
    funnel_data.columns = ["stage","count"]
    funnel_data["value"] = pipe_f.groupby("pipeline_stage")["deal_value_usd"].sum().reindex(stage_order, fill_value=0).values

    col1, col2 = st.columns([1.4, 1])
    with col1:
        st.subheader("🔽 Pipeline Funnel (by deal count)")
        fig = go.Figure(go.Funnel(
            y=funnel_data["stage"],
            x=funnel_data["count"],
            textposition="inside",
            textinfo="value+percent initial",
            marker={"color": ["#ADB5BD","#74C0FC","#339AF0","#1971C2",
                              "#1864AB","#2F9E44","#E03131"]},
        ))
        fig.update_layout(height=400, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("💰 Pipeline Value by Stage")
        fig2 = px.bar(
            funnel_data[funnel_data["value"] > 0],
            x="value", y="stage", orientation="h",
            color="stage", template="plotly_white",
            labels={"value":"Deal Value (USD)","stage":"Stage"},
            color_discrete_sequence=px.colors.sequential.Blues_r
        )
        fig2.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("🏅 Pipeline by Sport")
        sport_pipe = pipe_f.groupby("sport_focus").agg(
            deals=("deal_id","count"),
            total_value=("deal_value_usd","sum"),
            expected=("expected_revenue","sum")
        ).reset_index()
        fig3 = px.scatter(
            sport_pipe, x="deals", y="total_value", size="expected",
            color="sport_focus", color_discrete_map=SPORT_COLORS,
            hover_name="sport_focus", template="plotly_white",
            labels={"deals":"# Deals","total_value":"Total Value (USD)",
                    "sport_focus":"Sport"}
        )
        fig3.update_layout(height=320, showlegend=False)
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.subheader("👤 Sales Rep Performance")
        rep_perf = pipe_f[pipe_f["is_won"]].groupby("sales_rep").agg(
            won_deals=("deal_id","count"),
            revenue=("deal_value_usd","sum")
        ).reset_index().sort_values("revenue", ascending=False)
        fig4 = px.bar(
            rep_perf, x="sales_rep", y="revenue",
            color="won_deals", color_continuous_scale="Blues",
            labels={"revenue":"Revenue Won (USD)","sales_rep":"Sales Rep"},
            template="plotly_white"
        )
        fig4.update_layout(height=320)
        st.plotly_chart(fig4, use_container_width=True)

    st.subheader("📦 Deal Size Distribution")
    size_counts = pipe_f["deal_size_band"].value_counts().reset_index()
    size_counts.columns = ["band","count"]
    fig5 = px.pie(size_counts, values="count", names="band", hole=0.45,
                  template="plotly_white",
                  color_discrete_sequence=px.colors.sequential.Blues_r)
    fig5.update_layout(height=280)
    st.plotly_chart(fig5, use_container_width=True)

    st.subheader("📋 Open Deals")
    open_deals = pipe_f[~pipe_f["is_closed"]].sort_values("deal_value_usd", ascending=False)
    st.dataframe(
        open_deals[["deal_id","company_name","sport_focus","pipeline_stage",
                    "deal_value_usd","expected_revenue","sales_rep","quarter_created"]]
        .head(50).reset_index(drop=True),
        use_container_width=True
    )


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4: Customer Analytics
# ══════════════════════════════════════════════════════════════════════════════
elif section == "👥 Customer Analytics":
    st.title("👥 Customer Analytics")
    st.markdown("Fan demographics, acquisition channels, loyalty, and segmentation.")
    st.divider()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Fans", f"{len(cust_f):,}")
    col2.metric("Avg Loyalty Points", f"{cust_f['loyalty_points'].mean():,.0f}")
    col3.metric("High-Value Fans", f"{cust_f['is_high_value'].sum():,}")

    st.divider()

    col4, col5 = st.columns(2)

    with col4:
        st.subheader("🗺️ Fans by Region")
        reg_count = cust_f["region"].value_counts().reset_index()
        reg_count.columns = ["region","count"]
        fig = px.bar(
            reg_count, x="count", y="region", orientation="h",
            color="count", color_continuous_scale="Blues",
            template="plotly_white",
            labels={"count":"# Fans","region":"Region"}
        )
        fig.update_layout(height=300, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col5:
        st.subheader("📱 Acquisition Channels")
        ch = cust_f["acquisition_channel"].value_counts().reset_index()
        ch.columns = ["channel","count"]
        fig2 = px.pie(ch, values="count", names="channel", hole=0.4,
                      template="plotly_white",
                      color_discrete_sequence=px.colors.qualitative.Set2)
        fig2.update_traces(textposition="inside", textinfo="percent+label")
        fig2.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    col6, col7 = st.columns(2)

    with col6:
        st.subheader("🎂 Age Distribution by Fav Sport")
        fig3 = px.histogram(
            cust_f, x="age", color="favourite_sport",
            color_discrete_map=SPORT_COLORS,
            nbins=25, barmode="overlay", opacity=0.75,
            template="plotly_white",
            labels={"age":"Age","favourite_sport":"Sport"}
        )
        fig3.update_layout(height=320)
        st.plotly_chart(fig3, use_container_width=True)

    with col7:
        st.subheader("💎 Subscription Tiers")
        tier_order = ["Free","Silver","Gold","Platinum"]
        tier = cust_f["subscription_tier"].value_counts().reindex(tier_order).reset_index()
        tier.columns = ["tier","count"]
        fig4 = px.funnel(
            tier, x="count", y="tier",
            color_discrete_sequence=["#ADB5BD","#C0C0C0","#FFD700","#E8590C"],
            template="plotly_white"
        )
        fig4.update_layout(height=320)
        st.plotly_chart(fig4, use_container_width=True)

    st.subheader("📈 Monthly Fan Acquisition")
    cust_f_copy = cust_f.copy()
    cust_f_copy["join_ym"] = cust_f_copy["join_date"].dt.to_period("M").astype(str)
    monthly_acq = cust_f_copy.groupby("join_ym").size().reset_index(name="new_fans").sort_values("join_ym")
    fig5 = px.bar(monthly_acq, x="join_ym", y="new_fans",
                  color_discrete_sequence=["#339AF0"], template="plotly_white",
                  labels={"join_ym":"Month","new_fans":"New Fans"})
    fig5.update_layout(height=280)
    st.plotly_chart(fig5, use_container_width=True)

    st.subheader("🎯 Spend vs Loyalty Points")
    sample = cust_f.sample(min(500, len(cust_f)), random_state=1)
    fig6 = px.scatter(
        sample, x="total_spend_usd", y="loyalty_points",
        color="customer_segment", size="num_orders",
        hover_data=["full_name","favourite_sport","region"],
        template="plotly_white",
        labels={"total_spend_usd":"Total Spend (USD)","loyalty_points":"Loyalty Points"},
        color_discrete_sequence=px.colors.qualitative.Bold
    )
    fig6.update_layout(height=360)
    st.plotly_chart(fig6, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5: Revenue & Merchandise
# ══════════════════════════════════════════════════════════════════════════════
elif section == "💰 Revenue & Merchandise":
    st.title("💰 Revenue & Merchandise Analytics")
    st.divider()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Net Revenue",     f"${txns_f['net_revenue_usd'].sum():,.0f}")
    k2.metric("Total Profit",          f"${txns_f['profit_usd'].sum():,.0f}")
    k3.metric("Return Rate",           f"{txns_f['is_returned'].mean()*100:.1f}%")
    k4.metric("Discounted Txns",       f"{txns_f['is_discounted'].mean()*100:.1f}%")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📦 Revenue by Merchandise Category")
        cat_rev = txns_f.groupby("category")["net_revenue_usd"].sum().reset_index().sort_values("net_revenue_usd", ascending=True)
        fig = px.bar(cat_rev, x="net_revenue_usd", y="category", orientation="h",
                     color="net_revenue_usd", color_continuous_scale="Teal",
                     template="plotly_white",
                     labels={"net_revenue_usd":"Revenue (USD)","category":"Category"})
        fig.update_layout(height=340, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("🛍️ Sales Channel Mix")
        ch_rev = txns_f.groupby("channel")["net_revenue_usd"].sum().reset_index()
        fig2 = px.pie(ch_rev, values="net_revenue_usd", names="channel",
                      hole=0.4, template="plotly_white",
                      color_discrete_sequence=px.colors.qualitative.Pastel)
        fig2.update_traces(textposition="inside", textinfo="percent+label")
        fig2.update_layout(height=340, showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("🏅 Revenue & Profit by Sport (Quarterly)")
    q_sport = txns_f.groupby(["quarter","sport"]).agg(
        revenue=("net_revenue_usd","sum"),
        profit=("profit_usd","sum")
    ).reset_index()
    fig3 = px.bar(
        q_sport, x="quarter", y="revenue",
        color="sport", color_discrete_map=SPORT_COLORS,
        barmode="stack", template="plotly_white",
        labels={"revenue":"Revenue (USD)","quarter":"Quarter"}
    )
    fig3.update_layout(height=360)
    st.plotly_chart(fig3, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("🔝 Top 10 Products by Revenue")
        top_prod = txns_f.groupby("product_id")["net_revenue_usd"].sum().reset_index()
        top_prod = top_prod.merge(products[["product_id","product_name","sport"]], on="product_id")
        top_prod = top_prod.sort_values("net_revenue_usd", ascending=False).head(10)
        fig4 = px.bar(
            top_prod, x="net_revenue_usd", y="product_name", orientation="h",
            color="sport", color_discrete_map=SPORT_COLORS,
            template="plotly_white",
            labels={"net_revenue_usd":"Revenue (USD)","product_name":"Product"}
        )
        fig4.update_layout(height=360, showlegend=False)
        st.plotly_chart(fig4, use_container_width=True)

    with col4:
        st.subheader("💹 Gross Margin Distribution by Category")
        fig5 = px.box(
            products, x="category", y="gross_margin_pct",
            color="category", template="plotly_white",
            color_discrete_sequence=px.colors.qualitative.Set1,
            labels={"gross_margin_pct":"Gross Margin (%)","category":"Category"}
        )
        fig5.update_layout(height=360, showlegend=False)
        st.plotly_chart(fig5, use_container_width=True)

    st.subheader("📊 Discount Impact on Revenue")
    disc_impact = txns_f.groupby("discount_pct").agg(
        avg_revenue=("net_revenue_usd","mean"),
        count=("txn_id","count")
    ).reset_index()
    fig6 = px.scatter(
        disc_impact, x="discount_pct", y="avg_revenue", size="count",
        color="count", color_continuous_scale="Oranges",
        template="plotly_white",
        labels={"discount_pct":"Discount (%)","avg_revenue":"Avg Revenue (USD)"}
    )
    fig6.update_layout(height=300)
    st.plotly_chart(fig6, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6: Events & Partnerships
# ══════════════════════════════════════════════════════════════════════════════
elif section == "🎪 Events & Partnerships":
    st.title("🎪 Events & Partnerships")
    st.markdown("On-ground brand presence, fan acquisition via events, and partnership tiers.")
    st.divider()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Events Covered",         f"{len(events_f):,}")
    k2.metric("Total Attendance",        f"{events_f['attendance'].sum():,}")
    k3.metric("Event Merch Revenue",     f"${events_f['on_site_merch_rev_usd'].sum():,.0f}")
    k4.metric("New Customers via Events",f"{events_f['new_customers_acquired'].sum():,}")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🏟️ Attendance by Sport")
        att_sport = events_f.groupby("sport")["attendance"].sum().reset_index()
        fig = px.bar(
            att_sport.sort_values("attendance"), x="attendance", y="sport",
            orientation="h", color="sport", color_discrete_map=SPORT_COLORS,
            template="plotly_white",
            labels={"attendance":"Total Attendance","sport":"Sport"}
        )
        fig.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("📣 Social Impressions vs Merch Revenue")
        fig2 = px.scatter(
            events_f, x="social_impressions_mn", y="on_site_merch_rev_usd",
            color="sport", size="attendance",
            color_discrete_map=SPORT_COLORS,
            hover_data=["event_name","country"],
            template="plotly_white",
            labels={"social_impressions_mn":"Social Impressions (Mn)",
                    "on_site_merch_rev_usd":"Merch Revenue (USD)"}
        )
        fig2.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("🏅 Sponsor Tier Breakdown")
    tier_cnt = events_f["sponsor_tier"].value_counts().reset_index()
    tier_cnt.columns = ["tier","count"]
    col3, col4 = st.columns([1,2])
    with col3:
        fig3 = px.pie(tier_cnt, values="count", names="tier",
                      hole=0.45, template="plotly_white",
                      color_discrete_sequence=["#FFD700","#C0C0C0","#CD7F32","#1C7ED6"])
        fig3.update_traces(textposition="inside", textinfo="percent+label")
        fig3.update_layout(height=280, showlegend=False)
        st.plotly_chart(fig3, use_container_width=True)
    with col4:
        tier_rev = events_f.groupby("sponsor_tier").agg(
            events=("event_id","count"),
            avg_attendance=("attendance","mean"),
            total_merch=("on_site_merch_rev_usd","sum"),
            avg_nps=("nps_score","mean")
        ).reset_index().round(1)
        st.dataframe(tier_rev, use_container_width=True)

    st.subheader("📅 Merch Revenue Over Time by Sport")
    events_f_copy = events_f.copy()
    events_f_copy["event_ym"] = events_f_copy["event_date"].dt.to_period("M").astype(str)
    ev_time = events_f_copy.groupby(["event_ym","sport"])["on_site_merch_rev_usd"].sum().reset_index()
    fig4 = px.line(
        ev_time, x="event_ym", y="on_site_merch_rev_usd",
        color="sport", color_discrete_map=SPORT_COLORS,
        markers=True, template="plotly_white",
        labels={"event_ym":"Month","on_site_merch_rev_usd":"Merch Revenue (USD)"}
    )
    fig4.update_layout(height=340)
    st.plotly_chart(fig4, use_container_width=True)

    st.subheader("😊 NPS Score Distribution")
    fig5 = px.histogram(
        events_f, x="nps_score", color="sport",
        color_discrete_map=SPORT_COLORS,
        nbins=20, barmode="overlay", opacity=0.75,
        template="plotly_white",
        labels={"nps_score":"NPS Score","sport":"Sport"}
    )
    fig5.update_layout(height=280)
    st.plotly_chart(fig5, use_container_width=True)

    st.subheader("📋 Events Table")
    st.dataframe(
        events_f[["event_name","sport","region","country","event_date",
                  "attendance","on_site_merch_rev_usd","new_customers_acquired",
                  "sponsor_tier","nps_score","total_reach_mn"]]
        .sort_values("on_site_merch_rev_usd", ascending=False)
        .reset_index(drop=True)
        .head(40),
        use_container_width=True
    )

# ─── footer ───────────────────────────────────────────────────────────────────
st.divider()
st.caption("ArenaX Sports Brand 🇦🇪  |  UAE Launch — Business Validation Dashboard  |  Data: Synthetic  |  1 USD = 3.67 AED")
