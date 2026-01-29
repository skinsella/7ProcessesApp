"""Unsustainable Processes of the EU – Streamlit Application.

A modern rebuild of the Wynne Godley "Seven Unsustainable Processes"
macroeconomic analysis tool, originally written in R Shiny (2017).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    COLORS,
    COUNTRIES,
    COUNTRY_CODES,
    DEFAULT_COUNTRY,
    FIGURE_DESCRIPTIONS,
    THRESHOLDS,
)
from data.fetcher import fetch_m3, load_all_data
from data.processor import compute_annual, compute_quarterly, get_country_data
from charts import (
    fig_afr_gdp,
    fig_atr_gdp,
    fig_bop_decomposition,
    fig_cftr,
    fig_cftr_gdp,
    fig_comparison,
    fig_expenditure_income,
    fig_gov_balance,
    fig_growth_comparison,
    fig_m3,
    fig_net_lending,
    fig_private_deficit,
    fig_sectoral_balances,
)

# ── Page config ──────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Unsustainable Processes of the EU",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #1B3A5C;
    }
    [data-testid="stSidebar"] * {
        color: #E5E7EB !important;
    }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stRadio label {
        color: #E5E7EB !important;
        font-weight: 500;
    }
    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #F9FAFB;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 12px 16px;
    }
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 16px;
        border-radius: 6px 6px 0 0;
    }
    /* Plotly chart container */
    .js-plotly-plot {
        border-radius: 8px;
    }
    /* Description boxes */
    .desc-box {
        background: #F3F4F6;
        border-left: 4px solid #1B3A5C;
        padding: 12px 16px;
        border-radius: 0 6px 6px 0;
        margin-bottom: 16px;
        font-size: 0.92em;
        color: #374151;
    }
</style>
""", unsafe_allow_html=True)

# ── Data loading ─────────────────────────────────────────────────────────

@st.cache_data(ttl=86400 * 7, show_spinner="Fetching data from Eurostat & ECB ...")
def load_data():
    """Load, process, and cache all data."""
    raw = load_all_data()
    annual = compute_annual(raw["annual_na"], raw["annual_fin"], raw["cpi_annual"])
    quarterly = compute_quarterly(raw["quarterly_na"], raw["quarterly_fin"], raw["cpi_quarterly"])
    m3 = raw["m3"]
    return annual, quarterly, m3


try:
    annual_df, quarterly_df, m3_df = load_data()
    data_loaded = True
except Exception as exc:
    data_loaded = False
    st.error(f"Failed to load data: {exc}")
    st.info("The app needs to fetch data from Eurostat and ECB. "
            "Check your internet connection and try again.")
    st.stop()

# ── Sidebar ──────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## Unsustainable Processes of the EU")
    st.markdown("*Based on Wynne Godley's framework*")
    st.divider()

    # Country selector
    country_names = sorted(COUNTRIES.values())
    default_idx = country_names.index(COUNTRIES[DEFAULT_COUNTRY]) if COUNTRIES[DEFAULT_COUNTRY] in country_names else 0
    selected_country_name = st.selectbox("Country", country_names, index=default_idx)
    geo_code = COUNTRY_CODES[selected_country_name]

    # Frequency toggle
    freq = st.radio("Data frequency", ["Annual", "Quarterly"], horizontal=True)
    is_quarterly = freq == "Quarterly"

    st.divider()
    st.markdown(
        "**Data sources**\n"
        "- [Eurostat](https://ec.europa.eu/eurostat) national accounts\n"
        "- [ECB](https://www.ecb.europa.eu/stats/) M3 money stock\n\n"
        "Built by [Stephen Kinsella](https://stephenkinsella.net)"
    )

# ── Select working dataframe ─────────────────────────────────────────────

if is_quarterly:
    full_df = quarterly_df
else:
    full_df = annual_df

country_df = get_country_data(full_df, geo_code)

if len(country_df) == 0:
    st.warning(f"No data available for {selected_country_name} ({freq.lower()}). "
               "Try switching to Annual frequency or selecting another country.")
    st.stop()

# ── Helper: description box ──────────────────────────────────────────────

def desc_box(fig_num: int):
    title, text = FIGURE_DESCRIPTIONS.get(fig_num, ("", ""))
    st.markdown(f'<div class="desc-box"><strong>{title}</strong><br>{text}</div>',
                unsafe_allow_html=True)


# ── Helper: traffic-light metric ─────────────────────────────────────────

def _traffic_color(value, metric_key: str) -> str:
    """Return a CSS colour for traffic-light indicators."""
    if pd.isna(value):
        return "#9CA3AF"
    th = THRESHOLDS.get(metric_key)
    if th is None:
        return "#9CA3AF"
    if "green" in th and "amber" in th:
        g, a = th["green"], th["amber"]
        if isinstance(g, tuple):
            # Range-based (e.g. current account)
            if g[0] <= value <= g[1]:
                return COLORS["positive"]
            elif a[0] <= value <= a[1]:
                return COLORS["warning"]
            else:
                return COLORS["negative"]
        else:
            # Threshold-based (higher is better)
            if value >= g:
                return COLORS["positive"]
            elif value >= a:
                return COLORS["warning"]
            else:
                return COLORS["negative"]
    return "#9CA3AF"


# ── Tabs ─────────────────────────────────────────────────────────────────

tabs = st.tabs([
    "Overview",
    "Fiscal Analysis",
    "Trade Analysis",
    "Combined Analysis",
    "Sectoral Balances",
    "Money & Credit",
    "Country Comparison",
    "Data Explorer",
])

# =====================================================================
# TAB 1: Overview
# =====================================================================
with tabs[0]:
    st.header(f"{selected_country_name} – Overview")

    # Latest values
    latest = country_df.iloc[-1] if len(country_df) > 0 else pd.Series(dtype=float)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        gdp_val = latest.get("gdp", np.nan)
        gdp_d = latest.get("gdp_d", np.nan)
        delta_str = f"{gdp_d:+.1f}%" if pd.notna(gdp_d) else None
        st.metric("GDP (Millions)", f"{gdp_val:,.0f}" if pd.notna(gdp_val) else "N/A",
                  delta=delta_str)

    with col2:
        gb = latest.get("gen_gov_balance_pc", np.nan)
        st.metric("Gov. Balance (% GDP)", f"{gb:.1f}%" if pd.notna(gb) else "N/A")

    with col3:
        ca = latest.get("CA_pc", np.nan)
        st.metric("Current Account (% GDP)", f"{ca:.1f}%" if pd.notna(ca) else "N/A")

    with col4:
        sp = latest.get("S_pc", np.nan)
        st.metric("Private Balance (% GDP)", f"{sp:.1f}%" if pd.notna(sp) else "N/A")

    st.divider()

    # Godley framework explanation
    st.subheader("Wynne Godley's Framework")
    st.markdown("""
The **Seven Unsustainable Processes** analysis, developed by Wynne Godley at the
Levy Economics Institute, examines the macroeconomic financial balances of an
economy through the lens of the **sectoral balances identity**:

> **Private Balance + Government Balance + External Balance = 0**

This accounting identity means that if one sector is in surplus, at least one other
sector must be in deficit. The framework uses three key ratios to assess
sustainability:

- **Adjusted Fiscal Ratio (AFR)**: Government expenditure relative to the tax share
  of GDP. When AFR > GDP, the government is running a deficit.
- **Adjusted Trade Ratio (ATR)**: Export earnings relative to the import propensity.
  When ATR < GDP, there is a trade deficit.
- **Combined Fiscal-Trade Ratio (CFTR)**: The overall ratio of injections to
  withdrawals from the circular flow.

When these ratios diverge persistently from GDP, the implied financial balances
become *unsustainable* — requiring either policy adjustment, exchange rate
movement, or financial crisis to correct.
    """)

    # Quick sectoral balance chart
    st.subheader("Sectoral Balances at a Glance")
    st.plotly_chart(fig_sectoral_balances(country_df, selected_country_name),
                    use_container_width=True, key="overview_sectoral")


# =====================================================================
# TAB 2: Fiscal Analysis
# =====================================================================
with tabs[1]:
    st.header(f"Fiscal Analysis – {selected_country_name}")

    desc_box(1)
    st.plotly_chart(fig_gov_balance(country_df, selected_country_name),
                    use_container_width=True, key="fiscal_gov_balance")

    st.divider()

    desc_box(2)
    st.plotly_chart(fig_afr_gdp(country_df, selected_country_name),
                    use_container_width=True, key="fiscal_afr_gdp")

    st.plotly_chart(fig_growth_comparison(country_df, "AFR", "AFR", selected_country_name),
                    use_container_width=True, key="fiscal_afr_growth")


# =====================================================================
# TAB 3: Trade Analysis
# =====================================================================
with tabs[2]:
    st.header(f"Trade Analysis – {selected_country_name}")

    desc_box(3)
    st.plotly_chart(fig_bop_decomposition(country_df, selected_country_name),
                    use_container_width=True, key="trade_bop")

    st.divider()

    desc_box(4)
    st.plotly_chart(fig_atr_gdp(country_df, selected_country_name),
                    use_container_width=True, key="trade_atr_gdp")

    st.plotly_chart(fig_growth_comparison(country_df, "ATR", "ATR", selected_country_name),
                    use_container_width=True, key="trade_atr_growth")


# =====================================================================
# TAB 4: Combined Analysis
# =====================================================================
with tabs[3]:
    st.header(f"Combined Analysis – {selected_country_name}")

    desc_box(5)
    st.plotly_chart(fig_cftr(country_df, selected_country_name),
                    use_container_width=True, key="combined_cftr")

    st.divider()

    desc_box(6)
    st.plotly_chart(fig_cftr_gdp(country_df, selected_country_name),
                    use_container_width=True, key="combined_cftr_gdp")

    st.plotly_chart(fig_growth_comparison(country_df, "CFTR", "CFTR", selected_country_name),
                    use_container_width=True, key="combined_cftr_growth")


# =====================================================================
# TAB 5: Sectoral Balances
# =====================================================================
with tabs[4]:
    st.header(f"Sectoral Balances – {selected_country_name}")

    desc_box(7)
    st.plotly_chart(fig_sectoral_balances(country_df, selected_country_name),
                    use_container_width=True, key="sectoral_balances")

    st.divider()

    desc_box(8)
    st.plotly_chart(fig_expenditure_income(country_df, selected_country_name),
                    use_container_width=True, key="sectoral_exp_income")

    st.divider()

    desc_box(9)
    st.plotly_chart(fig_private_deficit(country_df, selected_country_name),
                    use_container_width=True, key="sectoral_prv_deficit")

    st.divider()

    desc_box(10)
    st.plotly_chart(fig_net_lending(country_df, selected_country_name),
                    use_container_width=True, key="sectoral_net_lending")


# =====================================================================
# TAB 6: Money & Credit
# =====================================================================
with tabs[5]:
    st.header("Money & Credit – Euro Area")

    desc_box(11)
    if m3_df is not None and len(m3_df) > 0:
        st.plotly_chart(fig_m3(m3_df), use_container_width=True, key="money_m3")
    else:
        st.warning("M3 data is not available. The ECB API may be temporarily unreachable.")

    st.markdown("""
**About M3**: The broad monetary aggregate M3 comprises currency in circulation,
overnight deposits, deposits with an agreed maturity up to 2 years, deposits
redeemable at notice up to 3 months, repurchase agreements, money market fund
shares/units, and debt securities with a maturity up to 2 years.

The ECB's former reference value for M3 growth was **4.5% per annum**, consistent
with the Governing Council's definition of price stability and trend real GDP
growth. While no longer an official target, it provides useful context.
    """)


# =====================================================================
# TAB 7: Country Comparison
# =====================================================================
with tabs[6]:
    st.header("Country Comparison")

    col_a, col_b = st.columns(2)
    with col_a:
        name_a = st.selectbox("Country A", country_names,
                              index=country_names.index(COUNTRIES.get(DEFAULT_COUNTRY, "Ireland")),
                              key="comp_a")
    with col_b:
        second_default = "Germany" if "Germany" in country_names else country_names[0]
        name_b = st.selectbox("Country B", country_names,
                              index=country_names.index(second_default),
                              key="comp_b")

    code_a = COUNTRY_CODES[name_a]
    code_b = COUNTRY_CODES[name_b]
    df_a = get_country_data(full_df, code_a)
    df_b = get_country_data(full_df, code_b)

    if len(df_a) == 0 or len(df_b) == 0:
        st.warning("Insufficient data for one of the selected countries.")
    else:
        # Comparison table
        st.subheader("Key Ratios (Latest Available)")
        metrics = [
            ("gen_gov_balance_pc", "Gov. Balance (% GDP)"),
            ("CA_pc", "Current Account (% GDP)"),
            ("S_pc", "Private Balance (% GDP)"),
            ("theta", "Tax Share (theta)"),
        ]
        table_data = []
        for col, label in metrics:
            val_a = df_a[col].dropna().iloc[-1] if col in df_a.columns and df_a[col].dropna().shape[0] > 0 else np.nan
            val_b = df_b[col].dropna().iloc[-1] if col in df_b.columns and df_b[col].dropna().shape[0] > 0 else np.nan
            table_data.append({
                "Metric": label,
                name_a: f"{val_a:.2f}" if pd.notna(val_a) else "N/A",
                name_b: f"{val_b:.2f}" if pd.notna(val_b) else "N/A",
            })
        st.table(pd.DataFrame(table_data))

        # Comparison charts
        comparison_vars = [
            ("gen_gov_balance_pc", "Gov. Balance (% GDP)"),
            ("AFR", "Adjusted Fiscal Ratio"),
            ("ATR", "Adjusted Trade Ratio"),
            ("CFTR", "Combined Fiscal-Trade Ratio"),
            ("S_pc", "Private Balance (% GDP)"),
            ("CA_pc", "Current Account (% GDP)"),
        ]
        for col, label in comparison_vars:
            if col in df_a.columns and col in df_b.columns:
                st.plotly_chart(
                    fig_comparison(df_a, df_b, col, label, name_a, name_b),
                    use_container_width=True,
                    key=f"comp_{col}",
                )


# =====================================================================
# TAB 8: Data Explorer
# =====================================================================
with tabs[7]:
    st.header("Data Explorer")

    st.subheader(f"Data for {selected_country_name} ({freq})")

    # Show key columns
    display_cols = [c for c in [
        "geo", "time", "country",
        "gdp", "gen_gov_balance_pc", "gov_exp", "gov_trev",
        "theta", "AFR", "ATR", "CFTR",
        "exports", "imports",
        "bop_pc", "bop_goods_pc", "bop_services_pc", "pb_bal_pc",
        "S_pc", "GDEF_pc", "CA_pc",
        "hh_sav_m_inv_pc", "nfc_sav_m_inv_pc",
        "nl_prv_pc", "disp_inc_real", "prv_exp_real",
    ] if c in country_df.columns]

    display_df = country_df[display_cols].copy()

    st.dataframe(display_df, use_container_width=True, hide_index=True)

    # Download buttons
    col_csv, col_xlsx = st.columns(2)
    with col_csv:
        csv = display_df.to_csv(index=False)
        st.download_button(
            "Download CSV",
            csv,
            file_name=f"{geo_code}_{freq.lower()}_data.csv",
            mime="text/csv",
        )
    with col_xlsx:
        try:
            from io import BytesIO
            buf = BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                display_df.to_excel(writer, index=False, sheet_name="Data")
            st.download_button(
                "Download Excel",
                buf.getvalue(),
                file_name=f"{geo_code}_{freq.lower()}_data.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        except ImportError:
            st.info("Install `openpyxl` for Excel downloads.")

    st.divider()

    # Methodology
    st.subheader("Methodology")
    st.markdown("""
**Data Sources**:
- **Eurostat**: European Sector Accounts – non-financial and financial national
  accounts (annual and quarterly). Datasets: `nasa_10_nf_tr`, `nasa_10_f_tr`,
  `nasq_10_nf_tr`, `nasq_10_f_tr`, `prc_hicp_aind`, `prc_hicp_midx`.
- **ECB**: M3 broad money aggregate for the Euro Area.
  Series: `BSI.M.U2.Y.V.M30.X.I.U2.2300.Z01.V`.

**Key Formulas**:
| Variable | Formula |
|----------|---------|
| theta (tax share) | Tax Revenue / GDP |
| AFR (Adjusted Fiscal Ratio) | Gov. Expenditure / theta |
| mu (import propensity) | Imports / GDP |
| ATR (Adjusted Trade Ratio) | Exports / mu |
| CFTR (Combined Fiscal-Trade Ratio) | (Gov.Exp + Exports) / (Tax Rev + Imports) |
| Private Balance (S) | Private Saving - Private Investment |
| Gov. Deficit (GDEF) | General Government Net Lending |
| Current Account (CA) | -(Rest of World Balance) |

**Forecasting**: ARIMA models selected automatically via `pmdarima.auto_arima`.
5-year horizon (annual) or 20-quarter horizon (quarterly). 95% confidence
intervals shown as shaded bands.

**Reference**: Godley, W. (1999). *Seven Unsustainable Processes: Medium-Term
Prospects and Policies for the United States and the World*. Levy Economics
Institute Strategic Analysis.
    """)
