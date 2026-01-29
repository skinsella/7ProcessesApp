"""Configuration constants for the 7 Processes App."""

import os
from pathlib import Path

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CACHE_TTL_SECONDS = 86400 * 7  # 7 days

# --- Country mappings (ISO 2-letter to display name) ---
COUNTRIES = {
    "AT": "Austria",
    "BE": "Belgium",
    "BG": "Bulgaria",
    "CY": "Cyprus",
    "CZ": "Czechia",
    "DE": "Germany",
    "DK": "Denmark",
    "EE": "Estonia",
    "EL": "Greece",
    "ES": "Spain",
    "FI": "Finland",
    "FR": "France",
    "HR": "Croatia",
    "HU": "Hungary",
    "IE": "Ireland",
    "IT": "Italy",
    "LT": "Lithuania",
    "LU": "Luxembourg",
    "LV": "Latvia",
    "MT": "Malta",
    "NL": "Netherlands",
    "PL": "Poland",
    "PT": "Portugal",
    "RO": "Romania",
    "SE": "Sweden",
    "SI": "Slovenia",
    "SK": "Slovakia",
    "EA19": "Euro Area",
}

# Reverse mapping: display name -> code
COUNTRY_CODES = {v: k for k, v in COUNTRIES.items()}

DEFAULT_COUNTRY = "IE"

# Countries with limited quarterly data (excluded from quarterly view)
QUARTERLY_EXCLUDED = {"IS", "TR", "ME", "RS"}

# Eurostat geo codes to exclude (aggregates and non-EU)
EXCLUDED_GEO = {"US", "EA", "EA18", "EEA", "EU", "EU27_2020", "EU28", "ME", "RS"}

# --- Eurostat dataset codes ---
EUROSTAT_DATASETS = {
    "nf_annual": "nasa_10_nf_tr",       # Non-financial accounts, annual
    "f_annual": "nasa_10_f_tr",          # Financial accounts, annual
    "nf_quarterly": "nasq_10_nf_tr",     # Non-financial accounts, quarterly
    "f_quarterly": "nasq_10_f_tr",       # Financial accounts, quarterly
    "cpi_annual": "prc_hicp_aind",       # CPI annual index
    "cpi_monthly": "prc_hicp_midx",      # CPI monthly index
}

# --- ECB SDMX series key for M3 ---
ECB_M3_SERIES = "BSI.M.U2.Y.V.M30.X.I.U2.2300.Z01.V"
ECB_API_BASE = "https://data-api.ecb.europa.eu/service/data"

# --- Eurostat sector codes ---
SECTORS = {
    "S1": "Total economy",
    "S11": "Non-financial corporations",
    "S12": "Financial corporations",
    "S13": "General government",
    "S14_S15": "Households + NPISH",
    "S14": "Households",
    "S15": "NPISH",
    "S1M": "Rest of world (from domestic perspective)",
    "S2": "Rest of world",
}

# National accounts transaction codes used
NA_ITEMS = {
    "B1GQ": "GDP (market prices)",
    "B9": "Net lending / net borrowing",
    "B8G": "Gross saving",
    "B6G": "Gross disposable income",
    "P3": "Final consumption expenditure",
    "P5G": "Gross capital formation",
    "P6": "Exports of goods and services",
    "P7": "Imports of goods and services",
    "D1": "Compensation of employees",
    "D2_M_D3": "Taxes on production less subsidies",
    "D4": "Property income",
    "D5": "Current taxes on income",
    "D61": "Social contributions",
    "D62": "Social benefits",
    "D7": "Other current transfers",
    "OTR": "Total resources",
    "OTE": "Total expenditure",
}

# --- Chart colour palette ---
COLORS = {
    "primary": "#1B3A5C",       # navy
    "secondary": "#E8590C",     # orange
    "tertiary": "#2E8B57",      # green
    "quaternary": "#8B5CF6",    # purple
    "positive": "#16a34a",      # green (traffic light)
    "warning": "#f59e0b",       # amber
    "negative": "#dc2626",      # red
    "forecast": "#6366f1",      # indigo
    "ci_fill": "rgba(99,102,241,0.15)",  # CI band fill
    "grid": "#E5E7EB",
    "bg": "#FFFFFF",
    "text": "#1F2937",
}

# --- Thresholds for traffic-light indicators ---
THRESHOLDS = {
    "gov_balance_pc": {"green": -3.0, "amber": -5.0},  # Maastricht -3%
    "ca_pc": {"green": (-3.0, 6.0), "amber": (-6.0, 9.0)},
    "gdp_growth": {"green": 1.5, "amber": 0.0},
}

# --- Forecast parameters ---
FORECAST_ANNUAL_PERIODS = 5
FORECAST_QUARTERLY_PERIODS = 20
CONFIDENCE_LEVEL = 0.95

# --- Plotly layout defaults ---
PLOTLY_LAYOUT = dict(
    font=dict(family="Inter, system-ui, sans-serif", size=13, color=COLORS["text"]),
    plot_bgcolor=COLORS["bg"],
    paper_bgcolor=COLORS["bg"],
    xaxis=dict(gridcolor=COLORS["grid"], showgrid=True, zeroline=False),
    yaxis=dict(gridcolor=COLORS["grid"], showgrid=True, zeroline=True,
               zerolinecolor="#9CA3AF", zerolinewidth=1),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    margin=dict(l=60, r=30, t=50, b=50),
    hovermode="x unified",
)

# --- Figure descriptions (for the UI) ---
FIGURE_DESCRIPTIONS = {
    1: (
        "General Government Balance (% of GDP)",
        "The government fiscal balance as a share of GDP. Negative values indicate a "
        "deficit. The Maastricht Treaty threshold is -3%."
    ),
    2: (
        "Adjusted Fiscal Ratio and GDP",
        "The Adjusted Fiscal Ratio (AFR) is government expenditure divided by the tax "
        "share of GDP (theta). When AFR > GDP, the government is injecting more into "
        "the economy than it withdraws via taxation, i.e. running a deficit."
    ),
    3: (
        "Balance of Payments Decomposition",
        "The current account broken into goods, services, and primary/secondary income "
        "balances, all as a share of GDP."
    ),
    4: (
        "Adjusted Trade Ratio and GDP",
        "The Adjusted Trade Ratio (ATR) is total exports plus income inflows divided by "
        "the import propensity (mu). When ATR < GDP, the country has a trade deficit."
    ),
    5: (
        "Combined Fiscal-Trade Ratio",
        "The CFTR combines the fiscal and trade ratios. It shows total injections "
        "(government spending + exports + income inflows) relative to total withdrawals "
        "(taxation + imports + income outflows). CFTR > 1 implies net injection."
    ),
    6: (
        "Combined Fiscal-Trade Ratio and GDP",
        "CFTR plotted alongside GDP with ARIMA forecast. When CFTR exceeds GDP growth, "
        "the economy receives net injections."
    ),
    7: (
        "Sectoral Balances",
        "The three-sector financial balance identity: Private Balance + Government "
        "Balance + External Balance = 0. This is an accounting identity that must hold."
    ),
    8: (
        "Real Private Expenditure and Disposable Income",
        "Private expenditure and disposable income deflated by CPI. Divergence between "
        "the two indicates growing private debt (expenditure > income) or saving."
    ),
    9: (
        "Private Financial Deficit (NFC vs Household)",
        "The saving-minus-investment gap for households and non-financial corporations "
        "separately, as a share of GDP."
    ),
    10: (
        "Net Lending and Private Financial Balance",
        "Net lending to the private sector vs the private financial balance, both "
        "as a share of disposable income."
    ),
    11: (
        "Growth in M3 Money Stock",
        "Year-on-year growth of the broad money aggregate M3 for the Euro Area. "
        "M3 includes currency, deposits, money market fund shares, repos, and "
        "debt securities up to 2 years."
    ),
}
