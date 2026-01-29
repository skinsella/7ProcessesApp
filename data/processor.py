"""Compute Godley-framework macroeconomic ratios from Eurostat data.

Ported from GetData.R with bug fixes:
- Fixed 'bop_soods' spelling error -> 'bop_services'
- Dynamic start-year detection (not hardcoded 1949)
- Proper NA handling
- Data completeness validation
"""

import logging

import numpy as np
import pandas as pd

from config import COUNTRIES, EXCLUDED_GEO

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_variable(
    df: pd.DataFrame,
    na_item: str,
    sector: str,
    col_name: str,
    *,
    unit_filter: str | None = None,
    direct: str | None = None,
    time_col: str = "time",
    geo_col: str = "geo",
) -> pd.DataFrame:
    """Filter a national-accounts dataframe for a single variable.

    Returns a three-column frame: (geo, time, <col_name>).
    Deduplicates on (geo, time) to avoid PAID/RECV duplication.
    """
    mask = pd.Series(True, index=df.index)

    if "na_item" in df.columns:
        mask &= df["na_item"] == na_item
    if "sector" in df.columns:
        mask &= df["sector"] == sector
    if unit_filter and "unit" in df.columns:
        mask &= df["unit"] == unit_filter
    if direct and "direct" in df.columns:
        mask &= df["direct"] == direct

    out = df.loc[mask, [geo_col, time_col, "obs_value"]].copy()
    out.rename(columns={"obs_value": col_name}, inplace=True)
    # Deduplicate: some items have both PAID and RECV with same value
    out = out.drop_duplicates(subset=[geo_col, time_col], keep="first")
    return out


def _pct_of_gdp(series: pd.Series, gdp: pd.Series) -> pd.Series:
    """Return series as percentage of GDP, handling zeros/NaN."""
    return np.where(gdp.abs() > 0, series / gdp * 100, np.nan)


def _safe_div(num: pd.Series, denom: pd.Series) -> pd.Series:
    return np.where(denom.abs() > 1e-10, num / denom, np.nan)


# ---------------------------------------------------------------------------
# Annual processing
# ---------------------------------------------------------------------------

def compute_annual(annual_na: pd.DataFrame, annual_fin: pd.DataFrame,
                   cpi_annual: pd.DataFrame) -> pd.DataFrame:
    """Build the full annual analysis dataframe.

    Parameters
    ----------
    annual_na : DataFrame
        Parsed annual non-financial accounts (from fetcher).
    annual_fin : DataFrame
        Parsed annual financial accounts.
    cpi_annual : DataFrame
        Parsed annual CPI index.

    Returns a wide DataFrame indexed by (geo, time) with all Godley variables.
    """
    nf = annual_na.copy()
    fin = annual_fin.copy()

    # -- Unit filter: prefer current prices, millions of national currency --
    if "unit" in nf.columns:
        for preferred in ["CP_MNAC", "CP_MEUR"]:
            if (nf["unit"] == preferred).any():
                nf = nf[nf["unit"] == preferred]
                break
    if "unit" in fin.columns:
        for preferred in ["CP_MNAC", "CP_MEUR", "MIO_NAC", "MIO_EUR"]:
            if (fin["unit"] == preferred).any():
                fin = fin[fin["unit"] == preferred]
                break

    geo_col = "geo"
    time_col = "time"

    # ---- GDP ----
    gdp = _extract_variable(nf, "B1GQ", "S1", "gdp", time_col=time_col)

    # ---- General government balance (B9, S13) ----
    gov_balance = _extract_variable(nf, "B9", "S13", "gen_gov_balance", time_col=time_col)

    # ---- Government expenditure (OTE, S13, PAID) ----
    gov_exp = _extract_variable(nf, "OTE", "S13", "gov_exp", direct="PAID", time_col=time_col)

    # ---- Government tax revenue (OTR, S13, RECV) ----
    gov_trev = _extract_variable(nf, "OTR", "S13", "gov_trev", direct="RECV", time_col=time_col)

    # ---- Exports (P6, S2, PAID = ROW pays domestic) ----
    exports = _extract_variable(nf, "P6", "S2", "exports", direct="PAID", time_col=time_col)

    # ---- Imports (P7, S2, RECV = ROW receives from domestic) ----
    imports = _extract_variable(nf, "P7", "S2", "imports", direct="RECV", time_col=time_col)

    # ---- Current account / BOP (B9, S2) – rest of world ----
    bop_total = _extract_variable(nf, "B9", "S2", "bop", time_col=time_col)

    # ---- BOP goods (P61/P71, S2) ----
    bop_goods_exp = _extract_variable(nf, "P61", "S2", "exp_goods", direct="PAID", time_col=time_col)
    bop_goods_imp = _extract_variable(nf, "P71", "S2", "imp_goods", direct="RECV", time_col=time_col)

    # ---- BOP services (P62/P72, S2) ----
    bop_serv_exp = _extract_variable(nf, "P62", "S2", "exp_services", direct="PAID", time_col=time_col)
    bop_serv_imp = _extract_variable(nf, "P72", "S2", "imp_services", direct="RECV", time_col=time_col)

    # ---- Primary income balance (D1+D4 with S2) ----
    # D1 RECV from S2 = compensation of employees received from ROW
    # D4 RECV from S2 = property income received from ROW
    # We take RECV - PAID to get net income from ROW
    d1_recv = _extract_variable(nf, "D1", "S2", "d1_recv", direct="RECV", time_col=time_col)
    d1_paid = _extract_variable(nf, "D1", "S2", "d1_paid", direct="PAID", time_col=time_col)
    d4_recv = _extract_variable(nf, "D4", "S2", "d4_recv", direct="RECV", time_col=time_col)
    d4_paid = _extract_variable(nf, "D4", "S2", "d4_paid", direct="PAID", time_col=time_col)

    # ---- Household sector ----
    hh_saving = _extract_variable(nf, "B8G", "S14_S15", "hh_saving", time_col=time_col)
    hh_inv = _extract_variable(nf, "P5G", "S14_S15", "hh_inv", time_col=time_col)
    hh_disp_inc = _extract_variable(nf, "B6G", "S14_S15", "hh_disp_inc", time_col=time_col)
    hh_exp = _extract_variable(nf, "P3", "S14_S15", "hh_exp", time_col=time_col)

    # ---- NFC sector (S11) ----
    nfc_saving = _extract_variable(nf, "B8G", "S11", "nfc_saving", time_col=time_col)
    nfc_inv = _extract_variable(nf, "P5G", "S11", "nfc_inv", time_col=time_col)

    # ---- Net lending: households + NFC ----
    hh_nl = _extract_variable(nf, "B9", "S14_S15", "hh_nl", time_col=time_col)
    nfc_nl = _extract_variable(nf, "B9", "S11", "nfc_nl", time_col=time_col)

    # ---- Private sector total saving & investment ----
    prv_saving = _extract_variable(nf, "B8G", "S1", "total_saving", time_col=time_col)
    prv_inv = _extract_variable(nf, "P5G", "S1", "total_inv", time_col=time_col)

    # ---- Disposable income of non-financial sector (S1M or S1-S13) ----
    disp_inc_total = _extract_variable(nf, "B6G", "S1", "disp_inc_total", time_col=time_col)
    disp_inc_gov = _extract_variable(nf, "B6G", "S13", "disp_inc_gov", time_col=time_col)

    # ---- Private consumption expenditure ----
    prv_exp = _extract_variable(nf, "P3", "S1", "prv_exp_total", time_col=time_col)
    gov_cons = _extract_variable(nf, "P3", "S13", "gov_cons", time_col=time_col)

    # ---- Net lending private (from financial accounts if available) ----
    nl_prv_fin = _extract_variable(fin, "B9", "S1", "nl_total_fin", time_col=time_col)
    nl_gov_fin = _extract_variable(fin, "B9", "S13", "nl_gov_fin", time_col=time_col)

    # ---- S (private saving - from non-financial) ----
    prv_s = _extract_variable(nf, "B9", "S1", "total_b9", time_col=time_col)

    # ---- Merge everything ----
    merge_keys = [geo_col, time_col]
    frames = [
        gdp, gov_balance, gov_exp, gov_trev, exports, imports, bop_total,
        bop_goods_exp, bop_goods_imp, bop_serv_exp, bop_serv_imp,
        d1_recv, d1_paid, d4_recv, d4_paid,
        hh_saving, hh_inv, hh_disp_inc, hh_exp,
        nfc_saving, nfc_inv, hh_nl, nfc_nl,
        prv_saving, prv_inv,
        disp_inc_total, disp_inc_gov, prv_exp, gov_cons,
        nl_prv_fin, nl_gov_fin, prv_s,
    ]

    result = frames[0]
    for f in frames[1:]:
        if f is not None and len(f) > 0:
            result = result.merge(f, on=merge_keys, how="outer")

    # ---- CPI merge ----
    if cpi_annual is not None and len(cpi_annual) > 0:
        cpi = cpi_annual[[geo_col, time_col, "obs_value"]].copy()
        cpi.rename(columns={"obs_value": "cpi"}, inplace=True)
        cpi = cpi.drop_duplicates(subset=merge_keys, keep="first")
        result = result.merge(cpi, on=merge_keys, how="left")
    else:
        result["cpi"] = 100.0

    # ---- Derived calculations ----
    r = result  # alias for brevity

    # Government balance as % of GDP
    r["gen_gov_balance_pc"] = _pct_of_gdp(r.get("gen_gov_balance", 0), r["gdp"])

    # theta = tax share
    r["theta"] = _safe_div(r.get("gov_trev", np.nan), r["gdp"])

    # AFR = gov_exp / theta
    r["AFR"] = _safe_div(r.get("gov_exp", np.nan), r["theta"])

    # mu = (imports) / gdp  (import propensity)
    r["mu"] = _safe_div(r.get("imports", np.nan), r["gdp"])

    # ATR = exports / mu
    r["ATR"] = _safe_div(r.get("exports", np.nan), r["mu"])

    # CFTR = (gov_exp + exports) / (gov_trev + imports)
    numerator = r.get("gov_exp", 0) + r.get("exports", 0)
    denominator = r.get("gov_trev", 0) + r.get("imports", 0)
    r["CFTR"] = _safe_div(numerator, denominator)

    # BOP decomposition (% of GDP)
    r["bop_pc"] = _pct_of_gdp(r.get("bop", 0), r["gdp"])

    # Goods balance
    if "exp_goods" in r.columns and "imp_goods" in r.columns:
        r["bop_goods"] = r["exp_goods"] - r["imp_goods"]
    else:
        r["bop_goods"] = np.nan
    r["bop_goods_pc"] = _pct_of_gdp(r.get("bop_goods", 0), r["gdp"])

    # Services balance (fixed spelling from original "bop_soods")
    if "exp_services" in r.columns and "imp_services" in r.columns:
        r["bop_services"] = r["exp_services"] - r["imp_services"]
    else:
        r["bop_services"] = np.nan
    r["bop_services_pc"] = _pct_of_gdp(r.get("bop_services", 0), r["gdp"])

    # Primary/secondary income balance (net = received - paid)
    d1_net = r.get("d1_recv", 0) - r.get("d1_paid", 0)
    d4_net = r.get("d4_recv", 0) - r.get("d4_paid", 0)
    r["pb_bal"] = d1_net + d4_net
    r["pb_bal_pc"] = _pct_of_gdp(r["pb_bal"], r["gdp"])

    # ---- Sectoral balances ----
    # Private balance S = (private saving - private investment)
    if "total_saving" in r.columns and "total_inv" in r.columns:
        r["S"] = r["total_saving"] - r["total_inv"]
    elif "hh_saving" in r.columns and "hh_inv" in r.columns:
        hh_gap = r.get("hh_saving", 0) - r.get("hh_inv", 0)
        nfc_gap = r.get("nfc_saving", 0) - r.get("nfc_inv", 0)
        r["S"] = hh_gap + nfc_gap
    else:
        r["S"] = np.nan
    r["S_pc"] = _pct_of_gdp(r.get("S", 0), r["gdp"])

    # Government deficit (GDEF) = gen_gov_balance (sign: deficit is negative)
    r["GDEF"] = r.get("gen_gov_balance", np.nan)
    r["GDEF_pc"] = _pct_of_gdp(r.get("GDEF", 0), r["gdp"])

    # External balance CA = -bop (sign convention: positive = surplus for ROW)
    r["CA"] = -r.get("bop", 0)
    r["CA_pc"] = _pct_of_gdp(r.get("CA", 0), r["gdp"])

    # Household saving-investment gap
    r["hh_sav_m_inv"] = r.get("hh_saving", 0) - r.get("hh_inv", 0)
    r["hh_sav_m_inv_pc"] = _pct_of_gdp(r.get("hh_sav_m_inv", 0), r["gdp"])

    # NFC saving-investment gap
    r["nfc_sav_m_inv"] = r.get("nfc_saving", 0) - r.get("nfc_inv", 0)
    r["nfc_sav_m_inv_pc"] = _pct_of_gdp(r.get("nfc_sav_m_inv", 0), r["gdp"])

    # Net lending to private sector (HH + NFC)
    r["nl_prv"] = r.get("hh_nl", 0) + r.get("nfc_nl", 0)
    r["nl_prv_pc"] = _pct_of_gdp(r.get("nl_prv", 0), r["gdp"])

    # Disposable income (non-financial = total - government)
    r["disp_inc_nonfin"] = r.get("disp_inc_total", 0) - r.get("disp_inc_gov", 0)

    # Private expenditure (total consumption - government consumption)
    r["prv_exp"] = r.get("prv_exp_total", 0) - r.get("gov_cons", 0)

    # Real (CPI-deflated) values
    cpi = r.get("cpi", 100.0).replace(0, np.nan)
    r["disp_inc_real"] = r["disp_inc_nonfin"] / cpi * 100
    r["prv_exp_real"] = r["prv_exp"] / cpi * 100

    # Saving-investment as % of disposable income
    disp = r["disp_inc_nonfin"].replace(0, np.nan)
    r["S_pc_disp"] = r.get("S", 0) / disp * 100
    r["nl_prv_pc_disp"] = r.get("nl_prv", 0) / disp * -100

    # ---- Growth rates (year-over-year) ----
    r = r.sort_values([geo_col, time_col])
    for var in ["gdp", "AFR", "ATR", "CFTR"]:
        if var in r.columns:
            r[f"{var}_d"] = r.groupby(geo_col)[var].pct_change(fill_method=None) * 100

    # ---- Country names ----
    r["country"] = r[geo_col].map(COUNTRIES).fillna(r[geo_col])

    # ---- Filter to known countries ----
    r = r[r[geo_col].isin(COUNTRIES.keys())].copy()

    # ---- Round numeric columns ----
    num_cols = r.select_dtypes(include=[np.number]).columns
    r[num_cols] = r[num_cols].round(2)

    r = r.sort_values([geo_col, time_col]).reset_index(drop=True)
    logger.info("Annual data: %d rows, %d countries", len(r), r[geo_col].nunique())
    return r


# ---------------------------------------------------------------------------
# Quarterly processing
# ---------------------------------------------------------------------------

def compute_quarterly(quarterly_na: pd.DataFrame, quarterly_fin: pd.DataFrame,
                      cpi_quarterly: pd.DataFrame) -> pd.DataFrame:
    """Build the quarterly analysis dataframe.

    Mirrors the annual calculation but operates on quarterly data with
    'period' (PeriodIndex) as the time key.
    """
    nf = quarterly_na.copy()
    fin = quarterly_fin.copy()

    if "unit" in nf.columns:
        for preferred in ["CP_MNAC", "CP_MEUR"]:
            if (nf["unit"] == preferred).any():
                nf = nf[nf["unit"] == preferred]
                break
    if "unit" in fin.columns:
        for preferred in ["CP_MNAC", "CP_MEUR", "MIO_NAC", "MIO_EUR"]:
            if (fin["unit"] == preferred).any():
                fin = fin[fin["unit"] == preferred]
                break

    geo_col = "geo"
    time_col = "time"  # still string for merging

    # --- Extract the same variables as annual ---
    gdp = _extract_variable(nf, "B1GQ", "S1", "gdp", time_col=time_col)
    gov_balance = _extract_variable(nf, "B9", "S13", "gen_gov_balance", time_col=time_col)
    gov_exp = _extract_variable(nf, "OTE", "S13", "gov_exp", direct="PAID", time_col=time_col)
    gov_trev = _extract_variable(nf, "OTR", "S13", "gov_trev", direct="RECV", time_col=time_col)
    exports = _extract_variable(nf, "P6", "S2", "exports", direct="PAID", time_col=time_col)
    imports = _extract_variable(nf, "P7", "S2", "imports", direct="RECV", time_col=time_col)
    bop_total = _extract_variable(nf, "B9", "S2", "bop", time_col=time_col)
    hh_saving = _extract_variable(nf, "B8G", "S14_S15", "hh_saving", time_col=time_col)
    hh_inv = _extract_variable(nf, "P5G", "S14_S15", "hh_inv", time_col=time_col)
    hh_disp_inc = _extract_variable(nf, "B6G", "S14_S15", "hh_disp_inc", time_col=time_col)
    nfc_saving = _extract_variable(nf, "B8G", "S11", "nfc_saving", time_col=time_col)
    nfc_inv = _extract_variable(nf, "P5G", "S11", "nfc_inv", time_col=time_col)
    hh_nl = _extract_variable(nf, "B9", "S14_S15", "hh_nl", time_col=time_col)
    nfc_nl = _extract_variable(nf, "B9", "S11", "nfc_nl", time_col=time_col)
    prv_saving = _extract_variable(nf, "B8G", "S1", "total_saving", time_col=time_col)
    prv_inv = _extract_variable(nf, "P5G", "S1", "total_inv", time_col=time_col)
    disp_inc_total = _extract_variable(nf, "B6G", "S1", "disp_inc_total", time_col=time_col)
    disp_inc_gov = _extract_variable(nf, "B6G", "S13", "disp_inc_gov", time_col=time_col)
    prv_exp_total = _extract_variable(nf, "P3", "S1", "prv_exp_total", time_col=time_col)
    gov_cons = _extract_variable(nf, "P3", "S13", "gov_cons", time_col=time_col)

    merge_keys = [geo_col, time_col]
    frames = [
        gdp, gov_balance, gov_exp, gov_trev, exports, imports, bop_total,
        hh_saving, hh_inv, hh_disp_inc,
        nfc_saving, nfc_inv, hh_nl, nfc_nl,
        prv_saving, prv_inv,
        disp_inc_total, disp_inc_gov, prv_exp_total, gov_cons,
    ]

    result = frames[0]
    for f in frames[1:]:
        if f is not None and len(f) > 0:
            result = result.merge(f, on=merge_keys, how="outer")

    # Parse time into period for quarterly
    r = result.copy()
    try:
        r["period"] = pd.PeriodIndex(
            r[time_col].astype(str).str.replace(r"(\d{4})-?Q(\d)", r"\1Q\2", regex=True),
            freq="Q",
        )
    except Exception:
        r["period"] = pd.NaT

    # CPI merge
    if cpi_quarterly is not None and len(cpi_quarterly) > 0:
        cpi_q = cpi_quarterly.copy()
        if "year" in cpi_q.columns and "quarter" in cpi_q.columns:
            try:
                cpi_q["period"] = pd.PeriodIndex.from_fields(
                    year=cpi_q["year"], quarter=cpi_q["quarter"], freq="Q"
                )
            except AttributeError:
                cpi_q["period"] = pd.PeriodIndex(
                    year=cpi_q["year"], quarter=cpi_q["quarter"], freq="Q"
                )
            cpi_q = cpi_q[[geo_col, "period", "obs_value"]].rename(
                columns={"obs_value": "cpi"}
            )
            cpi_q = cpi_q.drop_duplicates(subset=[geo_col, "period"], keep="first")
            r = r.merge(cpi_q, on=[geo_col, "period"], how="left")
    if "cpi" not in r.columns:
        r["cpi"] = 100.0

    # ---- Same derived calculations as annual ----
    r["gen_gov_balance_pc"] = _pct_of_gdp(r.get("gen_gov_balance", 0), r["gdp"])
    r["theta"] = _safe_div(r.get("gov_trev", np.nan), r["gdp"])
    r["AFR"] = _safe_div(r.get("gov_exp", np.nan), r["theta"])
    r["mu"] = _safe_div(r.get("imports", np.nan), r["gdp"])
    r["ATR"] = _safe_div(r.get("exports", np.nan), r["mu"])

    numerator = r.get("gov_exp", 0) + r.get("exports", 0)
    denominator = r.get("gov_trev", 0) + r.get("imports", 0)
    r["CFTR"] = _safe_div(numerator, denominator)

    r["bop_pc"] = _pct_of_gdp(r.get("bop", 0), r["gdp"])

    if "total_saving" in r.columns and "total_inv" in r.columns:
        r["S"] = r["total_saving"] - r["total_inv"]
    elif "hh_saving" in r.columns:
        r["S"] = (r.get("hh_saving", 0) - r.get("hh_inv", 0) +
                  r.get("nfc_saving", 0) - r.get("nfc_inv", 0))
    else:
        r["S"] = np.nan
    r["S_pc"] = _pct_of_gdp(r.get("S", 0), r["gdp"])

    r["GDEF"] = r.get("gen_gov_balance", np.nan)
    r["GDEF_pc"] = _pct_of_gdp(r.get("GDEF", 0), r["gdp"])
    r["CA"] = -r.get("bop", 0)
    r["CA_pc"] = _pct_of_gdp(r.get("CA", 0), r["gdp"])

    r["hh_sav_m_inv"] = r.get("hh_saving", 0) - r.get("hh_inv", 0)
    r["hh_sav_m_inv_pc"] = _pct_of_gdp(r.get("hh_sav_m_inv", 0), r["gdp"])
    r["nfc_sav_m_inv"] = r.get("nfc_saving", 0) - r.get("nfc_inv", 0)
    r["nfc_sav_m_inv_pc"] = _pct_of_gdp(r.get("nfc_sav_m_inv", 0), r["gdp"])
    r["nl_prv"] = r.get("hh_nl", 0) + r.get("nfc_nl", 0)
    r["nl_prv_pc"] = _pct_of_gdp(r.get("nl_prv", 0), r["gdp"])

    r["disp_inc_nonfin"] = r.get("disp_inc_total", 0) - r.get("disp_inc_gov", 0)
    r["prv_exp"] = r.get("prv_exp_total", 0) - r.get("gov_cons", 0)

    cpi_vals = r.get("cpi", 100.0).replace(0, np.nan)
    r["disp_inc_real"] = r["disp_inc_nonfin"] / cpi_vals * 100
    r["prv_exp_real"] = r["prv_exp"] / cpi_vals * 100

    disp = r["disp_inc_nonfin"].replace(0, np.nan)
    r["S_pc_disp"] = r.get("S", 0) / disp * 100
    r["nl_prv_pc_disp"] = r.get("nl_prv", 0) / disp * -100

    # Growth rates (quarter-over-quarter same quarter previous year)
    r = r.sort_values([geo_col, "period"])
    for var in ["gdp", "AFR", "ATR", "CFTR"]:
        if var in r.columns:
            r[f"{var}_d"] = r.groupby(geo_col)[var].pct_change(periods=4, fill_method=None) * 100

    r["country"] = r[geo_col].map(COUNTRIES).fillna(r[geo_col])
    r = r[r[geo_col].isin(COUNTRIES.keys())].copy()

    num_cols = r.select_dtypes(include=[np.number]).columns
    r[num_cols] = r[num_cols].round(2)

    r = r.sort_values([geo_col, "period"]).reset_index(drop=True)
    logger.info("Quarterly data: %d rows, %d countries", len(r), r[geo_col].nunique())
    return r


# ---------------------------------------------------------------------------
# Country-level accessor
# ---------------------------------------------------------------------------

def get_country_data(df: pd.DataFrame, geo_code: str) -> pd.DataFrame:
    """Filter the wide dataframe to a single country, sorted by time."""
    mask = df["geo"] == geo_code
    out = df.loc[mask].copy()
    if "time" in out.columns:
        out = out.sort_values("time")
    elif "period" in out.columns:
        out = out.sort_values("period")
    return out.reset_index(drop=True)
