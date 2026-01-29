"""Fetch macroeconomic data from Eurostat and ECB APIs with local caching."""

import hashlib
import io
import logging
import time
from pathlib import Path

import pandas as pd
import requests

from config import (
    CACHE_DIR,
    CACHE_TTL_SECONDS,
    ECB_API_BASE,
    ECB_M3_SERIES,
    EUROSTAT_DATASETS,
    EXCLUDED_GEO,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cache_path(name: str) -> Path:
    return CACHE_DIR / f"{name}.parquet"


def _cache_is_fresh(path: Path, ttl: int = CACHE_TTL_SECONDS) -> bool:
    if not path.exists():
        return False
    age = time.time() - path.stat().st_mtime
    return age < ttl


def _save_cache(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    logger.info("Cached %s (%d rows)", path.name, len(df))


def _load_cache(path: Path) -> pd.DataFrame:
    logger.info("Loading cache %s", path.name)
    return pd.read_parquet(path)


# ---------------------------------------------------------------------------
# Eurostat
# ---------------------------------------------------------------------------

EUROSTAT_API_BASE = "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data"


def _fetch_eurostat_sdmx(dataset_code: str) -> pd.DataFrame:
    """Fetch a Eurostat dataset via the SDMX 2.1 REST API (CSV format)."""
    url = f"{EUROSTAT_API_BASE}/{dataset_code}?format=SDMX-CSV&compressed=false"
    logger.info("Fetching Eurostat dataset %s ...", dataset_code)
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), low_memory=False)
    # Standardise column names to lower-case
    df.columns = [c.lower() for c in df.columns]
    return df


def fetch_eurostat(dataset_key: str, force: bool = False) -> pd.DataFrame:
    """Return a Eurostat dataset, using cache when available.

    Parameters
    ----------
    dataset_key : str
        A key into ``EUROSTAT_DATASETS`` (e.g. ``"nf_annual"``).
    force : bool
        If *True*, bypass the cache and re-fetch.
    """
    code = EUROSTAT_DATASETS[dataset_key]
    cache = _cache_path(f"eurostat_{code}")

    if not force and _cache_is_fresh(cache):
        return _load_cache(cache)

    df = _fetch_eurostat_sdmx(code)
    _save_cache(df, cache)
    return df


# ---------------------------------------------------------------------------
# Eurostat – national accounts helpers
# ---------------------------------------------------------------------------

def _parse_annual_na(df: pd.DataFrame) -> pd.DataFrame:
    """Parse an annual national-accounts SDMX-CSV dataframe.

    Keeps columns: geo, time (int year), na_item, sector, unit, obs_value.
    Filters to current prices, millions of national currency.
    """
    df = df.copy()
    # Rename for consistency
    rename_map = {}
    for c in df.columns:
        if c == "time_period":
            rename_map[c] = "time"
        elif c.startswith("obs_value") or c == "obs_value":
            rename_map[c] = "obs_value"
    df.rename(columns=rename_map, inplace=True)

    needed = {"geo", "time", "na_item", "sector", "unit", "obs_value"}
    # Some datasets have 'direct' in column name
    if "unit_measure" in df.columns and "unit" not in df.columns:
        df.rename(columns={"unit_measure": "unit"}, inplace=True)
    if "ref_area" in df.columns and "geo" not in df.columns:
        df.rename(columns={"ref_area": "geo"}, inplace=True)
    if "accounting_entry" in df.columns:
        # Keep only "B" (balance) when relevant; otherwise keep all
        pass  # we filter by na_item instead

    # Ensure numeric
    df["obs_value"] = pd.to_numeric(df.get("obs_value"), errors="coerce")
    df["time"] = pd.to_numeric(df.get("time"), errors="coerce")

    # Remove excluded geo
    if "geo" in df.columns:
        df = df[~df["geo"].isin(EXCLUDED_GEO)]

    return df


def _parse_quarterly_na(df: pd.DataFrame) -> pd.DataFrame:
    """Parse a quarterly national-accounts SDMX-CSV dataframe."""
    df = df.copy()
    rename_map = {}
    for c in df.columns:
        if c == "time_period":
            rename_map[c] = "time"
        elif c.startswith("obs_value") or c == "obs_value":
            rename_map[c] = "obs_value"
    if "unit_measure" in df.columns and "unit" not in df.columns:
        rename_map["unit_measure"] = "unit"
    if "ref_area" in df.columns and "geo" not in df.columns:
        rename_map["ref_area"] = "geo"
    df.rename(columns=rename_map, inplace=True)

    df["obs_value"] = pd.to_numeric(df.get("obs_value"), errors="coerce")

    # Parse quarterly time: "2020-Q1" -> period
    if "time" in df.columns:
        df["period"] = pd.PeriodIndex(
            df["time"].astype(str).str.replace(r"(\d{4})-?Q(\d)", r"\1Q\2", regex=True),
            freq="Q",
        )
        df["year"] = df["period"].apply(lambda p: p.year)
        df["quarter"] = df["period"].apply(lambda p: p.quarter)

    if "geo" in df.columns:
        df = df[~df["geo"].isin(EXCLUDED_GEO)]

    return df


def _parse_cpi_annual(df: pd.DataFrame) -> pd.DataFrame:
    """Parse annual CPI (HICP) index."""
    df = df.copy()
    rename_map = {}
    for c in df.columns:
        if c == "time_period":
            rename_map[c] = "time"
        elif c.startswith("obs_value"):
            rename_map[c] = "obs_value"
    if "ref_area" in df.columns and "geo" not in df.columns:
        rename_map["ref_area"] = "geo"
    df.rename(columns=rename_map, inplace=True)

    df["obs_value"] = pd.to_numeric(df.get("obs_value"), errors="coerce")
    df["time"] = pd.to_numeric(df.get("time"), errors="coerce")

    # Filter to "all items" HICP (CP00 or similar)
    if "coicop" in df.columns:
        df = df[df["coicop"].isin(["CP00", "TOT"])]
    # Index 2015=100 (annual average index, not rate of change)
    if "unit" in df.columns:
        df = df[df["unit"].isin(["INX_A_AVG", "I15", "I2015", "HICP2015"])]

    if "geo" in df.columns:
        df = df[~df["geo"].isin(EXCLUDED_GEO)]

    return df


def _parse_cpi_monthly(df: pd.DataFrame) -> pd.DataFrame:
    """Parse monthly CPI (HICP) index for quarterly aggregation."""
    df = df.copy()
    rename_map = {}
    for c in df.columns:
        if c == "time_period":
            rename_map[c] = "time"
        elif c.startswith("obs_value"):
            rename_map[c] = "obs_value"
    if "ref_area" in df.columns and "geo" not in df.columns:
        rename_map["ref_area"] = "geo"
    df.rename(columns=rename_map, inplace=True)

    df["obs_value"] = pd.to_numeric(df.get("obs_value"), errors="coerce")

    if "coicop" in df.columns:
        df = df[df["coicop"].isin(["CP00", "TOT"])]
    if "unit" in df.columns:
        df = df[df["unit"].isin(["I15", "I2015", "HICP2015", "INX_M"])]

    if "geo" in df.columns:
        df = df[~df["geo"].isin(EXCLUDED_GEO)]

    # Convert monthly to quarterly by averaging
    if "time" in df.columns:
        df["date"] = pd.to_datetime(df["time"], errors="coerce")
        df = df.dropna(subset=["date"])
        df["year"] = df["date"].dt.year
        df["quarter"] = df["date"].dt.quarter
        df = (
            df.groupby(["geo", "year", "quarter"], as_index=False)["obs_value"]
            .mean()
        )

    return df


# ---------------------------------------------------------------------------
# Public data-loading functions
# ---------------------------------------------------------------------------

def load_annual_na(force: bool = False) -> pd.DataFrame:
    """Load and parse annual non-financial national accounts."""
    raw = fetch_eurostat("nf_annual", force=force)
    return _parse_annual_na(raw)


def load_annual_fin(force: bool = False) -> pd.DataFrame:
    """Load and parse annual financial accounts."""
    raw = fetch_eurostat("f_annual", force=force)
    return _parse_annual_na(raw)  # same parse logic


def load_quarterly_na(force: bool = False) -> pd.DataFrame:
    """Load and parse quarterly non-financial national accounts."""
    raw = fetch_eurostat("nf_quarterly", force=force)
    return _parse_quarterly_na(raw)


def load_quarterly_fin(force: bool = False) -> pd.DataFrame:
    """Load and parse quarterly financial accounts."""
    raw = fetch_eurostat("f_quarterly", force=force)
    return _parse_quarterly_na(raw)


def load_cpi_annual(force: bool = False) -> pd.DataFrame:
    """Load annual CPI (HICP) index."""
    raw = fetch_eurostat("cpi_annual", force=force)
    return _parse_cpi_annual(raw)


def load_cpi_quarterly(force: bool = False) -> pd.DataFrame:
    """Load monthly CPI and aggregate to quarterly."""
    raw = fetch_eurostat("cpi_monthly", force=force)
    return _parse_cpi_monthly(raw)


# ---------------------------------------------------------------------------
# ECB – M3 money stock
# ---------------------------------------------------------------------------

def fetch_m3(force: bool = False) -> pd.DataFrame:
    """Fetch M3 money stock growth from ECB SDMX API.

    Returns DataFrame with columns: date, obs_value (year-on-year % growth).
    """
    cache = _cache_path("ecb_m3")
    if not force and _cache_is_fresh(cache):
        return _load_cache(cache)

    url = f"{ECB_API_BASE}/{ECB_M3_SERIES}?format=csvdata"
    logger.info("Fetching ECB M3 data ...")

    try:
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text), low_memory=False)
        df.columns = [c.lower() for c in df.columns]

        # ECB CSV has time_period and obs_value columns
        rename_map = {}
        for c in df.columns:
            if "time" in c and "period" in c:
                rename_map[c] = "time_period"
            if "obs_value" in c:
                rename_map[c] = "obs_value"
        df.rename(columns=rename_map, inplace=True)

        df["date"] = pd.to_datetime(df["time_period"], errors="coerce")
        df["obs_value"] = pd.to_numeric(df["obs_value"], errors="coerce")
        df = df[["date", "obs_value"]].dropna().sort_values("date").reset_index(drop=True)

    except Exception:
        # Fallback: try the ECB SDMX-ML generic API
        logger.warning("CSV download failed, trying SDMX-ML endpoint")
        url2 = (
            f"https://data-api.ecb.europa.eu/service/data/BSI/"
            f"M.U2.Y.V.M30.X.I.U2.2300.Z01.V?format=csvdata"
        )
        resp = requests.get(url2, timeout=60)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text), low_memory=False)
        df.columns = [c.lower() for c in df.columns]
        rename_map = {}
        for c in df.columns:
            if "time" in c and "period" in c:
                rename_map[c] = "time_period"
            if "obs_value" in c:
                rename_map[c] = "obs_value"
        df.rename(columns=rename_map, inplace=True)
        df["date"] = pd.to_datetime(df["time_period"], errors="coerce")
        df["obs_value"] = pd.to_numeric(df["obs_value"], errors="coerce")
        df = df[["date", "obs_value"]].dropna().sort_values("date").reset_index(drop=True)

    _save_cache(df, cache)
    return df


# ---------------------------------------------------------------------------
# Convenience: load everything
# ---------------------------------------------------------------------------

def load_all_data(force: bool = False) -> dict:
    """Load all datasets and return as a dict."""
    return {
        "annual_na": load_annual_na(force),
        "annual_fin": load_annual_fin(force),
        "quarterly_na": load_quarterly_na(force),
        "quarterly_fin": load_quarterly_fin(force),
        "cpi_annual": load_cpi_annual(force),
        "cpi_quarterly": load_cpi_quarterly(force),
        "m3": fetch_m3(force),
    }
