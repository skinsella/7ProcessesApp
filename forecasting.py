"""ARIMA forecasting for macroeconomic time series.

Uses pmdarima auto_arima with fallback to simple linear trend.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import CONFIDENCE_LEVEL, FORECAST_ANNUAL_PERIODS, FORECAST_QUARTERLY_PERIODS

logger = logging.getLogger(__name__)


@dataclass
class ForecastResult:
    """Container for forecast output."""
    values: np.ndarray          # point forecasts
    lower: np.ndarray           # lower confidence bound
    upper: np.ndarray           # upper confidence bound
    index: pd.Index | list      # time index for forecast horizon
    model_summary: str = ""     # short model description


def _build_forecast_index(last_time, periods: int, freq: str) -> pd.Index | list:
    """Create an index for the forecast horizon."""
    if freq == "quarterly" and isinstance(last_time, pd.Period):
        return pd.period_range(start=last_time + 1, periods=periods, freq="Q")
    elif freq == "annual":
        try:
            start = int(last_time) + 1
            return list(range(start, start + periods))
        except (ValueError, TypeError):
            return list(range(periods))
    else:
        try:
            start = int(last_time) + 1
            return list(range(start, start + periods))
        except (ValueError, TypeError):
            return list(range(periods))


def _linear_fallback(series: np.ndarray, periods: int) -> tuple:
    """Simple linear-trend fallback when ARIMA fails."""
    n = len(series)
    x = np.arange(n)
    mask = np.isfinite(series)
    if mask.sum() < 2:
        flat = series[mask][-1] if mask.any() else 0.0
        vals = np.full(periods, flat)
        return vals, vals - 2 * np.nanstd(series), vals + 2 * np.nanstd(series)

    coeffs = np.polyfit(x[mask], series[mask], 1)
    x_future = np.arange(n, n + periods)
    vals = np.polyval(coeffs, x_future)

    # Approximate CI from residual standard error
    fitted = np.polyval(coeffs, x[mask])
    resid_std = np.std(series[mask] - fitted)
    margin = 1.96 * resid_std * np.sqrt(1 + 1 / mask.sum() +
                                         (x_future - x[mask].mean()) ** 2 /
                                         np.sum((x[mask] - x[mask].mean()) ** 2))
    return vals, vals - margin, vals + margin


def forecast_series(
    series: pd.Series,
    periods: int | None = None,
    freq: str = "annual",
    last_time=None,
) -> ForecastResult | None:
    """Produce an ARIMA forecast for a numeric series.

    Parameters
    ----------
    series : pd.Series
        The historical time series (numeric values, may contain NaN).
    periods : int, optional
        Number of periods to forecast. Defaults based on ``freq``.
    freq : str
        ``"annual"`` or ``"quarterly"``.
    last_time : optional
        The last time value (year or Period) for building the forecast index.

    Returns
    -------
    ForecastResult or None if the series is too short.
    """
    if periods is None:
        periods = (
            FORECAST_QUARTERLY_PERIODS if freq == "quarterly"
            else FORECAST_ANNUAL_PERIODS
        )

    clean = series.dropna().values.astype(float)
    if len(clean) < 4:
        logger.warning("Series too short (%d obs) for forecasting", len(clean))
        return None

    # Determine last_time
    if last_time is None:
        if hasattr(series.index, "max"):
            last_time = series.index.max()
        else:
            last_time = len(clean) - 1

    forecast_idx = _build_forecast_index(last_time, periods, freq)

    # Try ARIMA first
    try:
        from pmdarima import auto_arima

        model = auto_arima(
            clean,
            seasonal=False,
            suppress_warnings=True,
            error_action="ignore",
            max_order=5,
            stepwise=True,
        )
        fc, ci = model.predict(n_periods=periods, return_conf_int=True,
                               alpha=1 - CONFIDENCE_LEVEL)
        summary = str(model.order)
        return ForecastResult(
            values=fc,
            lower=ci[:, 0],
            upper=ci[:, 1],
            index=forecast_idx,
            model_summary=f"ARIMA{summary}",
        )
    except Exception as exc:
        logger.warning("auto_arima failed: %s. Falling back to linear trend.", exc)

    # Fallback
    vals, lower, upper = _linear_fallback(clean, periods)
    return ForecastResult(
        values=vals,
        lower=lower,
        upper=upper,
        index=forecast_idx,
        model_summary="Linear trend (fallback)",
    )
