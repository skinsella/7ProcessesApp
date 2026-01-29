"""Plotly chart generators for the 7 Processes App.

Each function returns a plotly.graph_objects.Figure.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from config import COLORS, PLOTLY_LAYOUT
from forecasting import ForecastResult, forecast_series


def _base_layout(**overrides) -> dict:
    layout = {**PLOTLY_LAYOUT}
    layout.update(overrides)
    return layout


def _time_col(df: pd.DataFrame) -> str:
    return "period" if "period" in df.columns else "time"


def _time_values(df: pd.DataFrame) -> pd.Series:
    tc = _time_col(df)
    if tc == "period":
        return df[tc].astype(str)
    return df[tc]


def _freq(df: pd.DataFrame) -> str:
    return "quarterly" if "period" in df.columns else "annual"


def _add_forecast_traces(
    fig: go.Figure,
    df: pd.DataFrame,
    col: str,
    name: str,
    color: str,
    periods: int | None = None,
    show_ci: bool = True,
) -> go.Figure:
    """Add forecast line + CI band to an existing figure."""
    tc = _time_col(df)
    freq = _freq(df)
    series = df[col].dropna()
    if len(series) < 4:
        return fig

    last_time = df[tc].dropna().iloc[-1]
    fc = forecast_series(series, periods=periods, freq=freq, last_time=last_time)
    if fc is None:
        return fig

    # Forecast index as strings
    fc_x = [str(v) for v in fc.index]

    # Connect historical to forecast
    last_hist_x = str(df[tc].iloc[-1])
    last_hist_y = float(series.iloc[-1])
    connect_x = [last_hist_x] + fc_x
    connect_vals = [last_hist_y] + list(fc.values)

    fig.add_trace(go.Scatter(
        x=connect_x, y=connect_vals,
        mode="lines",
        line=dict(color=color, width=2, dash="dash"),
        name=f"{name} (forecast)",
        showlegend=True,
    ))

    if show_ci:
        connect_lower = [last_hist_y] + list(fc.lower)
        connect_upper = [last_hist_y] + list(fc.upper)
        fig.add_trace(go.Scatter(
            x=connect_x + connect_x[::-1],
            y=connect_upper + connect_lower[::-1],
            fill="toself",
            fillcolor=COLORS["ci_fill"],
            line=dict(width=0),
            name=f"{name} 95% CI",
            showlegend=False,
            hoverinfo="skip",
        ))

    return fig


# =========================================================================
# Figure 1: General Government Balance (bar chart)
# =========================================================================

def fig_gov_balance(df: pd.DataFrame, country_name: str = "") -> go.Figure:
    x = _time_values(df)
    y = df["gen_gov_balance_pc"]

    colors = [COLORS["positive"] if v >= 0 else COLORS["negative"]
              for v in y.fillna(0)]

    fig = go.Figure(go.Bar(x=x, y=y, marker_color=colors, name="Gov Balance (% GDP)"))

    # Maastricht -3% line
    fig.add_hline(y=-3, line_dash="dot", line_color=COLORS["warning"],
                  annotation_text="-3% Maastricht", annotation_position="top left")

    fig.update_layout(
        **_base_layout(title=f"General Government Balance – {country_name}",
                       yaxis_title="% of GDP")
    )
    return fig


# =========================================================================
# Figure 2: Adjusted Fiscal Ratio and GDP with forecast
# =========================================================================

def fig_afr_gdp(df: pd.DataFrame, country_name: str = "") -> go.Figure:
    x = _time_values(df)
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=x, y=df["AFR"], mode="lines+markers",
        line=dict(color=COLORS["primary"], width=2),
        marker=dict(size=4), name="AFR",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=df["gdp"], mode="lines+markers",
        line=dict(color=COLORS["secondary"], width=2),
        marker=dict(size=4), name="GDP",
    ))

    # Forecasts
    _add_forecast_traces(fig, df, "AFR", "AFR", COLORS["primary"])
    _add_forecast_traces(fig, df, "gdp", "GDP", COLORS["secondary"])

    fig.update_layout(
        **_base_layout(title=f"Adjusted Fiscal Ratio & GDP – {country_name}",
                       yaxis_title="Millions (current prices)")
    )
    return fig


# =========================================================================
# Figure 3: Balance of Payments decomposition
# =========================================================================

def fig_bop_decomposition(df: pd.DataFrame, country_name: str = "") -> go.Figure:
    x = _time_values(df)
    fig = go.Figure()

    series_defs = [
        ("bop_pc", "Current BOP", COLORS["primary"]),
        ("bop_goods_pc", "BOP Goods", COLORS["secondary"]),
        ("bop_services_pc", "BOP Services", COLORS["tertiary"]),
        ("pb_bal_pc", "Income Balance", COLORS["quaternary"]),
    ]

    for col, name, color in series_defs:
        if col in df.columns:
            fig.add_trace(go.Scatter(
                x=x, y=df[col], mode="lines+markers",
                line=dict(color=color, width=2),
                marker=dict(size=4), name=name,
            ))

    fig.add_hline(y=0, line_dash="solid", line_color="#9CA3AF", line_width=1)

    fig.update_layout(
        **_base_layout(title=f"Balance of Payments Decomposition – {country_name}",
                       yaxis_title="% of GDP")
    )
    return fig


# =========================================================================
# Figure 4: Adjusted Trade Ratio and GDP with forecast
# =========================================================================

def fig_atr_gdp(df: pd.DataFrame, country_name: str = "") -> go.Figure:
    x = _time_values(df)
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=x, y=df.get("ATR"), mode="lines+markers",
        line=dict(color=COLORS["primary"], width=2),
        marker=dict(size=4), name="ATR",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=df["gdp"], mode="lines+markers",
        line=dict(color=COLORS["secondary"], width=2),
        marker=dict(size=4), name="GDP",
    ))

    _add_forecast_traces(fig, df, "ATR", "ATR", COLORS["primary"])
    _add_forecast_traces(fig, df, "gdp", "GDP", COLORS["secondary"])

    fig.update_layout(
        **_base_layout(title=f"Adjusted Trade Ratio & GDP – {country_name}",
                       yaxis_title="Millions (current prices)")
    )
    return fig


# =========================================================================
# Figure 5: Combined Fiscal-Trade Ratio (AFR, ATR, CFTR)
# =========================================================================

def fig_cftr(df: pd.DataFrame, country_name: str = "") -> go.Figure:
    x = _time_values(df)
    fig = go.Figure()

    for col, name, color in [
        ("AFR", "AFR", COLORS["primary"]),
        ("ATR", "ATR", COLORS["secondary"]),
        ("CFTR", "CFTR", COLORS["tertiary"]),
    ]:
        if col in df.columns:
            fig.add_trace(go.Scatter(
                x=x, y=df[col], mode="lines+markers",
                line=dict(color=color, width=2),
                marker=dict(size=4), name=name,
            ))

    fig.update_layout(
        **_base_layout(title=f"Combined Fiscal-Trade Ratio – {country_name}",
                       yaxis_title="Ratio")
    )
    return fig


# =========================================================================
# Figure 6: CFTR + GDP with forecast
# =========================================================================

def fig_cftr_gdp(df: pd.DataFrame, country_name: str = "") -> go.Figure:
    x = _time_values(df)
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=x, y=df.get("CFTR"), mode="lines+markers",
        line=dict(color=COLORS["tertiary"], width=2),
        marker=dict(size=4), name="CFTR",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=df["gdp"], mode="lines+markers",
        line=dict(color=COLORS["secondary"], width=2),
        marker=dict(size=4), name="GDP",
        yaxis="y2",
    ))

    _add_forecast_traces(fig, df, "CFTR", "CFTR", COLORS["tertiary"])

    fig.update_layout(
        **_base_layout(
            title=f"CFTR & GDP – {country_name}",
            yaxis_title="CFTR Ratio",
            yaxis2=dict(
                title="GDP (Millions)", overlaying="y", side="right",
                gridcolor=COLORS["grid"], showgrid=False,
            ),
        )
    )
    return fig


# =========================================================================
# Figure 7: Sectoral Balances
# =========================================================================

def fig_sectoral_balances(df: pd.DataFrame, country_name: str = "") -> go.Figure:
    x = _time_values(df)
    fig = go.Figure()

    for col, name, color in [
        ("S_pc", "Private Balance", COLORS["primary"]),
        ("GDEF_pc", "Government Balance", COLORS["secondary"]),
        ("CA_pc", "External Balance", COLORS["tertiary"]),
    ]:
        if col in df.columns:
            fig.add_trace(go.Scatter(
                x=x, y=df[col], mode="lines+markers",
                line=dict(color=color, width=2),
                marker=dict(size=4), name=name,
            ))

    _add_forecast_traces(fig, df, "S_pc", "Private", COLORS["primary"])
    _add_forecast_traces(fig, df, "GDEF_pc", "Government", COLORS["secondary"])
    _add_forecast_traces(fig, df, "CA_pc", "External", COLORS["tertiary"])

    fig.add_hline(y=0, line_dash="solid", line_color="#9CA3AF", line_width=1)

    fig.update_layout(
        **_base_layout(title=f"Sectoral Balances – {country_name}",
                       yaxis_title="% of GDP")
    )
    return fig


# =========================================================================
# Figure 8: Real Private Expenditure and Disposable Income
# =========================================================================

def fig_expenditure_income(df: pd.DataFrame, country_name: str = "") -> go.Figure:
    x = _time_values(df)
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=x, y=df.get("prv_exp_real"), mode="lines+markers",
        line=dict(color=COLORS["primary"], width=2),
        marker=dict(size=4), name="Real Private Expenditure",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=df.get("disp_inc_real"), mode="lines+markers",
        line=dict(color=COLORS["secondary"], width=2),
        marker=dict(size=4), name="Real Disposable Income",
    ))

    _add_forecast_traces(fig, df, "prv_exp_real", "Expenditure", COLORS["primary"])
    _add_forecast_traces(fig, df, "disp_inc_real", "Income", COLORS["secondary"])

    fig.update_layout(
        **_base_layout(title=f"Real Private Expenditure & Disposable Income – {country_name}",
                       yaxis_title="Index (CPI-deflated)")
    )
    return fig


# =========================================================================
# Figure 9: Private Financial Deficit (NFC vs Household)
# =========================================================================

def fig_private_deficit(df: pd.DataFrame, country_name: str = "") -> go.Figure:
    x = _time_values(df)
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=x, y=df.get("hh_sav_m_inv_pc"), mode="lines+markers",
        line=dict(color=COLORS["primary"], width=2),
        marker=dict(size=4), name="Household (S-I)",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=df.get("nfc_sav_m_inv_pc"), mode="lines+markers",
        line=dict(color=COLORS["secondary"], width=2),
        marker=dict(size=4), name="NFC (S-I)",
    ))

    fig.add_hline(y=0, line_dash="solid", line_color="#9CA3AF", line_width=1)

    fig.update_layout(
        **_base_layout(title=f"Private Financial Deficit – {country_name}",
                       yaxis_title="% of GDP")
    )
    return fig


# =========================================================================
# Figure 10: Net Lending and Private Financial Balance
# =========================================================================

def fig_net_lending(df: pd.DataFrame, country_name: str = "") -> go.Figure:
    x = _time_values(df)
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=x, y=df.get("nl_prv_pc_disp"), mode="lines+markers",
        line=dict(color=COLORS["primary"], width=2),
        marker=dict(size=4), name="Net Lending (% Disp. Inc.)",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=df.get("S_pc_disp"), mode="lines+markers",
        line=dict(color=COLORS["secondary"], width=2),
        marker=dict(size=4), name="Private Balance (% Disp. Inc.)",
    ))

    fig.add_hline(y=0, line_dash="solid", line_color="#9CA3AF", line_width=1)

    fig.update_layout(
        **_base_layout(title=f"Net Lending & Private Balance – {country_name}",
                       yaxis_title="% of Disposable Income")
    )
    return fig


# =========================================================================
# Figure 11: M3 Money Stock Growth
# =========================================================================

def fig_m3(m3_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    x = m3_df["date"]
    y = m3_df["obs_value"]

    fig.add_trace(go.Scatter(
        x=x, y=y,
        mode="lines",
        fill="tozeroy",
        fillcolor="rgba(27,58,92,0.15)",
        line=dict(color=COLORS["primary"], width=2),
        name="M3 YoY Growth",
    ))

    fig.add_hline(y=0, line_dash="solid", line_color="#9CA3AF", line_width=1)

    # ECB reference value (4.5% until 2003, no longer official but useful context)
    fig.add_hline(y=4.5, line_dash="dot", line_color=COLORS["warning"],
                  annotation_text="4.5% reference", annotation_position="top left")

    fig.update_layout(
        **_base_layout(title="Growth in M3 Money Stock – Euro Area",
                       yaxis_title="Year-on-Year % Change",
                       xaxis_title="")
    )
    return fig


# =========================================================================
# Comparison chart (two countries)
# =========================================================================

def fig_comparison(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    col: str,
    label: str,
    name1: str,
    name2: str,
) -> go.Figure:
    """Side-by-side line comparison of a single variable for two countries."""
    fig = go.Figure()

    x1 = _time_values(df1)
    x2 = _time_values(df2)

    fig.add_trace(go.Scatter(
        x=x1, y=df1.get(col), mode="lines+markers",
        line=dict(color=COLORS["primary"], width=2),
        marker=dict(size=4), name=name1,
    ))
    fig.add_trace(go.Scatter(
        x=x2, y=df2.get(col), mode="lines+markers",
        line=dict(color=COLORS["secondary"], width=2),
        marker=dict(size=4), name=name2,
    ))

    fig.update_layout(
        **_base_layout(title=f"{label} – {name1} vs {name2}", yaxis_title=label)
    )
    return fig


# =========================================================================
# Growth-rate comparison chart (for figures 2, 4, 6 secondary plots)
# =========================================================================

def fig_growth_comparison(
    df: pd.DataFrame,
    col: str,
    col_label: str,
    country_name: str = "",
) -> go.Figure:
    """Plot year-over-year growth of a ratio vs GDP growth."""
    x = _time_values(df)
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=x, y=df.get(f"{col}_d"), mode="lines+markers",
        line=dict(color=COLORS["primary"], width=2),
        marker=dict(size=4), name=f"{col_label} Growth (%)",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=df.get("gdp_d"), mode="lines+markers",
        line=dict(color=COLORS["secondary"], width=2),
        marker=dict(size=4), name="GDP Growth (%)",
    ))

    fig.add_hline(y=0, line_dash="solid", line_color="#9CA3AF", line_width=1)

    fig.update_layout(
        **_base_layout(
            title=f"{col_label} vs GDP Growth Rates – {country_name}",
            yaxis_title="Year-over-Year % Change",
        )
    )
    return fig
