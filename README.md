# Unsustainable Processes of the EU

A macroeconomic analysis tool applying Wynne Godley's *Seven Unsustainable
Processes* framework to European Union countries.

Built with **Streamlit**, **Plotly**, and **pmdarima**. Data sourced from
**Eurostat** (national accounts) and the **ECB** (M3 money stock).

## Features

- **11 interactive charts** covering fiscal ratios, trade balances, sectoral
  balances, and monetary aggregates
- **ARIMA forecasting** with automatic model selection and 95% confidence
  intervals
- **27 EU countries + Euro Area** with annual and quarterly data
- **Country comparison** mode for side-by-side analysis
- **Data explorer** with CSV/Excel download
- **Auto-updating data** via weekly GitHub Actions workflow

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501`. On first run it fetches data from
Eurostat and ECB APIs (this may take a minute). Data is cached locally for 7
days.

## Project Structure

```
app.py                  Main Streamlit application
config.py               Constants, country mappings, thresholds
charts.py               Plotly chart generators
forecasting.py          ARIMA forecasting logic
data/
  fetcher.py            Eurostat + ECB data fetching with caching
  processor.py          Godley-framework calculations
  cache/                Cached parquet files (auto-created)
.streamlit/
  config.toml           Streamlit theme configuration
.github/workflows/
  update_data.yml       Weekly automated data refresh
```

## Framework

The analysis is based on the **sectoral balances identity**:

> Private Balance + Government Balance + External Balance = 0

Key ratios:

| Ratio | Formula | Interpretation |
|-------|---------|---------------|
| **AFR** | Gov. Expenditure / (Tax Revenue / GDP) | Fiscal stance |
| **ATR** | Exports / (Imports / GDP) | Trade position |
| **CFTR** | (Gov.Exp + Exports) / (Taxes + Imports) | Net injection |

When these ratios diverge persistently from GDP, the implied financial balances
become unsustainable.

## Data Sources

- **Eurostat**: `nasa_10_nf_tr`, `nasa_10_f_tr`, `nasq_10_nf_tr`,
  `nasq_10_f_tr`, `prc_hicp_aind`, `prc_hicp_midx`
- **ECB**: M3 money stock (`BSI.M.U2.Y.V.M30.X.I.U2.2300.Z01.V`)

## Reference

Godley, W. (1999). *Seven Unsustainable Processes: Medium-Term Prospects and
Policies for the United States and the World*. Levy Economics Institute
Strategic Analysis.

## License

MIT
