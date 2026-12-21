# Do supply-chain and geopolitical shocks help forecast US inflation?

Advanced Data Analytics, HEC Lausanne, autumn 2026 — Kevin Freire

This project forecasts average US CPI inflation 1, 3, 6 and 12 months ahead from oil prices (Brent), dry-bulk shipping costs (Baltic Dry Index) and geopolitical risk (GPR), with a naive benchmark, linear and Ridge regression, k-nearest neighbours, a neural network (MLP) and a Gaussian process, evaluated out of sample on 2019–2026. A Gaussian mixture model identifies shock regimes, and an event study looks at major geopolitical shocks.

## Requirements

- Python ≥ 3.11. Developed with Python 3.14 (GitHub Codespaces) and tested from a fresh clone in the Nuvolos workspace (Python 3.12, about 5 minutes), as well as on macOS and Google Colab: all tables are identical except the MLP forecasts, which differ by less than 0.02 percentage points because the L-BFGS optimiser depends on library versions. No conclusion changes.
- `pip install -r requirements.txt`
- No GPU or other resource beyond the provided workspace.

## Data

| File | Series | Source | Licence | In repository |
|---|---|---|---|---|
| `data/raw/cpi.csv` | US CPI, seasonally adjusted (CPIAUCSL) | BLS via FRED | Public domain | Yes |
| `data/raw/brent.csv` | Brent spot price, daily (DCOILBRENTEU) | EIA via FRED | Public domain | Yes |
| `data/raw/gpr.xlsx` | Geopolitical Risk Index | Caldara & Iacoviello (2022), [matteoiacoviello.com/gpr.htm](https://www.matteoiacoviello.com/gpr.htm) | Free to use with citation | Yes |
| `data/raw/bdi.csv` | Baltic Dry Index, monthly | Baltic Exchange via Investing.com | Redistribution not permitted | **No** |

Data retrieved on 7 December 2026. FRED series are committed so that results are reproducible; set `REFRESH_FRED = True` in `01_get_data` to download the latest vintage instead.

**Obtaining the BDI (required before running the code):**
1. Go to Investing.com → Baltic Dry Index → *Historical Data*.
2. Select **Monthly**, from **01/01/2005** to **30/11/2026**, and download the CSV.
3. Save it as `data/raw/bdi.csv` (the parser in `02_clean` handles the Investing.com format).

## How to run

**All at once** (5 to 10 minutes): from the repository root, run

    python run_all.py

It executes every notebook below in order, from a fresh kernel, and saves their outputs.

**Stage by stage**: open the notebooks in `code/` in this order, each with *Restart kernel → Run all*:

| Notebook | What it does | Time |
|---|---|---|
| `01_get_data` | Checks that the raw data are present; data inventory | < 1 min |
| `02_clean` | Parsing, monthly alignment, CPI gap (Oct 2025) interpolation, transformations, ADF tests | < 1 min |
| `03_model` | Tuning and walk-forward forecasts for all models, horizons and predictor sets | ~5 min |
| `04_evaluation` | Historical-mean benchmark, RMSE by sub-period, Diebold–Mariano tests | < 1 min |
| `05_uncertainty` | Gaussian-process predictive intervals and coverage | < 1 min |
| `06_events` | Event study of geopolitical shocks | < 1 min |
| `07_regimes` | Gaussian mixture shock regimes | < 1 min |
| `08_robustness` | Alternative Brent aggregation, GPR in levels, rolling window | ~3-4 min |
| `09_figures` | All figures and LaTeX tables of the paper | < 1 min |

Shared code is in `code/helpers.py`. Random seeds are fixed (`RANDOM_STATE = 42`).

## Outputs

- `results/`: every result reported in the paper (CSV)
- `results/tables/`: the tables of the paper in LaTeX, included directly in the paper with `\input`
- `figures/`: every figure in the paper (PDF and PNG)
- `data/processed/`: intermediate data (not committed, as it contains BDI-derived series)

## Paper and presentation

- `paper.pdf`: research paper (SIAM format)
- Presentation recording: *link to be added*

## Use of AI tools

Claude (Anthropic) was used as a programming and writing assistant: it drafted code following the author's specifications, helped to fix errors, and helped to structure and write the paper. Gemini (Google) suggested the initial topic. All research decisions were made by the author, and all code was run and checked by the author. See the appendix of the paper for details.