# AlphaForge-ML-Stock-Predictor

A batch machine-learning pipeline that fetches historical stock data (default: RIVN, 2022–2024) from Yahoo Finance, engineers features (moving averages, volatility, lag features), trains Random Forest and XGBoost regressors to predict next-day close prices, and renders 2D/3D matplotlib visualizations saved to `results/`.

## Cursor Cloud specific instructions

- This is a set of one-shot Python scripts — there are no long-running services, servers, databases, or ports.
- Dependencies are listed in `results/requirements.txt` (not repo root). Install with `pip3 install -r results/requirements.txt`.
- Always run scripts from the repo root (`/workspace`). `VisualizationScript.py` saves PNGs using the relative path `results/`, so running from another directory breaks the save.
- The scripts require outbound internet access to Yahoo Finance (`yfinance`). No API keys/secrets are needed.
- For headless runs, set `MPLBACKEND=Agg` (e.g. `MPLBACKEND=Agg python3 VisualizationScript.py`). Without it, `plt.show()` emits harmless "non-interactive" warnings; the PNGs still save either way.
- Run commands:
  - `python3 Pipeline.py` — data fetch + feature engineering only.
  - `python3 StockPrediction.py` — train + print RMSE/MAPE.
  - `MPLBACKEND=Agg python3 VisualizationScript.py` — full end-to-end run; regenerates `results/2D_Actual_vs_Predicted.png` and `results/3D_Actual_vs_Predicted.png`.
- There is no lint config, no test suite, and no build step in this repo.
