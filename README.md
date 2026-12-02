# CFTC Commitments of Traders (COT) Dashboard & Situation Interpreter

Live interactive CFTC Legacy Futures-Only (`6dca-aqww`) Commitments of Traders dashboard covering 39 futures contracts across Indices, Metals, Energy, Rates, Currencies, Crypto, and Agriculture.

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/amirbaram/cot)

## Features
- **Free, official CFTC SODA API** (`publicreporting.cftc.gov/resource/6dca-aqww.json`), cached locally in Parquet and refreshable on demand.
- **Net Positioning Chart** (Large Specs, Commercials, Small Specs) with toggleable **1Y & 3Y range bands** and synchronized **Open Interest** panel.
- **"What This Situation Points Towards" Interpreter**: 3-Year COT Index gauges, flow-mechanic decomposition (Fresh Longs vs. Short Covering vs. Long Liquidation), VIX inverse-volatility handling, and Treasury basis-trade notes.
- **Extremes Radar**: Cross-market scanner ranking all 39 contracts by positioning extremity and conviction.

## Run Locally
```bash
pip install -r requirements.txt
python serve_cot.py --port 8795
```
Then open `http://127.0.0.1:8795`.
