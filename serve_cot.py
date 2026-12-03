#!/usr/bin/env python3
"""serve_cot.py — Local CFTC Commitments of Traders (COT) Dashboard & Situation Interpreter (Port 8795).

Features:
- Free, official CFTC Legacy Futures-Only (6dca-aqww) data cached locally in Parquet.
- Grouped Net Positioning bar chart (Large Specs, Commercials, Small Specs) with 1Y/3Y range envelopes.
- Synchronized Open Interest bar panel with interactive hover crosshair & tooltips.
- Asset-class-aware "What This Points Towards" interpretation engine (Commercials vs. Large Specs,
  3Y COT Index extremes, flow mechanics: fresh buying vs. short covering, VIX inverse-vol handling).
- All-Markets Extremes Radar to spot crowded or washed-out futures across Indices, Metals, Energy,
  Rates, Currencies, Crypto, and Agriculture.

Run: .venv/bin/python serve_cot.py --port 8795
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
from flask import Flask, jsonify, render_template_string, request
from flask.json.provider import DefaultJSONProvider

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import breadth_engine as be
import cot_engine as ce

PORT = int(os.environ.get("PORT", 8795))

app = Flask(__name__)


class SafeJSONProvider(DefaultJSONProvider):
    """Sanitizes NaN and Infinity to None (null) for RFC 8259 compliance."""
    def dumps(self, obj, **kwargs):
        def sanitize(o):
            if isinstance(o, float):
                return None if (math.isnan(o) or math.isinf(o)) else o
            elif isinstance(o, dict):
                return {k: sanitize(v) for k, v in o.items()}
            elif isinstance(o, list):
                return [sanitize(v) for v in o]
            elif isinstance(o, (np.floating, np.integer, np.bool_)):
                return o.item()
            return o
        return super().dumps(sanitize(obj), **kwargs)


app.json = SafeJSONProvider(app)


@app.after_request
def add_no_cache_headers(resp):
    if request.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@app.route("/api/contracts")
def api_contracts():
    return jsonify({"contracts": ce.CONTRACTS})


@app.route("/api/cot")
def api_cot():
    symbol = request.args.get("symbol", "ES").upper().strip()
    try:
        years = int(request.args.get("years", "1"))
    except ValueError:
        years = 1
    years = max(1, min(5, years))
    try:
        payload = ce.get_contract_payload(symbol=symbol, years=years)
        return jsonify(payload)
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:
        return jsonify({"error": f"Failed to load COT data: {exc}"}), 500


@app.route("/api/radar")
def api_radar():
    try:
        rows = ce.get_market_radar()
        latest_date = rows[0]["report_date"] if rows else None
        return jsonify({"latest_date": latest_date, "count": len(rows), "markets": rows})
    except Exception as exc:
        return jsonify({"error": f"Failed to compute COT radar: {exc}"}), 500


@app.route("/api/breadth")
def api_breadth():
    try:
        return jsonify(be.load_breadth_data(force_recompute=False))
    except Exception as exc:
        return jsonify({"error": f"Failed to load breadth data: {exc}"}), 500


@app.route("/api/breadth/recompute", methods=["POST"])
def api_breadth_recompute():
    try:
        return jsonify(be.load_breadth_data(force_recompute=True))
    except Exception as exc:
        return jsonify({"error": f"Failed to recompute breadth: {exc}"}), 500


@app.route("/api/refresh", methods=["POST"])
@app.route("/api/reload", methods=["POST", "GET"])
def api_refresh():
    try:
        df = ce.load_cot_data(force_refresh=True)
        tff = ce.load_tff_data(force_refresh=True)
        latest_date = str(df["report_date"].max()) if not df.empty else None
        return jsonify({
            "ok": True,
            "status": "reloaded",
            "rows": len(df),
            "tff_rows": len(tff),
            "latest_date": latest_date,
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok", "service": "serve_cot", "port": PORT})


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>COT Data &amp; Positioning Interpreter | EPs Studio</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
:root {
  --bg: #0b0e14;
  --panel: #11151e;
  --panel-2: #161b26;
  --hover: #1d2433;
  --border: #202838;
  --border-bright: #2e3a52;
  --text: #f1f5f9;
  --muted: #94a3b8;
  --dim: #64748b;
  --amber: #f59e0b;
  --amber-soft: rgba(245, 158, 11, 0.14);
  --blue: #60a5fa;
  --coral: #f87171;
  --gold: #eab308;
  --green: #10b981;
  --green-soft: rgba(16, 185, 129, 0.14);
  --red: #ef4444;
  --red-soft: rgba(239, 68, 68, 0.14);
  --oi-bar: #365242;
  --oi-bar-hi: #4ade80;
}

* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  background: var(--bg);
  color: var(--text);
  height: 100vh;
  display: flex;
  flex-direction: column;
  overflow: hidden;
  font-size: 13px;
}

/* Header */
header {
  height: 52px;
  background: var(--panel);
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 18px;
  gap: 14px;
  flex-shrink: 0;
  z-index: 30;
}
.hdr-left { display: flex; align-items: center; gap: 14px; }
.brand {
  display: flex; align-items: center; gap: 8px;
  font-weight: 700; font-size: 14px; letter-spacing: -0.01em;
}
.live-dot {
  width: 7px; height: 7px; border-radius: 50%;
  background: var(--amber);
  box-shadow: 0 0 8px var(--amber);
}
.port-pill {
  font-family: 'JetBrains Mono', monospace;
  font-size: 10px; font-weight: 600;
  padding: 2px 7px; border-radius: 4px;
  background: var(--panel-2); border: 1px solid var(--border);
  color: var(--muted);
}
.date-pill {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px; color: var(--muted);
}

.view-tabs {
  display: flex; gap: 4px; background: var(--bg);
  padding: 3px; border-radius: 7px; border: 1px solid var(--border);
}
.view-tab {
  background: transparent; border: none; color: var(--muted);
  padding: 5px 12px; border-radius: 5px; cursor: pointer;
  font-size: 12px; font-weight: 600; transition: 0.15s;
}
.view-tab.active { background: var(--panel-2); color: var(--text); }
.view-tab:hover:not(.active) { color: var(--text); }

.hdr-right { display: flex; align-items: center; gap: 10px; }

/* Custom Market Dropdown */
.market-picker { position: relative; }
.market-btn {
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
  min-width: 220px; height: 32px; padding: 0 12px;
  background: var(--panel-2); border: 1px solid var(--border-bright);
  border-radius: 7px; color: var(--text); font-size: 12.5px; font-weight: 600;
  cursor: pointer; transition: border-color 0.15s;
}
.market-btn:hover { border-color: var(--amber); }
.market-menu {
  position: absolute; top: 38px; right: 0; width: 290px;
  max-height: 460px; overflow-y: auto;
  background: #141821; border: 1px solid var(--border-bright);
  border-radius: 10px; box-shadow: 0 18px 42px rgba(0,0,0,0.65);
  display: none; z-index: 100;
}
.market-menu.open { display: block; }
.market-search-wrap {
  position: sticky; top: 0; background: #141821;
  padding: 10px; border-bottom: 1px solid var(--border);
}
.market-search {
  width: 100%; height: 32px; padding: 0 10px;
  background: var(--bg); border: 1px solid var(--border);
  border-radius: 6px; color: var(--text); font-size: 12px; outline: none;
}
.market-search:focus { border-color: var(--amber); }
.market-group-lbl {
  font-size: 10px; font-weight: 700; letter-spacing: 0.08em;
  color: var(--dim); padding: 10px 14px 4px;
}
.market-item {
  display: flex; align-items: center; justify-content: space-between;
  padding: 7px 14px; cursor: pointer; font-size: 12.5px; color: #cbd5e1;
}
.market-item:hover { background: var(--hover); color: var(--text); }
.market-item.active {
  background: rgba(245, 158, 11, 0.15);
  color: #fbbf24; font-weight: 600;
}
.market-item .sym {
  font-family: 'JetBrains Mono', monospace; font-size: 11px; color: var(--dim);
}
.market-item.active .sym { color: #fbbf24; }

/* Timeframe pills */
.tf-group {
  display: flex; background: var(--bg); border: 1px solid var(--border);
  border-radius: 7px; padding: 2px; gap: 2px;
}
.tf-btn {
  border: none; background: transparent; color: var(--muted);
  font-family: 'JetBrains Mono', monospace; font-size: 11.5px; font-weight: 600;
  padding: 5px 9px; border-radius: 5px; cursor: pointer;
}
.tf-btn.active { background: var(--amber); color: #0b0e14; }
.tf-btn:hover:not(.active) { color: var(--text); }

.refresh-btn {
  height: 32px; padding: 0 11px; border-radius: 7px;
  background: var(--panel-2); border: 1px solid var(--border);
  color: var(--muted); font-size: 12px; font-weight: 600; cursor: pointer;
}
.refresh-btn:hover { border-color: var(--border-bright); color: var(--text); }
.refresh-btn:disabled { opacity: 0.5; cursor: wait; }

/* Main Layout */
main {
  flex: 1; min-height: 0; display: flex; overflow: hidden; padding: 14px 16px; gap: 14px;
}
.view-pane { width: 100%; height: 100%; min-height: 0; display: none; gap: 14px; }
.view-pane.active { display: flex; }

/* Charts Column */
.charts-col {
  flex: 1 1 66%; min-width: 0;
  display: flex; flex-direction: column; gap: 12px;
}
.card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  display: flex; flex-direction: column;
  overflow: hidden;
}
.chart-main-card { flex: 1 1 70%; min-height: 280px; }
.chart-oi-card { flex: 0 0 28%; min-height: 155px; }

.card-hdr {
  padding: 12px 16px 8px;
  display: flex; align-items: flex-start; justify-content: space-between;
  gap: 12px; flex-wrap: wrap;
}
.eyebrow {
  font-family: 'JetBrains Mono', monospace;
  font-size: 10px; letter-spacing: 0.08em; color: var(--dim);
  text-transform: uppercase;
}
.chart-title {
  font-size: 16px; font-weight: 700; margin-top: 2px;
  display: flex; align-items: baseline; gap: 8px;
}
.chart-sub { font-size: 12.5px; font-weight: 500; color: var(--muted); }

.legend-bar {
  padding: 0 16px 8px;
  display: flex; align-items: center; justify-content: space-between;
  gap: 12px; flex-wrap: wrap;
}
.legend-items { display: flex; align-items: center; gap: 16px; flex-wrap: wrap; }
.leg-pill {
  display: flex; align-items: center; gap: 6px;
  font-family: 'JetBrains Mono', monospace; font-size: 11.5px;
  color: #cbd5e1; cursor: pointer; user-select: none;
}
.leg-pill.off { opacity: 0.35; }
.leg-swatch { width: 10px; height: 3px; border-radius: 2px; }
.range-toggles {
  display: flex; align-items: center; gap: 12px;
  font-size: 11.5px; color: var(--muted);
}
.range-toggles label {
  display: flex; align-items: center; gap: 5px; cursor: pointer;
}
.range-toggles input { accent-color: var(--amber); cursor: pointer; }

.canvas-wrap {
  position: relative; flex: 1; min-height: 0; width: 100%;
  padding: 0 10px 8px;
}
canvas { display: block; width: 100%; height: 100%; }

/* Tooltip */
#cotTooltip {
  position: fixed; pointer-events: none; z-index: 200;
  background: rgba(15, 19, 28, 0.96);
  border: 1px solid var(--border-bright);
  border-radius: 8px; padding: 10px 12px;
  box-shadow: 0 12px 28px rgba(0,0,0,0.6);
  font-family: 'JetBrains Mono', monospace; font-size: 11.5px;
  min-width: 220px; display: none;
}
.tt-date { font-weight: 700; color: var(--text); margin-bottom: 6px; border-bottom: 1px solid var(--border); padding-bottom: 4px; }
.tt-row { display: flex; justify-content: space-between; gap: 14px; margin: 3px 0; }

/* Interpretation Column */
.interp-col {
  flex: 0 0 385px; max-width: 420px; min-width: 320px;
  min-height: 0; height: 100%;
  display: flex; flex-direction: column; gap: 12px;
  overflow-y: auto; padding-right: 4px; padding-bottom: 16px;
}
.interp-col > .card {
  flex-shrink: 0;
  overflow: visible;
}
.interp-col::-webkit-scrollbar { width: 6px; }
.interp-col::-webkit-scrollbar-thumb { background: var(--border-bright); border-radius: 3px; }

.verdict-card { padding: 15px 16px; }
.verdict-top {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  margin-bottom: 8px;
}
.bias-badge {
  font-family: 'JetBrains Mono', monospace;
  font-size: 10.5px; font-weight: 700; letter-spacing: 0.05em;
  padding: 3px 8px; border-radius: 5px; text-transform: uppercase;
}
.bias-bullish { background: var(--green-soft); color: #34d399; border: 1px solid rgba(16,185,129,0.35); }
.bias-bearish { background: var(--red-soft); color: #f87171; border: 1px solid rgba(239,68,68,0.35); }
.bias-caution { background: var(--amber-soft); color: #fbbf24; border: 1px solid rgba(245,158,11,0.35); }
.bias-neutral { background: rgba(148,163,184,0.12); color: #cbd5e1; border: 1px solid rgba(148,163,184,0.25); }

.conv-pill {
  font-family: 'JetBrains Mono', monospace; font-size: 11px; color: var(--muted);
}
.verdict-title {
  font-size: 14.5px; font-weight: 700; line-height: 1.3; margin-bottom: 8px;
}
.verdict-summary {
  font-size: 12.5px; line-height: 1.55; color: #cbd5e1;
}
.watch-box {
  margin-top: 11px; padding: 9px 11px; border-radius: 7px;
  background: var(--panel-2); border-left: 3px solid var(--amber);
  font-size: 12px; line-height: 1.48; color: #e2e8f0;
}
.watch-box strong { color: #fbbf24; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; display: block; margin-bottom: 2px; }

/* Gauges Card */
.gauges-card { padding: 14px 16px; }
.section-lbl {
  font-family: 'JetBrains Mono', monospace; font-size: 10.5px;
  text-transform: uppercase; letter-spacing: 0.07em; color: var(--dim);
  margin-bottom: 10px; font-weight: 700;
}
.gauge-row { margin-bottom: 11px; }
.gauge-row:last-child { margin-bottom: 0; }
.gauge-hdr {
  display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 4px;
}
.gauge-track {
  position: relative; height: 8px; border-radius: 4px;
  background: linear-gradient(90deg, rgba(239,68,68,0.22) 0%, rgba(239,68,68,0.22) 20%, #1c2433 20%, #1c2433 80%, rgba(16,185,129,0.22) 80%, rgba(16,185,129,0.22) 100%);
  border: 1px solid var(--border);
}
.gauge-fill {
  position: absolute; top: -2px; width: 10px; height: 10px; border-radius: 50%;
  transform: translateX(-50%); box-shadow: 0 0 8px rgba(0,0,0,0.6);
}

/* Drivers Card */
.drivers-card { padding: 14px 16px; }
.driver-item {
  padding: 9px 0; border-bottom: 1px solid var(--border);
}
.driver-item:last-child { border-bottom: none; padding-bottom: 0; }
.driver-item:first-of-type { padding-top: 2px; }
.driver-top {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  margin-bottom: 4px;
}
.driver-title { font-weight: 600; font-size: 12.2px; color: var(--text); }
.driver-tag {
  font-family: 'JetBrains Mono', monospace; font-size: 10.5px; font-weight: 600;
  padding: 2px 6px; border-radius: 4px;
}
.driver-detail { font-size: 11.8px; line-height: 1.48; color: var(--muted); }

/* Radar View */
.radar-wrap {
  flex: 1; display: flex; flex-direction: column; gap: 12px; min-width: 0;
}
.radar-toolbar {
  display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
}
.filter-pills { display: flex; gap: 6px; flex-wrap: wrap; }
.f-pill {
  padding: 5px 10px; border-radius: 6px; font-size: 11.5px; font-weight: 600;
  background: var(--panel); border: 1px solid var(--border); color: var(--muted);
  cursor: pointer;
}
.f-pill.active { background: var(--amber); color: #0b0e14; border-color: var(--amber); }

.radar-table-card { flex: 1; overflow: auto; }
table.radar-tbl {
  width: 100%; border-collapse: collapse; font-size: 12.5px;
}
table.radar-tbl th {
  position: sticky; top: 0; background: var(--panel-2);
  text-align: left; padding: 10px 12px; font-size: 11px;
  font-family: 'JetBrains Mono', monospace; color: var(--muted);
  border-bottom: 1px solid var(--border); z-index: 2;
}
table.radar-tbl td {
  padding: 10px 12px; border-bottom: 1px solid var(--border);
  vertical-align: middle;
}
table.radar-tbl tr { cursor: pointer; transition: background 0.12s; }
table.radar-tbl tbody tr:hover { background: var(--hover); }
.mono { font-family: 'JetBrains Mono', monospace; }
.num-pos { color: #34d399; }
.num-neg { color: #f87171; }

/* Market Breadth View */
.breadth-wrap {
  flex: 1; display: flex; flex-direction: column; gap: 10px; min-width: 0; min-height: 0;
}
.breadth-banner {
  padding: 12px 16px; display: flex; flex-direction: column; gap: 10px; flex-shrink: 0;
}
.breadth-banner-top {
  display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
}
.breadth-evo-grid {
  display: grid; grid-template-columns: repeat(4, minmax(150px, 1fr)); gap: 8px;
}
.evo-pill {
  background: var(--panel-2); border: 1px solid var(--border);
  border-radius: 7px; padding: 7px 10px;
}
.evo-lbl { font-size: 10.5px; color: var(--dim); text-transform: uppercase; letter-spacing: 0.05em; }
.evo-val { font-family: 'JetBrains Mono', monospace; font-size: 13.5px; font-weight: 700; margin-top: 2px; }
.evo-delta { font-family: 'JetBrains Mono', monospace; font-size: 10.5px; color: var(--muted); margin-top: 2px; }

.breadth-bars-row {
  display: flex; align-items: center; justify-content: center; gap: 28px; flex-wrap: wrap;
  padding: 6px 14px; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; flex-shrink: 0;
  font-family: 'JetBrains Mono', monospace; font-size: 11px;
}
.split-bar-item { display: flex; align-items: center; gap: 8px; }
.split-bar-track {
  width: 130px; height: 7px; border-radius: 4px; overflow: hidden; display: flex; background: #1c2433;
}

.breadth-table-card { flex: 1; min-height: 0; overflow: auto; }
table.breadth-tbl {
  width: 100%; border-collapse: collapse; font-family: 'JetBrains Mono', monospace; font-size: 11.5px;
  text-align: center;
}
table.breadth-tbl thead th {
  position: sticky; top: 0; z-index: 3; padding: 6px 6px; font-size: 10.5px; font-weight: 700;
  border-right: 1px solid rgba(0,0,0,0.25); border-bottom: 1px solid var(--border);
}
table.breadth-tbl thead tr.grp-row th { top: 0; padding: 5px 6px; font-size: 11px; }
table.breadth-tbl thead tr.sub-row th { top: 26px; font-size: 10px; line-height: 1.25; }
.bh-yellow { background: #eab308; color: #0b0e14; }
.bh-green  { background: #22c55e; color: #0b0e14; }
.bh-purple { background: #a855f7; color: #ffffff; }
.bh-blue   { background: #3b82f6; color: #ffffff; }

table.breadth-tbl td {
  padding: 6px 6px; border-bottom: 1px solid rgba(32, 40, 56, 0.75);
  border-right: 1px solid rgba(32, 40, 56, 0.35); white-space: nowrap;
}
table.breadth-tbl tbody tr:hover td { filter: brightness(1.16); }
.c-g3 { background: rgba(22, 163, 74, 0.85); color: #ffffff; font-weight: 700; }
.c-g2 { background: rgba(21, 128, 61, 0.55); color: #dcfce7; font-weight: 600; }
.c-g1 { background: rgba(21, 128, 61, 0.28); color: #bbf7d0; }
.c-r3 { background: rgba(220, 38, 38, 0.85); color: #ffffff; font-weight: 700; }
.c-r2 { background: rgba(185, 28, 28, 0.55); color: #fee2e2; font-weight: 600; }
.c-r1 { background: rgba(153, 27, 27, 0.30); color: #fecaca; }

@media (max-width: 1050px) {
  body { height: auto; overflow: auto; }
  .view-pane.active { flex-direction: column; }
  .interp-col { flex: none; max-width: none; width: 100%; }
  .chart-main-card { min-height: 340px; }
  .chart-oi-card { min-height: 170px; }
}
</style>
</head>
<body>
<header>
  <div class="hdr-left">
    <div class="brand">
      <span class="live-dot"></span>
      <span>COT Data</span>
      <span class="port-pill">CFTC LEGACY · TFF</span>
    </div>
    <div class="view-tabs">
      <button class="view-tab active" data-view="chart">Chart &amp; Situation</button>
      <button class="view-tab" data-view="radar">Extremes Radar</button>
      <button class="view-tab" data-view="breadth">Market Breadth</button>
    </div>
    <span class="date-pill" id="latestDatePill">Loading CFTC data…</span>
  </div>

  <div class="hdr-right">
    <div class="market-picker" id="marketPicker">
      <button class="market-btn" id="marketBtn">
        <span id="marketBtnLabel">S&amp;P 500 E-Mini (ES)</span>
        <span style="color:var(--muted)">▾</span>
      </button>
      <div class="market-menu" id="marketMenu">
        <div class="market-search-wrap">
          <input class="market-search" id="marketSearch" placeholder="Search markets..." autocomplete="off"/>
        </div>
        <div id="marketList"></div>
      </div>
    </div>

    <div class="tf-group" id="tfGroup">
      <button class="tf-btn active" data-years="1">1Y</button>
      <button class="tf-btn" data-years="2">2Y</button>
      <button class="tf-btn" data-years="3">3Y</button>
      <button class="tf-btn" data-years="5">5Y</button>
    </div>

    <button class="refresh-btn" id="refreshBtn" title="Fetch latest weekly data from CFTC SODA API">↻ Refresh</button>
  </div>
</header>

<main>
  <!-- VIEW 1: Chart & Situation Interpreter -->
  <section class="view-pane active" id="viewChart">
    <div class="charts-col">
      <div class="card chart-main-card">
        <div class="card-hdr">
          <div>
            <div class="eyebrow" id="chartEyebrow">CFTC · COMMITMENT OF TRADERS (LEGACY FUTURES)</div>
            <div class="chart-title">
              <span id="chartTitleName">S&amp;P 500 E-Mini — ES</span>
              <span class="chart-sub" id="chartSubTitle">· Net Positioning</span>
            </div>
          </div>
          <div class="range-toggles">
            <div class="tf-group" id="reportModeGroup" style="display:none;margin-right:4px;">
              <button class="tf-btn active" data-mode="legacy" style="font-family:Inter,sans-serif;font-size:11px;">Legacy</button>
              <button class="tf-btn" data-mode="tff" style="font-family:Inter,sans-serif;font-size:11px;" title="Asset Managers (Real Money / NAAIM proxy) vs. Leveraged Hedge Funds">Institutional (TFF)</button>
            </div>
            <span class="mono" id="weeksBadge" style="color:var(--dim)">52 weeks</span>
            <label><input type="checkbox" id="chk3yRange" checked/> 3yr range</label>
            <label><input type="checkbox" id="chk1yRange" checked/> 1yr range</label>
          </div>
        </div>
        <div class="legend-bar">
          <div class="legend-items" id="legendLegacy">
            <div class="leg-pill" data-series="large">
              <span class="leg-swatch" style="background:var(--blue)"></span>
              <span>Large Specs</span>
              <span id="legLargeVal" style="color:var(--blue)">—</span>
            </div>
            <div class="leg-pill" data-series="comm">
              <span class="leg-swatch" style="background:var(--coral)"></span>
              <span>Commercials</span>
              <span id="legCommVal" style="color:var(--coral)">—</span>
            </div>
            <div class="leg-pill" data-series="small">
              <span class="leg-swatch" style="background:var(--gold)"></span>
              <span>Small Specs</span>
              <span id="legSmallVal" style="color:var(--gold)">—</span>
            </div>
          </div>
          <div class="legend-items" id="legendTff" style="display:none;">
            <div class="leg-pill" data-series="asset_mgr">
              <span class="leg-swatch" style="background:#10b981"></span>
              <span>Asset Managers (Real Money)</span>
              <span id="legAmVal" style="color:#10b981">—</span>
            </div>
            <div class="leg-pill" data-series="lev_money">
              <span class="leg-swatch" style="background:#a855f7"></span>
              <span>Hedge Funds (Leveraged)</span>
              <span id="legLmVal" style="color:#a855f7">—</span>
            </div>
            <div class="leg-pill" data-series="dealer">
              <span class="leg-swatch" style="background:#60a5fa"></span>
              <span>Dealers</span>
              <span id="legDlVal" style="color:#60a5fa">—</span>
            </div>
          </div>
        </div>
        <div class="canvas-wrap">
          <canvas id="netCanvas"></canvas>
        </div>
      </div>

      <div class="card chart-oi-card">
        <div class="card-hdr" style="padding-bottom:4px;">
          <div class="eyebrow">OPEN INTEREST</div>
          <div class="eyebrow" id="oiLatestLbl">Total contracts outstanding</div>
        </div>
        <div class="canvas-wrap">
          <canvas id="oiCanvas"></canvas>
        </div>
      </div>
    </div>

    <aside class="interp-col">
      <div class="card verdict-card" id="combinedCard" style="display:none;background:linear-gradient(180deg, rgba(245,158,11,0.08) 0%, var(--panel) 100%);border-color:rgba(245,158,11,0.38);">
        <div class="verdict-top" style="margin-bottom:6px;">
          <span class="section-lbl" style="margin:0;color:#fbbf24;">★ Combined Verdict (Legacy + TFF)</span>
          <span class="bias-badge bias-neutral" id="combinedBadge">—</span>
        </div>
        <div class="verdict-title" id="combinedTitle" style="font-size:13.8px;margin-bottom:6px;">—</div>
        <div class="verdict-summary" id="combinedSummary" style="font-size:12.2px;"></div>
      </div>

      <div class="card verdict-card">
        <div class="section-lbl" style="margin-bottom:8px;">Legacy COT Situation</div>
        <div class="verdict-top">
          <span class="bias-badge bias-neutral" id="biasBadge">LOADING</span>
          <span class="conv-pill" id="convPill">Conviction: —</span>
        </div>
        <div class="verdict-title" id="verdictTitle">Analyzing CFTC positioning…</div>
        <div class="verdict-summary" id="verdictSummary"></div>
        <div class="watch-box" id="watchBox" style="display:none;">
          <strong>What to Watch / Confirmation</strong>
          <span id="watchText"></span>
        </div>
      </div>

      <div class="card verdict-card" id="tffCard" style="display:none;border-color:rgba(16,185,129,0.28);">
        <div class="verdict-top" style="margin-bottom:6px;">
          <span class="section-lbl" style="margin:0;">Real Money vs. Hedge Funds (TFF)</span>
          <span class="bias-badge bias-neutral" id="tffToneBadge">—</span>
        </div>
        <div class="verdict-title" id="tffHeadline" style="font-size:13.2px;margin-bottom:6px;">—</div>
        <div class="verdict-summary" id="tffPlain" style="font-size:12px;margin-bottom:10px;"></div>
        <div class="gauge-row" style="margin-bottom:8px;">
          <div class="gauge-hdr" style="font-size:11.5px;">
            <span>Asset Managers (Real Money / NAAIM Proxy)</span>
            <span class="mono" id="gAmVal" style="color:#10b981">—</span>
          </div>
          <div class="gauge-track"><div class="gauge-fill" id="gAmDot" style="left:50%;background:#10b981"></div></div>
        </div>
        <div class="gauge-row">
          <div class="gauge-hdr" style="font-size:11.5px;">
            <span>Leveraged Funds (Hedge Funds / CTAs)</span>
            <span class="mono" id="gLmVal" style="color:#a855f7">—</span>
          </div>
          <div class="gauge-track"><div class="gauge-fill" id="gLmDot" style="left:50%;background:#a855f7"></div></div>
        </div>
      </div>

      <div class="card gauges-card">
        <div class="section-lbl">3-Year COT Index (0% = 3Y Low · 100% = 3Y High)</div>
        <div class="gauge-row">
          <div class="gauge-hdr">
            <span>Commercials (Smart Money / Hedgers)</span>
            <span class="mono" id="gCommVal">—</span>
          </div>
          <div class="gauge-track"><div class="gauge-fill" id="gCommDot" style="left:50%;background:var(--coral)"></div></div>
        </div>
        <div class="gauge-row">
          <div class="gauge-hdr">
            <span>Large Specs (Funds / CTAs)</span>
            <span class="mono" id="gLargeVal">—</span>
          </div>
          <div class="gauge-track"><div class="gauge-fill" id="gLargeDot" style="left:50%;background:var(--blue)"></div></div>
        </div>
        <div class="gauge-row">
          <div class="gauge-hdr">
            <span>Small Specs (Retail)</span>
            <span class="mono" id="gSmallVal">—</span>
          </div>
          <div class="gauge-track"><div class="gauge-fill" id="gSmallDot" style="left:50%;background:var(--gold)"></div></div>
        </div>
      </div>

      <div class="card drivers-card">
        <div class="section-lbl">Positioning Drivers &amp; Flow Mechanics</div>
        <div id="driversList"></div>
      </div>
    </aside>
  </section>

  <!-- VIEW 2: All-Markets Extremes Radar -->
  <section class="view-pane" id="viewRadar">
    <div class="radar-wrap">
      <div class="radar-toolbar">
        <div class="filter-pills" id="radarGroupFilters">
          <button class="f-pill active" data-group="ALL">All Markets</button>
          <button class="f-pill" data-group="INDICES">Indices</button>
          <button class="f-pill" data-group="METALS">Metals</button>
          <button class="f-pill" data-group="ENERGY">Energy</button>
          <button class="f-pill" data-group="RATES">Rates</button>
          <button class="f-pill" data-group="CURRENCIES">Currencies</button>
          <button class="f-pill" data-group="CRYPTO">Crypto</button>
          <button class="f-pill" data-group="AGRICULTURE">Agriculture</button>
        </div>
        <div class="filter-pills" id="radarBiasFilters">
          <button class="f-pill active" data-bias="ALL">Any Bias</button>
          <button class="f-pill" data-bias="bullish">Bullish</button>
          <button class="f-pill" data-bias="bearish">Bearish</button>
          <button class="f-pill" data-bias="caution">Caution</button>
        </div>
      </div>

      <div class="card radar-table-card">
        <table class="radar-tbl">
          <thead>
            <tr>
              <th>Market</th>
              <th>Group</th>
              <th>What It Points Towards</th>
              <th>Conv.</th>
              <th>Large 3Y%</th>
              <th>Comm 3Y%</th>
              <th>Large Net</th>
              <th>4W Spec Flow</th>
            </tr>
          </thead>
          <tbody id="radarBody">
            <tr><td colspan="8" style="text-align:center;color:var(--muted);padding:32px;">Loading all CFTC markets…</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- VIEW 3: Stockbee Market Monitor Breadth -->
  <section class="view-pane" id="viewBreadth">
    <div class="breadth-wrap">
      <div class="card breadth-banner">
        <div class="breadth-banner-top">
          <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
            <span class="section-lbl" style="margin:0;color:#fbbf24;">★ Evolving Breadth State</span>
            <span class="bias-badge bias-neutral" id="breadthBiasBadge">LOADING</span>
            <strong id="breadthRegimeTitle" style="font-size:14px;">Analyzing US market breadth…</strong>
            <span class="mono" id="breadthDatePill" style="font-size:11px;color:var(--muted);"></span>
          </div>
          <button class="refresh-btn" id="recomputeBreadthBtn" title="Recompute breadth from local bars">↻ Recompute Breadth</button>
        </div>
        <div id="breadthSummaryText" style="font-size:12.4px;line-height:1.5;color:#cbd5e1;"></div>
        <div class="breadth-evo-grid" id="breadthEvoGrid"></div>
      </div>

      <div class="breadth-bars-row" id="breadthBarsRow" style="display:none;">
        <div class="split-bar-item">
          <span style="color:#4ade80" id="advLbl">Advancing —</span>
          <div class="split-bar-track">
            <div id="advBar" style="background:#22c55e;width:50%;"></div>
            <div id="decBar" style="background:#ef4444;width:50%;"></div>
          </div>
          <span style="color:#f87171" id="decLbl">Declining —</span>
        </div>
        <div class="split-bar-item">
          <span style="color:#60a5fa" id="nhLbl">52W High —</span>
          <div class="split-bar-track">
            <div id="nhBar" style="background:#3b82f6;width:50%;"></div>
            <div id="nlBar" style="background:#f59e0b;width:50%;"></div>
          </div>
          <span style="color:#fbbf24" id="nlLbl">52W Low —</span>
        </div>
      </div>

      <div class="card breadth-table-card">
        <table class="breadth-tbl">
          <thead>
            <tr class="grp-row">
              <th class="bh-yellow" rowspan="2">Date</th>
              <th class="bh-yellow" colspan="4">Primary Breadth Indicators</th>
              <th class="bh-green" colspan="8">Secondary Breadth Indicators</th>
              <th class="bh-purple" rowspan="2">10x ATR<br/>Ext.</th>
              <th class="bh-blue" rowspan="2">&gt;50dma</th>
              <th class="bh-yellow" rowspan="2">Stock<br/>Universe</th>
              <th class="bh-yellow" rowspan="2" id="breadthBenchHdr">SPY</th>
            </tr>
            <tr class="sub-row">
              <th class="bh-yellow">Up 4%+<br/>Today</th>
              <th class="bh-yellow">Down 4%+<br/>Today</th>
              <th class="bh-yellow">5 Day<br/>Ratio</th>
              <th class="bh-yellow">10 Day<br/>Ratio</th>
              <th class="bh-green">Up 25%+<br/>Quarter</th>
              <th class="bh-green">Down 25%+<br/>Quarter</th>
              <th class="bh-green">Up 25%+<br/>Month</th>
              <th class="bh-green">Down 25%+<br/>Month</th>
              <th class="bh-green">Up 50%+<br/>Month</th>
              <th class="bh-green">Down 50%+<br/>Month</th>
              <th class="bh-green">Up 13%+<br/>34 Days</th>
              <th class="bh-green">Down 13%+<br/>34 Days</th>
            </tr>
          </thead>
          <tbody id="breadthBody">
            <tr><td colspan="17" style="padding:32px;color:var(--muted);">Loading Stockbee Market Monitor breadth…</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>
</main>

<div id="cotTooltip"></div>

<script>
const state = {
  contracts: [],
  symbol: 'ES',
  years: 1,
  reportMode: 'legacy',
  payload: null,
  radar: [],
  radarGroup: 'ALL',
  radarBias: 'ALL',
  show: { large: true, comm: true, small: true, asset_mgr: true, lev_money: true, dealer: true, r3y: true, r1y: true },
  hoverIdx: -1,
};

function fmtSigned(n) {
  if (n === null || n === undefined || Number.isNaN(n)) return '—';
  const r = Math.round(n);
  if (r < 0) return `(${Math.abs(r).toLocaleString()})`;
  return r.toLocaleString();
}
function fmtPlus(n) {
  if (n === null || n === undefined || Number.isNaN(n)) return '—';
  const r = Math.round(n);
  return (r > 0 ? '+' : '') + r.toLocaleString();
}
function fmtCompact(n) {
  const a = Math.abs(n);
  if (a >= 1e6) return (n / 1e6).toFixed(2) + 'M';
  if (a >= 1e3) return Math.round(n / 1e3) + 'K';
  return String(Math.round(n));
}

async function init() {
  const res = await fetch('/api/contracts');
  const data = await res.json();
  state.contracts = data.contracts || [];
  renderMarketList('');
  await loadContract(state.symbol, state.years);
  loadRadar();
}

function renderMarketList(filter) {
  const q = (filter || '').trim().toLowerCase();
  const listEl = document.getElementById('marketList');
  const groups = {};
  for (const c of state.contracts) {
    const hay = `${c.name} ${c.symbol} ${c.group}`.toLowerCase();
    if (q && !hay.includes(q)) continue;
    if (!groups[c.group]) groups[c.group] = [];
    groups[c.group].push(c);
  }
  let html = '';
  for (const [grp, items] of Object.entries(groups)) {
    html += `<div class="market-group-lbl">${grp}</div>`;
    for (const c of items) {
      const act = c.symbol === state.symbol ? ' active' : '';
      html += `<div class="market-item${act}" data-sym="${c.symbol}">
        <span>${c.name}</span>
        <span class="sym">${c.symbol}</span>
      </div>`;
    }
  }
  listEl.innerHTML = html || `<div style="padding:14px;color:var(--dim);text-align:center;">No matching markets</div>`;
  listEl.querySelectorAll('.market-item').forEach(el => {
    el.addEventListener('click', () => {
      const sym = el.dataset.sym;
      closeMarketMenu();
      selectMarket(sym);
    });
  });
}

function selectMarket(sym) {
  state.symbol = sym;
  const c = state.contracts.find(x => x.symbol === sym);
  if (c) document.getElementById('marketBtnLabel').textContent = `${c.name} (${c.symbol})`;
  renderMarketList(document.getElementById('marketSearch').value);
  loadContract(state.symbol, state.years);
}

let _loadController = null;
let _loadSeq = 0;

async function loadContract(symbol, years) {
  const seq = ++_loadSeq;
  if (_loadController) {
    try { _loadController.abort(); } catch (_) {}
  }
  _loadController = new AbortController();
  document.getElementById('verdictTitle').textContent = `Loading ${symbol}…`;
  try {
    const res = await fetch(
      `/api/cot?symbol=${encodeURIComponent(symbol)}&years=${years}&_t=${Date.now()}`,
      { cache: 'no-store', signal: _loadController.signal }
    );
    const data = await res.json();
    if (seq !== _loadSeq) return; // Ignore stale out-of-order response
    if (data.error) throw new Error(data.error);
    state.payload = data;
    state.hoverIdx = -1;
    renderHeaderMeta(data);
    renderInterpretation(data.analysis);
    drawAllCharts();
  } catch (err) {
    if (err && err.name === 'AbortError') return;
    if (seq !== _loadSeq) return;
    document.getElementById('verdictTitle').textContent = 'Error loading COT data';
    document.getElementById('verdictSummary').textContent = String(err.message || err);
  }
}

async function loadRadar() {
  try {
    const res = await fetch('/api/radar');
    const data = await res.json();
    state.radar = data.markets || [];
    renderRadar();
  } catch (err) {
    document.getElementById('radarBody').innerHTML = `<tr><td colspan="8" style="color:var(--red);padding:20px;">${err}</td></tr>`;
  }
}

function syncReportModeUI() {
  const hasTff = Boolean(state.payload && state.payload.has_tff && state.payload.tff_series && state.payload.tff_series.length);
  if (!hasTff && state.reportMode === 'tff') state.reportMode = 'legacy';
  const grp = document.getElementById('reportModeGroup');
  grp.style.display = hasTff ? 'flex' : 'none';
  grp.querySelectorAll('.tf-btn').forEach(b => b.classList.toggle('active', b.dataset.mode === state.reportMode));
  const isTff = state.reportMode === 'tff' && hasTff;
  document.getElementById('legendLegacy').style.display = isTff ? 'none' : 'flex';
  document.getElementById('legendTff').style.display = isTff ? 'flex' : 'none';
  document.getElementById('chartEyebrow').textContent = isTff
    ? 'CFTC · TRADERS IN FINANCIAL FUTURES (TFF · INSTITUTIONAL)'
    : 'CFTC · COMMITMENT OF TRADERS (LEGACY FUTURES)';
  document.getElementById('chartSubTitle').textContent = isTff
    ? '· Real Money vs. Hedge Funds'
    : '· Net Positioning';
}

function renderHeaderMeta(data) {
  const c = data.contract;
  document.getElementById('marketBtnLabel').textContent = `${c.name} (${c.symbol})`;
  document.getElementById('chartTitleName').textContent = `${c.name} — ${c.symbol}`;
  document.getElementById('weeksBadge').textContent = `${data.weeks} weeks`;
  if (data.latest_date) {
    document.getElementById('latestDatePill').textContent = `CFTC Report: ${data.latest_date}`;
  }
  const m = data.analysis.metrics || {};
  document.getElementById('legLargeVal').textContent = fmtSigned(m.large_net);
  document.getElementById('legCommVal').textContent = fmtSigned(m.comm_net);
  document.getElementById('legSmallVal').textContent = fmtSigned(m.small_net);
  document.getElementById('oiLatestLbl').textContent = `Total OI: ${(m.open_interest || 0).toLocaleString()} contracts`;

  const inst = data.analysis.institutional;
  if (inst && inst.metrics) {
    document.getElementById('legAmVal').textContent = fmtSigned(inst.metrics.asset_mgr_net);
    document.getElementById('legLmVal').textContent = fmtSigned(inst.metrics.lev_money_net);
    document.getElementById('legDlVal').textContent = fmtSigned(inst.metrics.dealer_net);
  }
  syncReportModeUI();
}

function renderInterpretation(a) {
  const badge = document.getElementById('biasBadge');
  badge.className = `bias-badge bias-${a.bias || 'neutral'}`;
  badge.textContent = (a.bias || 'neutral').toUpperCase();
  document.getElementById('convPill').textContent = `Conviction: ${a.conviction || 0}/100`;
  document.getElementById('verdictTitle').textContent = a.verdict || '';
  document.getElementById('verdictSummary').textContent = a.summary || '';

  const watchBox = document.getElementById('watchBox');
  if (a.watch_for) {
    watchBox.style.display = 'block';
    document.getElementById('watchText').textContent = a.watch_for;
  } else {
    watchBox.style.display = 'none';
  }

  const m = a.metrics || {};
  const setGauge = (valId, dotId, pct) => {
    const p = Math.max(0, Math.min(100, Number(pct ?? 50)));
    document.getElementById(valId).textContent = `${p.toFixed(0)}%`;
    document.getElementById(dotId).style.left = `${p}%`;
  };
  setGauge('gCommVal', 'gCommDot', m.comm_cot_3y);
  setGauge('gLargeVal', 'gLargeDot', m.large_cot_3y);
  setGauge('gSmallVal', 'gSmallDot', m.small_cot_3y);

  // Combined Verdict card (reconciles Legacy + TFF when both exist)
  const combCard = document.getElementById('combinedCard');
  const comb = a.combined;
  if (comb) {
    combCard.style.display = 'block';
    const cb = document.getElementById('combinedBadge');
    cb.className = `bias-badge bias-${comb.bias || 'neutral'}`;
    cb.textContent = (comb.bias || 'neutral').toUpperCase();
    document.getElementById('combinedTitle').textContent = comb.label || '';
    document.getElementById('combinedSummary').textContent = comb.summary || '';
  } else {
    combCard.style.display = 'none';
  }

  // Institutional (TFF) summary card
  const tffCard = document.getElementById('tffCard');
  const inst = a.institutional;
  if (inst && inst.metrics) {
    tffCard.style.display = 'block';
    const tb = document.getElementById('tffToneBadge');
    tb.className = `bias-badge bias-${inst.tone || 'neutral'}`;
    tb.textContent = (inst.tone || 'neutral').toUpperCase();
    document.getElementById('tffHeadline').textContent = inst.headline || '';
    document.getElementById('tffPlain').textContent = inst.plain_english || '';
    setGauge('gAmVal', 'gAmDot', inst.metrics.asset_mgr_cot_3y);
    setGauge('gLmVal', 'gLmDot', inst.metrics.lev_money_cot_3y);
  } else {
    tffCard.style.display = 'none';
  }

  const dEl = document.getElementById('driversList');
  dEl.innerHTML = (a.drivers || []).map(d => `
    <div class="driver-item">
      <div class="driver-top">
        <span class="driver-title">${d.title}</span>
        <span class="driver-tag bias-${d.tone || 'neutral'}">${d.tag}</span>
      </div>
      <div class="driver-detail">${d.detail}</div>
    </div>
  `).join('');
}

function renderRadar() {
  const body = document.getElementById('radarBody');
  const rows = state.radar.filter(r => {
    if (state.radarGroup !== 'ALL' && r.group !== state.radarGroup) return false;
    if (state.radarBias !== 'ALL' && r.bias !== state.radarBias) return false;
    return true;
  });
  if (!rows.length) {
    body.innerHTML = `<tr><td colspan="8" style="text-align:center;color:var(--dim);padding:28px;">No markets match current filters.</td></tr>`;
    return;
  }
  body.innerHTML = rows.map(r => `
    <tr data-sym="${r.symbol}">
      <td><strong>${r.name}</strong> <span class="mono" style="color:var(--dim)">(${r.symbol})</span></td>
      <td class="mono" style="color:var(--muted);font-size:11px;">${r.group}</td>
      <td><span class="bias-badge bias-${r.bias}" style="margin-right:6px;">${r.bias}</span>${r.verdict}</td>
      <td class="mono">${r.conviction}</td>
      <td class="mono ${r.large_cot_3y >= 80 ? 'num-neg' : (r.large_cot_3y <= 20 ? 'num-pos' : '')}">${r.large_cot_3y.toFixed(0)}%</td>
      <td class="mono ${r.comm_cot_3y >= 80 ? 'num-pos' : (r.comm_cot_3y <= 20 ? 'num-neg' : '')}">${r.comm_cot_3y.toFixed(0)}%</td>
      <td class="mono">${fmtSigned(r.large_net)}</td>
      <td class="mono ${r.large_chg_4w >= 0 ? 'num-pos' : 'num-neg'}">${fmtPlus(r.large_chg_4w)}</td>
    </tr>
  `).join('');
  body.querySelectorAll('tr[data-sym]').forEach(tr => {
    tr.addEventListener('click', () => {
      switchView('chart');
      selectMarket(tr.dataset.sym);
    });
  });
}

/* ==================== HIGH-DPI CANVAS CHARTS ==================== */
function setupCanvas(canvas) {
  const rect = canvas.parentElement.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(200, Math.floor(rect.width - 20));
  const h = Math.max(100, Math.floor(rect.height - 8));
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  canvas.style.width = w + 'px';
  canvas.style.height = h + 'px';
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

const PAD = { left: 62, right: 16, top: 14, bottom: 32 };

function getActiveSeries() {
  if (!state.payload) return [];
  if (state.reportMode === 'tff' && state.payload.has_tff && state.payload.tff_series && state.payload.tff_series.length) {
    return state.payload.tff_series;
  }
  return state.payload.series || [];
}

function drawAllCharts() {
  const series = getActiveSeries();
  if (!series.length) return;
  drawNetChart(series);
  drawOiChart(series);
}

function drawNetChart(series) {
  const canvas = document.getElementById('netCanvas');
  const { ctx, w, h } = setupCanvas(canvas);
  ctx.clearRect(0, 0, w, h);

  const plotW = w - PAD.left - PAD.right;
  const plotH = h - PAD.top - PAD.bottom;
  const n = series.length;
  const isTff = state.reportMode === 'tff' && state.payload && state.payload.has_tff;

  // Compute Y min/max across active series + ranges
  let yMin = 0, yMax = 0;
  for (const r of series) {
    if (isTff) {
      if (state.show.asset_mgr) { yMin = Math.min(yMin, r.asset_mgr_net); yMax = Math.max(yMax, r.asset_mgr_net); }
      if (state.show.lev_money) { yMin = Math.min(yMin, r.lev_money_net); yMax = Math.max(yMax, r.lev_money_net); }
      if (state.show.dealer)    { yMin = Math.min(yMin, r.dealer_net);    yMax = Math.max(yMax, r.dealer_net); }
      if (state.show.r3y && state.show.asset_mgr) { yMin = Math.min(yMin, r.asset_mgr_min_3y); yMax = Math.max(yMax, r.asset_mgr_max_3y); }
      if (state.show.r1y && state.show.asset_mgr) { yMin = Math.min(yMin, r.asset_mgr_min_1y); yMax = Math.max(yMax, r.asset_mgr_max_1y); }
    } else {
      if (state.show.large) { yMin = Math.min(yMin, r.large_net); yMax = Math.max(yMax, r.large_net); }
      if (state.show.comm)  { yMin = Math.min(yMin, r.comm_net);  yMax = Math.max(yMax, r.comm_net); }
      if (state.show.small) { yMin = Math.min(yMin, r.small_net); yMax = Math.max(yMax, r.small_net); }
      if (state.show.r3y && state.show.large) { yMin = Math.min(yMin, r.large_min_3y); yMax = Math.max(yMax, r.large_max_3y); }
      if (state.show.r1y && state.show.large) { yMin = Math.min(yMin, r.large_min_1y); yMax = Math.max(yMax, r.large_max_1y); }
    }
  }
  // Compute clean round Y-axis ticks (1, 2, 2.5, 5 x 10^n)
  const rawSpan = Math.max(1000, yMax - yMin);
  const rawStep = rawSpan / 4.5;
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  const niceMult = norm <= 1 ? 1 : (norm <= 2 ? 2 : (norm <= 2.5 ? 2.5 : (norm <= 5 ? 5 : 10)));
  const step = niceMult * mag;
  yMin = Math.floor(yMin / step) * step;
  yMax = Math.ceil(yMax / step) * step;
  if (yMin === yMax) { yMin -= step; yMax += step; }

  const yToPx = v => PAD.top + plotH * (1 - (v - yMin) / (yMax - yMin));
  const xStep = plotW / Math.max(1, n);
  const xCenter = i => PAD.left + (i + 0.5) * xStep;

  // Gridlines & Y labels
  ctx.font = '10.5px "JetBrains Mono", monospace';
  ctx.fillStyle = '#64748b';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let val = yMin; val <= yMax + step * 0.01; val += step) {
    const cleanVal = Math.abs(val) < step * 1e-6 ? 0 : Math.round(val);
    const py = yToPx(cleanVal);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(PAD.left, py); ctx.lineTo(w - PAD.right, py); ctx.stroke();
    ctx.fillText(fmtSigned(cleanVal), PAD.left - 8, py);
  }

  // Shaded 3Y & 1Y range envelopes (Large Specs)
  const drawBand = (minKey, maxKey, fillStyle) => {
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = xCenter(i), y = yToPx(series[i][maxKey]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    for (let i = n - 1; i >= 0; i--) {
      ctx.lineTo(xCenter(i), yToPx(series[i][minKey]));
    }
    ctx.closePath();
    ctx.fillStyle = fillStyle;
    ctx.fill();
  };
  if (isTff) {
    if (state.show.r3y && state.show.asset_mgr) drawBand('asset_mgr_min_3y', 'asset_mgr_max_3y', 'rgba(16, 185, 129, 0.08)');
    if (state.show.r1y && state.show.asset_mgr) drawBand('asset_mgr_min_1y', 'asset_mgr_max_1y', 'rgba(16, 185, 129, 0.14)');
  } else {
    if (state.show.r3y && state.show.large) drawBand('large_min_3y', 'large_max_3y', 'rgba(96, 165, 250, 0.08)');
    if (state.show.r1y && state.show.large) drawBand('large_min_1y', 'large_max_1y', 'rgba(96, 165, 250, 0.14)');
  }

  // Zero line
  const zeroY = yToPx(0);
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(PAD.left, zeroY); ctx.lineTo(w - PAD.right, zeroY); ctx.stroke();

  // Grouped bars
  const active = [];
  if (isTff) {
    if (state.show.asset_mgr) active.push({ key: 'asset_mgr_net', color: '#10b981' });
    if (state.show.lev_money) active.push({ key: 'lev_money_net', color: '#a855f7' });
    if (state.show.dealer)    active.push({ key: 'dealer_net',    color: '#60a5fa' });
  } else {
    if (state.show.large) active.push({ key: 'large_net', color: '#60a5fa' });
    if (state.show.comm)  active.push({ key: 'comm_net',  color: '#f87171' });
    if (state.show.small) active.push({ key: 'small_net', color: '#eab308' });
  }

  const groupW = Math.max(2, Math.min(18, xStep * 0.72));
  const barW = Math.max(1, groupW / Math.max(1, active.length));

  for (let i = 0; i < n; i++) {
    const cx = xCenter(i);
    if (i === state.hoverIdx) {
      ctx.fillStyle = 'rgba(255, 255, 255, 0.05)';
      ctx.fillRect(cx - xStep / 2, PAD.top, xStep, plotH);
    }
    const startX = cx - (barW * active.length) / 2;
    active.forEach((s, idx) => {
      const val = series[i][s.key];
      const py = yToPx(val);
      const top = Math.min(py, zeroY);
      const bh = Math.max(1, Math.abs(py - zeroY));
      ctx.fillStyle = s.color;
      ctx.globalAlpha = (state.hoverIdx === -1 || state.hoverIdx === i) ? 0.92 : 0.65;
      ctx.fillRect(startX + idx * barW, top, Math.max(1, barW - 0.6), bh);
    });
  }
  ctx.globalAlpha = 1.0;

  // X-axis date ticks
  ctx.fillStyle = '#64748b';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  const labelCount = Math.min(9, Math.max(4, Math.floor(plotW / 95)));
  const stride = Math.max(1, Math.floor(n / labelCount));
  for (let i = 0; i < n; i += stride) {
    ctx.fillText(series[i].date, xCenter(i), h - PAD.bottom + 8);
  }
}

function drawOiChart(series) {
  const canvas = document.getElementById('oiCanvas');
  const { ctx, w, h } = setupCanvas(canvas);
  ctx.clearRect(0, 0, w, h);

  const plotW = w - PAD.left - PAD.right;
  const plotH = h - 10 - 20;
  const n = series.length;
  let maxOi = 1;
  for (const r of series) maxOi = Math.max(maxOi, r.open_interest);
  maxOi *= 1.08;

  const yToPx = v => 10 + plotH * (1 - v / maxOi);
  const xStep = plotW / Math.max(1, n);
  const xCenter = i => PAD.left + (i + 0.5) * xStep;

  ctx.font = '10px "JetBrains Mono", monospace';
  ctx.fillStyle = '#64748b';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let t = 0; t <= 3; t++) {
    const val = maxOi * (t / 3);
    const py = yToPx(val);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.07)';
    ctx.beginPath(); ctx.moveTo(PAD.left, py); ctx.lineTo(w - PAD.right, py); ctx.stroke();
    if (t > 0) ctx.fillText(fmtCompact(val), PAD.left - 8, py);
  }

  const barW = Math.max(1.5, xStep * 0.72);
  const baseY = yToPx(0);
  for (let i = 0; i < n; i++) {
    const cx = xCenter(i);
    const py = yToPx(series[i].open_interest);
    ctx.fillStyle = (i === state.hoverIdx) ? '#4ade80' : '#365242';
    ctx.fillRect(cx - barW / 2, py, barW, Math.max(1, baseY - py));
  }
}

function bindHover(canvasId) {
  const canvas = document.getElementById(canvasId);
  const tt = document.getElementById('cotTooltip');
  canvas.addEventListener('mousemove', e => {
    const series = getActiveSeries();
    if (!series.length) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const plotW = rect.width - PAD.left - PAD.right;
    const n = series.length;
    const idx = Math.floor(((mx - PAD.left) / plotW) * n);
    if (idx < 0 || idx >= n) {
      if (state.hoverIdx !== -1) { state.hoverIdx = -1; drawAllCharts(); }
      tt.style.display = 'none';
      return;
    }
    if (state.hoverIdx !== idx) {
      state.hoverIdx = idx;
      drawAllCharts();
    }
    const r = series[idx];
    const isTff = state.reportMode === 'tff' && state.payload && state.payload.has_tff;
    tt.innerHTML = isTff ? `
      <div class="tt-date">${r.date} (TFF)</div>
      <div class="tt-row"><span style="color:#10b981">Asset Mgrs</span><span>${fmtSigned(r.asset_mgr_net)} (${r.asset_mgr_cot_3y}%)</span></div>
      <div class="tt-row" style="color:var(--dim);font-size:10.5px;"><span>  L / S</span><span>${r.asset_mgr_long.toLocaleString()} / ${r.asset_mgr_short.toLocaleString()}</span></div>
      <div class="tt-row"><span style="color:#a855f7">Hedge Funds</span><span>${fmtSigned(r.lev_money_net)} (${r.lev_money_cot_3y}%)</span></div>
      <div class="tt-row" style="color:var(--dim);font-size:10.5px;"><span>  L / S</span><span>${r.lev_money_long.toLocaleString()} / ${r.lev_money_short.toLocaleString()}</span></div>
      <div class="tt-row"><span style="color:#60a5fa">Dealers</span><span>${fmtSigned(r.dealer_net)} (${r.dealer_cot_3y}%)</span></div>
      <div class="tt-row" style="margin-top:5px;border-top:1px solid var(--border);padding-top:4px;"><span style="color:#4ade80">Open Interest</span><span>${r.open_interest.toLocaleString()}</span></div>
    ` : `
      <div class="tt-date">${r.date}</div>
      <div class="tt-row"><span style="color:var(--blue)">Large Specs</span><span>${fmtSigned(r.large_net)} (${r.large_cot_3y}%)</span></div>
      <div class="tt-row" style="color:var(--dim);font-size:10.5px;"><span>  L / S</span><span>${r.large_long.toLocaleString()} / ${r.large_short.toLocaleString()}</span></div>
      <div class="tt-row"><span style="color:var(--coral)">Commercials</span><span>${fmtSigned(r.comm_net)} (${r.comm_cot_3y}%)</span></div>
      <div class="tt-row"><span style="color:var(--gold)">Small Specs</span><span>${fmtSigned(r.small_net)} (${r.small_cot_3y}%)</span></div>
      <div class="tt-row" style="margin-top:5px;border-top:1px solid var(--border);padding-top:4px;"><span style="color:#4ade80">Open Interest</span><span>${r.open_interest.toLocaleString()}</span></div>
    `;
    tt.style.display = 'block';
    const left = Math.min(window.innerWidth - 250, e.clientX + 16);
    const top = Math.max(12, Math.min(window.innerHeight - 190, e.clientY - 20));
    tt.style.left = left + 'px';
    tt.style.top = top + 'px';
  });
  canvas.addEventListener('mouseleave', () => {
    state.hoverIdx = -1;
    tt.style.display = 'none';
    drawAllCharts();
  });
}

/* ==================== UI EVENTS ==================== */
function openMarketMenu() {
  document.getElementById('marketMenu').classList.add('open');
  const inp = document.getElementById('marketSearch');
  inp.focus();
  inp.select();
}
function closeMarketMenu() {
  document.getElementById('marketMenu').classList.remove('open');
}

document.getElementById('marketBtn').addEventListener('click', e => {
  e.stopPropagation();
  const menu = document.getElementById('marketMenu');
  if (menu.classList.contains('open')) closeMarketMenu(); else openMarketMenu();
});
document.addEventListener('click', e => {
  if (!document.getElementById('marketPicker').contains(e.target)) closeMarketMenu();
});
document.getElementById('marketSearch').addEventListener('input', e => renderMarketList(e.target.value));

document.querySelectorAll('#tfGroup .tf-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#tfGroup .tf-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    state.years = Number(btn.dataset.years);
    loadContract(state.symbol, state.years);
  });
});

document.querySelectorAll('#reportModeGroup .tf-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    state.reportMode = btn.dataset.mode;
    state.hoverIdx = -1;
    syncReportModeUI();
    drawAllCharts();
  });
});

document.querySelectorAll('.leg-pill').forEach(pill => {
  pill.addEventListener('click', () => {
    const k = pill.dataset.series;
    state.show[k] = !state.show[k];
    pill.classList.toggle('off', !state.show[k]);
    drawAllCharts();
  });
});
document.getElementById('chk3yRange').addEventListener('change', e => { state.show.r3y = e.target.checked; drawAllCharts(); });
document.getElementById('chk1yRange').addEventListener('change', e => { state.show.r1y = e.target.checked; drawAllCharts(); });

async function loadBreadth(forceRecompute = false) {
  try {
    const url = forceRecompute ? '/api/breadth/recompute' : '/api/breadth';
    const opts = forceRecompute ? { method: 'POST' } : {};
    const res = await fetch(url, opts);
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    state.breadth = data;
    renderBreadth(data);
  } catch (err) {
    document.getElementById('breadthBody').innerHTML =
      `<tr><td colspan="17" style="color:var(--red);padding:24px;">${err}</td></tr>`;
  }
}

function renderBreadth(data) {
  const interp = data.interpretation || {};
  const badge = document.getElementById('breadthBiasBadge');
  badge.className = `bias-badge bias-${interp.bias || 'neutral'}`;
  badge.textContent = (interp.bias || 'neutral').toUpperCase();
  document.getElementById('breadthRegimeTitle').textContent = interp.regime || 'Market Breadth';
  document.getElementById('breadthDatePill').textContent = data.latest_date ? `As of ${data.latest_date}` : '';
  document.getElementById('breadthSummaryText').textContent = interp.summary || '';
  document.getElementById('breadthBenchHdr').textContent = data.bench_label || 'SPY';

  const evoEl = document.getElementById('breadthEvoGrid');
  evoEl.innerHTML = (interp.evolution || []).map(e => `
    <div class="evo-pill">
      <div class="evo-lbl">${e.label}</div>
      <div class="evo-val" style="color:${e.tone === 'bullish' ? '#34d399' : (e.tone === 'bearish' ? '#f87171' : (e.tone === 'caution' ? '#fbbf24' : '#f1f5f9'))}">${e.value}</div>
      <div class="evo-delta">${e.delta}</div>
    </div>
  `).join('');

  const rows = data.rows || [];
  if (rows.length) {
    const latest = rows[0];
    const adTot = Math.max(1, (latest.advancing || 0) + (latest.declining || 0));
    const advPct = (100 * (latest.advancing || 0) / adTot);
    const decPct = 100 - advPct;
    const hlTot = Math.max(1, (latest.new_high_52w || 0) + (latest.new_low_52w || 0));
    const nhPct = (100 * (latest.new_high_52w || 0) / hlTot);
    const nlPct = 100 - nhPct;
    document.getElementById('breadthBarsRow').style.display = 'flex';
    document.getElementById('advLbl').textContent = `Advancing ${advPct.toFixed(1)}% (${(latest.advancing||0).toLocaleString()})`;
    document.getElementById('decLbl').textContent = `Declining ${decPct.toFixed(1)}% (${(latest.declining||0).toLocaleString()})`;
    document.getElementById('advBar').style.width = `${advPct}%`;
    document.getElementById('decBar').style.width = `${decPct}%`;
    document.getElementById('nhLbl').textContent = `52W High ${nhPct.toFixed(1)}% (${(latest.new_high_52w||0).toLocaleString()})`;
    document.getElementById('nlLbl').textContent = `52W Low ${nlPct.toFixed(1)}% (${(latest.new_low_52w||0).toLocaleString()})`;
    document.getElementById('nhBar').style.width = `${nhPct}%`;
    document.getElementById('nlBar').style.width = `${nlPct}%`;
  }

  const clsUp4 = v => v >= 700 ? 'c-g3' : (v >= 400 ? 'c-g2' : (v >= 280 ? 'c-g1' : ''));
  const clsDn4 = v => v >= 700 ? 'c-r3' : (v >= 400 ? 'c-r2' : (v >= 280 ? 'c-r1' : ''));
  const clsR5  = v => v >= 2.5 ? 'c-g3' : (v >= 1.5 ? 'c-g2' : (v >= 1.15 ? 'c-g1' : (v <= 0.5 ? 'c-r3' : (v <= 0.85 ? 'c-r2' : (v < 1.0 ? 'c-r1' : '')))));
  const clsR10 = v => v >= 1.8 ? 'c-g3' : (v >= 1.25 ? 'c-g2' : (v >= 1.05 ? 'c-g1' : (v <= 0.65 ? 'c-r3' : (v <= 0.85 ? 'c-r2' : (v < 1.0 ? 'c-r1' : '')))));
  const clsUpQ = (u, d) => u >= 450 ? 'c-g2' : (u > d * 1.4 ? 'c-g1' : '');
  const clsDnQ = (d, u) => d >= 550 ? 'c-r3' : (d >= 380 ? 'c-r2' : (d > u * 1.5 ? 'c-r1' : ''));
  const clsUpM = v => v >= 220 ? 'c-g2' : (v >= 150 ? 'c-g1' : '');
  const clsDnM = v => v >= 350 ? 'c-r3' : (v >= 220 ? 'c-r2' : (v >= 150 ? 'c-r1' : ''));
  const clsDn50 = v => v >= 30 ? 'c-r3' : (v >= 18 ? 'c-r1' : '');
  const clsUp34 = (u, d) => u >= 800 ? 'c-g2' : (u > d * 1.2 ? 'c-g1' : '');
  const clsDn34 = (d, u) => d >= 850 ? 'c-r3' : (d >= 600 ? 'c-r2' : (d > u * 1.2 ? 'c-r1' : ''));
  const clsP50  = v => v >= 70 ? 'c-g2' : (v <= 30 ? 'c-r3' : (v <= 38 ? 'c-r1' : ''));

  const body = document.getElementById('breadthBody');
  if (!rows.length) {
    body.innerHTML = `<tr><td colspan="17" style="padding:32px;color:var(--dim);">No breadth rows available.</td></tr>`;
    return;
  }
  body.innerHTML = rows.map(r => `
    <tr>
      <td style="text-align:left;padding-left:10px;color:#e2e8f0;font-weight:600;">${r.date}</td>
      <td class="${clsUp4(r.up_4pct)}">${r.up_4pct}</td>
      <td class="${clsDn4(r.down_4pct)}">${r.down_4pct}</td>
      <td class="${clsR5(r.ratio_5d)}">${Number(r.ratio_5d).toFixed(2)}</td>
      <td class="${clsR10(r.ratio_10d)}">${Number(r.ratio_10d).toFixed(2)}</td>
      <td class="${clsUpQ(r.up_25_q, r.down_25_q)}">${r.up_25_q}</td>
      <td class="${clsDnQ(r.down_25_q, r.up_25_q)}">${r.down_25_q}</td>
      <td class="${clsUpM(r.up_25_m)}">${r.up_25_m}</td>
      <td class="${clsDnM(r.down_25_m)}">${r.down_25_m}</td>
      <td>${r.up_50_m}</td>
      <td class="${clsDn50(r.down_50_m)}">${r.down_50_m}</td>
      <td class="${clsUp34(r.up_13_34d, r.down_13_34d)}">${r.up_13_34d}</td>
      <td class="${clsDn34(r.down_13_34d, r.up_13_34d)}">${r.down_13_34d}</td>
      <td>${r.ext_10x_atr}</td>
      <td class="${clsP50(r.pct_above_50dma)}">${Number(r.pct_above_50dma).toFixed(1)}%</td>
      <td style="color:var(--muted);">${(r.universe_size || 0).toLocaleString()}</td>
      <td style="color:#e2e8f0;">${r.spx_close != null ? Number(r.spx_close).toLocaleString(undefined, {minimumFractionDigits:2, maximumFractionDigits:2}) : '—'}</td>
    </tr>
  `).join('');
}

function switchView(view) {
  document.querySelectorAll('.view-tab').forEach(t => t.classList.toggle('active', t.dataset.view === view));
  document.getElementById('viewChart').classList.toggle('active', view === 'chart');
  document.getElementById('viewRadar').classList.toggle('active', view === 'radar');
  document.getElementById('viewBreadth').classList.toggle('active', view === 'breadth');
  if (view === 'chart') setTimeout(drawAllCharts, 20);
  if (view === 'breadth' && !state.breadth) loadBreadth(false);
}
document.querySelectorAll('.view-tab').forEach(t => t.addEventListener('click', () => switchView(t.dataset.view)));

document.getElementById('recomputeBreadthBtn').addEventListener('click', async () => {
  const btn = document.getElementById('recomputeBreadthBtn');
  btn.disabled = true;
  btn.textContent = '↻ Computing…';
  try {
    await loadBreadth(true);
  } finally {
    btn.disabled = false;
    btn.textContent = '↻ Recompute Breadth';
  }
});

document.querySelectorAll('#radarGroupFilters .f-pill').forEach(b => {
  b.addEventListener('click', () => {
    document.querySelectorAll('#radarGroupFilters .f-pill').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    state.radarGroup = b.dataset.group;
    renderRadar();
  });
});
document.querySelectorAll('#radarBiasFilters .f-pill').forEach(b => {
  b.addEventListener('click', () => {
    document.querySelectorAll('#radarBiasFilters .f-pill').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    state.radarBias = b.dataset.bias;
    renderRadar();
  });
});

document.getElementById('refreshBtn').addEventListener('click', async () => {
  const btn = document.getElementById('refreshBtn');
  btn.disabled = true;
  btn.textContent = '↻ Fetching…';
  try {
    await fetch('/api/refresh', { method: 'POST' });
    await loadContract(state.symbol, state.years);
    await loadRadar();
  } finally {
    btn.disabled = false;
    btn.textContent = '↻ Refresh';
  }
});

window.addEventListener('resize', drawAllCharts);
bindHover('netCanvas');
bindHover('oiCanvas');
init();
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local CFTC COT Dashboard & Situation Interpreter (Port 8795)")
    parser.add_argument("--port", type=int, default=PORT, help="Port to listen on (default 8795)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host to bind (default 127.0.0.1)")
    args = parser.parse_args()

    # Warm cache on startup so first browser load is instant
    try:
        df = ce.load_cot_data()
        latest = str(df["report_date"].max()) if not df.empty else "none"
        print(f"[serve_cot] Loaded {len(df):,} CFTC COT rows (latest report: {latest})")
    except Exception as exc:
        print(f"[serve_cot] Warning: initial CFTC fetch failed ({exc}); will retry on demand.")

    print(f"[serve_cot] Listening on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
