"""
ETF / Stock Weekly Investing Backtester
=======================================
Strategies supported:
  1. DCA          – invest a fixed dollar amount every week
  2. MOMENTUM     – invest only when price > N-week moving average
  3. VALUE_AVG    – top up (or skip) to keep portfolio growing at a target rate
  4. RSI_FILTER   – invest only when RSI < oversold threshold

Data source:
  • If yfinance is installed and internet is available, real price data is fetched.
  • Otherwise synthetic OHLCV data (GBM) is generated so the framework still runs.

Output: backtest_results.xlsx   (multi-sheet, fully formatted)
"""

import sys
import math
import random
import warnings
import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import (
    Font, PatternFill, Alignment, Border, Side, numbers
)
from openpyxl.utils import get_column_letter
from openpyxl.chart import LineChart, Reference
from openpyxl.chart.series import DataPoint

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG  – edit these to change what gets tested
# ─────────────────────────────────────────────────────────────────────────────
TICKERS = ["SPY", "QQQ", "VTI", "AAPL", "MSFT"]
START_DATE = "2015-01-01"
END_DATE   = "2024-12-31"
WEEKLY_INVESTMENT = 100.0          # $ invested each eligible week
VALUE_AVG_TARGET_GROWTH = 100.0    # $ target portfolio growth per week (VALUE_AVG)
MA_WINDOW   = 20                   # weeks for momentum MA
RSI_WINDOW  = 14                   # weeks for RSI calculation
RSI_OVERSOLD = 40                  # RSI threshold (invest when RSI < this)
OUTPUT_FILE = "/mnt/user-data/outputs/backtest_results.xlsx"

# ─────────────────────────────────────────────────────────────────────────────
# COLOUR PALETTE (openpyxl hex, no leading #)
# ─────────────────────────────────────────────────────────────────────────────
C_HEADER_BG   = "1F3864"   # dark navy
C_HEADER_FG   = "FFFFFF"
C_SUBHEAD_BG  = "2F75B6"   # medium blue
C_SUBHEAD_FG  = "FFFFFF"
C_ALT_ROW     = "EBF3FB"   # light blue alternating row
C_POS         = "375623"   # dark green text
C_NEG         = "9C0006"   # dark red text
C_POS_FILL    = "C6EFCE"   # light green fill
C_NEG_FILL    = "FFC7CE"   # light red fill
C_INPUT_FG    = "0000FF"   # blue = hardcoded inputs
C_FORMULA_FG  = "000000"   # black = formulas
C_BORDER      = "BDD7EE"

THIN_BORDER = Border(
    left  =Side(style="thin", color=C_BORDER),
    right =Side(style="thin", color=C_BORDER),
    top   =Side(style="thin", color=C_BORDER),
    bottom=Side(style="thin", color=C_BORDER),
)

# ─────────────────────────────────────────────────────────────────────────────
# DATA LAYER
# ─────────────────────────────────────────────────────────────────────────────

def fetch_price_data(ticker: str, start: str, end: str) -> pd.Series:
    """Return a weekly closing-price Series indexed by date."""
    try:
        import yfinance as yf
        raw = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        if raw.empty:
            raise ValueError("Empty download")
        weekly = raw["Close"].resample("W-FRI").last().dropna()
        weekly.name = ticker
        return weekly
    except Exception:
        return _synthetic_prices(ticker, start, end)


def _synthetic_prices(ticker: str, start: str, end: str) -> pd.Series:
    """GBM-based synthetic weekly prices, deterministic per ticker."""
    seed = sum(ord(c) for c in ticker)
    rng  = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="W-FRI")
    n = len(dates)
    mu    = 0.10 / 52          # ~10% annual drift
    sigma = 0.18 / math.sqrt(52)
    returns = rng.normal(mu, sigma, n)
    prices  = 100.0 * np.exp(np.cumsum(returns))
    return pd.Series(prices, index=dates, name=ticker)


# ─────────────────────────────────────────────────────────────────────────────
# INDICATORS
# ─────────────────────────────────────────────────────────────────────────────

def moving_average(prices: pd.Series, window: int) -> pd.Series:
    return prices.rolling(window).mean()


def rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    delta = prices.diff()
    gain  = delta.clip(lower=0).rolling(window).mean()
    loss  = (-delta.clip(upper=0)).rolling(window).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


# ─────────────────────────────────────────────────────────────────────────────
# STRATEGIES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TradeLog:
    date: datetime.date
    price: float
    invested: float
    shares_bought: float
    shares_held: float
    portfolio_value: float
    total_invested: float


def run_dca(prices: pd.Series, weekly_amount: float) -> Tuple[List[TradeLog], pd.DataFrame]:
    """Dollar-Cost Averaging – invest every week unconditionally."""
    shares = 0.0
    total_invested = 0.0
    log = []
    for date, price in prices.items():
        shares_bought = weekly_amount / price
        shares += shares_bought
        total_invested += weekly_amount
        log.append(TradeLog(date.date(), price, weekly_amount, shares_bought,
                            shares, shares * price, total_invested))
    return log, _to_df(log)


def run_momentum(prices: pd.Series, weekly_amount: float,
                 ma_window: int) -> Tuple[List[TradeLog], pd.DataFrame]:
    """Invest only when price is above its MA (trend following)."""
    ma = moving_average(prices, ma_window)
    shares = 0.0
    total_invested = 0.0
    log = []
    for date, price in prices.items():
        ma_val = ma.get(date)
        if pd.isna(ma_val):
            invested = 0.0
        else:
            invested = weekly_amount if price > ma_val else 0.0
        shares_bought = invested / price if invested > 0 else 0.0
        shares += shares_bought
        total_invested += invested
        log.append(TradeLog(date.date(), price, invested, shares_bought,
                            shares, shares * price, total_invested))
    return log, _to_df(log)


def run_value_avg(prices: pd.Series, target_weekly_growth: float) -> Tuple[List[TradeLog], pd.DataFrame]:
    """Value Averaging – top up so portfolio hits the target value each week."""
    shares = 0.0
    total_invested = 0.0
    target_value = 0.0
    log = []
    for i, (date, price) in enumerate(prices.items()):
        target_value += target_weekly_growth
        current_value = shares * price
        invest_needed = max(0.0, target_value - current_value)   # never sell
        shares_bought = invest_needed / price if invest_needed > 0 else 0.0
        shares += shares_bought
        total_invested += invest_needed
        log.append(TradeLog(date.date(), price, invest_needed, shares_bought,
                            shares, shares * price, total_invested))
    return log, _to_df(log)


def run_rsi_filter(prices: pd.Series, weekly_amount: float,
                   rsi_window: int, oversold: float) -> Tuple[List[TradeLog], pd.DataFrame]:
    """Invest only when RSI < oversold threshold (buy the dip)."""
    rsi_series = rsi(prices, rsi_window)
    shares = 0.0
    total_invested = 0.0
    log = []
    for date, price in prices.items():
        rsi_val = rsi_series.get(date)
        if pd.isna(rsi_val):
            invested = 0.0
        else:
            invested = weekly_amount if rsi_val < oversold else 0.0
        shares_bought = invested / price if invested > 0 else 0.0
        shares += shares_bought
        total_invested += invested
        log.append(TradeLog(date.date(), price, invested, shares_bought,
                            shares, shares * price, total_invested))
    return log, _to_df(log)


def _to_df(log: List[TradeLog]) -> pd.DataFrame:
    return pd.DataFrame([vars(t) for t in log])


# ─────────────────────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(df: pd.DataFrame, ticker: str, strategy: str) -> dict:
    if df["total_invested"].iloc[-1] == 0:
        return {}
    total_invested   = df["total_invested"].iloc[-1]
    final_value      = df["portfolio_value"].iloc[-1]
    total_return_pct = (final_value - total_invested) / total_invested * 100
    n_weeks          = len(df)
    n_years          = n_weeks / 52
    # CAGR on invested capital
    cagr = ((final_value / total_invested) ** (1 / n_years) - 1) * 100 if n_years > 0 else 0

    port_values = df["portfolio_value"]
    roll_max    = port_values.cummax()
    drawdowns   = (port_values - roll_max) / roll_max * 100
    max_drawdown = drawdowns.min()

    weekly_returns = port_values.pct_change().dropna()
    sharpe = (weekly_returns.mean() / weekly_returns.std() * math.sqrt(52)
              if weekly_returns.std() > 0 else 0)

    weeks_invested = (df["invested"] > 0).sum()

    return {
        "Ticker"            : ticker,
        "Strategy"          : strategy,
        "Start Date"        : df["date"].iloc[0],
        "End Date"          : df["date"].iloc[-1],
        "Weeks Tested"      : n_weeks,
        "Weeks Invested"    : weeks_invested,
        "Total Invested ($)": round(total_invested, 2),
        "Final Value ($)"   : round(final_value, 2),
        "Total Return (%)"  : round(total_return_pct, 2),
        "CAGR (%)"          : round(cagr, 2),
        "Max Drawdown (%)"  : round(max_drawdown, 2),
        "Sharpe Ratio"      : round(sharpe, 3),
    }


# ─────────────────────────────────────────────────────────────────────────────
# EXCEL HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def hdr_cell(ws, row, col, value, size=11, bold=True,
             bg=C_HEADER_BG, fg=C_HEADER_FG, wrap=False):
    c = ws.cell(row=row, column=col, value=value)
    c.font      = Font(name="Arial", bold=bold, size=size, color=fg)
    c.fill      = PatternFill("solid", fgColor=bg)
    c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=wrap)
    c.border    = THIN_BORDER
    return c


def data_cell(ws, row, col, value, bold=False, color=C_FORMULA_FG,
              num_fmt=None, bg=None, align="right"):
    c = ws.cell(row=row, column=col, value=value)
    c.font      = Font(name="Arial", bold=bold, size=10, color=color)
    c.alignment = Alignment(horizontal=align, vertical="center")
    c.border    = THIN_BORDER
    if num_fmt:
        c.number_format = num_fmt
    if bg:
        c.fill = PatternFill("solid", fgColor=bg)
    return c


def pct_color(ws, row, col, value):
    """Write a % value with red/green conditional color + fill."""
    fg = C_POS if value >= 0 else C_NEG
    bg = C_POS_FILL if value >= 0 else C_NEG_FILL
    data_cell(ws, row, col, value / 100, bold=True, color=fg, bg=bg,
              num_fmt='0.00%;(0.00%)')


def autofit(ws, min_w=8, max_w=40):
    for col_cells in ws.columns:
        length = max(
            len(str(c.value)) if c.value is not None else 0
            for c in col_cells
        )
        ws.column_dimensions[get_column_letter(col_cells[0].column)].width = \
            min(max(length + 2, min_w), max_w)


# ─────────────────────────────────────────────────────────────────────────────
# SHEET WRITERS
# ─────────────────────────────────────────────────────────────────────────────

def write_cover(wb: openpyxl.Workbook):
    ws = wb.create_sheet("Cover", 0)
    ws.sheet_view.showGridLines = False
    ws.column_dimensions["A"].width = 4
    ws.column_dimensions["B"].width = 50
    ws.column_dimensions["C"].width = 30

    ws.merge_cells("B2:C2")
    t = ws["B2"]
    t.value     = "ETF & Stock Weekly Investing Backtester"
    t.font      = Font(name="Arial", bold=True, size=20, color=C_HEADER_BG)
    t.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[2].height = 36

    ws.merge_cells("B3:C3")
    s = ws["B3"]
    s.value     = f"Back-test period: {START_DATE}  →  {END_DATE}"
    s.font      = Font(name="Arial", italic=True, size=12, color="595959")
    s.alignment = Alignment(horizontal="center")

    rows = [
        ("Tickers Tested",     ", ".join(TICKERS)),
        ("Weekly Investment",  f"${WEEKLY_INVESTMENT:,.0f}"),
        ("Strategies",         "DCA · Momentum · Value Avg · RSI Filter"),
        ("MA Window",          f"{MA_WINDOW} weeks"),
        ("RSI Window / Level", f"{RSI_WINDOW} weeks / <{RSI_OVERSOLD}"),
        ("Output Generated",   datetime.date.today().strftime("%B %d, %Y")),
    ]
    for i, (label, val) in enumerate(rows, start=5):
        data_cell(ws, i, 2, label, bold=True, color=C_SUBHEAD_BG, align="left")
        data_cell(ws, i, 3, val,   bold=False, align="left")

    ws.freeze_panes = None


def write_assumptions(wb: openpyxl.Workbook):
    ws = wb.create_sheet("Assumptions")
    ws.sheet_view.showGridLines = False

    hdr_cell(ws, 1, 1, "Parameter", bg=C_HEADER_BG)
    hdr_cell(ws, 1, 2, "Value",     bg=C_HEADER_BG)
    hdr_cell(ws, 1, 3, "Notes",     bg=C_HEADER_BG)

    rows = [
        ("Tickers",                   ", ".join(TICKERS),             "Comma-separated list of symbols"),
        ("Start Date",                START_DATE,                      "YYYY-MM-DD"),
        ("End Date",                  END_DATE,                        "YYYY-MM-DD"),
        ("Weekly Investment ($)",     WEEKLY_INVESTMENT,               "Fixed $ per eligible week (DCA / Momentum / RSI)"),
        ("Value Avg Target Growth ($)", VALUE_AVG_TARGET_GROWTH,      "$ target increase in portfolio value per week"),
        ("Momentum MA Window (wks)",  MA_WINDOW,                       "Invest when price > this-week MA"),
        ("RSI Window (wks)",          RSI_WINDOW,                      "Lookback period for RSI calculation"),
        ("RSI Oversold Threshold",    RSI_OVERSOLD,                    "Invest when RSI is below this level"),
    ]
    for i, (param, val, note) in enumerate(rows, start=2):
        bg = C_ALT_ROW if i % 2 == 0 else None
        data_cell(ws, i, 1, param, bold=True,  align="left",  bg=bg)
        data_cell(ws, i, 2, val,   bold=False, align="center", bg=bg,
                  color=C_INPUT_FG)
        data_cell(ws, i, 3, note,  bold=False, align="left",  bg=bg)

    ws.column_dimensions["A"].width = 35
    ws.column_dimensions["B"].width = 20
    ws.column_dimensions["C"].width = 55


def write_summary(wb: openpyxl.Workbook, all_metrics: List[dict]):
    ws = wb.create_sheet("Summary")
    ws.sheet_view.showGridLines = False

    ws.merge_cells("A1:L1")
    t = ws["A1"]
    t.value     = "Backtest Summary – All Strategies & Tickers"
    t.font      = Font(name="Arial", bold=True, size=14, color=C_HEADER_FG)
    t.fill      = PatternFill("solid", fgColor=C_HEADER_BG)
    t.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 28

    cols = list(all_metrics[0].keys()) if all_metrics else []
    for j, col in enumerate(cols, start=1):
        hdr_cell(ws, 2, j, col, bg=C_SUBHEAD_BG, size=10, wrap=True)
    ws.row_dimensions[2].height = 30

    for i, m in enumerate(all_metrics, start=3):
        bg = C_ALT_ROW if i % 2 == 0 else None
        for j, (key, val) in enumerate(m.items(), start=1):
            if key in ("Total Return (%)", "CAGR (%)", "Max Drawdown (%)"):
                pct_color(ws, i, j, val)
            elif key in ("Total Invested ($)", "Final Value ($)"):
                data_cell(ws, i, j, val, num_fmt='"$"#,##0.00', bg=bg)
            elif isinstance(val, float):
                data_cell(ws, i, j, val, num_fmt="0.000", bg=bg)
            elif isinstance(val, int):
                data_cell(ws, i, j, val, num_fmt="#,##0", bg=bg)
            else:
                data_cell(ws, i, j, str(val), align="left", bg=bg)

    ws.freeze_panes = "A3"
    autofit(ws)


def write_detail_sheet(wb: openpyxl.Workbook, ticker: str,
                       strategy: str, df: pd.DataFrame, metrics: dict):
    sheet_name = f"{ticker}_{strategy[:3].upper()}"[:31]
    ws = wb.create_sheet(sheet_name)
    ws.sheet_view.showGridLines = False

    # ── title ──
    n_cols = len(df.columns)
    ws.merge_cells(f"A1:{get_column_letter(n_cols)}1")
    t = ws["A1"]
    t.value     = f"{ticker} – {strategy}"
    t.font      = Font(name="Arial", bold=True, size=13, color=C_HEADER_FG)
    t.fill      = PatternFill("solid", fgColor=C_HEADER_BG)
    t.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 26

    # ── metrics sidebar ──
    ws.merge_cells("J2:L2")
    hdr_cell(ws, 2, 10, "Performance Metrics", bg=C_SUBHEAD_BG, size=10)
    skip = {"Ticker", "Strategy"}
    mrow = 3
    for k, v in metrics.items():
        if k in skip:
            continue
        data_cell(ws, mrow, 10, k,   bold=True,  align="left")
        if isinstance(v, float) and "%" in k:
            pct_color(ws, mrow, 11, v)
        elif isinstance(v, float) and "$" in k:
            data_cell(ws, mrow, 11, v, num_fmt='"$"#,##0.00')
        else:
            data_cell(ws, mrow, 11, v, align="left" if isinstance(v, str) else "right")
        mrow += 1

    # ── column headers ──
    nice_names = {
        "date": "Date", "price": "Price ($)", "invested": "Invested ($)",
        "shares_bought": "Shares Bought", "shares_held": "Shares Held",
        "portfolio_value": "Portfolio Value ($)", "total_invested": "Total Invested ($)",
    }
    for j, col in enumerate(df.columns, start=1):
        hdr_cell(ws, 2, j, nice_names.get(col, col), bg=C_SUBHEAD_BG, size=10)

    # ── data rows ──
    fmt_map = {
        "price":           '"$"#,##0.00',
        "invested":        '"$"#,##0.00',
        "shares_bought":   "0.0000",
        "shares_held":     "0.0000",
        "portfolio_value": '"$"#,##0.00',
        "total_invested":  '"$"#,##0.00',
    }
    for i, row in enumerate(df.itertuples(index=False), start=3):
        bg = C_ALT_ROW if i % 2 == 0 else None
        for j, col in enumerate(df.columns, start=1):
            val = getattr(row, col)
            if col == "date":
                data_cell(ws, i, j, str(val), align="center", bg=bg)
            else:
                data_cell(ws, i, j, val, num_fmt=fmt_map.get(col), bg=bg)

    ws.freeze_panes = "A3"
    autofit(ws, min_w=10)

    # ── mini line chart: portfolio value ──
    chart = LineChart()
    chart.title  = f"{ticker} {strategy} – Portfolio Value"
    chart.y_axis.title = "Value ($)"
    chart.x_axis.title = "Week"
    chart.style  = 10
    chart.height = 12
    chart.width  = 24

    pv_col = list(df.columns).index("portfolio_value") + 1
    ti_col = list(df.columns).index("total_invested") + 1
    n_rows = len(df)

    data_ref1 = Reference(ws, min_col=pv_col, min_row=2, max_row=n_rows + 2)
    data_ref2 = Reference(ws, min_col=ti_col, min_row=2, max_row=n_rows + 2)
    chart.add_data(data_ref1, titles_from_data=True)
    chart.add_data(data_ref2, titles_from_data=True)
    chart.series[0].graphicalProperties.line.solidFill = "2F75B6"
    chart.series[1].graphicalProperties.line.solidFill = "FF6600"
    chart.series[1].graphicalProperties.line.dashDot   = "dash"

    ws.add_chart(chart, f"M{mrow + 2}")


def write_comparison_chart_sheet(wb: openpyxl.Workbook,
                                 pivot: pd.DataFrame, metric: str):
    """Bar-chart sheet comparing all strategies for a given metric."""
    ws = wb.create_sheet(f"Chart_{metric[:12]}")
    ws.sheet_view.showGridLines = False

    # write pivot table starting at A1
    ws.cell(1, 1, "Ticker \\ Strategy")
    for j, strat in enumerate(pivot.columns, start=2):
        hdr_cell(ws, 1, j, strat, bg=C_SUBHEAD_BG, size=10)
    for i, (idx, row) in enumerate(pivot.iterrows(), start=2):
        data_cell(ws, i, 1, idx, bold=True, align="left")
        for j, val in enumerate(row, start=2):
            pct_color(ws, i, j, val) if "%" in metric else \
                data_cell(ws, i, j, val, num_fmt='"$"#,##0.00')

    n_rows = len(pivot) + 1
    n_cols = len(pivot.columns) + 1

    from openpyxl.chart import BarChart
    chart = BarChart()
    chart.type   = "col"
    chart.title  = f"{metric} by Ticker & Strategy"
    chart.y_axis.title = metric
    chart.style  = 10
    chart.height = 14
    chart.width  = 26

    data_ref = Reference(ws, min_col=2, max_col=n_cols,
                         min_row=1, max_row=n_rows)
    cats_ref = Reference(ws, min_col=1, min_row=2, max_row=n_rows)
    chart.add_data(data_ref, titles_from_data=True)
    chart.set_categories(cats_ref)
    ws.add_chart(chart, f"A{n_rows + 3}")
    autofit(ws)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  ETF / Stock Weekly Investing Backtester")
    print("=" * 60)

    all_metrics: List[dict] = []
    detail_data: Dict[Tuple[str, str], pd.DataFrame] = {}

    strategies = {
        "DCA":         lambda p: run_dca(p, WEEKLY_INVESTMENT),
        "Momentum":    lambda p: run_momentum(p, WEEKLY_INVESTMENT, MA_WINDOW),
        "Value Avg":   lambda p: run_value_avg(p, VALUE_AVG_TARGET_GROWTH),
        "RSI Filter":  lambda p: run_rsi_filter(p, WEEKLY_INVESTMENT,
                                                RSI_WINDOW, RSI_OVERSOLD),
    }

    for ticker in TICKERS:
        print(f"\n[{ticker}] Fetching price data …")
        prices = fetch_price_data(ticker, START_DATE, END_DATE)
        print(f"  {len(prices)} weekly observations  "
              f"({prices.index[0].date()} → {prices.index[-1].date()})")

        for strat_name, strat_fn in strategies.items():
            _, df = strat_fn(prices)
            m = compute_metrics(df, ticker, strat_name)
            if m:
                all_metrics.append(m)
                detail_data[(ticker, strat_name)] = df
                print(f"  [{strat_name:12s}]  "
                      f"Invested ${m['Total Invested ($)']:>10,.0f}  →  "
                      f"Value ${m['Final Value ($)']:>10,.0f}  "
                      f"(Return: {m['Total Return (%)']:+.1f}%)")

    # ── Build Excel workbook ──────────────────────────────────────────────────
    print("\nBuilding Excel workbook …")
    wb = openpyxl.Workbook()
    wb.remove(wb.active)   # remove default blank sheet

    write_cover(wb)
    write_assumptions(wb)
    write_summary(wb, all_metrics)

    for (ticker, strat), df in detail_data.items():
        m = next(x for x in all_metrics
                 if x["Ticker"] == ticker and x["Strategy"] == strat)
        write_detail_sheet(wb, ticker, strat, df, m)

    # Comparison chart sheets
    metrics_df = pd.DataFrame(all_metrics)
    for metric in ["Total Return (%)", "CAGR (%)", "Final Value ($)"]:
        pivot = metrics_df.pivot(index="Ticker", columns="Strategy", values=metric)
        write_comparison_chart_sheet(wb, pivot, metric)

    wb.save(OUTPUT_FILE)
    print(f"\n✅  Saved → {OUTPUT_FILE}")
    print("    Sheets:", ", ".join(wb.sheetnames))


if __name__ == "__main__":
    main()
