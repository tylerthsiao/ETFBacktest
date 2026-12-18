import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# AI & Infrastructure - 200-Day SMA Supply Chain Mean-Reversion Backtest
# ---------------------------------------------------------
DATA_START = "2023-07-01"   # Extra history so 200-day SMA is ready by May 2024
EVAL_START = "2024-05-22"   # Standard start date (auto-aligns per ETF launch)
END_DATE = "2026-12-18"

RISK_FREE_RATE = 0.04
SIMULATED_ETF_FEE = 0.0065  # 0.65% annual expense ratio
SMA_WINDOW = 200
TOP_N_DISCOUNTED = 5        # Buy up to 5 supply-chain stocks below 200D SMA

THEME_NAME = "AI & Infrastructure"
UNIVERSE = ['NVDA', 'AMD', 'AVGO', 'MRVL', 'ANET', 'VRT', 'EQIX', 'MSFT', 'GOOGL', 'AMZN', 'META', 'PLTR']
BENCHMARKS = ['AIS', 'ARTY', 'CHAT', 'AIQ', 'AGIX']
DEFENSIVE_PROXY = "XLK"

ALL_TICKERS = list(set(UNIVERSE + BENCHMARKS + [DEFENSIVE_PROXY]))

# ---------------------------------------------------------
# 1. DATA DOWNLOAD & CLEANING
# ---------------------------------------------------------
print(f"Downloading data for {THEME_NAME} ({len(ALL_TICKERS)} tickers)...")
raw_data = yf.download(ALL_TICKERS, start=DATA_START, end=END_DATE, progress=False)
raw_prices = raw_data["Close"] if isinstance(raw_data.columns, pd.MultiIndex) else raw_data

missing = [col for col in raw_prices.columns if raw_prices[col].dropna().empty]
if missing:
    print(f"Note: Dropped unavailable/delisted tickers: {missing}")
    raw_prices = raw_prices.drop(columns=missing)

raw_prices = raw_prices.ffill()
daily_returns = raw_prices.pct_change()

VALID_UNIVERSE = [t for t in UNIVERSE if t in raw_prices.columns]
VALID_BENCHMARKS = [b for b in BENCHMARKS if b in raw_prices.columns]
HAS_DEFENSIVE = DEFENSIVE_PROXY in raw_prices.columns

# ---------------------------------------------------------
# 2. 200-DAY SMA MEAN-REVERSION BACKTEST ENGINE
# ---------------------------------------------------------
def run_200sma_dip():
    all_cols = VALID_UNIVERSE + ([DEFENSIVE_PROXY] if HAS_DEFENSIVE else [])
    eval_rets = daily_returns.loc[EVAL_START:].copy()
    port_rets = pd.Series(index=eval_rets.index, dtype=float)
    current_w = pd.Series(0.0, index=all_cols)
    daily_fee = SIMULATED_ETF_FEE / 252.0
    prev_month = None
    rebalance_log = []

    for date, row in eval_rets.iterrows():
        curr_month = date.to_period("M")
        if curr_month != prev_month:
            hist = raw_prices.loc[:date, VALID_UNIVERSE].iloc[:-1]
            if len(hist) >= SMA_WINDOW:
                latest = hist.iloc[-1]
                sma200 = hist.iloc[-SMA_WINDOW:].mean()
                pct_from_sma = (latest / sma200) - 1.0

                below = pct_from_sma[pct_from_sma < 0].dropna()
                picks = below.nsmallest(TOP_N_DISCOUNTED).index.tolist()

                w = pd.Series(0.0, index=all_cols)
                if len(picks) > 0:
                    slots = max(len(picks), 3)
                    for t in picks:
                        w[t] = 1.0 / slots
                    if HAS_DEFENSIVE:
                        w[DEFENSIVE_PROXY] = 1.0 - w.sum()
                elif HAS_DEFENSIVE:
                    w[DEFENSIVE_PROXY] = 1.0

                current_w = w
                pick_summary = {t: f"{pct_from_sma[t]*100:.1f}% vs 200D SMA" for t in picks}
                rebalance_log.append((date.strftime("%Y-%m-%d"), pick_summary))

            prev_month = curr_month

        r_day = row[all_cols].fillna(0.0)
        p_ret = (current_w * r_day).sum() - daily_fee
        port_rets.loc[date] = p_ret
        if (1 + p_ret) != 0:
            current_w = current_w * (1 + r_day) / (1 + p_ret + daily_fee)

    return port_rets, rebalance_log

strat_ret, log = run_200sma_dip()

# ---------------------------------------------------------
# 3. PERFORMANCE METRICS
# ---------------------------------------------------------
def calc_stats(r_series):
    r = r_series.dropna()
    if len(r) < 10:
        return None
    cum = (1 + r).cumprod()
    years = max(len(r) / 252.0, 0.01)
    cagr = (cum.iloc[-1] ** (1 / years)) - 1
    vol = r.std() * np.sqrt(252)
    sharpe = (cagr - RISK_FREE_RATE) / vol if vol != 0 else np.nan
    max_dd = ((cum - cum.cummax()) / cum.cummax()).min()
    return {
        "Total Ret": f"{(cum.iloc[-1] - 1) * 100:.1f}%",
        "CAGR": f"{cagr * 100:.2f}%",
        "Vol": f"{vol * 100:.2f}%",
        "Sharpe": f"{sharpe:.2f}",
        "Max DD": f"{max_dd * 100:.2f}%"
    }

comp = {f"200D SMA {THEME_NAME} (Custom)": strat_ret}
if HAS_DEFENSIVE:
    comp[f"Sector Proxy ({DEFENSIVE_PROXY})"] = daily_returns.loc[EVAL_START:, DEFENSIVE_PROXY]
for b in VALID_BENCHMARKS:
    comp[f"ETF Benchmark ({b})"] = daily_returns.loc[EVAL_START:, b]

results_df = pd.DataFrame(comp).dropna(subset=[f"200D SMA {THEME_NAME} (Custom)"])

print(f"\n=== MONTHLY 200-DAY SMA DIP SELECTIONS: {THEME_NAME.upper()} ===")
for dt, picks in log:
    print(f"{dt}: {picks}")

rows = []
for col in results_df.columns:
    st = calc_stats(results_df[col])
    if st:
        first_dt = results_df[col].dropna().index[0].strftime("%Y-%m-%d")
        rows.append({"Strategy / ETF": col, "Start": first_dt, **st})

print(f"\n=== PERFORMANCE SUMMARY: {THEME_NAME.upper()} ===")
print(pd.DataFrame(rows).set_index("Strategy / ETF").to_string())

# ---------------------------------------------------------
# 4. VISUALIZATION: GROWTH OF $100 & DRAWDOWNS
# ---------------------------------------------------------
cum_returns = (1 + results_df.fillna(0)).cumprod() * 100
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), gridspec_kw={'height_ratios': [2, 1]}, sharex=True)

for col in cum_returns.columns:
    lw = 2.8 if "200D SMA" in col else 1.5
    ax1.plot(cum_returns.index, cum_returns[col], label=col, linewidth=lw)

ax1.set_title(f"{THEME_NAME}: 200D SMA Supply Chain Strategy vs. ETFs (Growth of $100)", fontsize=13, fontweight="bold")
ax1.set_ylabel("Portfolio Value ($)")
ax1.legend(loc="upper left", fontsize=9)
ax1.grid(True, alpha=0.3)

for col in cum_returns.columns:
    dd = (cum_returns[col] / cum_returns[col].cummax() - 1) * 100
    lw = 2.2 if "200D SMA" in col else 1.2
    ax2.plot(dd.index, dd, label=col, linewidth=lw)

ax2.set_title("Drawdown (%) from Peak", fontsize=11)
ax2.set_ylabel("Drawdown (%)")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
