import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. CONFIGURATION & UNIVERSE
# ---------------------------------------------------------
DATA_START = "2023-07-01"   # Extra ~10 months so 200-day SMA is ready by May 2024
EVAL_START = "2024-05-22"   # Aligned with live GLP-1 ETF inception dates
END_DATE = "2026-12-14"

RISK_FREE_RATE = 0.04
SIMULATED_ETF_FEE = 0.0065  # 0.65% annual expense ratio
SMA_WINDOW = 200            # 200-day Simple Moving Average
TOP_N_DISCOUNTED = 5        # Buy up to 5 stocks trading below their 200D SMA

# Quality GLP-1 + Supply Chain Universe (Profitable leaders so "dips" rebound)
UNIVERSE = [
    "LLY",     # Eli Lilly
    "NVO",     # Novo Nordisk
    "AMGN",    # Amgen
    "MCK",     # McKesson (Cold-chain distribution)
    "COR",     # Cencora (Specialty distribution)
    "CAH",     # Cardinal Health (Pharma logistics)
    "TMO",     # Thermo Fisher (Fill-finish & CDMO)
    "WST",     # West Pharmaceutical (Delivery components)
    "STVN",    # Stevanato Group (Vials/syringes)
    "LONN.SW", # Lonza Group (Peptide CDMO)
    "BDX",     # Becton Dickinson (Injection devices)
    "DHR",     # Danaher (Bioprocessing)
    "ISRG"     # Intuitive Surgical (Metabolic/bariatric medtech)
]

DEFENSIVE_PROXY = "XLV"
BENCHMARKS = ["HRTS", "OZEM", "THNR", "XLV"]
ALL_TICKERS = list(set(UNIVERSE + BENCHMARKS))

# ---------------------------------------------------------
# 2. DATA DOWNLOAD & CLEANING
# ---------------------------------------------------------
print("Downloading historical price data...")
raw_data = yf.download(ALL_TICKERS, start=DATA_START, end=END_DATE, progress=False)
raw_prices = raw_data["Close"] if isinstance(raw_data.columns, pd.MultiIndex) else raw_data

missing = [col for col in raw_prices.columns if raw_prices[col].dropna().empty]
if missing:
    print(f"Dropping unavailable tickers: {missing}")
    raw_prices = raw_prices.drop(columns=missing)

raw_prices = raw_prices.ffill()
daily_returns = raw_prices.pct_change()

VALID_UNIVERSE = [t for t in UNIVERSE if t in raw_prices.columns]
VALID_BENCH = [b for b in BENCHMARKS if b in raw_prices.columns]

# ---------------------------------------------------------
# 3. 200-DAY SMA MEAN-REVERSION BACKTEST ENGINE
# ---------------------------------------------------------
def run_200sma_dip_etf(prices_df, returns_df, universe, sma_days=200, top_n=5, annual_fee=0.0065):
    """
    Monthly Rebalanced 200-Day SMA Mean-Reversion Strategy:
    - Computes 200-day Simple Moving Average strictly using prior-day prices (no look-ahead bias).
    - Identifies stocks trading BELOW their 200-day SMA (Price < SMA_200).
    - Selects up to Top N stocks with the largest discount below their 200-day SMA.
    - Allocates unused slots (if < 3 stocks are below 200D SMA) into XLV.
    """
    eval_returns = returns_df.loc[EVAL_START:].copy()
    all_cols = universe + ([DEFENSIVE_PROXY] if DEFENSIVE_PROXY in prices_df.columns else [])
    portfolio_returns = pd.Series(index=eval_returns.index, dtype=float)
    current_weights = pd.Series(0.0, index=all_cols)
    daily_fee_drag = annual_fee / 252.0
    prev_month = None
    rebalance_log = []

    for date, row in eval_returns.iterrows():
        curr_month = date.to_period("M")
        
        # Rebalance on the first trading day of every month
        if curr_month != prev_month:
            hist_prices = prices_df.loc[:date, universe].iloc[:-1]
            
            if len(hist_prices) >= sma_days:
                latest_price = hist_prices.iloc[-1]
                sma_200 = hist_prices.iloc[-sma_days:].mean()
                
                # Percentage distance from 200-day SMA (negative = trading below 200D SMA)
                pct_from_sma = (latest_price / sma_200) - 1.0
                
                # Filter strictly for stocks BELOW their 200-day moving average
                below_sma = pct_from_sma[pct_from_sma < 0].dropna()
                
                # Pick the Top N most discounted stocks (most negative pct_from_sma)
                discounted_picks = below_sma.nsmallest(top_n).index.tolist()
                
                weights = pd.Series(0.0, index=all_cols)
                if len(discounted_picks) > 0:
                    # Equal weight among picks, using XLV if fewer than 3 stocks are on sale
                    slots = max(len(discounted_picks), 3)
                    per_stock_w = 1.0 / slots
                    for t in discounted_picks:
                        weights[t] = per_stock_w
                    if DEFENSIVE_PROXY in all_cols:
                        weights[DEFENSIVE_PROXY] = 1.0 - weights.sum()
                elif DEFENSIVE_PROXY in all_cols:
                    weights[DEFENSIVE_PROXY] = 1.0
                
                current_weights = weights
                
                # Log picks along with their % discount below 200D SMA
                pick_summary = {
                    t: f"{pct_from_sma[t]*100:.1f}% vs 200D SMA"
                    for t in discounted_picks
                }
                rebalance_log.append((date.strftime("%Y-%m-%d"), pick_summary))
            
            prev_month = curr_month

        valid_ret = row[all_cols].fillna(0.0)
        port_ret = (current_weights * valid_ret).sum() - daily_fee_drag
        portfolio_returns.loc[date] = port_ret

        if (1 + port_ret) != 0:
            current_weights = current_weights * (1 + valid_ret) / (1 + port_ret + daily_fee_drag)

    return portfolio_returns, rebalance_log

sma_ret, sma_log = run_200sma_dip_etf(
    raw_prices, daily_returns, VALID_UNIVERSE,
    sma_days=SMA_WINDOW, top_n=TOP_N_DISCOUNTED, annual_fee=SIMULATED_ETF_FEE
)

label_map = {
    "HRTS": "Tema Heart & Health (HRTS)",
    "OZEM": "Roundhill GLP-1 (OZEM)",
    "THNR": "Amplify Weight Loss (THNR)",
    "XLV":  "Broad Healthcare (XLV)"
}

comp_dict = {"200D SMA Dip-Buying ETF": sma_ret}
for b in VALID_BENCH:
    comp_dict[label_map[b]] = daily_returns.loc[EVAL_START:, b]

results_df = pd.DataFrame(comp_dict).dropna(how="all").ffill().dropna()

# ---------------------------------------------------------
# 4. METRICS & OUTPUT
# ---------------------------------------------------------
def calculate_metrics(df, benchmark_col="Broad Healthcare (XLV)"):
    metrics = []
    has_bench = benchmark_col in df.columns
    bench_ret = df[benchmark_col] if has_bench else None

    for col in df.columns:
        r = df[col]
        cum_curve = (1 + r).cumprod()
        years = max(len(r) / 252.0, 0.01)
        cagr = (cum_curve.iloc[-1] ** (1 / years)) - 1
        ann_vol = r.std() * np.sqrt(252)
        sharpe = (cagr - RISK_FREE_RATE) / ann_vol if ann_vol != 0 else np.nan
        max_dd = ((cum_curve - cum_curve.cummax()) / cum_curve.cummax()).min()
        
        if has_bench:
            up_days = bench_ret > 0
            down_days = bench_ret < 0
            up_cap = (r[up_days].mean() / bench_ret[up_days].mean()) * 100
            down_cap = (r[down_days].mean() / bench_ret[down_days].mean()) * 100
        else:
            up_cap, down_cap = np.nan, np.nan

        metrics.append({
            "Strategy / ETF": col,
            "Total Return": f"{(cum_curve.iloc[-1] - 1) * 100:.1f}%",
            "CAGR": f"{cagr * 100:.2f}%",
            "Volatility": f"{ann_vol * 100:.2f}%",
            "Sharpe Ratio": f"{sharpe:.2f}",
            "Max Drawdown": f"{max_dd * 100:.2f}%",
            "Up Capture": f"{up_cap:.0f}%",
            "Down Capture": f"{down_cap:.0f}%"
        })
    return pd.DataFrame(metrics).set_index("Strategy / ETF")

print("\n=== MONTHLY 200-DAY SMA DIP SELECTIONS ===")
for dt, picks in sma_log:
    print(f"{dt}: {picks}")

print(f"\n=== 200D SMA DIP ETF VS. LIVE BENCHMARKS ({results_df.index[0].strftime('%Y-%m-%d')} to {results_df.index[-1].strftime('%Y-%m-%d')}) ===")
print(calculate_metrics(results_df).to_string())

# ---------------------------------------------------------
# 5. VISUALIZATION
# ---------------------------------------------------------
cum_returns = (1 + results_df).cumprod() * 100
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), gridspec_kw={'height_ratios': [2, 1]}, sharex=True)

for col in cum_returns.columns:
    lw = 2.8 if "200D SMA" in col else 1.5
    ax1.plot(cum_returns.index, cum_returns[col], label=col, linewidth=lw)

ax1.set_title("200-Day SMA Mean-Reversion ETF vs. Live GLP-1 ETFs (Growth of $100)", fontsize=13, fontweight="bold")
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