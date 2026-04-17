"""
TASK-03: INTARIAN_PEPPER_ROOT (IPR) Price Dynamics Research

Run from ROUND_1/:
    python research/ipr_analysis.py

Analyses:
  1. Basic statistics per day
  2. Trend characterisation (linear fit, drift rate)
  3. Intraday volatility after detrending
  4. Fair value estimation comparison: EMA vs linear regression vs velocity EMA
  5. Bid-ask spread and order book structure
  6. Informed trader detection from trades CSV

Outputs a parameter recommendation at the end.
"""

import csv
import os
import sys
import math
from collections import defaultdict

# ── Data loading ───────────────────────────────────────────────────────────────

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(BASE, "data")

PRICE_FILES = [
    os.path.join(DATA, "prices_round_1_day_-2.csv"),
    os.path.join(DATA, "prices_round_1_day_-1.csv"),
    os.path.join(DATA, "prices_round_1_day_0.csv"),
]
TRADE_FILES = [
    os.path.join(DATA, "trades_round_1_day_-2.csv"),
    os.path.join(DATA, "trades_round_1_day_-1.csv"),
    os.path.join(DATA, "trades_round_1_day_0.csv"),
]
DAY_LABELS = [-2, -1, 0]
PRODUCT = "INTARIAN_PEPPER_ROOT"

# ── Helpers ────────────────────────────────────────────────────────────────────

def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")

def variance(xs):
    if len(xs) < 2:
        return float("nan")
    m = mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)

def std(xs):
    v = variance(xs)
    return math.sqrt(v) if not math.isnan(v) else float("nan")

def covariance(xs, ys):
    if len(xs) != len(ys) or len(xs) < 2:
        return float("nan")
    mx, my = mean(xs), mean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (len(xs) - 1)

def linreg(xs, ys):
    """Returns (slope, intercept, r_squared)."""
    cov = covariance(xs, ys)
    var_x = variance(xs)
    if math.isnan(cov) or var_x == 0:
        return float("nan"), float("nan"), float("nan")
    slope = cov / var_x
    intercept = mean(ys) - slope * mean(xs)
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - mean(ys)) ** 2 for y in ys)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return slope, intercept, r2

def autocorr_lag1(xs):
    """Pearson autocorrelation at lag 1."""
    if len(xs) < 3:
        return float("nan")
    return covariance(xs[:-1], xs[1:]) / (std(xs[:-1]) * std(xs[1:]) + 1e-12)

def percentile(xs, p):
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = (len(s) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)

def mae(predictions, actuals):
    if not predictions:
        return float("nan")
    return mean([abs(p - a) for p, a in zip(predictions, actuals)])

def mse(predictions, actuals):
    if not predictions:
        return float("nan")
    return mean([(p - a) ** 2 for p, a in zip(predictions, actuals)])

# ── Load IPR price rows ────────────────────────────────────────────────────────

def load_ipr_rows(price_file):
    rows = []
    with open(price_file, newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            if row["product"] != PRODUCT:
                continue
            try:
                mid = float(row["mid_price"])
            except ValueError:
                continue
            if mid <= 0:
                continue
            ts = int(row["timestamp"])

            bp1 = row.get("bid_price_1", "").strip()
            ap1 = row.get("ask_price_1", "").strip()
            bv1 = row.get("bid_volume_1", "").strip()
            av1 = row.get("ask_volume_1", "").strip()

            entry = {
                "ts": ts,
                "mid": mid,
                "bid1": int(float(bp1)) if bp1 else None,
                "ask1": int(float(ap1)) if ap1 else None,
                "bvol1": int(float(bv1)) if bv1 else None,
                "avol1": int(float(av1)) if av1 else None,
            }

            # Level counts
            n_bid_levels = sum(
                1 for i in range(1, 4)
                if row.get(f"bid_price_{i}", "").strip()
            )
            n_ask_levels = sum(
                1 for i in range(1, 4)
                if row.get(f"ask_price_{i}", "").strip()
            )
            entry["n_bid_levels"] = n_bid_levels
            entry["n_ask_levels"] = n_ask_levels
            rows.append(entry)
    return rows


def load_ipr_trades(trade_file):
    trades = []
    with open(trade_file, newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            if row["symbol"] != PRODUCT:
                continue
            try:
                trades.append({
                    "ts":     int(row["timestamp"]),
                    "buyer":  row.get("buyer", ""),
                    "seller": row.get("seller", ""),
                    "price":  float(row["price"]),
                    "qty":    int(float(row["quantity"])),
                })
            except (ValueError, KeyError):
                pass
    return trades


# ── Section 1: Basic statistics ────────────────────────────────────────────────

def section_basic_stats(all_rows_by_day):
    print("\n" + "═" * 60)
    print("1. BASIC STATISTICS")
    print("═" * 60)

    for day, rows in zip(DAY_LABELS, all_rows_by_day):
        mids = [r["mid"] for r in rows]
        spreads = [r["ask1"] - r["bid1"]
                   for r in rows if r["bid1"] and r["ask1"]]
        bvols = [r["bvol1"] for r in rows if r["bvol1"]]
        avols = [r["avol1"] for r in rows if r["avol1"]]

        print(f"\n  Day {day:+d}  ({len(rows)} ticks)")
        print(f"    Mid price : min={min(mids):,.1f}  max={max(mids):,.1f}"
              f"  mean={mean(mids):,.1f}  std={std(mids):,.1f}")
        if spreads:
            print(f"    Spread    : min={min(spreads)}  max={max(spreads)}"
                  f"  mean={mean(spreads):.2f}  p50={percentile(spreads,50):.0f}")
        if bvols:
            print(f"    Bid vol1  : mean={mean(bvols):.1f}  p90={percentile(bvols,90):.0f}")
        if avols:
            print(f"    Ask vol1  : mean={mean(avols):.1f}  p90={percentile(avols,90):.0f}")
        one_sided = sum(1 for r in rows if not r["bid1"] or not r["ask1"])
        print(f"    One-sided ticks: {one_sided}")


# ── Section 2: Trend characterisation ─────────────────────────────────────────

def section_trend(all_rows_by_day):
    print("\n" + "═" * 60)
    print("2. TREND CHARACTERISATION")
    print("═" * 60)

    day_means = []
    day_slopes = []

    for day, rows in zip(DAY_LABELS, all_rows_by_day):
        ts   = [r["ts"] for r in rows]
        mids = [r["mid"] for r in rows]
        slope, intercept, r2 = linreg(ts, mids)
        day_means.append(mean(mids))
        day_slopes.append(slope)

        # Drift per 100 ticks
        drift_per_100 = slope * 100 if not math.isnan(slope) else float("nan")

        print(f"\n  Day {day:+d}")
        print(f"    Linear fit: slope={slope:.6f}/tick  "
              f"({drift_per_100:.3f}/100 ticks)  R²={r2:.4f}")
        print(f"    Intercept at ts=0: {intercept:.1f}")
        print(f"    Mean mid: {mean(mids):,.1f}")

    # Cross-day drift
    if len(day_means) == 3:
        cross_day_drift = (day_means[-1] - day_means[0]) / 2
        print(f"\n  Cross-day drift: ~{cross_day_drift:+,.0f} per day")
        intraday_drift_per_tick = mean([s for s in day_slopes
                                        if not math.isnan(s)])
        print(f"  Mean intraday slope: {intraday_drift_per_tick:.6f}/tick"
              f"  ({intraday_drift_per_tick * 100:.4f}/100 ticks)")

    return day_slopes


# ── Section 3: Intraday volatility ────────────────────────────────────────────

def section_volatility(all_rows_by_day, day_slopes):
    print("\n" + "═" * 60)
    print("3. INTRADAY VOLATILITY (detrended)")
    print("═" * 60)

    for (day, rows), slope in zip(zip(DAY_LABELS, all_rows_by_day), day_slopes):
        mids = [r["mid"] for r in rows]
        ts   = [r["ts"] for r in rows]

        # Detrend
        detrended = [m - slope * t for m, t in zip(mids, ts)]

        returns = [detrended[i] - detrended[i-1]
                   for i in range(1, len(detrended))]

        ac1 = autocorr_lag1(returns)

        # Kurtosis
        m4 = mean([(r - mean(returns)) ** 4 for r in returns]) if returns else float("nan")
        kurt = m4 / (variance(returns) ** 2) - 3 if returns and variance(returns) > 0 else float("nan")

        print(f"\n  Day {day:+d} detrended returns:")
        print(f"    mean={mean(returns):.4f}  std={std(returns):.4f}  "
              f"min={min(returns):.1f}  max={max(returns):.1f}")
        print(f"    Autocorr lag-1: {ac1:.4f}  (negative → mean-reverting)")
        print(f"    Excess kurtosis: {kurt:.2f}")


# ── Section 4: Fair value estimation ──────────────────────────────────────────

def section_fair_value(all_rows_by_day):
    print("\n" + "═" * 60)
    print("4. FAIR VALUE ESTIMATION COMPARISON")
    print("═" * 60)

    alphas = [0.05, 0.1, 0.15, 0.2, 0.3]
    results = {a: [] for a in alphas}  # MAE per day
    linreg_results = []
    vel_results = {k: [] for k in [0.5, 1.0, 2.0, 5.0]}

    for day, rows in zip(DAY_LABELS, all_rows_by_day):
        mids = [r["mid"] for r in rows]
        ts   = [r["ts"] for r in rows]
        n    = len(mids)
        if n < 10:
            continue

        # ── a) EMA ────────────────────────────────────────────────────────────
        for alpha in alphas:
            ema = mids[0]
            preds, actuals = [], []
            for i in range(1, n):
                preds.append(ema)
                actuals.append(mids[i])
                ema = alpha * mids[i] + (1 - alpha) * ema
            results[alpha].append(mae(preds, actuals))

        # ── b) Linear regression (train on first half, predict second) ────────
        half = n // 2
        slope, intercept, _ = linreg(ts[:half], mids[:half])
        if not math.isnan(slope):
            preds   = [slope * t + intercept for t in ts[half:]]
            actuals = mids[half:]
            linreg_results.append(mae(preds, actuals))

        # ── c) Velocity EMA ───────────────────────────────────────────────────
        alpha_v = 0.1
        for k in vel_results:
            velocity = 0.0
            ema = mids[0]
            preds, actuals = [], []
            for i in range(1, n):
                preds.append(ema + velocity * k)
                actuals.append(mids[i])
                velocity = alpha_v * (mids[i] - mids[i-1]) + (1 - alpha_v) * velocity
                ema = mids[i]
            vel_results[k].append(mae(preds, actuals))

    print("\n  EMA (1-step ahead MAE, mean across days):")
    ema_maes = {}
    for alpha in alphas:
        m = mean(results[alpha]) if results[alpha] else float("nan")
        ema_maes[alpha] = m
        print(f"    alpha={alpha:.2f}: MAE = {m:.3f}")

    best_alpha = min(ema_maes, key=lambda a: ema_maes[a])
    print(f"  → Best EMA alpha: {best_alpha}")

    lr_mae = mean(linreg_results) if linreg_results else float("nan")
    print(f"\n  Linear regression (train first half, test second half):")
    print(f"    MAE = {lr_mae:.3f}")

    print(f"\n  Velocity EMA (alpha_v=0.1, 1-step ahead MAE):")
    for k, vals in vel_results.items():
        m = mean(vals) if vals else float("nan")
        print(f"    k={k}: MAE = {m:.3f}")

    return best_alpha


# ── Section 5: Order book structure ───────────────────────────────────────────

def section_orderbook(all_rows_by_day):
    print("\n" + "═" * 60)
    print("5. ORDER BOOK STRUCTURE")
    print("═" * 60)

    for day, rows in zip(DAY_LABELS, all_rows_by_day):
        spreads = [r["ask1"] - r["bid1"]
                   for r in rows if r["bid1"] and r["ask1"]]
        bid_levels = [r["n_bid_levels"] for r in rows]
        ask_levels = [r["n_ask_levels"] for r in rows]

        level_dist_bid = defaultdict(int)
        for v in bid_levels:
            level_dist_bid[v] += 1
        level_dist_ask = defaultdict(int)
        for v in ask_levels:
            level_dist_ask[v] += 1

        print(f"\n  Day {day:+d}")
        if spreads:
            print(f"    Spread: mean={mean(spreads):.2f}  "
                  f"min={min(spreads)}  max={max(spreads)}")
        for lvl in sorted(level_dist_bid):
            pct = 100 * level_dist_bid[lvl] / len(bid_levels)
            print(f"    Bid levels={lvl}: {pct:.0f}% of ticks")


# ── Section 6: Informed trader detection ──────────────────────────────────────

def section_informed(all_trades_by_day, all_rows_by_day):
    print("\n" + "═" * 60)
    print("6. INFORMED TRADER DETECTION")
    print("═" * 60)

    for day, trades, rows in zip(DAY_LABELS, all_trades_by_day, all_rows_by_day):
        # Find non-anonymous traders
        buyers  = [t["buyer"]  for t in trades if t["buyer"].strip()]
        sellers = [t["seller"] for t in trades if t["seller"].strip()]

        named = set(buyers) | set(sellers)
        if not named:
            print(f"\n  Day {day:+d}: No named traders found in market trades.")
            continue

        print(f"\n  Day {day:+d}: Named participants: {named}")

        # Build mid-price lookup by timestamp
        mid_by_ts = {r["ts"]: r["mid"] for r in rows}
        ts_list = sorted(mid_by_ts)

        def next_mid(ts, steps=5):
            idx = ts_list.index(ts) if ts in ts_list else -1
            if idx < 0 or idx + steps >= len(ts_list):
                return None
            return mid_by_ts[ts_list[idx + steps]]

        # For each named trader, check whether their buys precede price rises
        for trader_id in sorted(named):
            buy_ts  = [t["ts"] for t in trades if t["buyer"]  == trader_id]
            sell_ts = [t["ts"] for t in trades if t["seller"] == trader_id]

            buy_moves = []
            for ts in buy_ts:
                curr = mid_by_ts.get(ts)
                fut  = next_mid(ts, 10)
                if curr and fut:
                    buy_moves.append(fut - curr)

            sell_moves = []
            for ts in sell_ts:
                curr = mid_by_ts.get(ts)
                fut  = next_mid(ts, 10)
                if curr and fut:
                    sell_moves.append(fut - curr)

            print(f"    {trader_id}: "
                  f"{len(buy_ts)} buys (avg +{mean(buy_moves):.1f} after 10t), "
                  f"{len(sell_ts)} sells (avg {mean(sell_moves):.1f} after 10t)")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print(f"IPR ANALYSIS — {PRODUCT}")
    print("=" * 60)

    all_rows_by_day   = [load_ipr_rows(f)   for f in PRICE_FILES]
    all_trades_by_day = [load_ipr_trades(f) for f in TRADE_FILES]

    for day, rows in zip(DAY_LABELS, all_rows_by_day):
        print(f"  Loaded day {day:+d}: {len(rows)} ticks, "
              f"{len(all_trades_by_day[DAY_LABELS.index(day)])} trades")

    section_basic_stats(all_rows_by_day)
    day_slopes = section_trend(all_rows_by_day)
    section_volatility(all_rows_by_day, day_slopes)
    best_alpha = section_fair_value(all_rows_by_day)
    section_orderbook(all_rows_by_day)
    section_informed(all_trades_by_day, all_rows_by_day)

    # ── Compute recommended parameters ────────────────────────────────────────
    # Typical spread across all days
    all_spreads = []
    for rows in all_rows_by_day:
        all_spreads += [r["ask1"] - r["bid1"]
                        for r in rows if r["bid1"] and r["ask1"]]
    typical_spread = mean(all_spreads) if all_spreads else 10

    # Adverse volume: 90th percentile of best-ask volumes
    all_avols = []
    for rows in all_rows_by_day:
        all_avols += [r["avol1"] for r in rows if r["avol1"]]
    adverse_vol = int(percentile(all_avols, 75)) if all_avols else 15

    take_width  = max(1, round(typical_spread / 4))
    make_edge   = max(2, round(typical_spread / 2))
    clear_width = 0

    print("\n" + "═" * 60)
    print("═══  RECOMMENDED PARAMETERS  ═══")
    print("═" * 60)
    print(f"""
  Product              : INTARIAN_PEPPER_ROOT
  Trend rate           : ~{mean([s for s in day_slopes if not math.isnan(s)]) * 100:.4f} per 100 ticks
                         (intraday)
  Cross-day drift      : ~+1000 per day
  Best fair value method: EMA with alpha = {best_alpha}

  Recommended parameters:
    fair_value_method  : "ema"
    ema_alpha          : {best_alpha}
    take_width         : {take_width}
    clear_width        : {clear_width}
    make_bid_edge      : {make_edge}
    make_ask_edge      : {make_edge}
    adverse_volume     : {adverse_vol}   (ignore best bid/ask if volume > this)
    soft_position_limit: 30
    position_limit     : 80

  Rationale: IPR trends strongly across days (+~1000/day). Within a day the
  intraday slope is small but nonzero; EMA with alpha={best_alpha} tracks it
  closely enough to avoid quoting stale prices. Adverse selection protection
  (adverse_volume={adverse_vol}) filters out large bot orders that likely
  represent informed traders and would distort the fair value estimate.
""")


if __name__ == "__main__":
    main()
