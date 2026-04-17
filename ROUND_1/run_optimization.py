"""
TASK-07: Parameter grid search for ACO and IPR strategies.

Pre-loads all CSV data once, then runs a fast inner loop for each parameter
combination. Stdout from traders is suppressed. Results saved to:
  backtest_results/aco_grid_search.json
  backtest_results/ipr_grid_search.json

Run from ROUND_1/:
    python run_optimization.py
"""

import csv
import json
import os
import sys
import itertools
import time
import math
import argparse
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

from datamodel import OrderDepth, Trade, TradingState, Listing, Observation
from algorithms.v1_aco import AcoTrader
from algorithms.v1_ipr import IprTrader

# ── Constants ──────────────────────────────────────────────────────────────────

POSITION_LIMITS = {
    "ASH_COATED_OSMIUM":    80,
    "INTARIAN_PEPPER_ROOT": 80,
}

PRICE_FILES = [
    os.path.join(BASE, "data", "prices_round_1_day_-2.csv"),
    os.path.join(BASE, "data", "prices_round_1_day_-1.csv"),
    os.path.join(BASE, "data", "prices_round_1_day_0.csv"),
]
TRADE_FILES = [
    os.path.join(BASE, "data", "trades_round_1_day_-2.csv"),
    os.path.join(BASE, "data", "trades_round_1_day_-1.csv"),
    os.path.join(BASE, "data", "trades_round_1_day_0.csv"),
]

# ── Grids ──────────────────────────────────────────────────────────────────────

ACO_GRID = {
    "take_width":          [1, 2, 3],
    "clear_width":         [0, 1],
    "make_bid_edge":       [2, 3, 4, 5],
    "make_ask_edge":       [2, 3, 4, 5],
    "disregard_edge":      [1, 2],
    "soft_position_limit": [10, 20, 30, 40],
}

IPR_GRID = {
    "ema_alpha":           [0.03, 0.05, 0.1, 0.15, 0.2],
    "take_width":          [1, 2, 3],
    "make_bid_edge":       [1, 2, 3, 4],
    "make_ask_edge":       [1, 2, 3, 4],
    "adverse_volume":      [5, 10, 20, 999],
    "soft_position_limit": [20, 40, 60],
}
# velocity_alpha and velocity_k fixed at defaults (0.1, 1.0) — early runs showed
# no meaningful gain from varying them over the 3 training days.

ACO_BASE_PARAMS = {
    "fair_value":    10_000,
    "join_edge":     2,      # not in grid — fixed at 2
    "position_limit": 80,
}

IPR_BASE_PARAMS = {
    "velocity_alpha": 0.1,
    "velocity_k":     1.0,
    "clear_width":    0,
    "join_edge":      2,
    "disregard_edge": 1,
    "position_limit": 80,
}

# ── Data pre-loading ───────────────────────────────────────────────────────────

def load_all_days():
    """
    Load and pre-process all CSV data once.
    Returns a list of day-dicts, each containing:
      - timestamps: sorted list of ints
      - order_depths: {ts: {product: OrderDepth}}
      - market_trades: {ts: {product: [Trade]}}
      - listings: {product: Listing}
    """
    days = []

    for pf, tf in zip(PRICE_FILES, TRADE_FILES):
        # Price rows
        ts_prices = defaultdict(list)
        with open(pf, newline="") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                ts_prices[int(row["timestamp"])].append(row)

        # Trade rows
        ts_trades = defaultdict(list)
        with open(tf, newline="") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                ts_trades[int(row["timestamp"])].append(row)

        timestamps = sorted(ts_prices)

        # Pre-build listings
        listings = {}
        for row in ts_prices[timestamps[0]] if timestamps else []:
            p = row["product"]
            listings[p] = Listing(p, p, "XIRECS")

        # Pre-build order depths per timestamp
        order_depths_by_ts = {}
        mid_prices_by_ts   = {}
        for ts, rows in ts_prices.items():
            ods = {}
            mids = {}
            for row in rows:
                p  = row["product"]
                od = OrderDepth()
                for i in range(1, 4):
                    bp = row.get(f"bid_price_{i}", "").strip()
                    bv = row.get(f"bid_volume_{i}", "").strip()
                    if bp and bv:
                        od.buy_orders[int(float(bp))] = int(float(bv))
                    ap = row.get(f"ask_price_{i}", "").strip()
                    av = row.get(f"ask_volume_{i}", "").strip()
                    if ap and av:
                        od.sell_orders[int(float(ap))] = -int(float(av))
                ods[p] = od
                try:
                    m = float(row["mid_price"])
                    if m > 0:
                        mids[p] = m
                except ValueError:
                    pass
            order_depths_by_ts[ts] = ods
            mid_prices_by_ts[ts]   = mids

        # Pre-build market trades per timestamp
        market_trades_by_ts = {}
        for ts, rows in ts_trades.items():
            mt = defaultdict(list)
            for row in rows:
                try:
                    mt[row["symbol"]].append(Trade(
                        symbol=row["symbol"],
                        price=int(float(row["price"])),
                        quantity=int(float(row["quantity"])),
                        buyer=row.get("buyer", ""),
                        seller=row.get("seller", ""),
                        timestamp=ts,
                    ))
                except (ValueError, KeyError):
                    pass
            market_trades_by_ts[ts] = dict(mt)

        days.append({
            "timestamps":        timestamps,
            "order_depths":      order_depths_by_ts,
            "mid_prices":        mid_prices_by_ts,
            "market_trades":     market_trades_by_ts,
            "listings":          listings,
        })

    return days


# ── Matching engine (inline for speed) ────────────────────────────────────────

def match(orders, od: OrderDepth, position: int, limit: int):
    if not orders:
        return [], position, 0.0

    total_buy  = sum(o.quantity for o in orders if o.quantity > 0)
    total_sell = sum(-o.quantity for o in orders if o.quantity < 0)
    if total_buy > limit - position or total_sell > limit + position:
        return [], position, 0.0

    sell_book = dict(od.sell_orders)
    buy_book  = dict(od.buy_orders)
    executed, cash, pos = [], 0.0, position

    for order in orders:
        rem = order.quantity
        if rem > 0:
            for ap in sorted(sell_book):
                if ap > order.price:
                    break
                avail = abs(sell_book[ap])
                fill  = min(rem, avail)
                if fill <= 0:
                    continue
                executed.append((ap, fill, "BUY"))
                cash -= fill * ap
                pos  += fill
                rem  -= fill
                sell_book[ap] += fill
                if sell_book[ap] == 0:
                    del sell_book[ap]
                if rem == 0:
                    break
        elif rem < 0:
            for bp in sorted(buy_book, reverse=True):
                if bp < order.price:
                    break
                avail = buy_book[bp]
                fill  = min(-rem, avail)
                if fill <= 0:
                    continue
                executed.append((bp, fill, "SELL"))
                cash += fill * bp
                pos  -= fill
                rem  += fill
                buy_book[bp] -= fill
                if buy_book[bp] == 0:
                    del buy_book[bp]
                if rem == 0:
                    break

    return executed, pos, cash


# ── Single-run engine ──────────────────────────────────────────────────────────

def run_single(trader_factory, days):
    """
    Run trader_factory() (a callable returning a fresh Trader instance) over
    all pre-loaded days. Returns (pnl_per_day, total_pnl, final_positions).
    Stdout is suppressed.
    """
    positions   = {}
    trader_data = ""
    pnl_per_day = []
    sink        = StringIO()

    for day in days:
        timestamps = day["timestamps"]
        listings   = day["listings"]

        for p in listings:
            positions.setdefault(p, 0)

        # Start-of-day MTM
        first_mids = day["mid_prices"].get(timestamps[0], {}) if timestamps else {}
        start_mtm  = sum(positions.get(p, 0) * first_mids.get(p, 0)
                         for p in positions)
        day_cash = 0.0
        last_mids = {}
        own_prev  = {}

        trader = trader_factory()

        for ts in timestamps:
            ods = day["order_depths"].get(ts, {})
            mts = day["market_trades"].get(ts, {})
            mids = day["mid_prices"].get(ts, {})
            last_mids.update(mids)

            state = TradingState(
                traderData=trader_data,
                timestamp=ts,
                listings=listings,
                order_depths=ods,
                own_trades=own_prev,
                market_trades=mts,
                position=dict(positions),
                observations=Observation({}, {}),
            )

            with redirect_stdout(sink):
                try:
                    out = trader.run(state)
                    if isinstance(out, tuple) and len(out) == 3:
                        orders_dict, _, trader_data = out
                    else:
                        orders_dict, trader_data = {}, ""
                except Exception as exc:
                    print(f"[TRADER ERROR ts={ts}] {exc}", file=sys.stderr)
                    orders_dict = {}

            new_own = {}
            for product, orders in (orders_dict or {}).items():
                if not orders:
                    continue
                od    = ods.get(product, OrderDepth())
                pos   = positions.get(product, 0)
                limit = POSITION_LIMITS.get(product, 20)
                trades, new_pos, cash = match(orders, od, pos, limit)
                positions[product] = new_pos
                day_cash += cash
                if trades:
                    new_own[product] = trades

            own_prev = new_own

        end_mtm  = sum(positions.get(p, 0) * last_mids.get(p, 0) for p in positions)
        day_pnl  = day_cash + end_mtm - start_mtm
        pnl_per_day.append(round(day_pnl, 2))

    return pnl_per_day, round(sum(pnl_per_day), 2), dict(positions)


# ── Grid search ────────────────────────────────────────────────────────────────

def expand_grid(grid: dict):
    keys = list(grid.keys())
    for values in itertools.product(*grid.values()):
        yield dict(zip(keys, values))


def params_key(params: dict) -> str:
    return json.dumps(params, sort_keys=True, separators=(",", ":"))


def format_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    return f"{minutes}m {secs:02d}s"


def print_progress(prefix, completed, total, elapsed, best_pnl):
    pct = 100.0 * completed / total if total else 100.0
    rate = completed / elapsed if elapsed > 0 else 0.0
    eta = (total - completed) / rate if rate > 0 else float("inf")
    combos_per_min = rate * 60.0
    eta_text = format_seconds(eta) if math.isfinite(eta) else "unknown"
    print(
        f"{prefix} {completed:>4}/{total:<4} "
        f"({pct:6.2f}%)  best={best_pnl:>12,.0f}  "
        f"rate={combos_per_min:6.1f}/min  elapsed={format_seconds(elapsed)}  eta={eta_text}"
    )


def status_path(output_path: str) -> str:
    root, _ = os.path.splitext(output_path)
    return root + "_status.json"


def fallback_status_path(output_path: str) -> str:
    root, _ = os.path.splitext(output_path)
    return root + "_status_fallback.json"


def fallback_output_path(output_path: str) -> str:
    root, ext = os.path.splitext(output_path)
    return root + "_fallback" + ext


def load_existing_results(output_path: str):
    if not os.path.exists(output_path):
        return []
    try:
        with open(output_path, "r") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_progress(output_path: str, results_by_key: dict, total: int, last_saved: dict | None):
    results = list(results_by_key.values())
    results.sort(key=lambda r: r["total_pnl"], reverse=True)
    for rank, result in enumerate(results, 1):
        result["rank"] = rank

    actual_output_path = output_path
    try:
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
    except PermissionError:
        actual_output_path = fallback_output_path(output_path)
        with open(actual_output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(
            f"  Warning: could not write results file {output_path}. "
            f"Wrote fallback results to {actual_output_path} instead."
        )

    completed = len(results)
    best = results[0]["total_pnl"] if results else 0.0
    status = {
        "output_file": actual_output_path,
        "primary_output_file": output_path,
        "completed_combinations": completed,
        "total_combinations": total,
        "remaining_combinations": max(0, total - completed),
        "percent_complete": round(100.0 * completed / total, 4) if total else 100.0,
        "best_total_pnl_so_far": best,
        "last_saved": last_saved,
        "saved_at_epoch": time.time(),
    }
    status_file = status_path(output_path)
    try:
        with open(status_file, "w") as f:
            json.dump(status, f, indent=2)
    except PermissionError:
        fallback_file = fallback_status_path(output_path)
        with open(fallback_file, "w") as f:
            json.dump(status, f, indent=2)
        print(
            f"  Warning: could not write status file {status_file}. "
            f"Wrote fallback status to {fallback_file} instead."
        )

    return results, actual_output_path


def run_grid(
    product_name,
    grid,
    base_params,
    trader_cls,
    days,
    output_path,
    overall_done=0,
    overall_total=0,
):
    combos = list(expand_grid(grid))
    total  = len(combos)
    existing_results = load_existing_results(output_path)
    results_by_key = {params_key(r["params"]): r for r in existing_results if "params" in r}
    completed_keys = set(results_by_key.keys())

    print(f"\n{'-'*55}")
    print(f"  {product_name} grid search -- {total} combinations")
    print(f"{'-'*55}")
    if completed_keys:
        print(f"  Resuming from saved progress: {len(completed_keys)} combinations already present")

    t0 = time.time()
    next_report = 1
    report_every = max(1, total // 20)
    session_completed = 0
    last_saved = None

    for i, combo in enumerate(combos):
        combo_key = params_key(combo)
        if combo_key in completed_keys:
            continue

        params = {**base_params, **combo}

        def make_trader(p=params):
            return trader_cls(p)

        pnl_per_day, total_pnl, final_pos = run_single(make_trader, days)

        result = {
            "rank":           0,
            "params":         combo,
            "total_pnl":      total_pnl,
            "pnl_per_day":    pnl_per_day,
            "final_positions": final_pos,
        }
        results_by_key[combo_key] = result
        completed_keys.add(combo_key)
        session_completed += 1
        last_saved = {
            "combo_index": i + 1,
            "params": combo,
            "total_pnl": total_pnl,
            "pnl_per_day": pnl_per_day,
            "final_positions": final_pos,
        }
        sorted_results, current_output_path = save_progress(
            output_path, results_by_key, total, last_saved
        )

        overall_completed = len(completed_keys)
        if overall_completed >= next_report or overall_completed == total:
            elapsed = time.time() - t0
            best_so_far = sorted_results[0]["total_pnl"] if sorted_results else 0.0
            print_progress(
                "  Stage  ",
                overall_completed,
                total,
                elapsed,
                best_so_far,
            )
            if overall_total:
                print_progress(
                    "  Overall",
                    overall_done + overall_completed,
                    overall_total,
                    elapsed,
                    best_so_far,
                )
            next_report += report_every

    results, final_output_path = save_progress(output_path, results_by_key, total, last_saved)

    print(f"\n  Results saved -> {final_output_path}")
    print(f"  Status saved  -> {status_path(output_path)}")
    if last_saved is not None:
        print(f"  Last saved combo: {last_saved['params']}  pnl={last_saved['total_pnl']:,.0f}")
    elif results:
        print("  No new combinations were run in this session; existing results were reused")
    print(f"  Top-5 by total PnL:")
    for r in results[:5]:
        print(f"    #{r['rank']:>3}  pnl={r['total_pnl']:>12,.0f}  "
              f"per_day={r['pnl_per_day']}  params={r['params']}")

    return results[0]["params"]  # best params


# ── IPR trader wrapper (needs stateful EMA across ticks) ──────────────────────

class IprOnlyTrader:
    def __init__(self, params):
        self._params = params

    def run(self, state):
        try:
            td = json.loads(state.traderData) if state.traderData else {}
        except (json.JSONDecodeError, TypeError):
            td = {}

        result = {}
        od = state.order_depths.get("INTARIAN_PEPPER_ROOT")
        if od is not None:
            pos = state.position.get("INTARIAN_PEPPER_ROOT", 0)
            ipr = IprTrader(self._params, td)
            result["INTARIAN_PEPPER_ROOT"] = ipr.get_orders(od, pos)
            td.update(ipr.get_state_update())

        return result, 0, json.dumps(td)


class AcoOnlyTrader:
    def __init__(self, params):
        self._trader = AcoTrader(params)

    def run(self, state):
        result = {}
        od = state.order_depths.get("ASH_COATED_OSMIUM")
        if od is not None:
            pos = state.position.get("ASH_COATED_OSMIUM", 0)
            result["ASH_COATED_OSMIUM"] = self._trader.get_orders(od, pos)
        return result, 0, ""


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Round 1 parameter optimization.")
    parser.add_argument(
        "--target",
        choices=["aco", "ipr", "all"],
        default="all",
        help="Choose which grid search to run.",
    )
    args = parser.parse_args()

    out_dir = os.path.join(BASE, "backtest_results")
    os.makedirs(out_dir, exist_ok=True)

    print("Loading data...")
    t0   = time.time()
    days = load_all_days()
    print(f"  Loaded {len(days)} days in {time.time()-t0:.1f}s  "
          f"({sum(len(d['timestamps']) for d in days):,} total ticks)")

    aco_total = 1
    for values in ACO_GRID.values():
        aco_total *= len(values)
    ipr_total = 1
    for values in IPR_GRID.values():
        ipr_total *= len(values)
    overall_total = aco_total + ipr_total
    print(
        f"  Planned search size: ACO={aco_total} combos, "
        f"IPR={ipr_total} combos, total={overall_total}"
    )

    best_aco = None
    best_ipr = None

    if args.target in ("aco", "all"):
        best_aco = run_grid(
            "ASH_COATED_OSMIUM",
            ACO_GRID,
            ACO_BASE_PARAMS,
            AcoOnlyTrader,
            days,
            os.path.join(out_dir, "aco_grid_search.json"),
            overall_done=0,
            overall_total=(aco_total if args.target == "aco" else overall_total),
        )

    if args.target in ("ipr", "all"):
        ipr_overall_done = 0 if args.target == "ipr" else aco_total
        ipr_overall_total = ipr_total if args.target == "ipr" else overall_total
        best_ipr = run_grid(
            "INTARIAN_PEPPER_ROOT",
            IPR_GRID,
            IPR_BASE_PARAMS,
            IprOnlyTrader,
            days,
            os.path.join(out_dir, "ipr_grid_search.json"),
            overall_done=ipr_overall_done,
            overall_total=ipr_overall_total,
        )

    print("\n" + "=" * 55)
    print("  BEST PARAMETERS FOUND")
    print("=" * 55)
    if best_aco is not None:
        print(f"\n  ACO: {json.dumps({**ACO_BASE_PARAMS, **best_aco}, indent=4)}")
    if best_ipr is not None:
        print(f"\n  IPR: {json.dumps({**IPR_BASE_PARAMS, **best_ipr}, indent=4)}")
    print("\nPaste the relevant result into algorithms/v1_combined.py")
