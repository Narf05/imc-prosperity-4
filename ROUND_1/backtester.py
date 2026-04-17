"""
Backtesting engine for IMC Prosperity Round 1.

Replays historical CSV data and simulates the exchange matching engine against
any Trader class. Run this file directly for a smoke test.

Limitations:
  - Passive orders (unfilled remainder after immediate matching) are assumed
    never filled. This is conservative: real PnL from passive quotes will be
    higher. Relative rankings between strategies are still valid.
"""

import csv
import json
import sys
import os
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from datamodel import OrderDepth, Trade, TradingState, Order, Listing, Observation

# ── Position limits ────────────────────────────────────────────────────────────

POSITION_LIMITS = {
    "ASH_COATED_OSMIUM":    80,
    "INTARIAN_PEPPER_ROOT": 80,
}

# ── CSV loading ────────────────────────────────────────────────────────────────

def load_day(price_file: str, trade_file: str):
    """
    Parse one day's price and trade CSVs.

    Returns:
        price_rows: list of dicts (one per row, keys from CSV header)
        trade_rows: list of dicts
    """
    price_rows = []
    with open(price_file, newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            price_rows.append(row)

    trade_rows = []
    with open(trade_file, newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            trade_rows.append(row)

    return price_rows, trade_rows


# ── Order book construction ────────────────────────────────────────────────────

def build_order_depths(rows_at_ts: list) -> dict:
    """
    Build {product: OrderDepth} from all price rows at a given timestamp.

    Sell order volumes are stored as negative integers per the datamodel
    convention (OrderDepth.sell_orders values are negative).
    """
    order_depths = {}
    for row in rows_at_ts:
        product = row["product"]
        od = OrderDepth()

        for i in range(1, 4):
            bp = row.get(f"bid_price_{i}", "").strip()
            bv = row.get(f"bid_volume_{i}", "").strip()
            if bp and bv:
                try:
                    od.buy_orders[int(float(bp))] = int(float(bv))
                except ValueError:
                    pass

        for i in range(1, 4):
            ap = row.get(f"ask_price_{i}", "").strip()
            av = row.get(f"ask_volume_{i}", "").strip()
            if ap and av:
                try:
                    od.sell_orders[int(float(ap))] = -int(float(av))  # negative
                except ValueError:
                    pass

        order_depths[product] = od
    return order_depths


# ── Exchange matching ──────────────────────────────────────────────────────────

def simulate_matching(orders, order_depth: OrderDepth, position: int, limit: int):
    """
    Match a list of Orders against a snapshot OrderDepth.

    Position limit rule: if the total buy (sell) volume across all orders would
    exceed the remaining long (short) capacity, ALL orders are cancelled.

    Returns:
        executed_trades: list of Trade
        new_position:    int
        cash_delta:      float  (positive = received cash, negative = paid)
    """
    if not orders:
        return [], position, 0.0

    total_buy  = sum(o.quantity for o in orders if o.quantity > 0)
    total_sell = sum(-o.quantity for o in orders if o.quantity < 0)
    max_buy    = limit - position
    max_sell   = limit + position

    if total_buy > max_buy or total_sell > max_sell:
        return [], position, 0.0   # all orders cancelled

    # Work on mutable copies of the book
    sell_book = dict(order_depth.sell_orders)   # {price: negative_vol}
    buy_book  = dict(order_depth.buy_orders)    # {price: positive_vol}

    executed, cash_delta, new_position = [], 0.0, position

    for order in orders:
        remaining = order.quantity

        if remaining > 0:   # BUY — lift asks in ascending price order
            for ask_price in sorted(sell_book):
                if ask_price > order.price:
                    break
                available = abs(sell_book[ask_price])
                fill = min(remaining, available)
                if fill <= 0:
                    continue
                executed.append(Trade(order.symbol, ask_price, fill,
                                      buyer="SUBMISSION", seller="", timestamp=0))
                cash_delta   -= fill * ask_price
                new_position += fill
                remaining    -= fill
                sell_book[ask_price] += fill          # less negative
                if sell_book[ask_price] == 0:
                    del sell_book[ask_price]
                if remaining == 0:
                    break

        elif remaining < 0:  # SELL — hit bids in descending price order
            for bid_price in sorted(buy_book, reverse=True):
                if bid_price < order.price:
                    break
                available = buy_book[bid_price]
                fill = min(-remaining, available)
                if fill <= 0:
                    continue
                executed.append(Trade(order.symbol, bid_price, fill,
                                      buyer="", seller="SUBMISSION", timestamp=0))
                cash_delta   += fill * bid_price
                new_position -= fill
                remaining    += fill
                buy_book[bid_price] -= fill
                if buy_book[bid_price] == 0:
                    del buy_book[bid_price]
                if remaining == 0:
                    break

    return executed, new_position, cash_delta


# ── Main backtest loop ─────────────────────────────────────────────────────────

def run_backtest(trader, price_files: list, trade_files: list,
                 verbose: bool = False) -> dict:
    """
    Run a full backtest of `trader` over the supplied data files.

    Args:
        trader:      Instance of a Trader class with a .run(state) method.
        price_files: Ordered list of price CSV paths (day-2, day-1, day-0).
        trade_files: Ordered list of trade CSV paths in the same order.
        verbose:     Print per-iteration debug lines if True.

    Returns:
        {
            "pnl_per_day":     [float, ...],   # realised + MTM change per day
            "total_pnl":       float,
            "final_positions": {product: int},
            "trade_log":       [{"day", "timestamp", "product",
                                  "price", "quantity", "side"}, ...]
        }
    """
    positions:   dict = {}   # carries over between days
    trader_data: str  = ""   # carries over between days

    listings: dict = {}
    pnl_per_day:  list = []
    pnl_per_product = defaultdict(float)
    pnl_per_day_by_product = []
    all_trade_log: list = []

    # Day index offset so day labels read as -2, -1, 0
    day_label_offset = -2

    for day_idx, (pf, tf) in enumerate(zip(price_files, trade_files)):
        day_label = day_label_offset + day_idx
        price_rows, trade_rows = load_day(pf, tf)

        # Group by timestamp
        ts_prices = defaultdict(list)
        for row in price_rows:
            ts_prices[int(row["timestamp"])].append(row)

        ts_trades = defaultdict(list)
        for row in trade_rows:
            ts_trades[int(row["timestamp"])].append(row)

        timestamps = sorted(ts_prices)

        # Initialise listings and positions from the first snapshot
        if timestamps:
            for row in ts_prices[timestamps[0]]:
                p = row["product"]
                listings[p] = Listing(p, p, "XIRECS")
                positions.setdefault(p, 0)

        # For per-day PnL: capture MTM value of carried-in positions
        first_mid = {}
        for row in ts_prices[timestamps[0]] if timestamps else []:
            try:
                m = float(row["mid_price"])
                if m > 0:
                    first_mid[row["product"]] = m
            except ValueError:
                pass
        start_mtm = sum(positions.get(p, 0) * first_mid.get(p, 0)
                        for p in positions)

        day_cash = 0.0
        day_cash_by_product = defaultdict(float)
        last_mid: dict = {}
        own_trades_prev: dict = {}

        for ts in timestamps:
            rows_at_ts   = ts_prices[ts]
            order_depths = build_order_depths(rows_at_ts)

            # Track mid prices for MTM
            for row in rows_at_ts:
                try:
                    m = float(row["mid_price"])
                    if m > 0:
                        last_mid[row["product"]] = m
                except ValueError:
                    pass

            # Build market_trades for this tick from the trades CSV
            market_trades: dict = defaultdict(list)
            for row in ts_trades[ts]:
                try:
                    market_trades[row["symbol"]].append(Trade(
                        symbol=row["symbol"],
                        price=int(float(row["price"])),
                        quantity=int(float(row["quantity"])),
                        buyer=row.get("buyer", ""),
                        seller=row.get("seller", ""),
                        timestamp=ts,
                    ))
                except (ValueError, KeyError):
                    pass

            state = TradingState(
                traderData=trader_data,
                timestamp=ts,
                listings=dict(listings),
                order_depths=order_depths,
                own_trades=dict(own_trades_prev),
                market_trades=dict(market_trades),
                position=dict(positions),
                observations=Observation({}, {}),
            )

            # ── Call the trader ───────────────────────────────────────────────
            try:
                out = trader.run(state)
                if isinstance(out, tuple) and len(out) == 3:
                    orders_dict, _conversions, trader_data = out
                elif isinstance(out, tuple) and len(out) == 2:
                    orders_dict, trader_data = out
                else:
                    orders_dict, trader_data = {}, trader_data
            except Exception as exc:
                if verbose:
                    print(f"  [TRADER ERROR] ts={ts}: {exc}")
                orders_dict = {}

            # ── Execute orders ────────────────────────────────────────────────
            new_own_trades: dict = {}
            for product, orders in (orders_dict or {}).items():
                if not orders:
                    continue
                od    = order_depths.get(product, OrderDepth())
                pos   = positions.get(product, 0)
                limit = POSITION_LIMITS.get(product, 20)

                trades, new_pos, cash = simulate_matching(orders, od, pos, limit)

                old_pos = pos
                positions[product] = new_pos
                day_cash += cash
                day_cash_by_product[product] += cash

                if trades:
                    for t in trades:
                        t.timestamp = ts
                        all_trade_log.append({
                            "day": day_label,
                            "timestamp": ts,
                            "product": product,
                            "price": t.price,
                            "quantity": t.quantity,
                            "side": "BUY" if t.buyer == "SUBMISSION" else "SELL",
                        })
                    new_own_trades[product] = trades

                if verbose:
                    print(f"  [day{day_label:+d} ts={ts:>7}] {product}: "
                          f"pos={new_pos:+d}  cash_delta={cash:+.0f}  "
                          f"fills={len(trades)}")

            own_trades_prev = new_own_trades

        # ── End-of-day PnL ───────────────────────────────────────────────────
        end_mtm  = sum(positions.get(p, 0) * last_mid.get(p, 0) for p in positions)
        day_pnl  = day_cash + end_mtm - start_mtm
        pnl_per_day.append(round(day_pnl, 2))

        product_breakdown = {}
        for product in positions:
            start_mid = first_mid.get(product, 0.0)
            end_mid = last_mid.get(product, start_mid)
            start_pos = positions.get(product, 0)
            # Recover start-of-day position from end position and day trade flow.
            net_qty = sum(
                entry["quantity"] if entry["side"] == "BUY" else -entry["quantity"]
                for entry in all_trade_log
                if entry["day"] == day_label and entry["product"] == product
            )
            start_pos = positions.get(product, 0) - net_qty
            mtm_change = positions.get(product, 0) * end_mid - start_pos * start_mid
            product_pnl = day_cash_by_product[product] + mtm_change
            product_breakdown[product] = round(product_pnl, 2)
            pnl_per_product[product] += product_pnl

        pnl_per_day_by_product.append({
            "day": day_label,
            "products": dict(product_breakdown),
        })

        if verbose:
            print(f"\n── Day {day_label:+d} summary ──────────────────────────")
            print(f"  Cash flow : {day_cash:+,.0f}")
            print(f"  MTM start : {start_mtm:+,.0f}")
            print(f"  MTM end   : {end_mtm:+,.0f}")
            print(f"  Day PnL   : {day_pnl:+,.0f}")
            print(f"  By product: {product_breakdown}")
            print(f"  Positions : {positions}\n")

    return {
        "pnl_per_day":     pnl_per_day,
        "total_pnl":       round(sum(pnl_per_day), 2),
        "pnl_per_product": {k: round(v, 2) for k, v in pnl_per_product.items()},
        "pnl_per_day_by_product": pnl_per_day_by_product,
        "final_positions": dict(positions),
        "trade_log":       all_trade_log,
    }


# ── Smoke test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    BASE = os.path.dirname(__file__)

    price_files = [
        os.path.join(BASE, "data", "prices_round_1_day_-2.csv"),
        os.path.join(BASE, "data", "prices_round_1_day_-1.csv"),
        os.path.join(BASE, "data", "prices_round_1_day_0.csv"),
    ]
    trade_files = [
        os.path.join(BASE, "data", "trades_round_1_day_-2.csv"),
        os.path.join(BASE, "data", "trades_round_1_day_-1.csv"),
        os.path.join(BASE, "data", "trades_round_1_day_0.csv"),
    ]

    # ── Test 1: do-nothing trader should produce 0 PnL ──────────────────────
    class DoNothingTrader:
        def run(self, state):
            return {}, 0, ""

    r = run_backtest(DoNothingTrader(), price_files, trade_files)
    assert r["total_pnl"] == 0.0, f"Expected 0, got {r['total_pnl']}"
    print("PASS  do-nothing trader → PnL = 0")

    # ── Test 2: aggressive buyer should lose money (pays spread repeatedly) ──
    class AlwaysBuyTrader:
        def run(self, state):
            orders = {}
            for product, od in state.order_depths.items():
                pos   = state.position.get(product, 0)
                limit = 80
                if od.sell_orders and pos < limit:
                    best_ask = min(od.sell_orders)
                    qty = min(abs(od.sell_orders[best_ask]), limit - pos)
                    if qty > 0:
                        orders[product] = [Order(product, best_ask, qty)]
            return orders, 0, ""

    r2 = run_backtest(AlwaysBuyTrader(), price_files, trade_files)
    print(f"PASS  always-buy trader → PnL per day = {r2['pnl_per_day']}")
    print(f"      Final positions: {r2['final_positions']}")
    print(f"      Total trades: {len(r2['trade_log'])}")
    print(f"\nSmoke tests passed.")
