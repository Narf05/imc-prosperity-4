"""
TASK-05: INTARIAN_PEPPER_ROOT (IPR) - EMA-based dynamic fair-value market maker.

The price trends strongly upward (~+1,000 per day). A static fair value would
quickly become stale, causing the strategy to accumulate a large adverse
position. Instead, we estimate fair value each tick using an Exponential
Moving Average (EMA) of the observed market-maker mid price.

Adverse selection protection: very large bot orders at best bid/ask are likely
from informed traders. We ignore them when computing the mid and fall back to
the filtered mid (or the last known EMA if no valid levels remain).

Strategy phases per tick - identical to ACO:
  1. TAKE  : lift asks below fair-take_width; hit bids above fair+take_width
  2. CLEAR : reduce accumulated position at fair +/- clear_width
  3. MAKE  : post passive bid/ask, penny or join existing bot quotes

State is persisted via traderData (JSON) so the EMA carries across ticks.

Upload this file to Prosperity as-is, or import IprTrader into v1_combined.py.
"""

import json
import os
import sys
from typing import List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datamodel import Order, OrderDepth, TradingState

# Parameters
# Updated from the latest TASK-07 grid-search results saved in this repo.

PARAMS = {
    "ema_alpha": 0.05,
    "velocity_alpha": 0.1,
    "velocity_k": 1.0,
    "take_width": 1,
    "clear_width": 0,
    "make_bid_edge": 2,
    "make_ask_edge": 2,
    "join_edge": 2,
    "disregard_edge": 1,
    "adverse_volume": 10,
    "soft_position_limit": 20,
    "position_limit": 80,
}

PRODUCT = "INTARIAN_PEPPER_ROOT"
STATE_KEY = "ipr_ema"
VEL_KEY = "ipr_velocity"


class IprTrader:
    """
    Self-contained IPR market maker. Can be used standalone or embedded inside
    a combined Trader class.

    Usage:
        trader = IprTrader(params, trader_data_dict)
        orders = trader.get_orders(order_depth, position)
        new_state = trader.get_state_update()   # persist this
    """

    def __init__(self, params: dict = None, state: dict = None):
        self.p = params or PARAMS
        self._state = state or {}
        self._ema: Optional[float] = self._state.get(STATE_KEY, None)
        self._velocity: float = float(self._state.get(VEL_KEY, 0.0) or 0.0)
        self._new_ema: Optional[float] = self._ema
        self._new_velocity: float = self._velocity

    def _compute_mmmid(self, od: OrderDepth) -> Optional[float]:
        """
        Market-maker mid price: uses best bid and best ask after filtering out
        levels whose volume exceeds adverse_volume (likely informed traders).
        Falls back to raw best bid/ask if no filtered levels exist.
        Returns None if the book is one-sided or empty.
        """
        adverse = self.p["adverse_volume"]

        filtered_bids = [p for p, v in od.buy_orders.items() if abs(v) <= adverse]
        filtered_asks = [p for p, v in od.sell_orders.items() if abs(v) <= adverse]

        best_bid = max(filtered_bids) if filtered_bids else (
            max(od.buy_orders) if od.buy_orders else None
        )
        best_ask = min(filtered_asks) if filtered_asks else (
            min(od.sell_orders) if od.sell_orders else None
        )

        if best_bid is None or best_ask is None:
            return None
        return (best_bid + best_ask) / 2.0

    def _update_fair_value(self, mmmid: float) -> float:
        alpha = self.p["ema_alpha"]
        vel_alpha = self.p["velocity_alpha"]
        vel_k = self.p["velocity_k"]

        if self._ema is None:
            self._new_ema = mmmid
            self._new_velocity = 0.0
        else:
            raw_velocity = mmmid - self._ema
            self._new_velocity = vel_alpha * raw_velocity + (1 - vel_alpha) * self._velocity
            self._new_ema = alpha * mmmid + (1 - alpha) * self._ema

        return self._new_ema + vel_k * self._new_velocity

    def _take(
        self,
        od: OrderDepth,
        fair: float,
        position: int,
        buy_vol: int,
        sell_vol: int,
    ):
        orders = []
        limit = self.p["position_limit"]
        take_width = self.p["take_width"]
        trend_positive = self._new_velocity > 0.05

        for ask_price in sorted(od.sell_orders):
            if ask_price > fair - take_width:
                break
            available = abs(od.sell_orders[ask_price])
            max_buy = limit - position - buy_vol
            qty = min(available, max_buy)
            if qty > 0:
                orders.append(Order(PRODUCT, ask_price, qty))
                buy_vol += qty
                print(f"  TAKE BUY  {qty}x@{ask_price}  (fair={fair:.1f})")

        sell_threshold = fair + take_width + (1 if trend_positive else 0)

        for bid_price in sorted(od.buy_orders, reverse=True):
            if bid_price < sell_threshold:
                break
            available = od.buy_orders[bid_price]
            max_sell = limit + position - sell_vol
            qty = min(available, max_sell)
            if qty > 0:
                orders.append(Order(PRODUCT, bid_price, -qty))
                sell_vol += qty
                print(f"  TAKE SELL {qty}x@{bid_price}  (fair={fair:.1f})")

        return orders, buy_vol, sell_vol

    def _clear(
        self,
        od: OrderDepth,
        fair: float,
        position: int,
        buy_vol: int,
        sell_vol: int,
    ):
        orders = []
        limit = self.p["position_limit"]
        clear_width = self.p["clear_width"]

        position_after = position + buy_vol - sell_vol

        if position_after > 0:
            for bid_price in sorted(od.buy_orders, reverse=True):
                if bid_price < fair - clear_width:
                    break
                available = od.buy_orders[bid_price]
                max_sell = limit + position - sell_vol
                desired = position_after if self._new_velocity <= 0 else max(1, position_after // 2)
                qty = min(available, desired, max_sell)
                if qty > 0:
                    orders.append(Order(PRODUCT, bid_price, -qty))
                    sell_vol += qty
                    position_after -= qty
                    print(f"  CLEAR SELL {qty}x@{bid_price}")

        elif position_after < 0:
            for ask_price in sorted(od.sell_orders):
                short_clear_width = clear_width + (1 if self._new_velocity > 0 else 0)
                if ask_price > fair + short_clear_width:
                    break
                available = abs(od.sell_orders[ask_price])
                max_buy = limit - position - buy_vol
                qty = min(available, -position_after, max_buy)
                if qty > 0:
                    orders.append(Order(PRODUCT, ask_price, qty))
                    buy_vol += qty
                    position_after += qty
                    print(f"  CLEAR BUY  {qty}x@{ask_price}")

        return orders, buy_vol, sell_vol

    def _make(
        self,
        od: OrderDepth,
        fair: float,
        position: int,
        buy_vol: int,
        sell_vol: int,
        bootstrapping: bool,
    ):
        """
        Post passive quotes. Skip on the very first tick (bootstrapping=True)
        to avoid getting adversely selected before the EMA has warmed up.
        """
        if bootstrapping:
            return []

        orders = []
        limit = self.p["position_limit"]
        disregard_edge = self.p["disregard_edge"]
        join_edge = self.p["join_edge"]
        bid_edge = self.p["make_bid_edge"]
        ask_edge = self.p["make_ask_edge"]
        soft_limit = self.p["soft_position_limit"]
        trend_positive = self._new_velocity > 0.05
        trend_negative = self._new_velocity < -0.05

        if trend_positive:
            bid_edge = max(1, bid_edge - 1)
            ask_edge += 1
        elif trend_negative:
            bid_edge += 1
            ask_edge = max(1, ask_edge - 1)

        bid_price = round(fair - bid_edge)
        bids_below_fair = sorted(
            [p for p in od.buy_orders if p < fair - disregard_edge],
            reverse=True,
        )
        if bids_below_fair:
            best_bot_bid = bids_below_fair[0]
            if fair - best_bot_bid <= join_edge:
                bid_price = best_bot_bid
            else:
                bid_price = best_bot_bid + 1

        ask_price = round(fair + ask_edge)
        asks_above_fair = sorted(
            [p for p in od.sell_orders if p > fair + disregard_edge],
        )
        if asks_above_fair:
            best_bot_ask = asks_above_fair[0]
            if best_bot_ask - fair <= join_edge:
                ask_price = best_bot_ask
            else:
                ask_price = best_bot_ask - 1

        position_after = position + buy_vol - sell_vol
        if position_after > soft_limit:
            ask_price -= 1
        elif position_after < -soft_limit:
            bid_price += 1

        buy_qty = limit - position - buy_vol
        sell_qty = limit + position - sell_vol

        if buy_qty > 0:
            orders.append(Order(PRODUCT, bid_price, buy_qty))
            print(f"  MAKE BID   {buy_qty}x@{bid_price}")

        if sell_qty > 0 and not (trend_positive and position <= 0):
            orders.append(Order(PRODUCT, ask_price, -sell_qty))
            print(f"  MAKE ASK   {sell_qty}x@{ask_price}")

        return orders

    def get_orders(self, od: OrderDepth, position: int) -> List[Order]:
        mmmid = self._compute_mmmid(od)
        bootstrapping = self._ema is None

        if mmmid is not None:
            fair = self._update_fair_value(mmmid)
        elif self._ema is not None:
            fair = self._ema + self.p["velocity_k"] * self._velocity
            self._new_ema = self._ema
            self._new_velocity = self._velocity
        else:
            return []

        buy_vol = 0
        sell_vol = 0

        take_orders, buy_vol, sell_vol = self._take(od, fair, position, buy_vol, sell_vol)
        clear_orders, buy_vol, sell_vol = self._clear(od, fair, position, buy_vol, sell_vol)
        make_orders = self._make(od, fair, position, buy_vol, sell_vol, bootstrapping)

        return take_orders + clear_orders + make_orders

    def get_state_update(self) -> dict:
        return {STATE_KEY: self._new_ema, VEL_KEY: self._new_velocity}


class Trader:
    def bid(self):
        return 15

    def run(self, state: TradingState):
        try:
            td = json.loads(state.traderData) if state.traderData else {}
        except (json.JSONDecodeError, TypeError):
            td = {}

        result = {}
        new_td = dict(td)
        position = state.position.get(PRODUCT, 0)
        od = state.order_depths.get(PRODUCT)

        if od is not None:
            trader = IprTrader(PARAMS, td)
            result[PRODUCT] = trader.get_orders(od, position)
            new_td.update(trader.get_state_update())
            fair = trader._new_ema
            velocity = trader._new_velocity
            print(json.dumps({
                "ts": state.timestamp,
                "product": PRODUCT,
                "pos": position,
                "ema": fair,
                "velocity": velocity,
                "orders": [str(order) for order in result[PRODUCT]],
            }))
        else:
            print(json.dumps({
                "ts": state.timestamp,
                "product": PRODUCT,
                "pos": position,
                "ema": td.get(STATE_KEY),
                "velocity": td.get(VEL_KEY, 0.0),
                "orders": [],
            }))

        return result, 0, json.dumps(new_td)


if __name__ == "__main__":
    import csv

    BASE = os.path.join(os.path.dirname(__file__), "..")

    def load_snapshot(price_file, product):
        rows = []
        with open(price_file, newline="") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                if row["product"] != product:
                    continue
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
                rows.append((int(row["timestamp"]), od))
        return rows

    pf = os.path.join(BASE, "data", "prices_round_1_day_0.csv")
    snapshots = load_snapshot(pf, PRODUCT)
    assert snapshots, "No IPR rows found"

    td = {}
    for i, (ts, od) in enumerate(snapshots[:5]):
        trader = IprTrader(PARAMS, td)
        orders = trader.get_orders(od, position=0)
        td.update(trader.get_state_update())
        ema = td.get(STATE_KEY)
        print(f"  tick {i}  ts={ts}  ema={ema:.2f}  orders={orders}")

    assert 11_000 < td[STATE_KEY] < 14_000, (
        f"EMA {td[STATE_KEY]:.1f} outside expected range for day 0"
    )

    trader = IprTrader(PARAMS, td)
    _ = trader.get_orders(snapshots[10][1], position=0)
    assert STATE_KEY in trader.get_state_update(), "Expected EMA in state update"
    assert VEL_KEY in trader.get_state_update(), "Expected velocity in state update"

    print("\nPASS  v1_ipr.py smoke test")
