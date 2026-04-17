"""
TASK-04: ASH_COATED_OSMIUM (ACO) - Static fair-value market maker.

Strategy: three-phase per tick
  Phase 1 - TAKE  : lift asks below fair-take_width; hit bids above fair+take_width
  Phase 2 - CLEAR : reduce position by trading at fair +/- clear_width
  Phase 3 - MAKE  : post passive bid/ask, penny or join existing bot quotes

Fair value is static at 10,000 (confirmed stable across all 3 data days).

Upload this file to Prosperity as-is, or import AcoTrader into v1_combined.py.
"""

import os
import sys
from typing import List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datamodel import Order, OrderDepth, TradingState

# Parameters
# Updated from the latest TASK-07 grid-search results in this repo.

PARAMS = {
    "fair_value": 10_000,
    "take_width": 3,
    "clear_width": 1,
    "make_bid_edge": 2,
    "make_ask_edge": 3,   # slightly wider ask — confirmed by grid search
    "join_edge": 2,
    "disregard_edge": 1,
    "soft_position_limit": 10,
    "position_limit": 80,
}

PRODUCT = "ASH_COATED_OSMIUM"


class AcoTrader:
    """
    Self-contained ACO market maker. Can be used standalone or embedded inside
    a combined Trader class.
    """

    def __init__(self, params: dict = None):
        self.p = params or PARAMS

    def _take(
        self,
        od: OrderDepth,
        fair: float,
        position: int,
        buy_vol: int,
        sell_vol: int,
    ) -> List[Order]:
        """
        Aggressively trade against any bot orders that are clearly mis-priced
        relative to the fair value.
        """
        orders = []
        limit = self.p["position_limit"]
        take_width = self.p["take_width"]

        for ask_price in sorted(od.sell_orders):
            if ask_price > fair - take_width:
                break
            available = abs(od.sell_orders[ask_price])
            max_buy = limit - position - buy_vol
            qty = min(available, max_buy)
            if qty > 0:
                orders.append(Order(PRODUCT, ask_price, qty))
                buy_vol += qty
                print(f"  TAKE BUY  {qty}x@{ask_price}  (fair={fair})")

        for bid_price in sorted(od.buy_orders, reverse=True):
            if bid_price < fair + take_width:
                break
            available = od.buy_orders[bid_price]
            max_sell = limit + position - sell_vol
            qty = min(available, max_sell)
            if qty > 0:
                orders.append(Order(PRODUCT, bid_price, -qty))
                sell_vol += qty
                print(f"  TAKE SELL {qty}x@{bid_price}  (fair={fair})")

        return orders, buy_vol, sell_vol

    def _clear(
        self,
        od: OrderDepth,
        fair: float,
        position: int,
        buy_vol: int,
        sell_vol: int,
    ) -> List[Order]:
        """
        Reduce an unwanted accumulated position by trading at fair +/- clear_width.
        Only trades against existing bot orders and never posts a new level.
        """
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
                qty = min(available, position_after, max_sell)
                if qty > 0:
                    orders.append(Order(PRODUCT, bid_price, -qty))
                    sell_vol += qty
                    position_after -= qty
                    print(f"  CLEAR SELL {qty}x@{bid_price}")

        elif position_after < 0:
            for ask_price in sorted(od.sell_orders):
                if ask_price > fair + clear_width:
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
    ) -> List[Order]:
        """
        Post passive bid and ask, pennying or joining existing bot quotes where
        profitable. Skew prices slightly when position is outside the soft limit.
        """
        orders = []
        limit = self.p["position_limit"]
        disregard_edge = self.p["disregard_edge"]
        join_edge = self.p["join_edge"]
        bid_edge = self.p["make_bid_edge"]
        ask_edge = self.p["make_ask_edge"]
        soft_limit = self.p["soft_position_limit"]

        bid_price = round(fair - bid_edge)
        bids_below_fair = sorted(
            [p for p in od.buy_orders if p < fair - disregard_edge],
            reverse=True,
        )
        if bids_below_fair:
            best_bot_bid = bids_below_fair[0]
            gap = fair - best_bot_bid
            if gap <= join_edge:
                bid_price = best_bot_bid
            else:
                bid_price = best_bot_bid + 1

        ask_price = round(fair + ask_edge)
        asks_above_fair = sorted(
            [p for p in od.sell_orders if p > fair + disregard_edge],
        )
        if asks_above_fair:
            best_bot_ask = asks_above_fair[0]
            gap = best_bot_ask - fair
            if gap <= join_edge:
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

        if sell_qty > 0:
            orders.append(Order(PRODUCT, ask_price, -sell_qty))
            print(f"  MAKE ASK   {sell_qty}x@{ask_price}")

        return orders

    def get_orders(self, od: OrderDepth, position: int) -> List[Order]:
        fair = float(self.p["fair_value"])
        buy_vol = 0
        sell_vol = 0

        take_orders, buy_vol, sell_vol = self._take(od, fair, position, buy_vol, sell_vol)
        clear_orders, buy_vol, sell_vol = self._clear(od, fair, position, buy_vol, sell_vol)
        make_orders = self._make(od, fair, position, buy_vol, sell_vol)

        return take_orders + clear_orders + make_orders


class Trader:
    def bid(self):
        return 15

    def run(self, state: TradingState):
        result = {}
        position = state.position.get(PRODUCT, 0)
        od = state.order_depths.get(PRODUCT)

        print(f"[ACO] ts={state.timestamp}  pos={position}")

        if od is not None:
            trader = AcoTrader(PARAMS)
            result[PRODUCT] = trader.get_orders(od, position)

        return result, 0, ""


if __name__ == "__main__":
    import csv

    BASE = os.path.join(os.path.dirname(__file__), "..")

    def load_snapshot(price_file, product):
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
                return od
        return None

    pf = os.path.join(BASE, "data", "prices_round_1_day_0.csv")
    od = load_snapshot(pf, PRODUCT)
    assert od is not None, "No ACO rows found"

    trader = AcoTrader()
    orders = trader.get_orders(od, position=0)
    print(f"\nOrders from flat position: {orders}")
    assert any(o.quantity > 0 for o in orders), "Expected at least one buy order"
    assert any(o.quantity < 0 for o in orders), "Expected at least one sell order"

    orders_long = trader.get_orders(od, position=50)
    print(f"Orders from long +50 position: {orders_long}")

    print("\nPASS  v1_aco.py smoke test")
