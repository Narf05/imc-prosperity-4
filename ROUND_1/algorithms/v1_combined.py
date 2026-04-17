"""
TASK-08: Combined Round 1 submission — ASH_COATED_OSMIUM + INTARIAN_PEPPER_ROOT.

ACO params: confirmed by full grid search (768 combos, best total PnL 11,056).
IPR params: best from partial grid search (5 combos completed); full 2,880-combo
            search pending — re-run `python run_optimization.py --target ipr`.

Upload this file directly to Prosperity.
"""

import json
import os
import sys
from typing import List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datamodel import Order, OrderDepth, TradingState

# ── ACO parameters (grid-search confirmed) ────────────────────────────────────

ACO_PARAMS = {
    "fair_value": 10_000,
    "take_width": 3,
    "clear_width": 1,
    "make_bid_edge": 2,
    "make_ask_edge": 3,
    "join_edge": 2,
    "disregard_edge": 1,
    "soft_position_limit": 10,
    "position_limit": 80,
}

# ── IPR parameters (partial grid search; refine after full run) ───────────────

IPR_PARAMS = {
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

ACO_PRODUCT = "ASH_COATED_OSMIUM"
IPR_PRODUCT = "INTARIAN_PEPPER_ROOT"
IPR_STATE_KEY = "ipr_ema"
IPR_VEL_KEY = "ipr_velocity"


# ── ACO market maker ──────────────────────────────────────────────────────────

class AcoTrader:
    def __init__(self, params: dict):
        self.p = params

    def _take(self, od, fair, position, buy_vol, sell_vol):
        orders = []
        limit = self.p["position_limit"]
        take_width = self.p["take_width"]

        for ask_price in sorted(od.sell_orders):
            if ask_price > fair - take_width:
                break
            qty = min(abs(od.sell_orders[ask_price]), limit - position - buy_vol)
            if qty > 0:
                orders.append(Order(ACO_PRODUCT, ask_price, qty))
                buy_vol += qty

        for bid_price in sorted(od.buy_orders, reverse=True):
            if bid_price < fair + take_width:
                break
            qty = min(od.buy_orders[bid_price], limit + position - sell_vol)
            if qty > 0:
                orders.append(Order(ACO_PRODUCT, bid_price, -qty))
                sell_vol += qty

        return orders, buy_vol, sell_vol

    def _clear(self, od, fair, position, buy_vol, sell_vol):
        orders = []
        limit = self.p["position_limit"]
        clear_width = self.p["clear_width"]
        position_after = position + buy_vol - sell_vol

        if position_after > 0:
            for bid_price in sorted(od.buy_orders, reverse=True):
                if bid_price < fair - clear_width:
                    break
                qty = min(od.buy_orders[bid_price], position_after,
                          limit + position - sell_vol)
                if qty > 0:
                    orders.append(Order(ACO_PRODUCT, bid_price, -qty))
                    sell_vol += qty
                    position_after -= qty

        elif position_after < 0:
            for ask_price in sorted(od.sell_orders):
                if ask_price > fair + clear_width:
                    break
                qty = min(abs(od.sell_orders[ask_price]), -position_after,
                          limit - position - buy_vol)
                if qty > 0:
                    orders.append(Order(ACO_PRODUCT, ask_price, qty))
                    buy_vol += qty
                    position_after += qty

        return orders, buy_vol, sell_vol

    def _make(self, od, fair, position, buy_vol, sell_vol):
        orders = []
        limit = self.p["position_limit"]
        disregard_edge = self.p["disregard_edge"]
        join_edge = self.p["join_edge"]
        bid_edge = self.p["make_bid_edge"]
        ask_edge = self.p["make_ask_edge"]
        soft_limit = self.p["soft_position_limit"]

        bid_price = round(fair - bid_edge)
        bids_below = sorted([p for p in od.buy_orders if p < fair - disregard_edge], reverse=True)
        if bids_below:
            best = bids_below[0]
            bid_price = best if fair - best <= join_edge else best + 1

        ask_price = round(fair + ask_edge)
        asks_above = sorted([p for p in od.sell_orders if p > fair + disregard_edge])
        if asks_above:
            best = asks_above[0]
            ask_price = best if best - fair <= join_edge else best - 1

        position_after = position + buy_vol - sell_vol
        if position_after > soft_limit:
            ask_price -= 1
        elif position_after < -soft_limit:
            bid_price += 1

        buy_qty = limit - position - buy_vol
        sell_qty = limit + position - sell_vol

        if buy_qty > 0:
            orders.append(Order(ACO_PRODUCT, bid_price, buy_qty))
        if sell_qty > 0:
            orders.append(Order(ACO_PRODUCT, ask_price, -sell_qty))

        return orders

    def get_orders(self, od: OrderDepth, position: int) -> List[Order]:
        fair = float(self.p["fair_value"])
        buy_vol = sell_vol = 0
        take, buy_vol, sell_vol = self._take(od, fair, position, buy_vol, sell_vol)
        clear, buy_vol, sell_vol = self._clear(od, fair, position, buy_vol, sell_vol)
        make = self._make(od, fair, position, buy_vol, sell_vol)
        return take + clear + make


# ── IPR market maker ──────────────────────────────────────────────────────────

class IprTrader:
    def __init__(self, params: dict, state: dict):
        self.p = params
        self._ema: Optional[float] = state.get(IPR_STATE_KEY)
        self._velocity: float = float(state.get(IPR_VEL_KEY, 0.0) or 0.0)
        self._new_ema = self._ema
        self._new_velocity = self._velocity

    def _compute_mmmid(self, od: OrderDepth) -> Optional[float]:
        adverse = self.p["adverse_volume"]
        filtered_bids = [p for p, v in od.buy_orders.items() if abs(v) <= adverse]
        filtered_asks = [p for p, v in od.sell_orders.items() if abs(v) <= adverse]
        best_bid = (max(filtered_bids) if filtered_bids
                    else (max(od.buy_orders) if od.buy_orders else None))
        best_ask = (min(filtered_asks) if filtered_asks
                    else (min(od.sell_orders) if od.sell_orders else None))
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

    def _take(self, od, fair, position, buy_vol, sell_vol):
        orders = []
        limit = self.p["position_limit"]
        take_width = self.p["take_width"]
        trend_positive = self._new_velocity > 0.05
        sell_threshold = fair + take_width + (1 if trend_positive else 0)

        for ask_price in sorted(od.sell_orders):
            if ask_price > fair - take_width:
                break
            qty = min(abs(od.sell_orders[ask_price]), limit - position - buy_vol)
            if qty > 0:
                orders.append(Order(IPR_PRODUCT, ask_price, qty))
                buy_vol += qty

        for bid_price in sorted(od.buy_orders, reverse=True):
            if bid_price < sell_threshold:
                break
            qty = min(od.buy_orders[bid_price], limit + position - sell_vol)
            if qty > 0:
                orders.append(Order(IPR_PRODUCT, bid_price, -qty))
                sell_vol += qty

        return orders, buy_vol, sell_vol

    def _clear(self, od, fair, position, buy_vol, sell_vol):
        orders = []
        limit = self.p["position_limit"]
        clear_width = self.p["clear_width"]
        position_after = position + buy_vol - sell_vol

        if position_after > 0:
            for bid_price in sorted(od.buy_orders, reverse=True):
                if bid_price < fair - clear_width:
                    break
                desired = position_after if self._new_velocity <= 0 else max(1, position_after // 2)
                qty = min(od.buy_orders[bid_price], desired, limit + position - sell_vol)
                if qty > 0:
                    orders.append(Order(IPR_PRODUCT, bid_price, -qty))
                    sell_vol += qty
                    position_after -= qty

        elif position_after < 0:
            short_clear_width = clear_width + (1 if self._new_velocity > 0 else 0)
            for ask_price in sorted(od.sell_orders):
                if ask_price > fair + short_clear_width:
                    break
                qty = min(abs(od.sell_orders[ask_price]), -position_after,
                          limit - position - buy_vol)
                if qty > 0:
                    orders.append(Order(IPR_PRODUCT, ask_price, qty))
                    buy_vol += qty
                    position_after += qty

        return orders, buy_vol, sell_vol

    def _make(self, od, fair, position, buy_vol, sell_vol, bootstrapping: bool):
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
        bids_below = sorted([p for p in od.buy_orders if p < fair - disregard_edge], reverse=True)
        if bids_below:
            best = bids_below[0]
            bid_price = best if fair - best <= join_edge else best + 1

        ask_price = round(fair + ask_edge)
        asks_above = sorted([p for p in od.sell_orders if p > fair + disregard_edge])
        if asks_above:
            best = asks_above[0]
            ask_price = best if best - fair <= join_edge else best - 1

        position_after = position + buy_vol - sell_vol
        if position_after > soft_limit:
            ask_price -= 1
        elif position_after < -soft_limit:
            bid_price += 1

        buy_qty = limit - position - buy_vol
        sell_qty = limit + position - sell_vol

        if buy_qty > 0:
            orders.append(Order(IPR_PRODUCT, bid_price, buy_qty))
        if sell_qty > 0 and not trend_positive:
            orders.append(Order(IPR_PRODUCT, ask_price, -sell_qty))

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

        buy_vol = sell_vol = 0
        take, buy_vol, sell_vol = self._take(od, fair, position, buy_vol, sell_vol)
        clear, buy_vol, sell_vol = self._clear(od, fair, position, buy_vol, sell_vol)
        make = self._make(od, fair, position, buy_vol, sell_vol, bootstrapping)
        return take + clear + make

    def get_state_update(self) -> dict:
        return {IPR_STATE_KEY: self._new_ema, IPR_VEL_KEY: self._new_velocity}


# ── Combined Trader (upload this to Prosperity) ───────────────────────────────

class Trader:
    def run(self, state: TradingState):
        try:
            td = json.loads(state.traderData) if state.traderData else {}
        except (json.JSONDecodeError, TypeError):
            td = {}

        result = {}
        new_td = dict(td)

        od_aco = state.order_depths.get(ACO_PRODUCT)
        if od_aco is not None:
            pos = state.position.get(ACO_PRODUCT, 0)
            result[ACO_PRODUCT] = AcoTrader(ACO_PARAMS).get_orders(od_aco, pos)

        od_ipr = state.order_depths.get(IPR_PRODUCT)
        if od_ipr is not None:
            pos = state.position.get(IPR_PRODUCT, 0)
            ipr = IprTrader(IPR_PARAMS, td)
            result[IPR_PRODUCT] = ipr.get_orders(od_ipr, pos)
            new_td.update(ipr.get_state_update())

        return result, 0, json.dumps(new_td)
