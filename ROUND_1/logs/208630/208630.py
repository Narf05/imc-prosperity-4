import json
from typing import Dict, List, Optional

from datamodel import Order, OrderDepth, TradingState


ACO = "ASH_COATED_OSMIUM"
IPR = "INTARIAN_PEPPER_ROOT"

ACO_PARAMS = {
    "fair_value": 10000,
    "take_width": 3,
    "clear_width": 1,
    "make_bid_edge": 2,
    "make_ask_edge": 3,
    "join_edge": 2,
    "disregard_edge": 1,
    "soft_position_limit": 10,
    "position_limit": 80,
}

IPR_PARAMS = {
    "ema_alpha": 0.3,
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


class MarketMaker:
    def __init__(self, symbol: str, params: dict):
        self.symbol = symbol
        self.params = params
        self.last_fair_value: Optional[float] = None

    def get_fair_value(
        self,
        order_depth: OrderDepth,
        position: int,
    ) -> tuple[Optional[float], bool]:
        raise NotImplementedError

    def get_state_update(self) -> dict:
        return {}

    def get_orders(self, order_depth: OrderDepth, position: int) -> List[Order]:
        fair_value, skip_make = self.get_fair_value(order_depth, position)
        self.last_fair_value = fair_value
        if fair_value is None:
            return []

        buy_volume = 0
        sell_volume = 0

        take_orders, buy_volume, sell_volume = self._take(
            order_depth, fair_value, position, buy_volume, sell_volume
        )
        clear_orders, buy_volume, sell_volume = self._clear(
            order_depth, fair_value, position, buy_volume, sell_volume
        )
        make_orders = [] if skip_make else self._make(
            order_depth, fair_value, position, buy_volume, sell_volume
        )
        return take_orders + clear_orders + make_orders

    def _take(
        self,
        order_depth: OrderDepth,
        fair_value: float,
        position: int,
        buy_volume: int,
        sell_volume: int,
    ) -> tuple[List[Order], int, int]:
        orders: List[Order] = []
        limit = self.params["position_limit"]
        take_width = self.params["take_width"]

        for ask_price in sorted(order_depth.sell_orders):
            if ask_price > fair_value - take_width:
                break
            available = abs(order_depth.sell_orders[ask_price])
            max_buy = limit - position - buy_volume
            quantity = min(available, max_buy)
            if quantity > 0:
                orders.append(Order(self.symbol, ask_price, quantity))
                buy_volume += quantity

        for bid_price in sorted(order_depth.buy_orders, reverse=True):
            if bid_price < fair_value + take_width:
                break
            available = order_depth.buy_orders[bid_price]
            max_sell = limit + position - sell_volume
            quantity = min(available, max_sell)
            if quantity > 0:
                orders.append(Order(self.symbol, bid_price, -quantity))
                sell_volume += quantity

        return orders, buy_volume, sell_volume

    def _clear(
        self,
        order_depth: OrderDepth,
        fair_value: float,
        position: int,
        buy_volume: int,
        sell_volume: int,
    ) -> tuple[List[Order], int, int]:
        orders: List[Order] = []
        limit = self.params["position_limit"]
        clear_width = self.params["clear_width"]
        position_after = position + buy_volume - sell_volume

        if position_after > 0:
            for bid_price in sorted(order_depth.buy_orders, reverse=True):
                if bid_price < fair_value - clear_width:
                    break
                available = order_depth.buy_orders[bid_price]
                max_sell = limit + position - sell_volume
                quantity = min(available, position_after, max_sell)
                if quantity > 0:
                    orders.append(Order(self.symbol, bid_price, -quantity))
                    sell_volume += quantity
                    position_after -= quantity

        elif position_after < 0:
            for ask_price in sorted(order_depth.sell_orders):
                if ask_price > fair_value + clear_width:
                    break
                available = abs(order_depth.sell_orders[ask_price])
                max_buy = limit - position - buy_volume
                quantity = min(available, -position_after, max_buy)
                if quantity > 0:
                    orders.append(Order(self.symbol, ask_price, quantity))
                    buy_volume += quantity
                    position_after += quantity

        return orders, buy_volume, sell_volume

    def _make(
        self,
        order_depth: OrderDepth,
        fair_value: float,
        position: int,
        buy_volume: int,
        sell_volume: int,
    ) -> List[Order]:
        orders: List[Order] = []
        limit = self.params["position_limit"]
        disregard_edge = self.params["disregard_edge"]
        join_edge = self.params["join_edge"]
        bid_edge = self.params["make_bid_edge"]
        ask_edge = self.params["make_ask_edge"]
        soft_limit = self.params["soft_position_limit"]

        bid_price = round(fair_value - bid_edge)
        eligible_bids = sorted(
            [price for price in order_depth.buy_orders if price < fair_value - disregard_edge],
            reverse=True,
        )
        if eligible_bids:
            best_bot_bid = eligible_bids[0]
            if fair_value - best_bot_bid <= join_edge:
                bid_price = best_bot_bid
            else:
                bid_price = best_bot_bid + 1

        ask_price = round(fair_value + ask_edge)
        eligible_asks = sorted(
            [price for price in order_depth.sell_orders if price > fair_value + disregard_edge]
        )
        if eligible_asks:
            best_bot_ask = eligible_asks[0]
            if best_bot_ask - fair_value <= join_edge:
                ask_price = best_bot_ask
            else:
                ask_price = best_bot_ask - 1

        if position > soft_limit:
            ask_price -= 1
        elif position < -soft_limit:
            bid_price += 1

        buy_quantity = limit - position - buy_volume
        sell_quantity = limit + position - sell_volume

        if buy_quantity > 0:
            orders.append(Order(self.symbol, bid_price, buy_quantity))
        if sell_quantity > 0:
            orders.append(Order(self.symbol, ask_price, -sell_quantity))
        return orders


class AcoTrader(MarketMaker):
    def __init__(self, params: dict):
        super().__init__(ACO, params)

    def get_fair_value(
        self,
        order_depth: OrderDepth,
        position: int,
    ) -> tuple[Optional[float], bool]:
        return float(self.params["fair_value"]), False


class IprTrader(MarketMaker):
    STATE_KEY = "ipr_ema"

    def __init__(self, params: dict, trader_data: dict):
        super().__init__(IPR, params)
        self.trader_data = trader_data
        self.ema = trader_data.get(self.STATE_KEY)
        self.new_ema = self.ema

    def _compute_market_maker_mid(self, order_depth: OrderDepth) -> Optional[float]:
        adverse_volume = self.params["adverse_volume"]
        filtered_bids = [
            price for price, volume in order_depth.buy_orders.items()
            if abs(volume) <= adverse_volume
        ]
        filtered_asks = [
            price for price, volume in order_depth.sell_orders.items()
            if abs(volume) <= adverse_volume
        ]

        best_bid = max(filtered_bids) if filtered_bids else (
            max(order_depth.buy_orders) if order_depth.buy_orders else None
        )
        best_ask = min(filtered_asks) if filtered_asks else (
            min(order_depth.sell_orders) if order_depth.sell_orders else None
        )

        if best_bid is None or best_ask is None:
            return None
        return (best_bid + best_ask) / 2.0

    def get_fair_value(
        self,
        order_depth: OrderDepth,
        position: int,
    ) -> tuple[Optional[float], bool]:
        mmmid = self._compute_market_maker_mid(order_depth)
        bootstrapping = self.ema is None

        if mmmid is not None:
            alpha = self.params["ema_alpha"]
            self.new_ema = mmmid if self.ema is None else alpha * mmmid + (1 - alpha) * self.ema
            return float(self.new_ema), bootstrapping

        if self.ema is not None:
            self.new_ema = self.ema
            return float(self.ema), bootstrapping

        return None, True

    def get_state_update(self) -> dict:
        return {self.STATE_KEY: self.new_ema}


class Trader:
    def bid(self):
        return 15

    def run(self, state: TradingState):
        try:
            trader_data = json.loads(state.traderData) if state.traderData else {}
        except (json.JSONDecodeError, TypeError):
            trader_data = {}

        new_trader_data = dict(trader_data)
        result: Dict[str, List[Order]] = {}

        aco_fair = None
        ipr_fair = None

        if ACO in state.order_depths:
            aco = AcoTrader(ACO_PARAMS)
            result[ACO] = aco.get_orders(
                state.order_depths[ACO],
                state.position.get(ACO, 0),
            )
            aco_fair = aco.last_fair_value

        if IPR in state.order_depths:
            ipr = IprTrader(IPR_PARAMS, trader_data)
            result[IPR] = ipr.get_orders(
                state.order_depths[IPR],
                state.position.get(IPR, 0),
            )
            new_trader_data.update(ipr.get_state_update())
            ipr_fair = ipr.last_fair_value

        print(json.dumps({
            "ts": state.timestamp,
            "pos": state.position,
            "aco_fv": aco_fair,
            "ipr_fv": ipr_fair,
            "orders": [str(order) for orders in result.values() for order in orders],
        }))

        return result, 0, json.dumps(new_trader_data)