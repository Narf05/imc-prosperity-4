from datamodel import Order, TradingState, OrderDepth
from typing import Dict, List
import json
import numpy as np


class Trader:
    POSITION_LIMITS = {
        "ASH_COATED_OSMIUM": 80,
        "INTARIAN_PEPPER_ROOT": 80,
    }

    OSMIUM_FAIR_WINDOW    = 50
    OSMIUM_AGGRESSIVE_DEV = 6

    IMBALANCE_THRESHOLD   = 0.3  # ab 30% Ungleichgewicht → mehr Volumen auf bevorzugte Seite

    def run(self, state: TradingState):
        result: Dict[str, List[Order]] = {}
        conversions = 0

        data = {}
        if state.traderData:
            try:
                data = json.loads(state.traderData)
            except Exception:
                data = {}

        if "osmium_mid_history" not in data:
            data["osmium_mid_history"] = []

        for product, order_depth in state.order_depths.items():
            orders: List[Order] = []
            position = state.position.get(product, 0)
            limit = self.POSITION_LIMITS.get(product, 0)

            if not order_depth.buy_orders or not order_depth.sell_orders:
                result[product] = orders
                continue

            best_bid = max(order_depth.buy_orders.keys())
            best_bid_volume = order_depth.buy_orders[best_bid]
            best_ask = min(order_depth.sell_orders.keys())
            best_ask_volume = order_depth.sell_orders[best_ask]

            if product == "ASH_COATED_OSMIUM":
                history = data["osmium_mid_history"]
                history.append((best_bid + best_ask) / 2)
                data["osmium_mid_history"] = history[-self.OSMIUM_FAIR_WINDOW:]
                orders.extend(self.trade_osmium(
                    product, position, limit,
                    best_bid, best_bid_volume,
                    best_ask, best_ask_volume,
                    data["osmium_mid_history"],
                    order_depth,
                ))

            elif product == "INTARIAN_PEPPER_ROOT":
                orders.extend(self.trade_pepper(
                    product, position, limit, order_depth,
                ))

            result[product] = orders

        return result, conversions, json.dumps(data)

    def trade_osmium(
        self,
        product: str,
        position: int,
        limit: int,
        best_bid: int,
        best_bid_volume: int,
        best_ask: int,
        best_ask_volume: int,
        history: List[float],
        order_depth: OrderDepth,
    ) -> List[Order]:
        orders: List[Order] = []

        # Fair Value: fest 10000 (Osmium mean-revertiert immer zu 10000)
        fair_value = 10000
        fft_direction = 0  # -1 fällt, 0 neutral, +1 steigt
        if len(history) >= 10:
            h = np.array(history)
            fft = np.fft.rfft(h)
            mask = np.zeros_like(fft)
            mask[0] = fft[0]
            dominant_idx = int(np.argmax(np.abs(fft[1:]))) + 1
            mask[dominant_idx] = fft[dominant_idx]
            filtered = np.fft.irfft(mask, n=len(h))
            if filtered[-1] > filtered[-2]:
                fft_direction = 1
            elif filtered[-1] < filtered[-2]:
                fft_direction = -1

        # Order Book Imbalance: +1 = viele Bids, -1 = viele Asks
        total_bid_vol = sum(order_depth.buy_orders.values())
        total_ask_vol = sum(-v for v in order_depth.sell_orders.values())
        total_vol = total_bid_vol + total_ask_vol
        imbalance = (total_bid_vol - total_ask_vol) / total_vol if total_vol > 0 else 0.0

        max_buy  = limit - position
        max_sell = limit + position

        # Aggressiv bei großer Abweichung (Threshold von 8 auf 5 gesenkt)
        if best_ask <= fair_value - self.OSMIUM_AGGRESSIVE_DEV:
            for price in sorted(order_depth.sell_orders.keys()):
                if max_buy <= 0:
                    break
                qty = min(max_buy, -order_depth.sell_orders[price])
                if qty > 0:
                    orders.append(Order(product, price, qty))
                    max_buy -= qty

        elif best_bid >= fair_value + self.OSMIUM_AGGRESSIVE_DEV:
            for price in sorted(order_depth.buy_orders.keys(), reverse=True):
                if max_sell <= 0:
                    break
                qty = min(max_sell, order_depth.buy_orders[price])
                if qty > 0:
                    orders.append(Order(product, price, -qty))
                    max_sell -= qty

        else:
            if best_ask < fair_value and max_buy > 0:
                qty = min(max_buy, -best_ask_volume)
                if qty > 0:
                    orders.append(Order(product, best_ask, qty))

            if best_bid > fair_value and max_sell > 0:
                qty = min(max_sell, best_bid_volume)
                if qty > 0:
                    orders.append(Order(product, best_bid, -qty))

        rem_buy  = limit - position - sum(o.quantity for o in orders if o.quantity > 0)
        rem_sell = limit + position - sum(-o.quantity for o in orders if o.quantity < 0)

        bid_quote = best_bid + 1
        ask_quote = best_ask - 1

        # Signal kombinieren: Imbalance + FFT-Richtung
        # fft_direction: +1 steigt, -1 fällt, 0 neutral
        # imbalance: +1 viele Bids, -1 viele Asks
        signal = 0
        if fft_direction == -1 or imbalance > self.IMBALANCE_THRESHOLD:
            signal = 1   # Preis fällt oder viele Käufer → mehr kaufen
        elif fft_direction == 1 or imbalance < -self.IMBALANCE_THRESHOLD:
            signal = -1  # Preis steigt oder viele Verkäufer → mehr verkaufen

        if signal == 1:
            buy_frac, sell_frac = 1.0, 0.25   # maximal kaufen, wenig verkaufen
        elif signal == -1:
            buy_frac, sell_frac = 0.25, 1.0   # wenig kaufen, maximal verkaufen
        else:
            buy_frac, sell_frac = 1.0, 1.0    # neutral: beide Seiten voll

        bid_qty = round(rem_buy * buy_frac)
        ask_qty = round(rem_sell * sell_frac)

        if bid_qty > 0 and bid_quote < best_ask:
            orders.append(Order(product, bid_quote, bid_qty))

        if ask_qty > 0 and ask_quote > best_bid:
            orders.append(Order(product, ask_quote, -ask_qty))

        return orders

    def trade_pepper(
        self,
        product: str,
        position: int,
        limit: int,
        order_depth: OrderDepth,
    ) -> List[Order]:
        orders: List[Order] = []

        max_buy = limit - position
        for price in sorted(order_depth.sell_orders.keys()):
            if max_buy <= 0:
                break
            qty = min(max_buy, -order_depth.sell_orders[price])
            if qty > 0:
                orders.append(Order(product, price, qty))
                max_buy -= qty

        return orders