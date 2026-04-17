"""Manual auction optimizer for the Round 1 exchange auction.

The script first looks for DRYLAND_FLAX and EMBER_MUSHROOM in the local
Round 1 CSVs. The supplied repository data does not include those products,
so the implementation also contains an analytical fallback that recommends
dominant bids under data absence and explains the limitation.
"""

from __future__ import annotations

import csv
from collections import defaultdict
import math
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PRODUCT_CONFIG = {
    "DRYLAND_FLAX": {"buyback": 30.0, "fee": 0.0},
    "EMBER_MUSHROOM": {"buyback": 20.0, "fee": 0.10},
}
TEST_QUANTITIES = [1, 5, 10, 20, 50, 100]


def discover_available_rows() -> dict[str, dict[str, list[dict]]]:
    found: dict[str, dict[str, list[dict]]] = {
        product: {"price_rows": [], "trade_rows": []} for product in PRODUCT_CONFIG
    }

    for price_file in sorted(DATA_DIR.glob("prices_round_1_day_*.csv")):
        with price_file.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle, delimiter=";")
            for row in reader:
                product = row.get("product")
                if product in found:
                    found[product]["price_rows"].append(row)

    for trade_file in sorted(DATA_DIR.glob("trades_round_1_day_*.csv")):
        with trade_file.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle, delimiter=";")
            for row in reader:
                product = row.get("symbol")
                if product in found:
                    found[product]["trade_rows"].append(row)

    return found


def cumulative_bid_volume(bids: dict[float, int], price: float) -> int:
    return sum(volume for bid_price, volume in bids.items() if bid_price >= price)


def cumulative_ask_volume(asks: dict[float, int], price: float) -> int:
    return sum(volume for ask_price, volume in asks.items() if ask_price <= price)


def reconstruct_curves(price_rows: list[dict]) -> tuple[dict[float, int], dict[float, int]]:
    bids: dict[float, int] = defaultdict(int)
    asks: dict[float, int] = defaultdict(int)
    for row in price_rows:
        for level in (1, 2, 3):
            bid_price = row.get(f"bid_price_{level}")
            bid_volume = row.get(f"bid_volume_{level}")
            ask_price = row.get(f"ask_price_{level}")
            ask_volume = row.get(f"ask_volume_{level}")
            if bid_price and bid_volume:
                bids[float(bid_price)] += int(float(bid_volume))
            if ask_price and ask_volume:
                asks[float(ask_price)] += int(float(ask_volume))
    return dict(bids), dict(asks)


def clearing_price_without_us(bids: dict[float, int], asks: dict[float, int]) -> float | None:
    if not bids or not asks:
        return None
    candidate_prices = sorted(set(bids) | set(asks))
    best_price = None
    best_volume = -1
    for price in candidate_prices:
        volume = min(cumulative_bid_volume(bids, price), cumulative_ask_volume(asks, price))
        if volume > best_volume or (volume == best_volume and (best_price is None or price > best_price)):
            best_volume = volume
            best_price = price
    return best_price


def simulate_bid(
    bids: dict[float, int],
    asks: dict[float, int],
    bid_price: float,
    bid_quantity: int,
    buyback: float,
    fee: float,
) -> dict:
    augmented_bids = dict(bids)
    augmented_bids[bid_price] = augmented_bids.get(bid_price, 0) + bid_quantity
    clearing_price = clearing_price_without_us(augmented_bids, asks)
    if clearing_price is None or clearing_price > bid_price:
        filled = 0
    else:
        supply_at_clearing = cumulative_ask_volume(asks, clearing_price)
        preexisting_demand = cumulative_bid_volume(bids, clearing_price)
        if clearing_price == bid_price:
            preexisting_demand += bids.get(bid_price, 0)
        queue_ahead = preexisting_demand
        filled = max(0, min(bid_quantity, supply_at_clearing - queue_ahead))
    profit = (buyback - clearing_price - fee) * filled if clearing_price is not None else 0.0
    return {
        "bid_price": bid_price,
        "bid_quantity": bid_quantity,
        "clearing_price": clearing_price,
        "filled_quantity": filled,
        "profit": profit,
    }


def analytical_fallback(product: str, buyback: float, fee: float) -> dict:
    recommended_price = math.floor(buyback - fee - 1e-9)
    recommended_qty = max(TEST_QUANTITIES)
    conservative_profit = (buyback - recommended_price - fee) * recommended_qty
    rationale = (
        "No auction order-book data was present in the Round 1 CSVs, so the fallback is to bid the "
        "highest strictly profitable integer price and the largest tested size. If filled, every unit "
        "remains profitable even when your own bid sets the clearing price."
    )
    return {
        "product": product,
        "recommended_bid_price": recommended_price,
        "recommended_bid_quantity": recommended_qty,
        "expected_clearing_price": float(recommended_price),
        "expected_profit": conservative_profit,
        "rationale": rationale,
        "used_fallback": True,
    }


def optimize_from_data(product: str, price_rows: list[dict], buyback: float, fee: float) -> dict:
    bids, asks = reconstruct_curves(price_rows)
    base_clearing = clearing_price_without_us(bids, asks)
    if base_clearing is None:
        return analytical_fallback(product, buyback, fee)

    candidates = []
    for step in range(11):
        price = base_clearing - step
        for quantity in TEST_QUANTITIES:
            result = simulate_bid(bids, asks, price, quantity, buyback, fee)
            candidates.append(result)

    best = max(candidates, key=lambda item: (item["profit"], item["filled_quantity"], -item["clearing_price"]))
    best["product"] = product
    best["recommended_bid_price"] = best.pop("bid_price")
    best["recommended_bid_quantity"] = best.pop("bid_quantity")
    best["expected_clearing_price"] = best.pop("clearing_price")
    best["expected_profit"] = best.pop("profit")
    best["used_fallback"] = False
    best["rationale"] = (
        f"Reconstructed order-book snapshots imply a base clearing price of {base_clearing:.2f}; "
        "the selected bid maximizes simulated profit while respecting last-in-queue priority."
    )
    return best


def main() -> None:
    available = discover_available_rows()
    recommendations = []

    for product, cfg in PRODUCT_CONFIG.items():
        rows = available[product]["price_rows"]
        if rows:
            recommendation = optimize_from_data(product, rows, cfg["buyback"], cfg["fee"])
        else:
            recommendation = analytical_fallback(product, cfg["buyback"], cfg["fee"])
        recommendations.append(recommendation)

    missing_products = [
        product
        for product, payload in available.items()
        if not payload["price_rows"] and not payload["trade_rows"]
    ]
    if missing_products:
        print(
            "Note: no auction data was found in the local Round 1 CSVs for "
            + ", ".join(missing_products)
            + ". Using analytical fallback recommendations."
        )

    print("=== Manual Trading Recommendations ===\n")
    total_profit = 0.0
    for recommendation in recommendations:
        total_profit += recommendation["expected_profit"]
        label = recommendation["product"]
        suffix = " (after 0.10/unit fee)" if label == "EMBER_MUSHROOM" else ""
        print(f"{label}:")
        print(f"  Recommended bid price:    {recommendation['recommended_bid_price']}")
        print(f"  Recommended bid quantity: {recommendation['recommended_bid_quantity']}")
        print(f"  Expected clearing price:  {recommendation['expected_clearing_price']}")
        print(f"  Expected profit:          {recommendation['expected_profit']:.2f} XIRECs{suffix}")
        print(f"  Rationale: {recommendation['rationale']}")
        print()

    print(f"Total expected manual profit: {total_profit:.2f} XIRECs")


if __name__ == "__main__":
    main()
