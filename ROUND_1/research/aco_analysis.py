"""ACO market microstructure analysis for Round 1.

This script reads the three Round 1 price CSVs directly, analyzes
ASH_COATED_OSMIUM behavior, and prints a compact report with suggested
strategy parameters.
"""

from __future__ import annotations

import csv
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


PRODUCT = "ASH_COATED_OSMIUM"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PRICE_FILES = sorted(DATA_DIR.glob("prices_round_1_day_*.csv"))


def to_int(value: str) -> int | None:
    if value is None or value == "":
        return None
    return int(float(value))


def to_float(value: str) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def autocorrelation(values: list[float], lag: int) -> float:
    if len(values) <= lag + 1:
        return float("nan")
    left = values[:-lag]
    right = values[lag:]
    mean_left = statistics.fmean(left)
    mean_right = statistics.fmean(right)
    numerator = sum((x - mean_left) * (y - mean_right) for x, y in zip(left, right))
    denom_left = sum((x - mean_left) ** 2 for x in left)
    denom_right = sum((y - mean_right) ** 2 for y in right)
    if denom_left <= 0 or denom_right <= 0:
        return float("nan")
    return numerator / math.sqrt(denom_left * denom_right)


def ar1_beta(values: list[float]) -> float:
    if len(values) < 2:
        return float("nan")
    prev = values[:-1]
    curr = values[1:]
    mean_prev = statistics.fmean(prev)
    mean_curr = statistics.fmean(curr)
    numerator = sum((x - mean_prev) * (y - mean_curr) for x, y in zip(prev, curr))
    denominator = sum((x - mean_prev) ** 2 for x in prev)
    if denominator <= 0:
        return float("nan")
    return numerator / denominator


def half_life_from_deviations(mids: list[float]) -> float | None:
    if len(mids) < 2:
        return None
    mean_mid = statistics.fmean(mids)
    deviations = [mid - mean_mid for mid in mids]
    phi = ar1_beta(deviations)
    if not (0 < abs(phi) < 1):
        return None
    return math.log(0.5) / math.log(abs(phi))


def format_number(value: float | None, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.{digits}f}"


def load_rows() -> dict[int, list[dict]]:
    rows_by_day: dict[int, list[dict]] = defaultdict(list)
    for price_file in PRICE_FILES:
        with price_file.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle, delimiter=";")
            for raw in reader:
                if raw["product"] != PRODUCT:
                    continue
                day = int(raw["day"])
                bids = []
                asks = []
                for level in (1, 2, 3):
                    bid_price = to_int(raw[f"bid_price_{level}"])
                    bid_volume = to_int(raw[f"bid_volume_{level}"])
                    ask_price = to_int(raw[f"ask_price_{level}"])
                    ask_volume = to_int(raw[f"ask_volume_{level}"])
                    if bid_price is not None and bid_volume is not None:
                        bids.append((bid_price, bid_volume))
                    if ask_price is not None and ask_volume is not None:
                        asks.append((ask_price, ask_volume))
                row = {
                    "timestamp": int(raw["timestamp"]),
                    "mid": to_float(raw["mid_price"]),
                    "bids": bids,
                    "asks": asks,
                }
                rows_by_day[day].append(row)
    return dict(sorted(rows_by_day.items()))


def compute_day_stats(rows: list[dict]) -> dict:
    mids = [row["mid"] for row in rows if row["mid"] not in (None, 0)]
    spreads = []
    best_bid_volumes = []
    best_ask_volumes = []
    one_sided = 0
    empty = 0
    level_count_counter = Counter()
    bid_gap_12 = []
    bid_gap_23 = []
    ask_gap_12 = []
    ask_gap_23 = []
    bid_price_counter = Counter()
    ask_price_counter = Counter()
    best_bid_all = []
    best_ask_all = []
    fair_abs_errors = {"simple_mid": [], "volume_mid": [], "wall_mid": []}

    for idx, row in enumerate(rows):
        bids = row["bids"]
        asks = row["asks"]
        if not bids and not asks:
            empty += 1
        elif not bids or not asks:
            one_sided += 1

        level_count_counter[(len(bids), len(asks))] += 1

        if bids:
            best_bid_all.append(bids[0][1])
            best_bid_volumes.append(bids[0][1])
            for price, volume in bids:
                bid_price_counter[price] += 1
                best_bid_all.append(volume)
            if len(bids) >= 2:
                bid_gap_12.append(bids[0][0] - bids[1][0])
            if len(bids) >= 3:
                bid_gap_23.append(bids[1][0] - bids[2][0])

        if asks:
            best_ask_all.append(asks[0][1])
            best_ask_volumes.append(asks[0][1])
            for price, volume in asks:
                ask_price_counter[price] += 1
                best_ask_all.append(volume)
            if len(asks) >= 2:
                ask_gap_12.append(asks[1][0] - asks[0][0])
            if len(asks) >= 3:
                ask_gap_23.append(asks[2][0] - asks[1][0])

        if bids and asks:
            spreads.append(asks[0][0] - bids[0][0])

        if idx + 1 < len(rows) and rows[idx + 1]["mid"] not in (None, 0) and bids and asks:
            next_mid = rows[idx + 1]["mid"]
            simple_mid = (bids[0][0] + asks[0][0]) / 2
            bid_vol = bids[0][1]
            ask_vol = asks[0][1]
            volume_mid = ((asks[0][0] * bid_vol) + (bids[0][0] * ask_vol)) / (bid_vol + ask_vol)
            wall_mid = (min(price for price, _ in bids) + max(price for price, _ in asks)) / 2
            fair_abs_errors["simple_mid"].append(abs(simple_mid - next_mid))
            fair_abs_errors["volume_mid"].append(abs(volume_mid - next_mid))
            fair_abs_errors["wall_mid"].append(abs(wall_mid - next_mid))

    returns = [curr - prev for prev, curr in zip(mids, mids[1:])]
    top_wall_prices = (bid_price_counter + ask_price_counter).most_common(5)
    large_volume_threshold = percentile(best_bid_volumes + best_ask_volumes, 0.95)

    return {
        "count": len(rows),
        "mids": mids,
        "returns": returns,
        "mean": statistics.fmean(mids),
        "std": statistics.pstdev(mids),
        "min": min(mids),
        "max": max(mids),
        "median": statistics.median(mids),
        "spreads": spreads,
        "best_bid_volumes": best_bid_volumes,
        "best_ask_volumes": best_ask_volumes,
        "one_sided": one_sided,
        "empty": empty,
        "autocorr": {lag: autocorrelation(returns, lag) for lag in (1, 2, 5, 10)},
        "return_ar1": ar1_beta(returns),
        "half_life": half_life_from_deviations(mids),
        "fair_abs_errors": {
            key: statistics.fmean(values) if values else float("nan")
            for key, values in fair_abs_errors.items()
        },
        "level_count_counter": level_count_counter,
        "bid_gap_12": bid_gap_12,
        "bid_gap_23": bid_gap_23,
        "ask_gap_12": ask_gap_12,
        "ask_gap_23": ask_gap_23,
        "top_wall_prices": top_wall_prices,
        "large_volume_threshold": large_volume_threshold,
        "large_best_bids": sum(1 for value in best_bid_volumes if value >= large_volume_threshold),
        "large_best_asks": sum(1 for value in best_ask_volumes if value >= large_volume_threshold),
    }


def aggregate_stats(day_stats: dict[int, dict]) -> dict:
    all_rows = []
    for stats in day_stats.values():
        for idx, mid in enumerate(stats["mids"]):
            all_rows.append(mid)
    mids = [mid for stats in day_stats.values() for mid in stats["mids"]]
    returns = [curr - prev for prev, curr in zip(mids, mids[1:])]
    spreads = [spread for stats in day_stats.values() for spread in stats["spreads"]]
    best_bid_volumes = [v for stats in day_stats.values() for v in stats["best_bid_volumes"]]
    best_ask_volumes = [v for stats in day_stats.values() for v in stats["best_ask_volumes"]]
    fair_scores = defaultdict(list)
    level_counter = Counter()
    wall_counter = Counter()
    for stats in day_stats.values():
        for key, value in stats["fair_abs_errors"].items():
            fair_scores[key].append(value)
        level_counter.update(stats["level_count_counter"])
        wall_counter.update(dict(stats["top_wall_prices"]))

    return {
        "mids": mids,
        "returns": returns,
        "spreads": spreads,
        "best_bid_volumes": best_bid_volumes,
        "best_ask_volumes": best_ask_volumes,
        "mean": statistics.fmean(mids),
        "std": statistics.pstdev(mids),
        "min": min(mids),
        "max": max(mids),
        "median": statistics.median(mids),
        "autocorr": {lag: autocorrelation(returns, lag) for lag in (1, 2, 5, 10)},
        "return_ar1": ar1_beta(returns),
        "half_life": half_life_from_deviations(mids),
        "fair_abs_errors": {
            key: statistics.fmean(values) if values else float("nan")
            for key, values in fair_scores.items()
        },
        "level_count_counter": level_counter,
        "top_wall_prices": wall_counter.most_common(5),
        "one_sided": sum(stats["one_sided"] for stats in day_stats.values()),
        "empty": sum(stats["empty"] for stats in day_stats.values()),
    }


def recommend_params(aggregate: dict) -> dict:
    best_fair_name = min(aggregate["fair_abs_errors"], key=aggregate["fair_abs_errors"].get)
    best_mae = aggregate["fair_abs_errors"][best_fair_name]
    take_width = max(2, int(round(best_mae + 0.25)))
    clear_width = 0
    make_edge = max(3, take_width + 1)
    join_edge = max(1, make_edge - 1)
    disregard_edge = 1
    fair_value = round(aggregate["mean"])
    rationale = (
        "ACO stays tightly anchored around 10,000 with modest one-tick mean reversion, "
        "so a static fair value and small edges should capture spread without leaning too hard."
    )
    return {
        "fair_name": best_fair_name,
        "fair_value": fair_value,
        "take_width": take_width,
        "clear_width": clear_width,
        "make_edge": make_edge,
        "join_edge": join_edge,
        "disregard_edge": disregard_edge,
        "rationale": rationale,
    }


def print_day_section(day: int, stats: dict) -> None:
    print(f"Day {day}:")
    print(
        "  Mid stats: "
        f"mean={stats['mean']:.3f} std={stats['std']:.3f} min={stats['min']:.1f} "
        f"max={stats['max']:.1f} median={stats['median']:.1f}"
    )
    print(
        "  Spread stats: "
        f"mean={statistics.fmean(stats['spreads']):.3f} "
        f"p50={percentile(stats['spreads'], 0.50):.3f} "
        f"p90={percentile(stats['spreads'], 0.90):.3f}"
    )
    print(
        "  Best volumes: "
        f"bid_mean={statistics.fmean(stats['best_bid_volumes']):.2f} "
        f"ask_mean={statistics.fmean(stats['best_ask_volumes']):.2f} "
        f"wall_threshold~p95={stats['large_volume_threshold']:.2f}"
    )
    print(
        "  Book completeness: "
        f"one_sided={stats['one_sided']} empty={stats['empty']} "
        f"levels={dict(stats['level_count_counter'].most_common(4))}"
    )
    print(
        "  Return autocorr: "
        + ", ".join(
            f"lag{lag}={format_number(value)}" for lag, value in stats["autocorr"].items()
        )
        + f", ar1_beta={format_number(stats['return_ar1'])}"
    )
    print(f"  Deviation half-life: {format_number(stats['half_life'])} ticks")
    print(
        "  Fair-value MAE to next mid: "
        + ", ".join(
            f"{name}={format_number(value)}" for name, value in stats["fair_abs_errors"].items()
        )
    )
    print(
        "  Level gaps: "
        f"bid1-2={format_number(statistics.fmean(stats['bid_gap_12']) if stats['bid_gap_12'] else float('nan'))} "
        f"bid2-3={format_number(statistics.fmean(stats['bid_gap_23']) if stats['bid_gap_23'] else float('nan'))} "
        f"ask1-2={format_number(statistics.fmean(stats['ask_gap_12']) if stats['ask_gap_12'] else float('nan'))} "
        f"ask2-3={format_number(statistics.fmean(stats['ask_gap_23']) if stats['ask_gap_23'] else float('nan'))}"
    )
    print(f"  Frequent wall prices: {stats['top_wall_prices']}")


def main() -> None:
    rows_by_day = load_rows()
    if not rows_by_day:
        raise FileNotFoundError("No ACO rows found in Round 1 price files.")

    day_stats = {day: compute_day_stats(rows) for day, rows in rows_by_day.items()}
    aggregate = aggregate_stats(day_stats)
    params = recommend_params(aggregate)
    drift = day_stats[max(day_stats)]["mean"] - day_stats[min(day_stats)]["mean"]

    print("=== ACO Detailed Report ===")
    for day, stats in day_stats.items():
        print_day_section(day, stats)

    print("Aggregate:")
    print(
        "  Mid stats: "
        f"mean={aggregate['mean']:.3f} std={aggregate['std']:.3f} "
        f"min={aggregate['min']:.1f} max={aggregate['max']:.1f} median={aggregate['median']:.1f}"
    )
    print(
        "  Return autocorr: "
        + ", ".join(
            f"lag{lag}={format_number(value)}" for lag, value in aggregate["autocorr"].items()
        )
        + f", ar1_beta={format_number(aggregate['return_ar1'])}"
    )
    print(f"  Deviation half-life: {format_number(aggregate['half_life'])} ticks")
    print(
        "  Aggregate fair-value MAE: "
        + ", ".join(
            f"{name}={format_number(value)}" for name, value in aggregate["fair_abs_errors"].items()
        )
    )
    print(f"  Frequent wall prices: {aggregate['top_wall_prices']}")

    print("\n=== ACO Analysis Summary ===")
    print(f"Fair value estimate: {params['fair_value']} ({params['fair_name']})")
    print(f"Day-over-day drift: {drift:.3f} per day")
    print("Recommended parameters:")
    print(f"  take_width:     {params['take_width']}")
    print(f"  clear_width:    {params['clear_width']}")
    print(f"  make_edge:      {params['make_edge']}")
    print(f"  join_edge:      {params['join_edge']}")
    print(f"  disregard_edge: {params['disregard_edge']}")
    print(f"Rationale: {params['rationale']}")


if __name__ == "__main__":
    main()
