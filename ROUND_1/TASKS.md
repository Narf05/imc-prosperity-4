# Round 1 — Task Board

## Context (read this before any task)

**Competition:** IMC Prosperity 4 — algorithmic trading competition.  
**Goal:** Write a Python `Trader` class that earns ≥ 200,000 XIRECs across the round.  
**Products in Round 1:**
- `ASH_COATED_OSMIUM` (ACO) — position limit ±80, price ~10,000, very stable/mean-reverting
- `INTARIAN_PEPPER_ROOT` (IPR) — position limit ±80, price trending strongly upward (~+1,000/day)

**Mechanism:** The `Trader.run(state)` method is called ~10,000 times per simulation. Each call receives a `TradingState` with the current order book, recent trades, and your position. You return `(orders_dict, conversions, traderData_str)`. State persists between calls only via the `traderData` string (jsonpickle, max 50k chars). Runs on AWS Lambda (Python 3.12).

**Repository layout:**
```
ROUND_1/
├── datamodel.py                   # Official classes: TradingState, Order, OrderDepth, Trade, etc.
├── backtester.py                  # [TASK-01] Exchange simulation engine
├── algorithms/
│   ├── v1_aco.py                  # [TASK-04] ASH_COATED_OSMIUM strategy
│   ├── v1_ipr.py                  # [TASK-05] INTARIAN_PEPPER_ROOT strategy
│   └── v1_combined.py             # [TASK-08] Final submission combining all strategies
├── research/
│   ├── aco_analysis.py            # [TASK-02] ACO price dynamics script
│   ├── ipr_analysis.py            # [TASK-03] IPR price dynamics script
│   └── manual_trading.py          # [TASK-06] Auction optimization script
├── backtest_results/              # CSV/JSON output from TASK-07
└── data/
    ├── prices_round_1_day_-2.csv  # Historical order book snapshots, day -2
    ├── prices_round_1_day_-1.csv  # Historical order book snapshots, day -1
    ├── prices_round_1_day_0.csv   # Historical order book snapshots, day 0
    ├── trades_round_1_day_-2.csv  # Historical market trades, day -2
    ├── trades_round_1_day_-1.csv  # Historical market trades, day -1
    └── trades_round_1_day_0.csv   # Historical market trades, day 0
```

**Data file formats:**

`prices_round_1_day_X.csv` — semicolon-separated:
```
day;timestamp;product;bid_price_1;bid_volume_1;bid_price_2;bid_volume_2;bid_price_3;bid_volume_3;ask_price_1;ask_volume_1;ask_price_2;ask_volume_2;ask_price_3;ask_volume_3;mid_price;profit_and_loss
```
- `timestamp` goes from 0 to 999,900 in steps of 100 (10,000 rows per day)
- `mid_price` may be 0 when one side is empty — filter these out
- Up to 3 bid levels and 3 ask levels per snapshot

`trades_round_1_day_X.csv` — semicolon-separated:
```
timestamp;buyer;seller;symbol;currency;price;quantity
```
- `buyer` and `seller` are bot IDs (or empty for anonymous)

**Key price observations (already verified):**
- ACO: mean ~10,000 across all 3 days, range ~9,977–10,023 (±23 from mean, total range ~46)
- IPR: mean drifts +~1,000/day: day-2 ~10,500, day-1 ~11,500, day-0 ~12,500

---

## TASK-01 — Build the Backtesting Engine

**Output file:** `ROUND_1/backtester.py`  
**Dependencies:** None — this task is fully self-contained.

### What to build

A backtesting engine that replays historical CSV data and simulates the exchange matching engine against any `Trader` class. It must match the real exchange behavior closely enough to give trustworthy PnL estimates.

### Detailed specification

**Entry point:**
```python
def run_backtest(
    trader,               # instance of a Trader class (has .run(state) method)
    price_files: list,    # list of price CSV paths e.g. ["data/prices_round_1_day_-2.csv", ...]
    trade_files: list,    # list of trades CSV paths e.g. ["data/trades_round_1_day_-2.csv", ...]
    verbose: bool = False # if True, print per-iteration debug info
) -> dict:
    # returns a summary dict with keys:
    # "pnl_per_day": list of floats
    # "total_pnl": float
    # "final_positions": dict[product, int]
    # "trade_log": list of dicts (timestamp, product, price, quantity, side)
```

**Exchange simulation rules** (must match Prosperity exactly):

1. **Order matching:** When the trader places a buy order at price P and there are bot sell orders at price ≤ P, execute them in ascending price order until the quantity is filled or no more eligible levels exist. Symmetrically for sell orders.

2. **Position limit enforcement:** Before processing any orders in an iteration, check that the cumulative buy (sell) volume, if fully filled, would not exceed the long (short) position limit. If it would, cancel ALL orders for that product (not just the excess).
   - Position limits: ACO = 80, IPR = 80

3. **Passive order residual:** After immediate matching, any unfilled remainder is placed passively. In the next iteration, it should appear in market_trades as executed if a bot trades against it (simulate this by checking if the next snapshot's order book has moved through that price level — or simplistically, assume bots will trade a fraction of passive orders; see note below).

4. **Simplification for passive orders:** For the backtest, assume passive orders are **never filled** (conservative estimate). This is simpler to implement and still gives useful relative rankings between strategies. Document this limitation clearly in the module docstring.

5. **PnL calculation:** Track cash flow directly. Each buy of Q units at price P changes cash by `-Q * P`. Each sell changes cash by `+Q * P`. Final PnL = cash + sum(position[p] * mid_price[p]) for each product p (mark-to-market at the last mid_price of the day).

6. **Market trades:** Populate `state.market_trades` from the trades CSV rows whose timestamp matches the current iteration timestamp.

7. **Own trades:** Populate `state.own_trades` with the trades executed in the previous iteration.

8. **traderData:** Pass the `traderData` string returned by the trader back in as `state.traderData` on the next call. Initialize as `""`.

9. **Multi-day continuity:** Position and traderData carry over between days. Cash resets per day for PnL reporting, but cumulative position continues.

**Data loading helper:**
```python
def load_day(price_file: str, trade_file: str) -> tuple:
    # returns (price_rows, trade_rows) as lists of parsed dicts
```

**Required imports:** only `csv`, `json`, `collections`, `datamodel` (from the same directory).

### Acceptance criteria

- Running `run_backtest(trader, [...], [...])` with a dummy trader that sends no orders returns `total_pnl = 0.0`.
- Running with a trader that buys everything at the best ask produces a negative PnL (paid spread repeatedly).
- The function prints or returns per-iteration position and cash when `verbose=True`.
- No crashes on any of the three supplied day files.

---

## TASK-02 — Research: ASH_COATED_OSMIUM Price Dynamics

**Output file:** `ROUND_1/research/aco_analysis.py`  
**Dependencies:** None — reads CSVs directly, no other tasks needed.

### Goal

Deeply characterize the behavior of `ASH_COATED_OSMIUM` across the three data days, and produce a set of recommended trading parameters backed by data.

### What to analyze

**1. Basic statistics (per day and aggregate):**
- Mid-price distribution: mean, std, min, max, median
- Distribution of bid-ask spreads (ask_price_1 - bid_price_1) at each timestamp
- Distribution of best bid/ask volumes
- Number of timestamps with one-sided or empty books

**2. Mean-reversion properties:**
- Plot (or print) mid-price over time for each day
- Compute autocorrelation of mid-price returns at lag 1, 2, 5, 10 (use `statistics` or `numpy`)
- Fit a simple AR(1) model: `return_t = beta * return_{t-1} + epsilon`. Report beta.
- Estimate the "half-life" of deviations from the day mean: how many ticks does it take for a deviation to halve?

**3. Fair value estimation:**
- Test multiple fair value candidates:
  - Simple mid-price `(best_bid + best_ask) / 2`
  - Volume-weighted mid: `(best_ask * bid_vol + best_bid * ask_vol) / (bid_vol + ask_vol)` (i.e., price weighted by opposite volume)
  - Wall mid: `(min(all_bids) + max(all_asks)) / 2`
- For each, compute the mean absolute deviation from the next-tick mid price (predictive power)

**4. Order book structure:**
- Typical number of levels (1, 2, or 3 present)
- Distribution of level-2 and level-3 presence
- Typical spread between level-1 and level-2 bids/asks
- Are there recurring "wall" prices? (prices that appear very frequently in the book)

**5. Bot order size:**
- Distribution of best-bid and best-ask volumes
- Identify any anomalously large orders (walls) that could signal informed activity

### Output

Print a summary report at the end of the script containing:

```
=== ACO Analysis Summary ===
Fair value estimate: <number>
Day-over-day drift: <number> per day (or "none")
Recommended parameters:
  take_width:    <n>   # buy/sell when price is this far from fair
  clear_width:   <n>   # edge at which to reduce position
  make_edge:     <n>   # default spread half-width for passive quotes
  join_edge:     <n>   # join existing quotes within this distance from fair
  disregard_edge: <n>  # ignore levels within this distance (too close to fair)
Rationale: <1-2 sentences>
```

---

## TASK-03 — Research: INTARIAN_PEPPER_ROOT Price Dynamics

**Output file:** `ROUND_1/research/ipr_analysis.py`  
**Dependencies:** None — reads CSVs directly.

### Goal

Characterize the trending behavior of `INTARIAN_PEPPER_ROOT` and identify the best method to estimate a dynamic fair value that the trading algorithm can use.

### What to analyze

**1. Trend characterization:**
- Mid-price per day: mean, std, min, max
- Overall drift: confirm ~+1,000/day. Compute exact intraday drift rate (units per 100-tick interval)
- Is the trend linear? Fit `price = a * timestamp + b` per day and report R². 
- Is there intraday mean-reversion on top of the trend?

**2. Intraday volatility:**
- Compute tick-by-tick returns: `r_t = mid_{t} - mid_{t-1}`
- Distribution of returns: mean, std, kurtosis
- Are returns autocorrelated after detrending? (compute AR(1) beta on detrended returns)

**3. Fair value estimation approaches — compare all of these:**

   a. **Linear regression (per day):** `fair = slope * timestamp + intercept` — train on first N ticks, predict rest. Report MAE vs actual mid.  
   b. **EMA:** `fair_t = alpha * mid_t + (1 - alpha) * fair_{t-1}`. Test alpha ∈ {0.01, 0.05, 0.1, 0.2, 0.5}. Report how closely the EMA tracks the current mid.  
   c. **Velocity EMA:** `velocity_t = alpha_v * (mid_t - mid_{t-1}) + (1 - alpha_v) * velocity_{t-1}`, then `fair_t = mid_t + velocity_t * k`. Report best k.  
   d. **Mean-reversion around trend:** Fit trend line, then apply AR(1) correction to residuals.

   For each approach, report: mean squared error vs actual mid (1-step ahead), and whether it helps avoid adverse selection.

**4. Bid-ask spread and order book:**
- Same as Task-02 for ACO: typical spread, volume distribution, wall prices
- Does the spread widen around price "jumps"? 

**5. Informed trader detection:**
- In `trades_round_1_day_X.csv`, are there non-anonymous buyer/seller IDs (i.e., non-empty buyer/seller fields)?
- If so, do trades by specific IDs predict subsequent price moves? (check if buying by ID X precedes price increases)

### Output

Print a summary report:

```
=== IPR Analysis Summary ===
Trend rate: ~<X> per 100 ticks
Best fair value method: <name>
Best parameters for that method: <params>
Day-over-day starting price: day-2=~X, day-1=~X, day0=~X
Recommended parameters:
  fair_value_method: <name>
  ema_alpha / slope: <value>
  take_width:        <n>
  clear_width:       <n>
  make_edge:         <n>
  adverse_volume:    <n>  # ignore large bot orders when estimating mid (adverse selection protection)
Rationale: <1-2 sentences>
```

---

## TASK-04 — Algorithm: ASH_COATED_OSMIUM

**Output file:** `ROUND_1/algorithms/v1_aco.py`  
**Dependencies:** None — use the parameter defaults below. (Results from TASK-02 can improve it, but the algorithm must work standalone.)

### What to build

A `Trader` class that trades only `ASH_COATED_OSMIUM` using a static fair-value market-making strategy. The logic has three phases per iteration: **take**, **clear**, **make**.

### Starting parameters

```python
PARAMS = {
    "fair_value": 10000,   # known stable price
    "take_width": 2,       # lift any ask ≤ fair-2 or hit any bid ≥ fair+2
    "clear_width": 0,      # reduce position if quote is at fair ± 0 (at mid)
    "make_bid_edge": 3,    # passive bid at fair - 3
    "make_ask_edge": 3,    # passive ask at fair + 3
    "join_edge": 2,        # join (match) existing quote if it's within 2 of fair
    "disregard_edge": 1,   # ignore bot quotes within 1 of fair (they'll trade at mid)
    "soft_position_limit": 30,  # skew quotes when position exceeds this
    "position_limit": 80,
}
```

### Phase 1: Take

Scan the order book. For every bot sell order at price ≤ `fair_value - take_width`, send a buy order against it (lift the ask). For every bot buy order at price ≥ `fair_value + take_width`, send a sell order against it (hit the bid). Respect position limit minus current position.

### Phase 2: Clear

If your position after Phase 1 is positive, try to reduce it by selling into any bot buy orders at price ≥ `fair_value - clear_width`. If position is negative, buy into bot sell orders at price ≤ `fair_value + clear_width`. This prevents positions from building up.

### Phase 3: Make

Post passive quotes on both sides using remaining allowed volume (position_limit - position - buy_volume_so_far for bids). 

Bid price: start at `fair_value - make_bid_edge`. If there are bot buy orders in range (`fair_value - disregard_edge` to `fair_value - make_bid_edge`), penny the best one (quote at bot_bid + 1), but only if it's still below `fair_value - disregard_edge`.

Ask price: symmetric.

**Position skew:** If `abs(position) > soft_position_limit`, tighten the bid (raise by 1) if short, or tighten the ask (lower by 1) if long. This helps mean-revert the position.

### State management

No state needed between iterations for ACO — the fair value is static. Set `traderData = ""` and `conversions = 0`.

### Structure

```python
from datamodel import OrderDepth, TradingState, Order
from typing import List
import json

PARAMS = { ... }

class Trader:
    def run(self, state: TradingState):
        result = {}
        position = state.position.get("ASH_COATED_OSMIUM", 0)
        order_depth = state.order_depths.get("ASH_COATED_OSMIUM")
        if order_depth:
            result["ASH_COATED_OSMIUM"] = self._trade_aco(order_depth, position)
        return result, 0, ""

    def _trade_aco(self, order_depth, position) -> List[Order]:
        ...
```

### Acceptance criteria

- All three phases are implemented.
- Never sends orders that would exceed position limit ±80.
- Returns valid `(dict, int, str)` from `run()`.
- Logged output (via `print`) shows the fair value and order intentions.

---

## TASK-05 — Algorithm: INTARIAN_PEPPER_ROOT

**Output file:** `ROUND_1/algorithms/v1_ipr.py`  
**Dependencies:** None — use the defaults below.

### What to build

A `Trader` class that trades only `INTARIAN_PEPPER_ROOT` using a **dynamic fair value** (EMA-based) market-making strategy. The price trends strongly; a static fair value will lead to large adverse positions. The fair value must adapt each tick.

### Starting parameters

```python
PARAMS = {
    "ema_alpha": 0.1,       # smoothing factor; higher = faster tracking
    "take_width": 2,        # take orders this far outside fair value
    "clear_width": 0,
    "make_bid_edge": 3,
    "make_ask_edge": 3,
    "join_edge": 2,
    "disregard_edge": 1,
    "adverse_volume": 15,   # don't use large orders to estimate mid (adverse selection)
    "soft_position_limit": 30,
    "position_limit": 80,
}
```

### Fair value estimation

Each tick, compute the current market mid:
1. Get best bid and best ask from the order book.
2. Filter for "market maker" mid: ignore best bid/ask if their volume exceeds `adverse_volume` (these are informed traders, not MMs); fall back to the next level or the last known price.
3. Update EMA: `ema = alpha * mmmid + (1 - alpha) * last_ema`
4. Use `ema` as the fair value for this tick.

Bootstrap: on the first tick, set `ema = mmmid`.

### State persistence

The EMA value must persist across ticks. Use `traderData`:
```python
# Loading
state_obj = json.loads(state.traderData) if state.traderData else {}
ema = state_obj.get("ipr_ema", None)

# Saving
state_obj["ipr_ema"] = ema
return result, 0, json.dumps(state_obj)
```

### Trading logic

Identical to TASK-04 (take → clear → make), but use the EMA as the fair value rather than the static 10,000.

**Important edge case:** On the very first tick (ema is None, traderData is empty), do not place any make orders. Only place take orders if the spread looks clearly profitable (best_ask - best_bid > 4). This avoids getting immediately adversely selected on startup.

### Acceptance criteria

- EMA updates correctly every tick.
- State persists via `traderData` (verify by printing ema on tick 2+).
- Never exceeds position limit ±80.
- On day-0, the fair value estimate should be in the range 11,994–13,007.

---

## TASK-06 — Manual Trading: Auction Optimization

**Output file:** `ROUND_1/research/manual_trading.py`  
**Dependencies:** None.

### Context

The round includes a manual **Exchange Auction** for two products:

| Product | Guaranteed buyback | Fee |
|---|---|---|
| `DRYLAND_FLAX` | 30 per unit | none |
| `EMBER_MUSHROOM` | 20 per unit | 0.10 per unit |

**Auction mechanics:**
- You submit a **single limit order** (price, quantity) for each product.
- You submit **last** — no other orders arrive after yours, but you have **last time priority** at every price level (worst queue position).
- Exchange selects a single **clearing price** that: (1) maximizes total traded volume, then (2) breaks ties by choosing the higher price.
- All bids at price ≥ clearing price execute at the clearing price. All asks at price ≤ clearing price execute at the clearing price.
- After the auction, the Merchant Guild **buys back your inventory** at the fixed prices above.

**Your goal:** Buy as many units as possible at a price below the guaranteed buyback price, net of fees.

### Analysis to perform

**1. Load and parse the auction order book**

The auction order book is provided in the `trades_round_1_day_X.csv` files (look for DRYLAND_FLAX and EMBER_MUSHROOM symbols) or may be embedded in the price CSV. Parse all existing bids and asks for these products to reconstruct the order book before your order.

If the data files don't contain these products, note this and proceed to analytical reasoning only.

**2. Reconstruct the supply/demand curve**

From all existing buy orders (bids), build a cumulative demand curve: at each price level, how many total units are bid at ≥ that price?

From all existing sell orders (asks), build a cumulative supply curve: at each price level, how many total units are offered at ≤ that price?

**3. Find the clearing price without your order**

The clearing price without your order is where supply meets demand (or the highest price where supply ≥ demand if no exact cross). Note this.

**4. Simulate your order's impact**

Since you submit last (last time priority), adding your bid of size Q at price P:
- Increases demand at price P and above by Q units.
- May change the clearing price if your bid is above the current clearing price.
- Even if the clearing price stays the same, you may or may not get filled (depends on total demand vs supply at clearing price; you are last in queue).

Compute: for bid prices P ∈ {existing_clearing_price, existing_clearing_price - 1, ..., existing_clearing_price - 10} and quantities Q ∈ {1, 5, 10, 20, 50, 100}:
- Will you be filled? (Is supply at P ≥ your queue position?)
- What is the clearing price?
- What is your profit? `profit = (buyback_price - clearing_price - fee) * filled_quantity`

**5. Optimal order**

Report the (price, quantity) pair that maximizes expected profit for each product.

### Output

```
=== Manual Trading Recommendations ===

DRYLAND_FLAX:
  Recommended bid price:    <X>
  Recommended bid quantity: <Y>
  Expected clearing price:  <Z>
  Expected profit:          <P> XIRECs
  Rationale: <1-2 sentences>

EMBER_MUSHROOM:
  Recommended bid price:    <X>
  Recommended bid quantity: <Y>
  Expected clearing price:  <Z>
  Expected profit:          <P> XIRECs (after 0.10/unit fee)
  Rationale: <1-2 sentences>

Total expected manual profit: <T> XIRECs
```

---

## TASK-07 — Parameter Optimization

**Output files:** `ROUND_1/backtest_results/aco_grid_search.json`, `ROUND_1/backtest_results/ipr_grid_search.json`  
**Dependencies:** TASK-01 (backtester.py) and TASK-04 (v1_aco.py) and TASK-05 (v1_ipr.py) must exist.

### Goal

Run a grid search over the key parameters for each product strategy, using the backtester to measure PnL. Find the parameter set that maximizes total PnL across all three days.

### Grid search parameters

**ASH_COATED_OSMIUM:**
```python
aco_grid = {
    "take_width":        [1, 2, 3],
    "clear_width":       [0, 1],
    "make_bid_edge":     [2, 3, 4, 5],
    "make_ask_edge":     [2, 3, 4, 5],
    "disregard_edge":    [1, 2],
    "soft_position_limit": [10, 20, 30, 40],
}
```

**INTARIAN_PEPPER_ROOT:**
```python
ipr_grid = {
    "ema_alpha":         [0.05, 0.1, 0.15, 0.2, 0.3],
    "take_width":        [1, 2, 3],
    "make_bid_edge":     [2, 3, 4],
    "make_ask_edge":     [2, 3, 4],
    "adverse_volume":    [10, 15, 20, 999],  # 999 = disabled
    "soft_position_limit": [20, 30, 40],
}
```

### How to run

For each parameter combination:
1. Instantiate the relevant `Trader` class with those parameters.
2. Call `run_backtest(trader, price_files, trade_files)`.
3. Record `total_pnl`, `pnl_per_day`, and `final_positions`.

Write results to JSON files sorted by `total_pnl` descending.

### Output format

```json
[
  {
    "rank": 1,
    "params": {"take_width": 1, "make_bid_edge": 3, ...},
    "total_pnl": 45231.5,
    "pnl_per_day": [14200.0, 15800.0, 15231.5],
    "final_positions": {"ASH_COATED_OSMIUM": 3}
  },
  ...
]
```

Also print a human-readable top-10 leaderboard to stdout.

### Notes

- Keep the runs fast: avoid any O(n²) loops in the backtest inner loop.
- Total combinations: ACO ~96, IPR ~270. Should complete in under a few minutes.
- If the Trader class does not support constructor params, modify `v1_aco.py` / `v1_ipr.py` to accept an optional `params` dict argument in `__init__`.

---

## TASK-08 — Final Combined Trader

**Output file:** `ROUND_1/algorithms/v1_combined.py`  
**Dependencies:** TASK-04, TASK-05 (to understand the sub-strategies). TASK-07 output (to pick best params).

### Goal

Merge both product strategies into a single, clean, submission-ready `Trader` class. This is the file that will be uploaded to the Prosperity platform.

### Architecture

Model the structure after the Frankfurt Hedgehogs reference (per-product trader classes, dispatched from a central `Trader.run()`):

```python
class AcoTrader:
    def __init__(self, state, trader_data, params): ...
    def get_orders(self) -> list: ...

class IprTrader:
    def __init__(self, state, trader_data, params): ...
    def get_orders(self) -> list: ...

class Trader:
    def run(self, state: TradingState):
        trader_data = json.loads(state.traderData) if state.traderData else {}
        new_trader_data = {}

        result = {}
        conversions = 0

        if "ASH_COATED_OSMIUM" in state.order_depths:
            aco = AcoTrader(state, trader_data, ACO_PARAMS)
            result["ASH_COATED_OSMIUM"] = aco.get_orders()

        if "INTARIAN_PEPPER_ROOT" in state.order_depths:
            ipr = IprTrader(state, trader_data, IPR_PARAMS)
            result["INTARIAN_PEPPER_ROOT"] = ipr.get_orders()
            new_trader_data.update(ipr.get_state_update())

        return result, conversions, json.dumps(new_trader_data)
```

### Requirements

1. **Parametrized:** Both `ACO_PARAMS` and `IPR_PARAMS` are module-level dicts. Update them with the best values found in TASK-07.

2. **Structured logging:** Every call to `run()` must print a single JSON line:
   ```python
   print(json.dumps({
       "ts": state.timestamp,
       "pos": state.position,
       "aco_fv": ...,
       "ipr_fv": ...,
       "orders": [str(o) for orders in result.values() for o in orders]
   }))
   ```

3. **Graceful degradation:** If a product is absent from `state.order_depths`, skip it silently. Do not crash.

4. **No external libraries beyond:** `json`, `math`, `statistics`, `numpy`, `typing`, `jsonpickle`, `datamodel`.

5. **Passes the `bid()` method check:** Add a `bid(self)` stub that returns any integer (required by the platform):
   ```python
   def bid(self):
       return 15
   ```

6. **Single file:** Everything needed to run must be in `v1_combined.py` plus `datamodel.py`. No other local imports.

### Acceptance criteria

- `from algorithms.v1_combined import Trader; t = Trader(); t.run(mock_state)` returns `(dict, int, str)` without error.
- The returned `traderData` string is valid JSON.
- All orders respect position limits for both products.
- File is ≤ 500 lines (keep it clean; extract helpers if needed).

---

## Quick Reference: datamodel.py classes

```python
class Order:
    symbol: str
    price: int       # positive = limit price
    quantity: int    # positive = buy, negative = sell

class OrderDepth:
    buy_orders: Dict[int, int]   # {price: volume} — volumes are POSITIVE
    sell_orders: Dict[int, int]  # {price: volume} — volumes are NEGATIVE

class Trade:
    symbol: str; price: int; quantity: int
    buyer: str; seller: str; timestamp: int
    # buyer/seller = "SUBMISSION" if it's your trade, else bot ID or ""

class TradingState:
    traderData: str           # your persisted state string from last tick
    timestamp: int            # 0, 100, 200, ..., 999900 within a day
    listings: Dict[str, Listing]
    order_depths: Dict[str, OrderDepth]
    own_trades: Dict[str, List[Trade]]
    market_trades: Dict[str, List[Trade]]
    position: Dict[str, int]  # current position per product
    observations: Observation
```

**Gotcha:** `sell_orders` values are **negative integers** in the real exchange (e.g., `{10010: -5}` means 5 units offered at 10010). Always take `abs()` when using sell volumes.
