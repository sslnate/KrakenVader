"""Position exit guidance for BTC 15-minute Kalshi contracts.

This module is advisory only. It never submits or cancels orders.
Prices are contract values in dollars (0.01-0.99).
"""
from dataclasses import dataclass

@dataclass
class ExitPlan:
    mark: float
    pnl_per_contract: float
    pnl_pct_on_cost: float
    stop: float
    first_target: float
    final_target: float
    action: str
    reason: str


def _dollars(market, dollars_key, cents_key):
    value = market.get(dollars_key)
    if value not in (None, ""):
        return float(value)
    value = market.get(cents_key)
    if value not in (None, ""):
        return float(value) / 100.0
    return None


def advise_exit(trade, market, seconds_left, reversal="NONE", stop_cents=15,
                first_target_cents=15, final_target_cents=25, time_exit_seconds=120):
    if not trade or trade.get("status") != "OPEN":
        return None
    entry = float(trade.get("entry_price", 0) or 0)
    if not 0 < entry < 1:
        return None
    bid = _dollars(market, "yes_bid_dollars", "yes_bid")
    ask = _dollars(market, "yes_ask_dollars", "yes_ask")
    if bid is None or ask is None or not (0 < bid < 1 and 0 < ask < 1):
        return None
    # Executable liquidation marks: YES holders sell at YES bid; NO holders buy YES at ask.
    mark = bid if trade.get("direction") == "UP" else 1.0 - ask
    pnl = mark - entry
    pnl_pct = pnl / entry * 100
    stop = max(0.01, entry - stop_cents / 100)
    t1 = min(0.99, entry + first_target_cents / 100)
    t2 = min(0.99, entry + final_target_cents / 100)

    opposing = ((trade.get("direction") == "UP" and reversal == "REVERSAL_DOWN") or
                (trade.get("direction") == "DOWN" and reversal == "REVERSAL_UP"))
    if mark <= stop:
        action, reason = "EXIT NOW", f"Executable mark is at/below the {stop_cents}¢ risk stop."
    elif opposing and pnl > 0:
        action, reason = "TAKE PROFIT / EXIT", "Independent reversal detector is opposing the held position while it is profitable."
    elif seconds_left is not None and seconds_left <= time_exit_seconds:
        action, reason = "CLOSE BEFORE EXPIRY", "Time-based risk rule: avoid relying on a last-minute quote or settlement move."
    elif mark >= t2:
        action, reason = "TAKE PROFIT", f"Final target reached (+{final_target_cents}¢ per contract); consider closing the remainder."
    elif mark >= t1:
        action, reason = "TRIM / TRAIL", f"First target reached (+{first_target_cents}¢); consider taking partial profit and protecting the rest."
    else:
        action, reason = "HOLD WITH STOP", "No exit trigger yet; keep the predefined stop active and reassess each refresh."
    return ExitPlan(mark, pnl, pnl_pct, stop, t1, t2, action, reason)
