
"""Kalshi V2 execution helpers. Live trading is opt-in in the Streamlit UI."""
import base64
import os
import time
import uuid
from urllib.parse import urlsplit

import requests
from cryptography.hazmat.primitives.serialization import load_pem_private_key
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives import hashes

BASE = "https://external-api.kalshi.com/trade-api/v2"
PREFIX = "/trade-api/v2"

class KalshiClient:
    def __init__(self, key_id: str, private_key_pem: str, base_url: str = BASE):
        self.key_id = key_id.strip()
        self.base_url = base_url.rstrip("/")
        self.private_key = load_pem_private_key(private_key_pem.encode(), password=None)

    def _headers(self, method: str, path: str):
        ts = str(int(time.time() * 1000))
        path_only = urlsplit(path).path
        message = (ts + method.upper() + PREFIX + path_only).encode()
        if isinstance(self.private_key, Ed25519PrivateKey):
            sig = self.private_key.sign(message)
        else:
            sig = self.private_key.sign(
                message,
                padding.PSS(mgf=padding.MGF1(hashes.SHA256()),
                            salt_length=hashes.SHA256().digest_size),
                hashes.SHA256(),
            )
        return {
            "KALSHI-ACCESS-KEY": self.key_id,
            "KALSHI-ACCESS-TIMESTAMP": ts,
            "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode(),
            "Content-Type": "application/json",
        }

    def request(self, method: str, path: str, *, params=None, payload=None):
        r = requests.request(
            method, self.base_url + path, params=params, json=payload,
            headers=self._headers(method, path), timeout=10,
        )
        r.raise_for_status()
        return r.json() if r.content else {}

    def submit_ioc(self, ticker: str, side: str, count: float, price_dollars: float):
        # V2 quotes the YES leg: bid buys YES; ask sells YES (buys NO exposure).
        payload = {
            "ticker": ticker,
            "client_order_id": str(uuid.uuid4()),
            "side": side,
            "count": f"{count:.2f}",
            "price": f"{price_dollars:.4f}",
            "time_in_force": "immediate_or_cancel",
            "self_trade_prevention_type": "taker_at_cross",
            "cancel_order_on_pause": True,
        }
        data = self.request("POST", "/portfolio/events/orders", payload=payload)
        return data.get("order", data)

def _dollars(market, dollars_key, cents_key):
    value = market.get(dollars_key)
    if value not in (None, ""):
        return float(value)
    value = market.get(cents_key)
    if value not in (None, ""):
        return float(value) / 100.0
    return None

def execute_entry(client, market, direction, contracts=10):
    ticker = market["ticker"]
    yes_bid = _dollars(market, "yes_bid_dollars", "yes_bid")
    yes_ask = _dollars(market, "yes_ask_dollars", "yes_ask")
    if yes_bid is None or yes_ask is None:
        raise RuntimeError("Kalshi market did not provide both YES bid and ask; refusing blind order.")
    if direction == "UP":
        side, price, position_entry = "bid", yes_ask, yes_ask
    elif direction == "DOWN":
        side, price, position_entry = "ask", yes_bid, 1.0 - yes_bid
    else:
        raise ValueError("Only UP or DOWN predictions can be traded.")
    if not (0.01 <= price <= 0.99):
        raise RuntimeError(f"Invalid executable quote: {price}")
    result = client.submit_ioc(ticker, side, contracts, price)
    filled = float(result.get("fill_count", 0) or 0)
    avg_yes = result.get("average_fill_price")
    if avg_yes not in (None, ""):
        avg_yes = float(avg_yes)
        position_entry = avg_yes if direction == "UP" else 1.0 - avg_yes
    return {
        "ticker": ticker, "direction": direction, "side": side,
        "contracts_requested": contracts, "contracts_filled": filled,
        "entry_price": position_entry, "entry_yes_price": float(avg_yes) if avg_yes not in (None, "") else price,
        "entry_order_id": result.get("order_id"),
        "status": "OPEN" if filled > 0 else "NO_FILL",
    }

def manage_stop_loss(client, trade, market, stop_cents=35):
    """Exit filled contracts when executable liquidation value is <= entry - 35c."""
    if trade.get("status") != "OPEN" or float(trade.get("contracts_filled", 0)) <= 0:
        return trade
    yes_bid = _dollars(market, "yes_bid_dollars", "yes_bid")
    yes_ask = _dollars(market, "yes_ask_dollars", "yes_ask")
    if yes_bid is None or yes_ask is None:
        return trade
    direction = trade["direction"]
    mark = yes_bid if direction == "UP" else 1.0 - yes_ask
    stop_price = float(trade["entry_price"]) - stop_cents / 100.0
    trade["mark_price"] = mark
    trade["stop_price"] = stop_price
    if mark > stop_price:
        return trade
    # Liquidate using IOC: sell YES for UP, buy YES to close synthetic NO for DOWN.
    side = "ask" if direction == "UP" else "bid"
    exit_yes_price = yes_bid if direction == "UP" else yes_ask
    result = client.submit_ioc(
        trade["ticker"], side, float(trade["contracts_filled"]), exit_yes_price
    )
    closed = float(result.get("fill_count", 0) or 0)
    trade["contracts_filled"] = max(0.0, float(trade["contracts_filled"]) - closed)
    trade["stop_order_id"] = result.get("order_id")
    trade["last_exit_fill_count"] = closed
    trade["status"] = "STOPPED" if trade["contracts_filled"] <= 0.0001 else "OPEN"
    trade["stop_triggered"] = True
    return trade
