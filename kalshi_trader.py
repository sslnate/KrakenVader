"""Safer Kalshi V2 limit-order execution for KrakenVader.

All prices are dollars per contract. The bot deliberately fails closed when
order/fill state cannot be verified. Stop handling is refresh-driven, not an
exchange-hosted guaranteed stop.
"""
from __future__ import annotations

import base64
import json
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from urllib.parse import urlsplit

import requests
from cryptography.hazmat.primitives.serialization import load_pem_private_key
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives import hashes

BASE = "https://external-api.kalshi.com/trade-api/v2"
PREFIX = "/trade-api/v2"
ENTRY_CAP = 0.40
TAKE_PROFIT_CENTS = 8
STOP_LOSS_CENTS = 5
CONTRACTS = 1
DAILY_LOSS_LIMIT = 10.0
MIN_SIGNAL_SCORE = 70.0
EXPIRY_BUFFER_SECONDS = 45


class KalshiClient:
    def __init__(self, key_id: str, private_key_pem: str, base_url: str = BASE,
                 read_base_url: str = "https://external-api-read.kalshi.com/trade-api/v2"):
        self.key_id = key_id.strip()
        self.base_url = base_url.rstrip("/")
        self.read_base_url = read_base_url.rstrip("/")
        self.private_key = load_pem_private_key(private_key_pem.encode(), password=None)

    def _headers(self, method: str, path: str):
        ts = str(int(time.time() * 1000))
        path_only = urlsplit(path).path
        message = (ts + method.upper() + PREFIX + path_only).encode()
        if isinstance(self.private_key, Ed25519PrivateKey):
            sig = self.private_key.sign(message)
        else:
            sig = self.private_key.sign(message, padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=hashes.SHA256().digest_size), hashes.SHA256())
        return {
            "KALSHI-ACCESS-KEY": self.key_id,
            "KALSHI-ACCESS-TIMESTAMP": ts,
            "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode(),
            "Content-Type": "application/json",
        }

    def request(self, method, path, *, params=None, payload=None):
        host = self.read_base_url if method.upper() == "GET" else self.base_url
        response = requests.request(method, host + path, params=params,
            json=payload, headers=self._headers(method, path), timeout=10)
        response.raise_for_status()
        return response.json() if response.content else {}

    def place_limit(self, ticker, book_side, count, price, client_order_id,
                    *, post_only=False, tif="good_till_canceled"):
        payload = {
            "ticker": ticker, "client_order_id": client_order_id,
            "side": book_side, "count": f"{count:.2f}",
            "price": f"{price:.4f}", "time_in_force": tif,
            "self_trade_prevention_type": "taker_at_cross",
            "post_only": bool(post_only), "cancel_order_on_pause": True,
        }
        data = self.request("POST", "/portfolio/events/orders", payload=payload)
        return data.get("order", data)

    def get_order(self, order_id):
        # Order reads remain on the portfolio read endpoint.
        data = self.request("GET", f"/portfolio/orders/{order_id}")
        return data.get("order", data)

    def cancel_order(self, order_id, ticker=None):
        params = {"market_ticker": ticker} if ticker else None
        data = self.request("DELETE", f"/portfolio/events/orders/{order_id}", params=params)
        return data.get("order", data)

    def find_order_by_client_id(self, ticker, client_order_id):
        data = self.request("GET", "/portfolio/orders", params={"ticker": ticker, "limit": 100})
        for order in data.get("orders", []):
            if order.get("client_order_id") == client_order_id:
                return order
        return None

    def get_fills(self, ticker=None, order_id=None):
        params = {"limit": 200}
        if ticker: params["ticker"] = ticker
        if order_id: params["order_id"] = order_id
        data = self.request("GET", "/portfolio/fills", params=params)
        return data.get("fills", [])

    def get_positions(self, ticker=None):
        params = {"limit": 200, "count_filter": "position"}
        if ticker: params["ticker"] = ticker
        data = self.request("GET", "/portfolio/positions", params=params)
        return data.get("market_positions", data.get("positions", []))


def dollars(market, dollars_key, cents_key):
    value = market.get(dollars_key)
    if value not in (None, ""):
        return float(value)
    value = market.get(cents_key)
    return float(value) / 100 if value not in (None, "") else None


def new_client_id(ticker, purpose):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"krakenvader:{ticker}:{purpose}"))


def order_fill_count(order):
    for key in ("fill_count", "fill_count_fp", "taker_fill_count"):
        if order.get(key) not in (None, ""):
            return float(order[key])
    return 0.0


def order_avg_price(order, direction):
    # V2 average_fill_price is the YES-book fill price in dollars.
    raw = order.get("average_fill_price") or order.get("average_fill_price_dollars")
    if raw not in (None, ""):
        yes_price = float(raw)
        return yes_price if direction == "UP" else 1.0 - yes_price
    # Derive weighted price from actual fill records where possible.
    return None


class TradingStore:
    """Postgres-backed journal. Live execution is disabled without this store."""
    def __init__(self, database_url):
        if not database_url:
            raise RuntimeError("KRAKENVADER_DATABASE_URL is required for durable live-trading state")
        try:
            import psycopg2
            from psycopg2.extras import Json
        except ImportError as exc:
            raise RuntimeError("Install psycopg2-binary to use durable trading storage") from exc
        self.psycopg2, self.Json = psycopg2, Json
        self.database_url = database_url
        self._init_db()

    def _connect(self):
        return self.psycopg2.connect(self.database_url, connect_timeout=8)

    def _init_db(self):
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("CREATE TABLE IF NOT EXISTS krakenvader_state (state_key TEXT PRIMARY KEY, payload JSONB NOT NULL, updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW())")
            cur.execute("INSERT INTO krakenvader_state(state_key,payload) VALUES('main', %s) ON CONFLICT DO NOTHING", (self.Json({"trades": {}, "attempted": [], "realized": {}, "emergency_shutdown": False}),))

    def load(self):
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT payload FROM krakenvader_state WHERE state_key='main'")
            row = cur.fetchone()
            return row[0] if row else {"trades": {}, "attempted": [], "realized": {}, "emergency_shutdown": False}

    def save(self, state):
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("UPDATE krakenvader_state SET payload=%s, updated_at=NOW() WHERE state_key='main'", (self.Json(state),))

    def emergency_stop(self):
        state = self.load(); state["emergency_shutdown"] = True; self.save(state)

    def clear_emergency_stop(self):
        state = self.load(); state["emergency_shutdown"] = False; self.save(state)


@contextmanager
def _noop_context():
    yield


def realized_loss_today(state):
    today = datetime.now(timezone.utc).date().isoformat()
    return min(0.0, float(state.get("realized", {}).get(today, 0.0)))


def _record_realized(state, pnl):
    today = datetime.now(timezone.utc).date().isoformat()
    state.setdefault("realized", {})[today] = round(
        float(state.get("realized", {}).get(today, 0.0)) + pnl, 4)


def _get_trade_quote(market, direction):
    bid = dollars(market, "yes_bid_dollars", "yes_bid")
    ask = dollars(market, "yes_ask_dollars", "yes_ask")
    if bid is None or ask is None:
        raise RuntimeError("Kalshi market is missing YES bid/ask quotes")
    # Liquidation mark expressed in the held outcome's dollars.
    return bid if direction == "UP" else 1.0 - ask, bid, ask


def start_entry(client, state, market, direction, confidence, close_dt):
    ticker = market["ticker"]
    if ticker in state.get("attempted", []):
        return {"status": "ENTRY_ALREADY_ATTEMPTED"}
    if confidence < MIN_SIGNAL_SCORE:
        return {"status": "SKIPPED_LOW_SCORE", "score": confidence}
    if state.get("emergency_shutdown"):
        return {"status": "EMERGENCY_SHUTDOWN"}
    # Refuse to enter if this market already has an account position; this avoids
    # mixing manual trades with the bot's one-contract journal.
    existing_positions = client.get_positions(ticker)
    for position in existing_positions:
        if abs(float(position.get("position_fp", 0) or 0)) > 0.0001:
            return {"status": "EXISTING_ACCOUNT_POSITION", "position": position}
    if realized_loss_today(state) <= -DAILY_LOSS_LIMIT:
        return {"status": "DAILY_LOSS_LIMIT"}
    terminal = {"CLOSED", "NO_FILL", "ENTRY_ERROR", "SKIPPED_LOW_SCORE"}
    if any(t.get("status") not in terminal for t in state.get("trades", {}).values()):
        return {"status": "MAX_ONE_POSITION"}
    seconds_left = (close_dt - datetime.now(timezone.utc)).total_seconds() if close_dt else 0
    if seconds_left <= EXPIRY_BUFFER_SECONDS:
        return {"status": "TOO_CLOSE_TO_EXPIRY"}

    bid = dollars(market, "yes_bid_dollars", "yes_bid")
    ask = dollars(market, "yes_ask_dollars", "yes_ask")
    if bid is None or ask is None:
        raise RuntimeError("No valid Kalshi bid/ask; refusing blind entry")
    # bid buys YES (UP); ask sells YES, equivalent to buying NO (DOWN).
    book_side = "bid" if direction == "UP" else "ask"
    yes_limit = ENTRY_CAP if direction == "UP" else 1.0 - ENTRY_CAP
    if not (0.01 <= yes_limit <= 0.99):
        raise RuntimeError("Computed entry limit is outside the valid price range")

    # Persist intent before network call. If the request times out, do NOT blindly retry.
    state.setdefault("attempted", []).append(ticker)
    trade = {"ticker": ticker, "direction": direction, "status": "ENTRY_SUBMITTING",
             "contracts_requested": CONTRACTS, "entry_order_id": None,
             "entry_client_order_id": new_client_id(ticker, "entry"),
             "entry_limit_outcome_price": ENTRY_CAP, "created_at": datetime.now(timezone.utc).isoformat(),
             "close_time": close_dt.isoformat() if close_dt else None,
             "contracts_filled": 0.0, "entry_price": None, "exit_order_id": None}
    state.setdefault("trades", {})[ticker] = trade
    return trade


def submit_prepared_entry(client, state, ticker):
    trade = state["trades"][ticker]
    yes_limit = trade["entry_limit_outcome_price"] if trade["direction"] == "UP" else 1.0 - trade["entry_limit_outcome_price"]
    book_side = "bid" if trade["direction"] == "UP" else "ask"
    result = client.place_limit(ticker, book_side, CONTRACTS, yes_limit,
        trade["entry_client_order_id"], post_only=False, tif="good_till_canceled")
    trade["entry_order_id"] = result.get("order_id")
    trade["status"] = "ENTRY_WORKING"
    trade["entry_submit_response"] = result
    return trade


def _cancel_if_open(client, order_id, ticker=None):
    if not order_id: return None
    try:
        return client.cancel_order(order_id, ticker=ticker)
    except requests.HTTPError as exc:
        # A race with a fill/cancel is resolved by fetching the final order below.
        try: return client.get_order(order_id)
        except Exception: raise exc


def _refresh_order(client, order_id):
    if not order_id: return {}
    return client.get_order(order_id)


def verified_average_yes_price(client, order, order_id, ticker):
    """Use actual execution records first; never substitute the requested limit."""
    fills = client.get_fills(ticker=ticker, order_id=order_id)
    total_qty = 0.0
    total_cost = 0.0
    for fill in fills:
        qty_raw = fill.get("count_fp", fill.get("count"))
        price_raw = fill.get("yes_price_dollars", fill.get("yes_price"))
        if qty_raw in (None, "") or price_raw in (None, ""):
            continue
        qty = float(qty_raw)
        price = float(price_raw)
        if "yes_price_dollars" not in fill:
            price /= 100.0
        if qty > 0 and 0 < price < 1:
            total_qty += qty
            total_cost += qty * price
    if total_qty > 0:
        return total_cost / total_qty
    return order_avg_price(order, "UP")


def _exit_price_for_target(direction, outcome_price):
    return outcome_price if direction == "UP" else 1.0 - outcome_price


def _place_take_profit(client, trade):
    target = min(0.99, float(trade["entry_price"]) + TAKE_PROFIT_CENTS / 100)
    yes_price = _exit_price_for_target(trade["direction"], target)
    side = "ask" if trade["direction"] == "UP" else "bid"
    cid = trade.get("exit_client_order_id") or new_client_id(trade["ticker"], "take-profit")
    return client.place_limit(trade["ticker"], side, trade["contracts_filled"], yes_price,
        cid, post_only=False, tif="good_till_canceled")


def manage_trade(client, state, ticker, market, close_dt, persist=None):
    """Refresh order fills, cancel entry remainder, manage TP/stop/expiry."""
    trade = state.get("trades", {}).get(ticker)
    if not trade or trade.get("status") in ("CLOSED", "NO_FILL", "SKIPPED_LOW_SCORE", "ENTRY_ERROR"):
        return trade

    now = datetime.now(timezone.utc)
    seconds_left = (close_dt - now).total_seconds() if close_dt else -1

    if trade.get("entry_client_order_id") and not trade.get("entry_order_id") and trade.get("status") in ("ENTRY_SUBMITTING", "ENTRY_RECONCILIATION_REQUIRED"):
        # Resolve an ambiguous POST by client ID. Never submit the same intent twice.
        found = client.find_order_by_client_id(ticker, trade["entry_client_order_id"])
        if found and found.get("order_id"):
            trade["entry_order_id"] = found["order_id"]
            trade["status"] = "ENTRY_WORKING"
        else:
            trade["status"] = "ENTRY_RECONCILIATION_REQUIRED"
            trade["error"] = "Entry POST outcome is not yet visible. No retry was sent; check Kalshi orders."
            return trade

    if trade.get("entry_order_id") and trade.get("status") in ("ENTRY_WORKING", "ENTRY_RECONCILIATION_REQUIRED", "FILL_PRICE_UNVERIFIED"):
        order = _refresh_order(client, trade["entry_order_id"])
        fills = order_fill_count(order)
        avg_yes = verified_average_yes_price(client, order, trade["entry_order_id"], ticker)
        avg = avg_yes if avg_yes is None or trade["direction"] == "UP" else 1.0 - avg_yes
        if fills > 0 and avg is None:
            # Do not invent an average from a quote; wait for authoritative fill price.
            trade["status"] = "FILL_PRICE_UNVERIFIED"
            trade["last_order_snapshot"] = order
            return trade
        remaining = float(order.get("remaining_count", order.get("remaining_count_fp", 0)) or 0)
        if fills > 0:
            # Cancel the unfilled remainder so this ticker cannot grow beyond the intended one-contract entry.
            if remaining > 0 and order.get("status") not in ("canceled", "executed"):
                _cancel_if_open(client, trade["entry_order_id"], ticker)
                order = _refresh_order(client, trade["entry_order_id"])
                fills = order_fill_count(order)
                avg_yes = verified_average_yes_price(client, order, trade["entry_order_id"], ticker)
                avg = avg_yes if avg_yes is None or trade["direction"] == "UP" else 1.0 - avg_yes
                if avg is None:
                    trade["status"] = "FILL_PRICE_UNVERIFIED"; trade["last_order_snapshot"] = order; return trade
            trade["contracts_filled"] = min(float(CONTRACTS), fills)
            trade["entry_price"] = avg
            trade["status"] = "OPEN"
            trade["entry_final_order"] = order
        elif remaining <= 0 or order.get("status") in ("canceled", "executed"):
            trade["status"] = "NO_FILL"
            return trade
        elif seconds_left <= EXPIRY_BUFFER_SECONDS or state.get("emergency_shutdown"):
            _cancel_if_open(client, trade["entry_order_id"], ticker)
            trade["status"] = "NO_FILL"
            trade["entry_cancel_reason"] = "emergency_shutdown" if state.get("emergency_shutdown") else "expiry_buffer"
            return trade

    if trade.get("exit_client_order_id") and not trade.get("exit_order_id") and trade.get("status") in ("TP_SUBMITTING", "STOP_EXIT_SUBMITTING", "EXIT_RECONCILIATION_REQUIRED"):
        found = client.find_order_by_client_id(ticker, trade["exit_client_order_id"])
        if found and found.get("order_id"):
            trade["exit_order_id"] = found["order_id"]
            trade["status"] = "EXIT_WORKING"
        else:
            trade["status"] = "EXIT_RECONCILIATION_REQUIRED"
            trade["error"] = "Exit POST outcome is not yet visible. No duplicate was sent; inspect Kalshi orders."
            return trade

    if trade.get("status") in ("OPEN", "EXIT_WORKING", "STOP_EXIT_PENDING", "EXPIRY_RISK", "EXIT_FILL_PRICE_UNVERIFIED", "EMERGENCY_EXIT_PENDING", "EXIT_RECONCILIATION_REQUIRED"):
        # Reconcile exit order fills before submitting anything else.
        exit_id = trade.get("exit_order_id")
        if exit_id:
            exit_order = _refresh_order(client, exit_id)
            exit_fills = order_fill_count(exit_order)
            exit_remaining = float(exit_order.get("remaining_count", exit_order.get("remaining_count_fp", 0)) or 0)
            if exit_fills > 0 and exit_remaining > 0 and exit_order.get("status") not in ("canceled", "executed"):
                _cancel_if_open(client, exit_id, ticker)
                exit_order = _refresh_order(client, exit_id)
                exit_fills = order_fill_count(exit_order)
            if exit_fills > 0:
                exit_avg_yes = verified_average_yes_price(client, exit_order, exit_id, ticker)
                if exit_avg_yes is None:
                    trade["status"] = "EXIT_FILL_PRICE_UNVERIFIED"; trade["last_exit_order"] = exit_order; return trade
                exit_outcome = exit_avg_yes if trade["direction"] == "UP" else 1.0 - exit_avg_yes
                closed_qty = min(float(trade["contracts_filled"]), exit_fills)
                pnl = (exit_outcome - float(trade["entry_price"])) * closed_qty
                trade["contracts_filled"] = max(0.0, float(trade["contracts_filled"]) - closed_qty)
                trade["realized_pnl_gross"] = round(float(trade.get("realized_pnl_gross", 0)) + pnl, 4)
                _record_realized(state, pnl)
                trade["last_exit_fill_price"] = exit_outcome
                trade["last_exit_fill_count"] = closed_qty
                trade["exit_order_id"] = None
                trade["exit_client_order_id"] = None
                if trade["contracts_filled"] <= 0.0001:
                    trade["status"] = "CLOSED"
                    trade["closed_at"] = now.isoformat()
                    return trade
                trade["status"] = "OPEN"
            elif exit_order.get("status") in ("canceled", "executed", "expired"):
                trade["exit_order_id"] = None
                trade["exit_client_order_id"] = None
                trade["status"] = "OPEN"

        if trade.get("contracts_filled", 0) <= 0:
            return trade
        # Reconcile the journal against Kalshi's account-level signed net position.
        # Positive position_fp = YES; negative = NO. A mismatch is surfaced, but
        # fills/order data remains the source for this order's precise exit sizing.
        account_positions = client.get_positions(ticker)
        actual_signed = sum(float(p.get("position_fp", 0) or 0) for p in account_positions)
        expected_signed = float(trade["contracts_filled"]) * (1 if trade["direction"] == "UP" else -1)
        trade["account_position_fp"] = actual_signed
        trade["position_reconciled"] = abs(actual_signed - expected_signed) < 0.02
        if not trade["position_reconciled"]:
            trade["position_warning"] = "Kalshi net position differs from this bot's fill journal; check for manual trades or delayed fills."
        mark, yes_bid, yes_ask = _get_trade_quote(market, trade["direction"])
        entry = float(trade["entry_price"])
        stop = entry - STOP_LOSS_CENTS / 100
        target = entry + TAKE_PROFIT_CENTS / 100
        expiry_due = seconds_left <= EXPIRY_BUFFER_SECONDS
        emergency = bool(state.get("emergency_shutdown"))
        stop_due = mark <= stop

        if expiry_due or emergency or stop_due:
            # Cancel resting TP first, then submit a marketable IOC limit at the current executable quote.
            if trade.get("exit_order_id"):
                _cancel_if_open(client, trade["exit_order_id"], ticker)
                trade["exit_order_id"] = None
            side = "ask" if trade["direction"] == "UP" else "bid"
            executable_yes = yes_bid if trade["direction"] == "UP" else yes_ask
            purpose = "emergency" if emergency else ("expiry" if expiry_due else "stop")
            cid = new_client_id(ticker, purpose + "-" + str(int(time.time() // 8)))
            trade["exit_client_order_id"] = cid
            trade["status"] = "STOP_EXIT_SUBMITTING"
            trade["exit_reason"] = purpose
            if persist: persist(state)
            result = client.place_limit(ticker, side, trade["contracts_filled"], executable_yes,
                cid, post_only=False, tif="immediate_or_cancel")
            trade["exit_order_id"] = result.get("order_id")
            trade["status"] = "STOP_EXIT_PENDING" if stop_due else ("EMERGENCY_EXIT_PENDING" if emergency else "EXPIRY_RISK")
            trade["exit_reason"] = purpose
            trade["last_exit_submit"] = result
            return trade

        if not trade.get("exit_order_id"):
            trade["exit_attempt"] = int(trade.get("exit_attempt", 0)) + 1
            trade["exit_client_order_id"] = new_client_id(ticker, f"take-profit-{trade['exit_attempt']}")
            trade["status"] = "TP_SUBMITTING"
            if persist: persist(state)
            result = _place_take_profit(client, trade)
            trade["exit_order_id"] = result.get("order_id")
            trade["status"] = "EXIT_WORKING"
            trade["exit_reason"] = "take_profit"
            trade["take_profit_submit"] = result
        return trade

    return trade
