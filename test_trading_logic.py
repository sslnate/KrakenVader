from datetime import datetime, timedelta, timezone

from kalshi_trader import start_entry, submit_prepared_entry, verified_average_yes_price


class FakeClient:
    def __init__(self):
        self.orders = []
    def get_positions(self, ticker=None):
        return []
    def place_limit(self, ticker, book_side, count, price, client_order_id, **kwargs):
        self.orders.append((ticker, book_side, count, price, client_order_id, kwargs))
        return {"order_id": "order-1", "fill_count": "0.00", "remaining_count": "1.00"}
    def get_fills(self, ticker=None, order_id=None):
        return [
            {"count_fp": "0.40", "yes_price_dollars": "0.3900"},
            {"count_fp": "0.60", "yes_price_dollars": "0.4000"},
        ]


def test_up_entry_uses_40_cent_yes_bid_limit():
    client = FakeClient()
    state = {"trades": {}, "attempted": [], "realized": {}, "emergency_shutdown": False}
    market = {"ticker": "BTC-TEST", "yes_bid_dollars": "0.35", "yes_ask_dollars": "0.37"}
    close = datetime.now(timezone.utc) + timedelta(minutes=10)
    trade = start_entry(client, state, market, "UP", 75, close)
    assert trade["status"] == "ENTRY_SUBMITTING"
    submit_prepared_entry(client, state, "BTC-TEST")
    assert client.orders[0][1] == "bid"
    assert client.orders[0][3] == 0.40
    assert client.orders[0][2] == 1


def test_down_entry_uses_60_cent_yes_ask_for_40_cent_no():
    client = FakeClient()
    state = {"trades": {}, "attempted": [], "realized": {}, "emergency_shutdown": False}
    market = {"ticker": "BTC-TEST", "yes_bid_dollars": "0.63", "yes_ask_dollars": "0.65"}
    close = datetime.now(timezone.utc) + timedelta(minutes=10)
    start_entry(client, state, market, "DOWN", 80, close)
    submit_prepared_entry(client, state, "BTC-TEST")
    assert client.orders[0][1] == "ask"
    assert client.orders[0][3] == 0.60


def test_entry_gates_and_no_duplicate_ticker():
    client = FakeClient()
    state = {"trades": {}, "attempted": [], "realized": {}, "emergency_shutdown": False}
    market = {"ticker": "BTC-TEST", "yes_bid_dollars": "0.30", "yes_ask_dollars": "0.32"}
    close = datetime.now(timezone.utc) + timedelta(minutes=10)
    assert start_entry(client, state, market, "UP", 69, close)["status"] == "SKIPPED_LOW_SCORE"
    start_entry(client, state, market, "UP", 80, close)
    assert start_entry(client, state, market, "UP", 80, close)["status"] == "ENTRY_ALREADY_ATTEMPTED"


def test_actual_average_price_comes_from_fills():
    avg = verified_average_yes_price(FakeClient(), {}, "order-1", "BTC-TEST")
    assert round(avg, 4) == 0.396
