import json
import os
import time
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
import requests
import streamlit as st
from streamlit_autorefresh import st_autorefresh
from kalshi_trader import KalshiClient, execute_entry, manage_stop_loss
from exit_advisor import advise_exit

st.set_page_config(page_title="KrakenVader — BTC 15m Kalshi Signal Bot", page_icon="₿", layout="wide")

COINBASE = "https://api.exchange.coinbase.com"
KRAKEN = "https://api.kraken.com/0/public"
KALSHI = "https://external-api.kalshi.com/trade-api/v2"
TIMEOUT = 8
MARKET_DURATION_SEC = 15 * 60            # 15-minute Kalshi window
PREDICTION_LOCK_REMAINING_SEC = 12 * 60  # Unlock when <= 12 minutes remain (3 minutes elapsed)
PREDICTION_UNLOCK_ELAPSED_SEC = MARKET_DURATION_SEC - PREDICTION_LOCK_REMAINING_SEC  # 180s (3m)

HISTORY_FILE = "bot_learning_history.json"

DEFAULT_FEATURE_WEIGHTS = {
    "ema_trend": 1.25,
    "rsi_bias": 0.75,
    "macd_bias": 0.75,
    "mom_5m": 0.75,
    "mom_15m": 0.75,
    "exchange_agreement": 0.25,
    "strike_distance": 0.75,
}

st.markdown("""
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
.metric-card {background: rgba(128,128,128,.10); padding: 14px; border-radius: 12px;}
.small-muted {color: #888; font-size: .85rem;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
/* Phone-first layout refinements */
.block-container {max-width: 1100px; padding: 1rem 1rem 2rem 1rem;}
[data-testid="stMetric"] {background: rgba(128,128,128,.09); padding: 12px; border-radius: 12px;}
[data-testid="stMetricValue"] {font-size: clamp(1.15rem, 5vw, 2rem);}
h1 {font-size: clamp(1.45rem, 6vw, 2.15rem) !important; color: #F6C945 !important;}
h2 {font-size: clamp(1.15rem, 4.5vw, 1.55rem) !important; color: #62D9F5 !important;}
[data-testid="stMetric"] {border: 1px solid rgba(98,217,245,.28); box-shadow: 0 3px 16px rgba(0,0,0,.12);}
.stButton button {border-radius: 10px; font-weight: 700;}
div[data-testid="stDataFrame"] {font-size: .82rem;}
@media (max-width: 700px) {
  .block-container {padding-left: .65rem; padding-right: .65rem;}
  [data-testid="stHorizontalBlock"] {gap: .55rem;}
  [data-testid="stMetric"] {padding: 9px;}
  [data-testid="stMetricLabel"] {font-size: .75rem;}
  [data-testid="stMetricValue"] {font-size: 1.05rem;}
  .stButton button {width: 100%;}
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Persistent Learning & Prediction-Lock Store
# ---------------------------------------------------------------------------
def default_state():
    return {
        "weights": dict(DEFAULT_FEATURE_WEIGHTS),
        "wins": 0,
        "losses": 0,
        "pushes": 0,
        "locked_predictions": {},   # ticker -> locked prediction dict
        "resolved_history": [],     # list of settled prediction dicts
        "hourly_stats": {},         # "HH" (UTC) -> {"wins": int, "losses": int}
        "pattern_stats": {},        # pattern_name -> {"wins": int, "losses": int}
    }


def load_state():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            base = default_state()
            base.update(data)
            # Ensure all default weight keys exist
            merged_w = dict(DEFAULT_FEATURE_WEIGHTS)
            merged_w.update(base.get("weights", {}))
            base["weights"] = merged_w
            return base
        except Exception:
            pass
    return default_state()


def save_state(state):
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
    except Exception:
        pass


def reset_state():
    fresh = default_state()
    save_state(fresh)
    return fresh


# ---------------------------------------------------------------------------
# Market Data Fetchers
# ---------------------------------------------------------------------------
def get_json(url, params=None):
    r = requests.get(url, params=params, timeout=TIMEOUT,
                     headers={"User-Agent": "BTC-Kalshi-Signal-Bot/2.0"})
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=8, show_spinner=False)
def get_coinbase_candles():
    data = get_json(f"{COINBASE}/products/BTC-USD/candles", {"granularity": 60})
    df = pd.DataFrame(data, columns=["time", "low", "high", "open", "close", "volume"])
    if df.empty:
        raise RuntimeError("Coinbase returned no candles")
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.sort_values("time").dropna().reset_index(drop=True)


@st.cache_data(ttl=8, show_spinner=False)
def get_kraken_candles():
    payload = get_json(f"{KRAKEN}/OHLC", {"pair": "XBTUSD", "interval": 1})
    if payload.get("error"):
        raise RuntimeError("Kraken: " + ", ".join(payload["error"]))
    result = payload.get("result", {})
    key = next((k for k in result.keys() if k != "last"), None)
    if not key or not result.get(key):
        raise RuntimeError("Kraken returned no OHLC candles")
    df = pd.DataFrame(result[key],
                      columns=["time", "open", "high", "low", "close", "vwap", "volume", "count"])
    df["time"] = pd.to_datetime(pd.to_numeric(df["time"]), unit="s", utc=True)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.sort_values("time").dropna().reset_index(drop=True)


@st.cache_data(ttl=3, show_spinner=False)
def get_spot_prices():
    cb = get_json(f"{COINBASE}/products/BTC-USD/ticker")
    kr = get_json(f"{KRAKEN}/Ticker", {"pair": "XBTUSD"})
    kr_key = next(iter(kr.get("result", {})), None)
    if not kr_key:
        raise RuntimeError("Kraken ticker unavailable")
    return float(cb["price"]), float(kr["result"][kr_key]["c"][0])


@st.cache_data(ttl=5, show_spinner=False)
def get_kalshi_markets():
    payload = get_json(f"{KALSHI}/markets",
                       {"series_ticker": "KXBTC15M", "status": "open", "limit": 20})
    return payload.get("markets", [])


def fetch_kalshi_market_by_ticker(ticker: str):
    """Fetch a single Kalshi market (used to check settlement after close)."""
    try:
        payload = get_json(f"{KALSHI}/markets/{ticker}")
        return payload.get("market", payload)
    except Exception:
        return None


@st.cache_data(ttl=4, show_spinner=False)
def get_kalshi_orderbook(ticker: str):
    """Fetch public YES/NO bid ladders; asks are implied by the opposite bid."""
    if not ticker:
        return None
    try:
        payload = get_json(f"{KALSHI}/markets/{ticker}/orderbook")
        return payload.get("orderbook_fp", payload.get("orderbook", {}))
    except Exception:
        return None


def enrich_market_with_orderbook(market):
    """Attach best executable quotes and top-level depth where available."""
    if not market:
        return market
    book = get_kalshi_orderbook(market.get("ticker"))
    if not book:
        return market
    yes_levels = book.get("yes_dollars", []) or []
    no_levels = book.get("no_dollars", []) or []
    try:
        if yes_levels:
            best_yes = max(yes_levels, key=lambda x: float(x[0]))
            market["yes_bid_dollars"] = float(best_yes[0])
            market["yes_bid_size"] = float(best_yes[1])
        if no_levels:
            best_no = max(no_levels, key=lambda x: float(x[0]))
            market["yes_ask_dollars"] = 1.0 - float(best_no[0])
            market["yes_ask_size"] = float(best_no[1])
        market["orderbook_depth"] = {
            "yes_bid_levels": len(yes_levels), "no_bid_levels": len(no_levels),
            "yes_bid_top_size": market.get("yes_bid_size"),
            "yes_ask_top_size": market.get("yes_ask_size"),
        }
    except (TypeError, ValueError, IndexError):
        market["orderbook_depth"] = None
    return market


# ---------------------------------------------------------------------------
# Technical Indicators & Chart Pattern Recognition
# ---------------------------------------------------------------------------
def add_indicators(df):
    x = df.copy().sort_values("time").drop_duplicates("time")
    x["ema9"] = x["close"].ewm(span=9, adjust=False).mean()
    x["ema21"] = x["close"].ewm(span=21, adjust=False).mean()
    delta = x["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    x["rsi"] = 100 - (100 / (1 + rs))
    ema12 = x["close"].ewm(span=12, adjust=False).mean()
    ema26 = x["close"].ewm(span=26, adjust=False).mean()
    x["macd"] = ema12 - ema26
    x["macd_signal"] = x["macd"].ewm(span=9, adjust=False).mean()
    x["macd_hist"] = x["macd"] - x["macd_signal"]
    x["return_3"] = x["close"].pct_change(3) * 100
    x["return_5"] = x["close"].pct_change(5) * 100
    x["return_15"] = x["close"].pct_change(15) * 100
    x["vol_avg20"] = x["volume"].rolling(20).mean()
    x["volume_ratio"] = x["volume"] / x["vol_avg20"].replace(0, np.nan)
    return x


def detect_chart_patterns(df) -> list:
    """Identify simple candle/structure chart patterns from recent 1m bars."""
    if len(df) < 12:
        return ["insufficient_data"]
    patterns = []
    tail = df.tail(12)
    last = tail.iloc[-1]
    prev = tail.iloc[-2]
    prev5 = tail.iloc[-6:-1]

    # Candle body/wick ratios
    rng = max(1e-9, float(last["high"] - last["low"]))
    body = float(last["close"] - last["open"])
    upper_wick = float(last["high"] - max(last["open"], last["close"]))
    lower_wick = float(min(last["open"], last["close"]) - last["low"])

    if lower_wick > abs(body) * 1.8 and lower_wick / rng > 0.5:
        patterns.append("hammer_bullish_wick")
    if upper_wick > abs(body) * 1.8 and upper_wick / rng > 0.5:
        patterns.append("shooting_star_bearish_wick")

    # Engulfing
    prev_body = float(prev["close"] - prev["open"])
    if body > 0 and prev_body < 0 and last["close"] > prev["open"] and last["open"] < prev["close"]:
        patterns.append("bullish_engulfing")
    elif body < 0 and prev_body > 0 and last["close"] < prev["open"] and last["open"] > prev["close"]:
        patterns.append("bearish_engulfing")

    # Breakout / breakdown vs prior 5-bar range
    prior_high = float(prev5["high"].max())
    prior_low = float(prev5["low"].min())
    if last["close"] > prior_high:
        patterns.append("range_breakout_up")
    elif last["close"] < prior_low:
        patterns.append("range_breakdown_down")

    # Higher highs / lower lows
    highs = tail["high"].tail(4).values
    lows = tail["low"].tail(4).values
    if highs[-1] > highs[-2] > highs[-3] and lows[-1] > lows[-2] > lows[-3]:
        patterns.append("uptrend_staircase")
    elif highs[-1] < highs[-2] < highs[-3] and lows[-1] < lows[-2] < lows[-3]:
        patterns.append("downtrend_staircase")

    # Volume spike
    vr = last.get("volume_ratio", np.nan)
    if pd.notna(vr) and float(vr) >= 1.6:
        patterns.append("high_volume_surge")

    if not patterns:
        patterns.append("consolidation_chop")
    return patterns


def resample_5m(df):
    x = df.set_index("time").sort_index()
    out = x.resample("5min").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum"
    }).dropna().reset_index()
    return add_indicators(out)


def choose_market(markets):
    if not markets:
        return None
    now = datetime.now(timezone.utc)
    def close_time(m):
        raw = m.get("close_time") or m.get("expiration_time") or m.get("expected_expiration_time")
        try:
            return pd.to_datetime(raw, utc=True)
        except Exception:
            return pd.Timestamp.max.tz_localize("UTC")
    valid = [m for m in markets if m.get("status", "open") == "open"]
    if not valid:
        valid = markets
    future = [m for m in valid if close_time(m) > now]
    return min(future, key=close_time) if future else valid[0]


def get_market_close_dt(market) -> Optional[pd.Timestamp]:
    if not market:
        return None
    raw = market.get("close_time") or market.get("expiration_time") or market.get("expected_expiration_time")
    if not raw:
        return None
    try:
        return pd.to_datetime(raw, utc=True)
    except Exception:
        return None


def market_strike(m):
    if not m:
        return None
    for key in ("floor_strike", "strike_price", "cap_strike"):
        value = m.get(key)
        if value not in (None, ""):
            try:
                return float(value)
            except (TypeError, ValueError):
                pass
    return None


def format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    m, s = divmod(sec, 60)
    return f"{m}m {s:02d}s"


# ---------------------------------------------------------------------------
# Flip / Reversal Engine (Independent API)
# ---------------------------------------------------------------------------
def detect_reversal(df, price: float, strike: Optional[float]):
    """Flip indicator engine (runs on its own API feed, e.g. Kraken)."""
    if len(df) < 6:
        return "NONE", 0, []

    last = df.iloc[-1]
    prev = df.iloc[-2]
    prev3 = df.iloc[-4]

    bull_score = 0
    bear_score = 0
    reasons = []

    ema_diff_now = last["ema9"] - last["ema21"]
    ema_diff_prev = prev["ema9"] - prev["ema21"]
    ema_diff_prev3 = prev3["ema9"] - prev3["ema21"]
    if ema_diff_now > 0 and (ema_diff_prev <= 0 or ema_diff_prev3 <= 0):
        bull_score += 2
        reasons.append("Bullish EMA9/EMA21 crossover (flipping UP)")
    elif ema_diff_now < 0 and (ema_diff_prev >= 0 or ema_diff_prev3 >= 0):
        bear_score += 2
        reasons.append("Bearish EMA9/EMA21 crossover (flipping DOWN)")

    macd_hist_now = last.get("macd_hist", last["macd"] - last["macd_signal"])
    macd_hist_prev = prev.get("macd_hist", prev["macd"] - prev["macd_signal"])
    if pd.notna(macd_hist_now) and pd.notna(macd_hist_prev):
        if macd_hist_now > 0 and macd_hist_prev <= 0:
            bull_score += 2
            reasons.append("MACD crossed above signal (bullish momentum flip)")
        elif macd_hist_now < 0 and macd_hist_prev >= 0:
            bear_score += 2
            reasons.append("MACD crossed below signal (bearish momentum flip)")

    rsi_now = float(last["rsi"]) if pd.notna(last["rsi"]) else 50.0
    rsi_prev = float(prev["rsi"]) if pd.notna(prev["rsi"]) else 50.0
    rsi_min3 = float(df["rsi"].tail(4).min()) if df["rsi"].tail(4).notna().any() else 50.0
    rsi_max3 = float(df["rsi"].tail(4).max()) if df["rsi"].tail(4).notna().any() else 50.0
    if rsi_min3 <= 35 and rsi_now - rsi_prev >= 3:
        bull_score += 1
        reasons.append(f"RSI rebounding from oversold ({rsi_min3:.1f} → {rsi_now:.1f})")
    if rsi_max3 >= 65 and rsi_prev - rsi_now >= 3:
        bear_score += 1
        reasons.append(f"RSI rejecting from overbought ({rsi_max3:.1f} → {rsi_now:.1f})")

    ret3 = float(last["return_3"]) if pd.notna(last["return_3"]) else 0.0
    ret15 = float(last["return_15"]) if pd.notna(last["return_15"]) else 0.0
    if ret15 < -0.10 and ret3 > 0.06:
        bull_score += 1
        reasons.append(f"3m momentum flipping UP ({ret3:+.3f}%) vs 15m trend ({ret15:+.3f}%)")
    elif ret15 > 0.10 and ret3 < -0.06:
        bear_score += 1
        reasons.append(f"3m momentum flipping DOWN ({ret3:+.3f}%) vs 15m trend ({ret15:+.3f}%)")

    if strike and strike > 0:
        prev_close = float(prev3["close"])
        if prev_close < strike <= price:
            bull_score += 2
            reasons.append(f"Price flipped ABOVE strike (${strike:,.2f})")
        elif prev_close > strike >= price:
            bear_score += 2
            reasons.append(f"Price flipped BELOW strike (${strike:,.2f})")

    if bull_score >= 2 and bull_score > bear_score:
        return "REVERSAL_UP", bull_score, reasons
    elif bear_score >= 2 and bear_score > bull_score:
        return "REVERSAL_DOWN", bear_score, reasons
    return "NONE", max(bull_score, bear_score), reasons


# ---------------------------------------------------------------------------
# Adaptive Prediction Engine (Uses Learned Weights, Time & Pattern Stats)
# ---------------------------------------------------------------------------
def score_signal(df, price, strike, cb_price, kr_price, state, now_utc):
    """Prediction engine using learned feature weights, time-of-day stats, and chart patterns."""
    w = state["weights"]
    last = df.iloc[-1]
    score = 0.0
    reasons = []
    # Record normalized directional votes (+1 / -1 / scaled) so the learner can update weights
    features = {}

    ema_vote = 1.0 if last["ema9"] > last["ema21"] else -1.0
    features["ema_trend"] = ema_vote
    score += ema_vote * w["ema_trend"]
    reasons.append(f"1m EMA9 {'above' if ema_vote > 0 else 'below'} EMA21 (w={w['ema_trend']:.2f})")

    rsi = float(last["rsi"]) if pd.notna(last["rsi"]) else 50.0
    if rsi >= 55:
        rsi_vote = 1.0
        reasons.append(f"RSI bullish ({rsi:.1f}, w={w['rsi_bias']:.2f})")
    elif rsi <= 45:
        rsi_vote = -1.0
        reasons.append(f"RSI bearish ({rsi:.1f}, w={w['rsi_bias']:.2f})")
    else:
        rsi_vote = 0.0
        reasons.append(f"RSI neutral ({rsi:.1f})")
    features["rsi_bias"] = rsi_vote
    score += rsi_vote * w["rsi_bias"]

    macd_vote = 1.0 if last["macd"] > last["macd_signal"] else -1.0
    features["macd_bias"] = macd_vote
    score += macd_vote * w["macd_bias"]
    reasons.append(f"MACD {'above' if macd_vote > 0 else 'below'} signal (w={w['macd_bias']:.2f})")

    ret5 = float(last["return_5"]) if pd.notna(last["return_5"]) else 0.0
    ret15 = float(last["return_15"]) if pd.notna(last["return_15"]) else 0.0
    m5_vote = float(np.clip(ret5 * 0.6, -1.0, 1.0))
    m15_vote = float(np.clip(ret15 * 0.33, -1.0, 1.0))
    features["mom_5m"] = m5_vote
    features["mom_15m"] = m15_vote
    score += m5_vote * w["mom_5m"]
    score += m15_vote * w["mom_15m"]
    reasons.append(f"5m mom {ret5:+.3f}% / 15m {ret15:+.3f}%")

    spread_pct = abs(cb_price - kr_price) / ((cb_price + kr_price) / 2) * 100
    ex_vote = 1.0 if (cb_price - kr_price) * ret5 >= 0 else -1.0
    features["exchange_agreement"] = ex_vote
    score += ex_vote * w["exchange_agreement"]
    reasons.append(f"Coinbase/Kraken spread {spread_pct:.4f}%")

    distance_pct = ((price - strike) / strike) * 100 if strike else 0.0
    dist_vote = float(np.clip(distance_pct * 1.05, -1.0, 1.0)) if strike else 0.0
    features["strike_distance"] = dist_vote
    score += dist_vote * w["strike_distance"]
    if strike:
        reasons.append(f"Spot is {distance_pct:+.3f}% vs strike (w={w['strike_distance']:.2f})")

    # Chart patterns
    patterns = detect_chart_patterns(df)
    reasons.append("Patterns: " + ", ".join(patterns))

    direction = "UP" if score >= 0 else "DOWN"
    confidence = min(92.0, 50.0 + abs(score) * 8.0)

    # Historical time-of-day (UTC hour) adjustment
    hour_key = now_utc.strftime("%H")
    h_stat = state["hourly_stats"].get(hour_key)
    if h_stat and (h_stat["wins"] + h_stat["losses"]) >= 3:
        h_total = h_stat["wins"] + h_stat["losses"]
        h_wr = h_stat["wins"] / h_total
        adj = (h_wr - 0.5) * 18.0  # -9 to +9 pts
        confidence = float(np.clip(confidence + adj, 45.0, 95.0))
        reasons.append(f"Time-of-day {hour_key}:00 UTC win rate {h_wr*100:.0f}% ({adj:+.1f} conf)")

    # Historical chart-pattern adjustment
    pat_adjs = []
    for p in patterns:
        p_stat = state["pattern_stats"].get(p)
        if p_stat and (p_stat["wins"] + p_stat["losses"]) >= 3:
            p_tot = p_stat["wins"] + p_stat["losses"]
            p_wr = p_stat["wins"] / p_tot
            pat_adjs.append((p_wr - 0.5) * 12.0)
    if pat_adjs:
        p_adj = float(np.mean(pat_adjs))
        confidence = float(np.clip(confidence + p_adj, 45.0, 95.0))
        reasons.append(f"Pattern history adjustment: {p_adj:+.1f} conf")

    if spread_pct > 0.15:
        confidence = max(45.0, confidence - 12.0)
        reasons.append("Confidence reduced: exchange prices diverge")
    if abs(distance_pct) < 0.05 if strike else False:
        confidence = max(45.0, confidence - 8.0)
        reasons.append("Near-strike uncertainty")

    if confidence < 58:
        direction = "NO CLEAR EDGE"

    return direction, confidence, score, reasons, rsi, ret5, ret15, distance_pct, spread_pct, features, patterns


# ---------------------------------------------------------------------------
# Settlement & Online Learning Update
# ---------------------------------------------------------------------------
def resolve_pending_predictions(state, current_blended_price: float, now_utc: datetime):
    """Check any locked predictions whose 15m close time has passed and learn from results."""
    updated = False
    to_remove = []

    for ticker, rec in list(state["locked_predictions"].items()):
        close_iso = rec.get("close_time")
        if not close_iso:
            continue
        try:
            close_dt = pd.to_datetime(close_iso, utc=True)
        except Exception:
            continue

        # Wait at least 15 seconds after close before resolving
        if (now_utc - close_dt).total_seconds() < 15:
            continue

        direction = rec.get("direction")
        strike = rec.get("strike")
        outcome = None  # "WIN" | "LOSS" | "PUSH" | "SKIP"
        settlement_source = "spot_estimate"

        # Skip non-directional calls
        if direction not in ("UP", "DOWN"):
            outcome = "SKIP"
        else:
            # 1) Try Kalshi official result
            m = fetch_kalshi_market_by_ticker(ticker)
            if m and m.get("result") in ("yes", "no"):
                res = m["result"]
                won = (direction == "UP" and res == "yes") or (direction == "DOWN" and res == "no")
                outcome = "WIN" if won else "LOSS"
                settlement_source = "kalshi_result"
            # 2) Fallback: compare current spot against locked strike
            elif strike is not None and (now_utc - close_dt).total_seconds() >= 60:
                if abs(current_blended_price - strike) < 1e-6:
                    outcome = "PUSH"
                else:
                    actual_up = current_blended_price > strike
                    won = (direction == "UP" and actual_up) or (direction == "DOWN" and not actual_up)
                    outcome = "WIN" if won else "LOSS"

        if outcome is None:
            continue

        rec["outcome"] = outcome
        rec["resolved_at"] = now_utc.isoformat()
        rec["settlement_source"] = settlement_source
        rec["resolved_price"] = current_blended_price

        if outcome in ("WIN", "LOSS"):
            if outcome == "WIN":
                state["wins"] += 1
            else:
                state["losses"] += 1

            # Update time-of-day stats
            hk = rec.get("hour_utc", now_utc.strftime("%H"))
            hs = state["hourly_stats"].setdefault(hk, {"wins": 0, "losses": 0})
            if outcome == "WIN":
                hs["wins"] += 1
            else:
                hs["losses"] += 1

            # Update chart-pattern stats
            for pat in rec.get("patterns", []):
                ps = state["pattern_stats"].setdefault(pat, {"wins": 0, "losses": 0})
                if outcome == "WIN":
                    ps["wins"] += 1
                else:
                    ps["losses"] += 1

            # Online weight learning (gentle multiplicative / additive nudge)
            lr = 0.08
            sign_pred = 1.0 if direction == "UP" else -1.0
            actual_sign = sign_pred if outcome == "WIN" else -sign_pred
            feats = rec.get("features", {})
            for k, v in feats.items():
                if k not in state["weights"] or v == 0:
                    continue
                # Reward features that agreed with the actual outcome, nudge down those that disagreed
                agreement = 1.0 if (v * actual_sign) > 0 else -1.0
                new_w = state["weights"][k] + lr * agreement * abs(float(v))
                state["weights"][k] = float(np.clip(new_w, 0.15, 2.50))
        elif outcome == "PUSH":
            state["pushes"] += 1

        state["resolved_history"].append(rec)
        # Keep history bounded
        state["resolved_history"] = state["resolved_history"][-200:]
        to_remove.append(ticker)
        updated = True

    for t in to_remove:
        state["locked_predictions"].pop(t, None)

    if updated:
        save_state(state)
    return state


# ---------------------------------------------------------------------------
# UI Layout
# ---------------------------------------------------------------------------
state = load_state()

st.markdown(
    """
    <div style="text-align: left; margin-bottom: 0.25rem;">
        <div style="color: #FFD700; font-size: clamp(2rem, 6vw, 2.75rem); font-weight: 800; line-height: 1.1;">KrakenVader</div>
        <div style="color: #cccccc; font-size: 1rem; margin-top: 0.15rem;">by - nate</div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.title("₿ BTC 15-Minute Kalshi Signal Bot")
st.caption("BTC 15-minute predictions • Kalshi execution is opt-in • Split Coinbase/Kraken feeds")

def get_secret(name, default=""):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return os.getenv(name, default)

kalshi_key_id = get_secret("KALSHI_API_KEY_ID")
kalshi_private_key = get_secret("KALSHI_PRIVATE_KEY")
kalshi_base_url = get_secret("KALSHI_BASE_URL", "https://external-api.kalshi.com/trade-api/v2")
st.sidebar.markdown("---")
st.sidebar.subheader("Kalshi Auto-Trading")
live_trading = st.sidebar.checkbox("ENABLE LIVE TRADING", value=False,
    help="When enabled, each newly locked UP/DOWN prediction submits an immediate-or-cancel order.")
contracts_per_signal = st.sidebar.number_input("Contracts per signal", min_value=1, max_value=100, value=10, step=1)
stop_loss_cents = st.sidebar.number_input("Hard stop loss (¢)", min_value=1, max_value=99, value=15, step=1)
first_target_cents = st.sidebar.number_input("First profit target (¢)", min_value=1, max_value=98, value=15, step=1)
final_target_cents = st.sidebar.number_input("Final profit target (¢)", min_value=2, max_value=99, value=25, step=1)
time_exit_seconds = st.sidebar.number_input("Close before expiry (seconds)", min_value=30, max_value=600, value=120, step=30)
if live_trading and (not kalshi_key_id or not kalshi_private_key):
    st.sidebar.error("Add KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY in Streamlit Secrets.")
if live_trading and kalshi_key_id and kalshi_private_key:
    st.sidebar.warning("LIVE ORDERS ENABLED — real money at risk.")
else:
    st.sidebar.info("Trading disabled. Signals and dashboard remain active.")

refresh = st.sidebar.slider("Refresh interval (seconds)", 3, 30, 8)
st.sidebar.markdown("---")
st.sidebar.subheader("Independent API Routing")
pred_source = st.sidebar.selectbox(
    "Prediction signal API",
    ["Coinbase (BTC-USD)", "Kraken (XBTUSD)"],
    index=0,
    help="Select the exchange API used exclusively for the UP/DOWN prediction score."
)
flip_source = st.sidebar.selectbox(
    "Flip / Reversal indicator API",
    ["Kraken (XBTUSD)", "Coinbase (BTC-USD)"],
    index=0,
    help="Select the exchange API used exclusively for reversal/flip detection."
)
st.sidebar.markdown("---")
st.sidebar.caption("Predictions unlock when **≤ 12 minutes remain** and **LOCK** once the bot chooses **UP** or **DOWN** (skips locking on NO CLEAR EDGE).")
if st.sidebar.button("Reset Win/Loss & Learning Data"):
    state = reset_state()
    st.sidebar.success("Learning history cleared.")
st.sidebar.caption("Data is public. No trading keys or order placement are used.")
st.sidebar.info("Signals are heuristic, not guaranteed probabilities or financial advice.")
st_autorefresh(interval=refresh * 1000, key="btc_refresh")

try:
    with st.spinner("Fetching exchange candles and Kalshi market..."):
        cb_candles = get_coinbase_candles()
        kr_candles = get_kraken_candles()
        cb_price, kr_price = get_spot_prices()
        markets = get_kalshi_markets()

    cb_ind = add_indicators(cb_candles)
    kr_ind = add_indicators(kr_candles)

    if pred_source.startswith("Coinbase"):
        pred_df = cb_ind
        pred_price = cb_price
        pred_label = "Coinbase API"
    else:
        pred_df = kr_ind
        pred_price = kr_price
        pred_label = "Kraken API"

    if flip_source.startswith("Kraken"):
        flip_df = kr_ind
        flip_price = kr_price
        flip_label = "Kraken API"
    else:
        flip_df = cb_ind
        flip_price = cb_price
        flip_label = "Coinbase API"

    market = choose_market(markets)
    market = enrich_market_with_orderbook(market)
    ticker = market.get("ticker", "UNKNOWN") if market else None
    strike = market_strike(market)
    close_dt = get_market_close_dt(market)
    blended_price = (cb_price + kr_price) / 2
    now_utc = datetime.now(timezone.utc)
    kalshi_client = None
    if kalshi_key_id and kalshi_private_key:
        try:
            kalshi_client = KalshiClient(kalshi_key_id, kalshi_private_key, kalshi_base_url)
        except Exception as auth_setup_error:
            st.sidebar.error(f"Kalshi key configuration error: {auth_setup_error}")

    # Monitor existing live positions on every dashboard refresh, even if entry toggle is off.
    active_trade_ticker = next((t for t, r in state["locked_predictions"].items()
                                if r.get("trade", {}).get("status") == "OPEN"), None)
    if active_trade_ticker and kalshi_client:
        try:
            fresh_market = fetch_kalshi_market_by_ticker(active_trade_ticker)
            trade = state["locked_predictions"][active_trade_ticker]["trade"]
            if fresh_market:
                updated_trade = manage_stop_loss(kalshi_client, trade, fresh_market, stop_loss_cents)
                state["locked_predictions"][active_trade_ticker]["trade"] = updated_trade
                save_state(state)
                if updated_trade.get("status", "").startswith("STOP"):
                    st.warning(f"Stop-loss activated for {active_trade_ticker}: {updated_trade['status']}")
        except Exception as stop_error:
            st.error(f"Stop-loss monitor error for {active_trade_ticker}: {stop_error}")

    # Settle any previously locked predictions whose windows have closed
    state = resolve_pending_predictions(state, blended_price, now_utc)

    # Calculate 15-minute window timing
    time_remaining_sec = None
    elapsed_sec = None
    prediction_unlocked = False
    if close_dt is not None:
        time_remaining_sec = (close_dt - now_utc).total_seconds()
        elapsed_sec = max(0.0, MARKET_DURATION_SEC - time_remaining_sec)
        prediction_unlocked = 0 < time_remaining_sec <= PREDICTION_LOCK_REMAINING_SEC

    if strike is None:
        st.warning("Kalshi returned open markets, but no strike was available yet. Using current spot as temporary reference.")
        reference_strike = blended_price
    else:
        reference_strike = strike

    # Always run live flip indicator on its independent API feed
    reversal_state, reversal_strength, reversal_reasons = detect_reversal(
        flip_df, flip_price, strike
    )

    # Check if this market already has a LOCKED prediction
    locked_rec = state["locked_predictions"].get(ticker) if ticker else None

    if locked_rec:
        direction = locked_rec["direction"]
        confidence = locked_rec["confidence"]
        score = locked_rec["score"]
        reasons = locked_rec["reasons"]
        patterns = locked_rec.get("patterns", [])
        dist = locked_rec.get("distance_pct", 0.0)
        spread = abs(cb_price - kr_price) / blended_price * 100
        is_locked_now = True
    else:
        direction, confidence, score, reasons, rsi, ret5, ret15, dist, spread, features, patterns = score_signal(
            pred_df, pred_price, reference_strike, cb_price, kr_price, state, now_utc
        )
        is_locked_now = False

        # Once unlocked (<= 12m remaining), we have a real ticker, and the bot chooses UP or DOWN, LOCK the prediction!
        # Do NOT lock when it says "NO CLEAR EDGE" — keep evaluating until it picks UP or DOWN.
        if prediction_unlocked and ticker and ticker != "UNKNOWN" and direction in ("UP", "DOWN"):
            locked_rec = {
                "ticker": ticker,
                "direction": direction,
                "confidence": round(confidence, 1),
                "score": round(score, 3),
                "reasons": reasons,
                "features": features,
                "patterns": patterns,
                "distance_pct": round(dist, 4),
                "strike": strike,
                "entry_price": round(pred_price, 2),
                "locked_at": now_utc.isoformat(),
                "close_time": close_dt.isoformat() if close_dt is not None else None,
                "hour_utc": now_utc.strftime("%H"),
                "pred_api": pred_label,
            }
            state["locked_predictions"][ticker] = locked_rec
            save_state(state)
            is_locked_now = True

            # One entry attempt per market lock. Persist the attempt before sending to prevent
            # duplicate orders if Streamlit reruns while the network request is in flight.
            locked_rec["trade"] = {"status": "ENTRY_PENDING", "contracts_requested": int(contracts_per_signal)}
            state["locked_predictions"][ticker] = locked_rec
            save_state(state)
            if live_trading and kalshi_client:
                try:
                    trade_result = execute_entry(kalshi_client, market, direction, int(contracts_per_signal))
                    locked_rec["trade"] = trade_result
                    state["locked_predictions"][ticker] = locked_rec
                    save_state(state)
                    if trade_result["contracts_filled"] > 0:
                        st.success(f"Kalshi entry filled: {trade_result['contracts_filled']:.2f} contracts at ${trade_result['entry_price']:.2f} per contract.")
                    else:
                        st.warning("Kalshi IOC entry received no fill; no position opened.")
                except Exception as trade_error:
                    locked_rec["trade"] = {"status": "ENTRY_ERROR", "error": str(trade_error)}
                    state["locked_predictions"][ticker] = locked_rec
                    save_state(state)
                    st.error(f"Kalshi entry failed: {trade_error}")
            elif not live_trading:
                locked_rec["trade"] = {"status": "SIGNAL_ONLY"}
                state["locked_predictions"][ticker] = locked_rec
                save_state(state)

    # Top metrics row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("BTC blended spot", f"${blended_price:,.2f}")
    c2.metric("Coinbase BTC-USD", f"${cb_price:,.2f}")
    c3.metric("Kraken BTC/USD", f"${kr_price:,.2f}")
    c4.metric("Exchange spread", f"{spread:.4f}%")

    # Timing bar
    if close_dt is not None:
        wait_remaining = max(0.0, time_remaining_sec - PREDICTION_LOCK_REMAINING_SEC)
        progress = float(np.clip(elapsed_sec / MARKET_DURATION_SEC, 0.0, 1.0))
        st.progress(progress)
        if is_locked_now:
            st.caption(f"🔒 Elapsed: **{format_duration(elapsed_sec)}** / 15m 00s • Remaining: **{format_duration(time_remaining_sec)}** • **Prediction LOCKED for `{ticker}`**")
        elif prediction_unlocked:
            st.caption(f"⏱️ Elapsed: **{format_duration(elapsed_sec)}** / 15m 00s • Remaining: **{format_duration(time_remaining_sec)}** • **Prediction UNLOCKED**")
        elif time_remaining_sec > PREDICTION_LOCK_REMAINING_SEC:
            st.caption(f"⏳ Elapsed: **{format_duration(elapsed_sec)}** / 15m 00s • Remaining: **{format_duration(time_remaining_sec)}** • Prediction unlocks in **{format_duration(wait_remaining)}** (at 12m left / 3m in)")
        else:
            st.caption("⌛ Market window has closed. Waiting for the next open KXBTC15M market...")
    else:
        st.warning("No market close time returned by Kalshi. Prediction remains locked until a valid close time is available.")

    st.divider()
    left, right = st.columns([1.2, 1])
    with left:
        st.subheader(f"15-minute direction signal ({pred_label})")
        st.caption("Confidence is a heuristic strength score from indicators and local history; it is not a calibrated win probability or an expected-value estimate.")

        if not prediction_unlocked and not is_locked_now:
            if close_dt is not None and time_remaining_sec > PREDICTION_LOCK_REMAINING_SEC:
                wait_remaining = time_remaining_sec - PREDICTION_LOCK_REMAINING_SEC
                st.info(f"⏳ WAITING — No prediction until 12 minutes left ({format_duration(wait_remaining)} until unlock)")
            else:
                st.info("⏳ WAITING — No active prediction window right now")
            st.caption("Observation mode: live prices, charts, and flip indicator remain active. Once the prediction is made at ≤ 12m left, it stays locked until settlement.")
        else:
            lock_badge = " 🔒 LOCKED" if is_locked_now else ""
            if direction == "UP":
                st.success(f"UP ↑{lock_badge}  |  Heuristic confidence: {confidence:.0f}/100")
            elif direction == "DOWN":
                st.error(f"DOWN ↓{lock_badge}  |  Heuristic confidence: {confidence:.0f}/100")
            else:
                st.warning(f"NO CLEAR EDGE{lock_badge}  |  Heuristic confidence: {confidence:.0f}/100")
            if locked_rec:
                st.caption(f"Locked at `{locked_rec.get('locked_at', '')[:19].replace('T', ' ')} UTC` at ${locked_rec.get('entry_price', pred_price):,.2f} — will auto-grade after close.")
            elif direction == "NO CLEAR EDGE":
                st.caption("Still watching — prediction will **not** lock until it chooses **UP** or **DOWN**.")

        m1, m2 = st.columns(2)
        m1.metric("Prediction score", f"{score:+.2f}" if (prediction_unlocked or is_locked_now) else "Locked (12m left)")
        m2.metric("Distance from strike", f"{dist:+.3f}%" if strike else "Strike unavailable")

        st.markdown("---")
        st.subheader(f"Flip / Reversal Indicator ({flip_label})")
        if reversal_state == "REVERSAL_UP":
            st.success(f"🔄 FLIPPING UP ↑  |  Strength: {reversal_strength}/8")
        elif reversal_state == "REVERSAL_DOWN":
            st.error(f"🔄 FLIPPING DOWN ↓  |  Strength: {reversal_strength}/8")
        else:
            st.info(f"No active flip detected on **{flip_label}** (${flip_price:,.2f}).")

    with right:
        st.subheader("Kalshi active market")
        if market:
            st.write(f"**Ticker:** `{market.get('ticker', 'N/A')}`")
            st.write(f"**Title:** {market.get('title') or market.get('subtitle') or 'Title not supplied'}")
            st.write(f"**Strike / floor:** {f'${strike:,.2f}' if strike else 'Not posted'}")
            close_raw = market.get("close_time") or market.get("expiration_time") or "Not supplied"
            st.write(f"**Close:** {close_raw}")
            st.write(f"**Status:** {market.get('status', 'unknown')}")
            yes_bid = market.get("yes_bid_dollars", market.get("yes_bid"))
            yes_ask = market.get("yes_ask_dollars", market.get("yes_ask"))
            if yes_bid is not None: st.write(f"**YES bid:** {yes_bid}")
            if yes_ask is not None: st.write(f"**YES ask:** {yes_ask}")
            depth = market.get("orderbook_depth") or {}
            if depth:
                st.write(f"**Top YES bid depth:** {depth.get('yes_bid_top_size', '—')} contracts")
                st.write(f"**Top YES ask depth:** {depth.get('yes_ask_top_size', '—')} contracts")
                st.caption("Depth is top-of-book size from the public order book, not total market liquidity or open interest.")
            for label, key in (("Open interest", "open_interest"), ("Volume", "volume"), ("YES bid size", "yes_bid_size"), ("YES ask size", "yes_ask_size")):
                if market.get(key) is not None:
                    st.write(f"**{label}:** {market.get(key)}")
            if yes_bid is not None and yes_ask is not None:
                try:
                    bid_d = float(yes_bid) / 100 if float(yes_bid) > 1 else float(yes_bid)
                    ask_d = float(yes_ask) / 100 if float(yes_ask) > 1 else float(yes_ask)
                    st.write(f"**YES spread:** {(ask_d-bid_d)*100:.1f}¢")
                    if ask_d - bid_d > 0.08:
                        st.warning("Wide Kalshi spread (>8¢): execution costs may erase the apparent edge.")
                except (TypeError, ValueError):
                    pass
        else:
            st.warning("No open KXBTC15M market was returned. Check the series availability on Kalshi.")

    # Execution status
    st.divider()
    st.subheader("Kalshi execution status")
    if locked_rec and locked_rec.get("trade"):
        st.json(locked_rec["trade"])
        if locked_rec["trade"].get("status") == "OPEN":
            st.caption(f"Position is monitored for a {int(stop_loss_cents)}¢ adverse move on each refresh.")
    else:
        st.caption("No trade has been attempted for the current market lock.")

    # Position management: advisory profit-taking and hold/exit guidance
    st.divider()
    st.subheader("Position manager — hold, trim, or sell")
    active_record = state["locked_predictions"].get(ticker) if ticker else None
    active_trade = active_record.get("trade", {}) if active_record else {}
    if active_trade.get("status") == "OPEN" and market:
        plan = advise_exit(
            active_trade, market, time_remaining_sec, reversal_state,
            stop_cents=int(stop_loss_cents),
            first_target_cents=int(first_target_cents),
            final_target_cents=int(final_target_cents),
            time_exit_seconds=int(time_exit_seconds),
        )
        if plan:
            if plan.action in ("EXIT NOW", "CLOSE BEFORE EXPIRY"):
                st.error(f"{plan.action}: {plan.reason}")
            elif plan.action in ("TAKE PROFIT", "TAKE PROFIT / EXIT"):
                st.success(f"{plan.action}: {plan.reason}")
            elif plan.action == "TRIM / TRAIL":
                st.warning(f"{plan.action}: {plan.reason}")
            else:
                st.info(f"{plan.action}: {plan.reason}")
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Executable exit mark", f"${plan.mark:.2f}")
            e2.metric("Open P/L per contract", f"${plan.pnl_per_contract:+.2f}")
            e3.metric("Stop level", f"${plan.stop:.2f}")
            e4.metric("Final target", f"${plan.final_target:.2f}")
            st.caption(f"First target ${plan.first_target:.2f} • Return on entry cost {plan.pnl_pct_on_cost:+.1f}% • Position {active_trade.get('direction')} • {int(active_trade.get('contracts_filled', 0))} contracts")
            st.warning("Exit guidance is advisory. The existing hard-stop routine may submit an IOC exit; profit targets and time exits are not automatically sold. Confirm the live order book before manually closing.")
        else:
            st.warning("Cannot calculate a reliable exit mark: Kalshi bid/ask or entry price is missing. Do not infer a mark from last trade.")
    else:
        st.caption("No filled open position in the current market. The exit advisor activates after an entry fill.")

    # Win / Loss & Adaptive Learning Dashboard
    st.divider()
    st.subheader("Performance & Adaptive Learning")
    total_wl = state["wins"] + state["losses"]
    win_rate = (state["wins"] / total_wl * 100) if total_wl > 0 else 0.0
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Wins", state["wins"])
    p2.metric("Losses", state["losses"])
    p3.metric("Win Rate", f"{win_rate:.1f}%" if total_wl > 0 else "—")
    p4.metric("Pending Locked", len(state["locked_predictions"]))

    l1, l2 = st.columns(2)
    with l1:
        st.write("**Learned Feature Weights**")
        w_df = pd.DataFrame([
            {"feature": k, "weight": round(v, 3)}
            for k, v in state["weights"].items()
        ]).sort_values("weight", ascending=False)
        st.dataframe(w_df, use_container_width=True, hide_index=True)
    with l2:
        st.write("**Chart Pattern Win Rates**")
        if state["pattern_stats"]:
            p_rows = []
            for pat, s in state["pattern_stats"].items():
                tot = s["wins"] + s["losses"]
                wr = (s["wins"] / tot * 100) if tot else 0
                p_rows.append({"pattern": pat, "W": s["wins"], "L": s["losses"], "win_%": round(wr, 1)})
            st.dataframe(pd.DataFrame(p_rows).sort_values("win_%", ascending=False), use_container_width=True, hide_index=True)
        else:
            st.caption("No settled pattern stats yet. Stats populate automatically as markets close.")

    if state["hourly_stats"]:
        st.write("**Time-of-Day Win Rates (UTC Hour)**")
        h_rows = []
        for hk, s in sorted(state["hourly_stats"].items()):
            tot = s["wins"] + s["losses"]
            wr = (s["wins"] / tot * 100) if tot else 0
            h_rows.append({"hour_utc": f"{hk}:00", "W": s["wins"], "L": s["losses"], "win_%": round(wr, 1)})
        st.dataframe(pd.DataFrame(h_rows), use_container_width=True, hide_index=True)

    if state["resolved_history"]:
        st.write("**Recent Settled Predictions**")
        hist_df = pd.DataFrame(state["resolved_history"][-10:][::-1])
        cols = [c for c in ["ticker", "direction", "confidence", "outcome", "strike", "resolved_price", "settlement_source", "hour_utc"] if c in hist_df.columns]
        st.dataframe(hist_df[cols], use_container_width=True, hide_index=True)

    st.divider()
    st.subheader(f"Trend chart — {pred_label} (Prediction feed)")
    chart_df = pred_df.tail(90).set_index("time")[["close", "ema9", "ema21"]]
    st.line_chart(chart_df, height=300)

    if reversal_reasons:
        st.subheader(f"Flip / Reversal indicators ({flip_label})")
        for item in reversal_reasons:
            st.write("🔄 " + item)

    st.subheader(f"Prediction breakdown ({pred_label})")
    for item in reasons:
        st.write("• " + item)

    st.subheader("Exchange candle snapshots")
    a, b = st.columns(2)
    with a:
        st.write("**Coinbase — latest 1-minute candles**")
        st.dataframe(cb_ind.tail(8)[["time", "open", "high", "low", "close", "volume", "rsi"]], use_container_width=True, hide_index=True)
    with b:
        st.write("**Kraken — latest 1-minute candles**")
        st.dataframe(kr_ind.tail(8)[["time", "open", "high", "low", "close", "volume", "rsi"]], use_container_width=True, hide_index=True)

    st.subheader(f"5-minute trend confirmation ({pred_label})")
    five = resample_5m(pred_df[["time", "open", "high", "low", "close", "volume"]])
    if len(five):
        f = five.iloc[-1]
        trend5 = "Bullish" if f["ema9"] > f["ema21"] else "Bearish"
        st.write(f"**5m trend:** {trend5}  •  **RSI:** {f['rsi']:.1f}  •  **MACD:** {f['macd']:.2f}")
        st.line_chart(five.tail(48).set_index("time")[["close", "ema9", "ema21"]], height=240)

    st.caption(f"Last successful refresh: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
except requests.HTTPError as e:
    st.error(f"An exchange/API request failed: {e}. The app will retry on the next refresh.")
except requests.RequestException as e:
    st.error(f"Network error: {e}. Check your internet connection.")
except Exception as e:
    st.error(f"Data or parsing error: {e}")
    st.caption("The dashboard will retry automatically. If this persists, check the README troubleshooting section.")
