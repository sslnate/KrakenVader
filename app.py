import json
import os
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
import requests
import streamlit as st
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="KrakenVader — BTC 15m Kalshi Signal Bot (v6)", page_icon="₿", layout="wide")

COINBASE = "https://api.exchange.coinbase.com"
KRAKEN = "https://api.kraken.com/0/public"
KALSHI = "https://external-api.kalshi.com/trade-api/v2"
CRYPTOCOMPARE_NEWS = "https://min-api.cryptocompare.com/data/v2/news/"
FEAR_GREED_API = "https://api.alternative.me/fng/?limit=2"
YAHOO_CHART = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"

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
    # External context weights
    "news_sentiment": 0.65,
    "macro_risk_on": 0.70,
    "fear_greed_bias": 0.30,
}

# Auto-pruning defaults (eliminates losing strategies automatically)
DEFAULT_MIN_SAMPLES_PRUNE = 8     # Minimum settled trades before a strategy can be pruned
DEFAULT_PRUNE_WIN_RATE = 0.38     # Disable strategies with win rate below 38%

# Lightweight financial & macro headline scoring lexicons
BULLISH_KEYWORDS = {
    "surge", "rally", "bull", "bullish", "inflow", "inflows", "approved", "approval",
    "adoption", "breakout", "record high", "all-time high", "ath", "rate cut", "cuts",
    "dovish", "easing", "buy", "accumulat", "upgrade", "partnership", "soar", "gain",
    "rebound", "recover", "etf buy", "institutional", "optimism", "boost"
}
BEARISH_KEYWORDS = {
    "crash", "plunge", "bear", "bearish", "outflow", "outflows", "reject", "lawsuit",
    "sue", "sec charge", "hack", "exploit", "drain", "ban", "crackdown", "tariff",
    "rate hike", "hawkish", "inflation hot", "selloff", "sell-off", "liquidation",
    "liquidated", "dump", "drop", "tumble", "panic", "default", "bankrupt", "recession",
    "war", "missile", "sanction", "investigation", "fraud", "fud"
}
MACRO_SHOCK_KEYWORDS = {
    "fomc", "powell", "fed ", "federal reserve", "cpi", "inflation", "nonfarm", "nfp",
    "payroll", "interest rate", "rate decision", "tariff", "recession", "war", "default",
    "treasury", "sec ", "etf decision", "jobs report", "gdp", "ppi"
}

st.markdown("""
<style>
.block-container {max-width: 1100px; padding: 1rem 1rem 2rem 1rem;}
[data-testid="stMetric"] {background: rgba(128,128,128,.09); padding: 12px; border-radius: 12px;}
[data-testid="stMetricValue"] {font-size: clamp(1.15rem, 5vw, 2rem);}
h1 {font-size: clamp(1.45rem, 6vw, 2.15rem) !important;}
h2 {font-size: clamp(1.15rem, 4.5vw, 1.55rem) !important;}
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
# Persistent Learning, Strategy Stats & Auto-Pruning Store
# ---------------------------------------------------------------------------
def default_state():
    return {
        "weights": dict(DEFAULT_FEATURE_WEIGHTS),
        "feature_stats": {k: {"wins": 0, "losses": 0} for k in DEFAULT_FEATURE_WEIGHTS},
        "disabled_features": [],    # Features auto-pruned for poor win rate
        "disabled_patterns": [],    # Chart patterns auto-pruned / marked avoid
        "disabled_hours": [],       # UTC hours auto-blocked due to low win rate
        "pruning_log": [],          # Log of when/why strategies were removed or restored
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
            merged_w = dict(DEFAULT_FEATURE_WEIGHTS)
            merged_w.update(base.get("weights", {}))
            base["weights"] = merged_w
            fs = {k: {"wins": 0, "losses": 0} for k in DEFAULT_FEATURE_WEIGHTS}
            fs.update(base.get("feature_stats", {}))
            base["feature_stats"] = fs
            for key in ("disabled_features", "disabled_patterns", "disabled_hours", "pruning_log"):
                base.setdefault(key, [])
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


def restore_pruned_strategies(state):
    """Manually re-enable all pruned features, patterns, and hours while keeping history."""
    state["disabled_features"] = []
    state["disabled_patterns"] = []
    state["disabled_hours"] = []
    state["pruning_log"].append({
        "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "action": "RESTORED ALL",
        "target": "All pruned features, patterns, and UTC hours re-enabled manually",
    })
    state["pruning_log"] = state["pruning_log"][-50:]
    save_state(state)
    return state


def run_strategy_pruning(state, min_samples: int, prune_wr: float, now_utc: datetime):
    """Automatically disable features, patterns, and UTC hours that consistently underperform."""
    ts = now_utc.strftime("%Y-%m-%d %H:%M UTC")
    changed = False

    # 1) Prune failing indicator/macro features
    active_features = [k for k in DEFAULT_FEATURE_WEIGHTS if k not in state["disabled_features"]]
    for feat, stat in state.get("feature_stats", {}).items():
        tot = stat["wins"] + stat["losses"]
        if tot < min_samples:
            continue
        wr = stat["wins"] / tot
        # Never prune below 3 active features so the bot always has a core signal
        if wr < prune_wr and feat not in state["disabled_features"] and len(active_features) > 3:
            state["disabled_features"].append(feat)
            active_features.remove(feat)
            state["weights"][feat] = 0.0
            state["pruning_log"].append({
                "time": ts,
                "action": "PRUNED FEATURE",
                "target": f"{feat} ({wr*100:.1f}% WR over {tot} trades)",
            })
            changed = True

    # 2) Prune failing chart patterns (triggers caution penalty & skips trusting them)
    for pat, stat in state.get("pattern_stats", {}).items():
        tot = stat["wins"] + stat["losses"]
        if tot < min_samples:
            continue
        wr = stat["wins"] / tot
        if wr < prune_wr and pat not in state["disabled_patterns"]:
            state["disabled_patterns"].append(pat)
            state["pruning_log"].append({
                "time": ts,
                "action": "PRUNED PATTERN",
                "target": f"{pat} ({wr*100:.1f}% WR over {tot} trades)",
            })
            changed = True

    # 3) Block failing UTC trading hours
    for hk, stat in state.get("hourly_stats", {}).items():
        tot = stat["wins"] + stat["losses"]
        if tot < min_samples:
            continue
        wr = stat["wins"] / tot
        if wr < prune_wr and hk not in state["disabled_hours"]:
            state["disabled_hours"].append(hk)
            state["pruning_log"].append({
                "time": ts,
                "action": "BLOCKED HOUR",
                "target": f"{hk}:00 UTC ({wr*100:.1f}% WR over {tot} trades)",
            })
            changed = True

    if changed:
        state["pruning_log"] = state["pruning_log"][-50:]
    return changed


# ---------------------------------------------------------------------------
# HTTP Helper
# ---------------------------------------------------------------------------
def get_json(url, params=None, headers=None):
    hdrs = {"User-Agent": "BTC-Kalshi-Signal-Bot/6.0"}
    if headers:
        hdrs.update(headers)
    r = requests.get(url, params=params, timeout=TIMEOUT, headers=hdrs)
    r.raise_for_status()
    return r.json()


# ---------------------------------------------------------------------------
# Crypto Market Data Fetchers
# ---------------------------------------------------------------------------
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
    try:
        payload = get_json(f"{KALSHI}/markets/{ticker}")
        return payload.get("market", payload)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# External Data Fetchers: News, Macro Economy & Sentiment
# ---------------------------------------------------------------------------
@st.cache_data(ttl=120, show_spinner=False)
def get_news_context():
    try:
        payload = get_json(CRYPTOCOMPARE_NEWS, {"lang": "EN", "categories": "BTC,Regulation,Market"})
        articles = payload.get("Data", [])[:15]
    except Exception:
        return {
            "score": 0.0,
            "label": "Unavailable",
            "macro_shock": False,
            "shock_hits": [],
            "headlines": [],
        }

    now_ts = datetime.now(timezone.utc).timestamp()
    weighted_sum = 0.0
    total_w = 0.0
    shock_hits = []
    headlines = []

    for art in articles:
        title = str(art.get("title", "")).strip()
        body = str(art.get("body", ""))[:240]
        pub_ts = float(art.get("published_on", now_ts))
        age_hours = max(0.05, (now_ts - pub_ts) / 3600.0)
        recency_w = float(np.exp(-age_hours / 4.0))

        text_l = f"{title} {body}".lower()
        bull_hits = sum(1 for kw in BULLISH_KEYWORDS if kw in text_l)
        bear_hits = sum(1 for kw in BEARISH_KEYWORDS if kw in text_l)

        art_sent = 0.0
        if bull_hits + bear_hits > 0:
            art_sent = (bull_hits - bear_hits) / (bull_hits + bear_hits)

        is_shock = any(kw in title.lower() for kw in MACRO_SHOCK_KEYWORDS)
        if is_shock and age_hours <= 3.0:
            shock_hits.append(title)

        weighted_sum += art_sent * recency_w
        total_w += recency_w

        headlines.append({
            "title": title,
            "source": art.get("source_info", {}).get("name", art.get("source", "")),
            "age_min": int(round(age_hours * 60)),
            "sentiment": round(art_sent, 2),
            "macro_flag": is_shock,
            "url": art.get("url", ""),
        })

    score = float(np.clip(weighted_sum / total_w, -1.0, 1.0)) if total_w > 0 else 0.0
    label = "Bullish" if score >= 0.20 else ("Bearish" if score <= -0.20 else "Neutral")

    return {
        "score": round(score, 3),
        "label": label,
        "macro_shock": len(shock_hits) > 0,
        "shock_hits": shock_hits[:3],
        "headlines": headlines[:8],
    }


def _fetch_yahoo_pct_change(symbol: str):
    try:
        data = get_json(
            YAHOO_CHART.format(symbol=symbol),
            params={"range": "1d", "interval": "5m"},
            headers={"User-Agent": "Mozilla/5.0"},
        )
        res = data.get("chart", {}).get("result", [])
        if not res:
            return None
        meta = res[0].get("meta", {})
        price = meta.get("regularMarketPrice")
        prev_close = meta.get("chartPreviousClose") or meta.get("previousClose")
        if price is None or not prev_close:
            return None
        pct = ((float(price) - float(prev_close)) / float(prev_close)) * 100.0
        closes = res[0].get("indicators", {}).get("quote", [{}])[0].get("close", [])
        closes = [c for c in closes if c is not None]
        pct_15m = 0.0
        if len(closes) >= 4 and closes[-4]:
            pct_15m = ((float(closes[-1]) - float(closes[-4])) / float(closes[-4])) * 100.0
        return {"price": float(price), "day_pct": round(pct, 3), "pct_15m": round(pct_15m, 3)}
    except Exception:
        return None


@st.cache_data(ttl=60, show_spinner=False)
def get_macro_context():
    symbols = {
        "sp500": "^GSPC",
        "nasdaq": "^IXIC",
        "dxy": "DX-Y.NYB",
        "tnx": "^TNX",
        "gold": "GC=F",
    }
    data = {k: _fetch_yahoo_pct_change(sym) for k, sym in symbols.items()}

    components = []
    if data["nasdaq"]:
        components.append(np.clip(data["nasdaq"]["day_pct"] / 1.5, -1.0, 1.0) * 0.45)
        components.append(np.clip(data["nasdaq"]["pct_15m"] / 0.25, -1.0, 1.0) * 0.25)
    if data["sp500"]:
        components.append(np.clip(data["sp500"]["day_pct"] / 1.2, -1.0, 1.0) * 0.30)
    if data["dxy"]:
        components.append(-np.clip(data["dxy"]["day_pct"] / 0.5, -1.0, 1.0) * 0.50)
    if data["tnx"]:
        components.append(-np.clip(data["tnx"]["day_pct"] / 3.0, -1.0, 1.0) * 0.20)

    macro_score = float(np.clip(sum(components), -1.0, 1.0)) if components else 0.0
    label = "Risk-On (Tailwind)" if macro_score >= 0.20 else ("Risk-Off (Headwind)" if macro_score <= -0.20 else "Mixed / Neutral")
    return {"score": round(macro_score, 3), "label": label, "markets": data}


@st.cache_data(ttl=300, show_spinner=False)
def get_fear_greed_index():
    try:
        payload = get_json(FEAR_GREED_API)
        item = payload.get("data", [{}])[0]
        val = int(item.get("value", 50))
        cls = str(item.get("value_classification", "Neutral"))
        vote = float(np.clip((val - 50) / 50.0, -1.0, 1.0))
        return {"value": val, "label": cls, "vote": round(vote, 3)}
    except Exception:
        return {"value": 50, "label": "Unavailable", "vote": 0.0}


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
    if len(df) < 12:
        return ["insufficient_data"]
    patterns = []
    tail = df.tail(12)
    last = tail.iloc[-1]
    prev = tail.iloc[-2]
    prev5 = tail.iloc[-6:-1]

    rng = max(1e-9, float(last["high"] - last["low"]))
    body = float(last["close"] - last["open"])
    upper_wick = float(last["high"] - max(last["open"], last["close"]))
    lower_wick = float(min(last["open"], last["close"]) - last["low"])

    if lower_wick > abs(body) * 1.8 and lower_wick / rng > 0.5:
        patterns.append("hammer_bullish_wick")
    if upper_wick > abs(body) * 1.8 and upper_wick / rng > 0.5:
        patterns.append("shooting_star_bearish_wick")

    prev_body = float(prev["close"] - prev["open"])
    if body > 0 and prev_body < 0 and last["close"] > prev["open"] and last["open"] < prev["close"]:
        patterns.append("bullish_engulfing")
    elif body < 0 and prev_body > 0 and last["close"] < prev["open"] and last["open"] > prev["close"]:
        patterns.append("bearish_engulfing")

    prior_high = float(prev5["high"].max())
    prior_low = float(prev5["low"].min())
    if last["close"] > prior_high:
        patterns.append("range_breakout_up")
    elif last["close"] < prior_low:
        patterns.append("range_breakdown_down")

    highs = tail["high"].tail(4).values
    lows = tail["low"].tail(4).values
    if highs[-1] > highs[-2] > highs[-3] and lows[-1] > lows[-2] > lows[-3]:
        patterns.append("uptrend_staircase")
    elif highs[-1] < highs[-2] < highs[-3] and lows[-1] < lows[-2] < lows[-3]:
        patterns.append("downtrend_staircase")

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
# Adaptive Prediction Engine (Auto-Prunes Failing Features/Patterns/Hours)
# ---------------------------------------------------------------------------
def score_signal(
    df, price, strike, cb_price, kr_price, state, now_utc,
    news_ctx, macro_ctx, fng_ctx, use_external=True
):
    w = state["weights"]
    disabled_f = set(state.get("disabled_features", []))
    disabled_p = set(state.get("disabled_patterns", []))
    disabled_h = set(state.get("disabled_hours", []))

    last = df.iloc[-1]
    score = 0.0
    reasons = []
    features = {}

    def apply_feature(name: str, vote: float, desc: str):
        nonlocal score
        features[name] = float(vote)
        if name in disabled_f:
            reasons.append(f"🚫 {desc} [PRUNED — ignored]")
            return
        weight = float(w.get(name, 0.0))
        score += vote * weight
        reasons.append(f"{desc} (w={weight:.2f})")

    # 1. Chart Technicals
    ema_vote = 1.0 if last["ema9"] > last["ema21"] else -1.0
    apply_feature("ema_trend", ema_vote, f"1m EMA9 {'above' if ema_vote > 0 else 'below'} EMA21")

    rsi = float(last["rsi"]) if pd.notna(last["rsi"]) else 50.0
    rsi_vote = 1.0 if rsi >= 55 else (-1.0 if rsi <= 45 else 0.0)
    rsi_lbl = "bullish" if rsi_vote > 0 else ("bearish" if rsi_vote < 0 else "neutral")
    apply_feature("rsi_bias", rsi_vote, f"RSI {rsi_lbl} ({rsi:.1f})")

    macd_vote = 1.0 if last["macd"] > last["macd_signal"] else -1.0
    apply_feature("macd_bias", macd_vote, f"MACD {'above' if macd_vote > 0 else 'below'} signal")

    ret5 = float(last["return_5"]) if pd.notna(last["return_5"]) else 0.0
    ret15 = float(last["return_15"]) if pd.notna(last["return_15"]) else 0.0
    m5_vote = float(np.clip(ret5 * 0.6, -1.0, 1.0))
    m15_vote = float(np.clip(ret15 * 0.33, -1.0, 1.0))
    apply_feature("mom_5m", m5_vote, f"5m momentum {ret5:+.3f}%")
    apply_feature("mom_15m", m15_vote, f"15m momentum {ret15:+.3f}%")

    spread_pct = abs(cb_price - kr_price) / ((cb_price + kr_price) / 2) * 100
    ex_vote = 1.0 if (cb_price - kr_price) * ret5 >= 0 else -1.0
    apply_feature("exchange_agreement", ex_vote, f"Exchange agreement (spread {spread_pct:.4f}%)")

    distance_pct = ((price - strike) / strike) * 100 if strike else 0.0
    dist_vote = float(np.clip(distance_pct * 1.05, -1.0, 1.0)) if strike else 0.0
    apply_feature("strike_distance", dist_vote, f"Spot {distance_pct:+.3f}% vs strike")

    # 2. External News, Macro Economy & Sentiment
    if use_external:
        apply_feature(
            "news_sentiment",
            float(news_ctx.get("score", 0.0)),
            f"News sentiment: {news_ctx.get('label', 'Neutral')} ({news_ctx.get('score', 0.0):+.2f})"
        )
        apply_feature(
            "macro_risk_on",
            float(macro_ctx.get("score", 0.0)),
            f"Macro economy (SPX/NDX/DXY/TNX): {macro_ctx.get('label', 'Neutral')} ({macro_ctx.get('score', 0.0):+.2f})"
        )
        apply_feature(
            "fear_greed_bias",
            float(fng_ctx.get("vote", 0.0)),
            f"Fear & Greed: {fng_ctx.get('value', 50)}/100 ({fng_ctx.get('label', 'Neutral')})"
        )

    patterns = detect_chart_patterns(df)
    reasons.append("Patterns: " + ", ".join(patterns))

    direction = "UP" if score >= 0 else "DOWN"
    confidence = min(92.0, 50.0 + abs(score) * 7.5)

    # Time-of-day UTC adjustment & auto-block
    hour_key = now_utc.strftime("%H")
    if hour_key in disabled_h:
        confidence = max(45.0, confidence - 18.0)
        reasons.append(f"🚫 Hour {hour_key}:00 UTC is AUTO-BLOCKED due to historically low win rate (-18.0 conf)")
    else:
        h_stat = state["hourly_stats"].get(hour_key)
        if h_stat and (h_stat["wins"] + h_stat["losses"]) >= 3:
            h_total = h_stat["wins"] + h_stat["losses"]
            h_wr = h_stat["wins"] / h_total
            adj = (h_wr - 0.5) * 18.0
            confidence = float(np.clip(confidence + adj, 45.0, 95.0))
            reasons.append(f"Time-of-day {hour_key}:00 UTC win rate {h_wr*100:.0f}% ({adj:+.1f} conf)")

    # Pattern history adjustment & auto-penalty for pruned patterns
    pat_adjs = []
    pruned_pat_hits = [p for p in patterns if p in disabled_p]
    if pruned_pat_hits:
        confidence = max(45.0, confidence - 10.0)
        reasons.append(f"🚫 Pruned losing pattern(s) detected: {', '.join(pruned_pat_hits)} (-10.0 conf)")
    for p in patterns:
        if p in disabled_p:
            continue
        p_stat = state["pattern_stats"].get(p)
        if p_stat and (p_stat["wins"] + p_stat["losses"]) >= 3:
            p_tot = p_stat["wins"] + p_stat["losses"]
            p_wr = p_stat["wins"] / p_tot
            pat_adjs.append((p_wr - 0.5) * 12.0)
    if pat_adjs:
        p_adj = float(np.mean(pat_adjs))
        confidence = float(np.clip(confidence + p_adj, 45.0, 95.0))
        reasons.append(f"Pattern history adjustment: {p_adj:+.1f} conf")

    # Risk & whipsaw guards
    if spread_pct > 0.15:
        confidence = max(45.0, confidence - 12.0)
        reasons.append("Confidence reduced: exchange prices diverge")
    if abs(distance_pct) < 0.05 if strike else False:
        confidence = max(45.0, confidence - 8.0)
        reasons.append("Near-strike uncertainty")
    if use_external and news_ctx.get("macro_shock"):
        confidence = max(45.0, confidence - 7.0)
        reasons.append("Confidence reduced: recent high-impact macro/economic headline detected")

    if confidence < 58:
        direction = "NO CLEAR EDGE"

    return direction, confidence, score, reasons, rsi, ret5, ret15, distance_pct, spread_pct, features, patterns


# ---------------------------------------------------------------------------
# Settlement, Online Learning & Auto-Pruning
# ---------------------------------------------------------------------------
def resolve_pending_predictions(
    state, current_blended_price: float, now_utc: datetime,
    auto_prune: bool, min_samples_prune: int, prune_wr: float
):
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

        if (now_utc - close_dt).total_seconds() < 15:
            continue

        direction = rec.get("direction")
        strike = rec.get("strike")
        outcome = None
        settlement_source = "spot_estimate"

        if direction not in ("UP", "DOWN"):
            outcome = "SKIP"
        else:
            m = fetch_kalshi_market_by_ticker(ticker)
            if m and m.get("result") in ("yes", "no"):
                res = m["result"]
                won = (direction == "UP" and res == "yes") or (direction == "DOWN" and res == "no")
                outcome = "WIN" if won else "LOSS"
                settlement_source = "kalshi_result"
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

            hk = rec.get("hour_utc", now_utc.strftime("%H"))
            hs = state["hourly_stats"].setdefault(hk, {"wins": 0, "losses": 0})
            if outcome == "WIN":
                hs["wins"] += 1
            else:
                hs["losses"] += 1

            for pat in rec.get("patterns", []):
                ps = state["pattern_stats"].setdefault(pat, {"wins": 0, "losses": 0})
                if outcome == "WIN":
                    ps["wins"] += 1
                else:
                    ps["losses"] += 1

            # Update per-feature directional accuracy stats + online weights
            lr = 0.08
            sign_pred = 1.0 if direction == "UP" else -1.0
            actual_sign = sign_pred if outcome == "WIN" else -sign_pred
            feats = rec.get("features", {})
            disabled_f = set(state.get("disabled_features", []))

            for k, v in feats.items():
                if k not in state["weights"] or v == 0:
                    continue
                agreed = (v * actual_sign) > 0
                fstat = state["feature_stats"].setdefault(k, {"wins": 0, "losses": 0})
                if agreed:
                    fstat["wins"] += 1
                else:
                    fstat["losses"] += 1

                # Keep pruned features at 0 weight unless manually restored
                if k in disabled_f:
                    state["weights"][k] = 0.0
                    continue

                agreement = 1.0 if agreed else -1.0
                new_w = state["weights"][k] + lr * agreement * abs(float(v))
                state["weights"][k] = float(np.clip(new_w, 0.15, 2.50))
        elif outcome == "PUSH":
            state["pushes"] += 1

        state["resolved_history"].append(rec)
        state["resolved_history"] = state["resolved_history"][-300:]
        to_remove.append(ticker)
        updated = True

    for t in to_remove:
        state["locked_predictions"].pop(t, None)

    if auto_prune:
        pruned = run_strategy_pruning(state, min_samples_prune, prune_wr, now_utc)
        if pruned:
            updated = True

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
        <div style="color: #cccccc; font-size: 1rem; margin-top: 0.15rem;">by - nate • v6 (Macro + News + Auto-Pruning Learner)</div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.title("₿ BTC 15-Minute Kalshi Signal Bot")
st.caption("Read-only • Learns from all data • Auto-removes failing strategies • News, Macro & Technicals")

refresh = st.sidebar.slider("Refresh interval (seconds)", 3, 30, 8)
st.sidebar.markdown("---")
use_external = st.sidebar.checkbox("Factor in News, Economy & Sentiment", value=True)

st.sidebar.markdown("---")
st.sidebar.subheader("Auto-Pruning (Eliminate Losers)")
auto_prune = st.sidebar.checkbox(
    "Auto-remove failing strategies",
    value=True,
    help="Automatically disables features, chart patterns, and UTC hours that consistently underperform."
)
min_samples_prune = st.sidebar.number_input("Min settled trades before pruning", 4, 50, DEFAULT_MIN_SAMPLES_PRUNE, 1)
prune_wr_pct = st.sidebar.slider("Prune win-rate threshold (%)", 20, 48, int(DEFAULT_PRUNE_WIN_RATE * 100), 1)
if st.sidebar.button("Restore All Pruned Strategies"):
    state = restore_pruned_strategies(state)
    st.sidebar.success("All pruned strategies restored.")

st.sidebar.markdown("---")
st.sidebar.subheader("Independent API Routing")
pred_source = st.sidebar.selectbox("Prediction signal API", ["Coinbase (BTC-USD)", "Kraken (XBTUSD)"], index=0)
flip_source = st.sidebar.selectbox("Flip / Reversal indicator API", ["Kraken (XBTUSD)", "Coinbase (BTC-USD)"], index=0)

st.sidebar.markdown("---")
if st.sidebar.button("Reset Win/Loss & Learning Data"):
    state = reset_state()
    st.sidebar.success("Learning history cleared.")
st.sidebar.caption("Data is public. No trading keys or order placement are used.")
st.sidebar.info("Signals are heuristic, not guaranteed probabilities or financial advice.")
st_autorefresh(interval=refresh * 1000, key="btc_refresh")

try:
    with st.spinner("Fetching exchanges, Kalshi market, news & macro economy..."):
        cb_candles = get_coinbase_candles()
        kr_candles = get_kraken_candles()
        cb_price, kr_price = get_spot_prices()
        markets = get_kalshi_markets()
        news_ctx = get_news_context()
        macro_ctx = get_macro_context()
        fng_ctx = get_fear_greed_index()

    cb_ind = add_indicators(cb_candles)
    kr_ind = add_indicators(kr_candles)

    pred_df, pred_price, pred_label = (cb_ind, cb_price, "Coinbase API") if pred_source.startswith("Coinbase") else (kr_ind, kr_price, "Kraken API")
    flip_df, flip_price, flip_label = (kr_ind, kr_price, "Kraken API") if flip_source.startswith("Kraken") else (cb_ind, cb_price, "Coinbase API")

    market = choose_market(markets)
    ticker = market.get("ticker", "UNKNOWN") if market else None
    strike = market_strike(market)
    close_dt = get_market_close_dt(market)
    blended_price = (cb_price + kr_price) / 2
    now_utc = datetime.now(timezone.utc)

    state = resolve_pending_predictions(
        state, blended_price, now_utc,
        auto_prune=auto_prune,
        min_samples_prune=int(min_samples_prune),
        prune_wr=prune_wr_pct / 100.0,
    )

    time_remaining_sec = None
    elapsed_sec = None
    prediction_unlocked = False
    if close_dt is not None:
        time_remaining_sec = (close_dt - now_utc).total_seconds()
        elapsed_sec = max(0.0, MARKET_DURATION_SEC - time_remaining_sec)
        prediction_unlocked = 0 < time_remaining_sec <= PREDICTION_LOCK_REMAINING_SEC

    reference_strike = strike if strike is not None else blended_price
    if strike is None:
        st.warning("Kalshi returned open markets, but no strike was available yet. Using current spot as temporary reference.")

    reversal_state, reversal_strength, reversal_reasons = detect_reversal(flip_df, flip_price, strike)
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
            pred_df, pred_price, reference_strike, cb_price, kr_price, state, now_utc,
            news_ctx, macro_ctx, fng_ctx, use_external=use_external
        )
        is_locked_now = False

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

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("BTC blended spot", f"${blended_price:,.2f}")
    c2.metric("Coinbase BTC-USD", f"${cb_price:,.2f}")
    c3.metric("Kraken BTC/USD", f"${kr_price:,.2f}")
    c4.metric("Exchange spread", f"{spread:.4f}%")

    if news_ctx.get("macro_shock"):
        st.warning(f"⚠️ **High-Impact Macro/News Alert:** *{news_ctx['shock_hits'][0]}*")

    if close_dt is not None:
        wait_remaining = max(0.0, time_remaining_sec - PREDICTION_LOCK_REMAINING_SEC)
        st.progress(float(np.clip(elapsed_sec / MARKET_DURATION_SEC, 0.0, 1.0)))
        if is_locked_now:
            st.caption(f"🔒 Elapsed: **{format_duration(elapsed_sec)}** / 15m 00s • Remaining: **{format_duration(time_remaining_sec)}** • **Prediction LOCKED for `{ticker}`**")
        elif prediction_unlocked:
            st.caption(f"⏱️ Elapsed: **{format_duration(elapsed_sec)}** / 15m 00s • Remaining: **{format_duration(time_remaining_sec)}** • **Prediction UNLOCKED**")
        elif time_remaining_sec > PREDICTION_LOCK_REMAINING_SEC:
            st.caption(f"⏳ Elapsed: **{format_duration(elapsed_sec)}** / 15m 00s • Remaining: **{format_duration(time_remaining_sec)}** • Unlocks in **{format_duration(wait_remaining)}**")
        else:
            st.caption("⌛ Market window has closed. Waiting for the next open KXBTC15M market...")

    st.divider()
    left, right = st.columns([1.2, 1])
    with left:
        st.subheader(f"15-minute direction signal ({pred_label})")
        if not prediction_unlocked and not is_locked_now:
            wait_msg = f" ({format_duration(time_remaining_sec - PREDICTION_LOCK_REMAINING_SEC)} until unlock)" if (close_dt is not None and time_remaining_sec > PREDICTION_LOCK_REMAINING_SEC) else ""
            st.info(f"⏳ WAITING — No prediction until 12 minutes left{wait_msg}")
        else:
            lock_badge = " 🔒 LOCKED" if is_locked_now else ""
            if direction == "UP":
                st.success(f"UP ↑{lock_badge}  |  Heuristic confidence: {confidence:.0f}/100")
            elif direction == "DOWN":
                st.error(f"DOWN ↓{lock_badge}  |  Heuristic confidence: {confidence:.0f}/100")
            else:
                st.warning(f"NO CLEAR EDGE{lock_badge}  |  Heuristic confidence: {confidence:.0f}/100")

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
            st.write(f"**Close:** {market.get('close_time') or market.get('expiration_time') or 'Not supplied'}")
            st.write(f"**Status:** {market.get('status', 'unknown')}")
        else:
            st.warning("No open KXBTC15M market was returned.")

    st.divider()
    st.subheader("Global Economy, News & Sentiment Context")
    mkts = macro_ctx.get("markets", {})
    e1, e2, e3, e4, e5 = st.columns(5)
    e1.metric("S&P 500", f"{mkts['sp500']['day_pct']:+.2f}%" if mkts.get("sp500") else "—", f"15m: {mkts['sp500']['pct_15m']:+.2f}%" if mkts.get("sp500") else None)
    e2.metric("Nasdaq", f"{mkts['nasdaq']['day_pct']:+.2f}%" if mkts.get("nasdaq") else "—", f"15m: {mkts['nasdaq']['pct_15m']:+.2f}%" if mkts.get("nasdaq") else None)
    e3.metric("US Dollar (DXY)", f"{mkts['dxy']['day_pct']:+.2f}%" if mkts.get("dxy") else "—", "Inverse to BTC", delta_color="inverse")
    e4.metric("10Y Yield", f"{mkts['tnx']['day_pct']:+.2f}%" if mkts.get("tnx") else "—", f"{mkts['tnx']['price']:.2f}%" if mkts.get("tnx") else None, delta_color="inverse")
    e5.metric("Fear & Greed", f"{fng_ctx['value']}/100", fng_ctx["label"])

    n_col1, n_col2 = st.columns([1, 2])
    with n_col1:
        st.write(f"**Macro Regime:** {macro_ctx['label']} (`{macro_ctx['score']:+.2f}`)")
        st.write(f"**News Sentiment:** {news_ctx['label']} (`{news_ctx['score']:+.2f}`)")
    with n_col2:
        if news_ctx["headlines"]:
            for h in news_ctx["headlines"][:5]:
                tag = "🟢" if h["sentiment"] > 0 else ("🔴" if h["sentiment"] < 0 else "⚪")
                shock = " ⚠️ MACRO" if h["macro_flag"] else ""
                st.write(f"{tag} [{h['title']}]({h['url']}) — *{h['source']} ({h['age_min']}m ago)*{shock}")

    # Performance, Auto-Pruning & Adaptive Learning Dashboard
    st.divider()
    st.subheader("Performance, Adaptive Learning & Auto-Pruning")
    total_wl = state["wins"] + state["losses"]
    win_rate = (state["wins"] / total_wl * 100) if total_wl > 0 else 0.0
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Wins", state["wins"])
    p2.metric("Losses", state["losses"])
    p3.metric("Win Rate", f"{win_rate:.1f}%" if total_wl > 0 else "—")
    p4.metric("Pruned Strategies", len(state["disabled_features"]) + len(state["disabled_patterns"]) + len(state["disabled_hours"]))

    l1, l2 = st.columns(2)
    with l1:
        st.write("**Feature Accuracy & Weights**")
        f_rows = []
        for k, v in state["weights"].items():
            fs = state["feature_stats"].get(k, {"wins": 0, "losses": 0})
            tot = fs["wins"] + fs["losses"]
            wr = (fs["wins"] / tot * 100) if tot else None
            status = "PRUNED" if k in state["disabled_features"] else "ACTIVE"
            f_rows.append({
                "feature": k,
                "status": status,
                "weight": round(v, 3),
                "W/L": f"{fs['wins']}/{fs['losses']}",
                "win_%": round(wr, 1) if wr is not None else "—",
            })
        st.dataframe(pd.DataFrame(f_rows), use_container_width=True, hide_index=True)

    with l2:
        st.write("**Chart Pattern Win Rates**")
        if state["pattern_stats"]:
            p_rows = []
            for pat, s in state["pattern_stats"].items():
                tot = s["wins"] + s["losses"]
                wr = (s["wins"] / tot * 100) if tot else 0
                status = "PRUNED" if pat in state["disabled_patterns"] else "ACTIVE"
                p_rows.append({"pattern": pat, "status": status, "W": s["wins"], "L": s["losses"], "win_%": round(wr, 1)})
            st.dataframe(pd.DataFrame(p_rows).sort_values("win_%", ascending=False), use_container_width=True, hide_index=True)
        else:
            st.caption("No settled pattern stats yet.")

    if state["pruning_log"]:
        st.write("**Recent Auto-Pruning Log**")
        st.dataframe(pd.DataFrame(state["pruning_log"][-8:][::-1]), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader(f"Trend chart — {pred_label}")
    st.line_chart(pred_df.tail(90).set_index("time")[["close", "ema9", "ema21"]], height=280)

    if reversal_reasons:
        st.subheader(f"Flip / Reversal indicators ({flip_label})")
        for item in reversal_reasons:
            st.write("🔄 " + item)

    st.subheader(f"Prediction breakdown ({pred_label})")
    for item in reasons:
        st.write("• " + item)

    st.caption(f"Last successful refresh: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
except requests.HTTPError as e:
    st.error(f"An exchange/API request failed: {e}. The app will retry on the next refresh.")
except requests.RequestException as e:
    st.error(f"Network error: {e}. Check your internet connection.")
except Exception as e:
    st.error(f"Data or parsing error: {e}")
