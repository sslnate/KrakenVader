# BTC 15-Minute Kalshi Signal Bot — KrakenVader v6

## What's New in v6
- **Auto-Pruning Strategy Eliminator:** Tracks individual win/loss accuracy for every indicator/macro feature, chart pattern, and UTC trading hour. Once a strategy hits the minimum sample size (default: 8 settled trades) and falls below the win-rate threshold (default: 38%), the bot automatically disables it (sets feature weight to 0, flags pruned patterns with a caution penalty, or blocks losing UTC hours) and logs the change.
- **Restore Control:** One-click sidebar button to re-enable pruned strategies at any time without wiping your historical win/loss data.
- **Global Economy & News Integration (v5):** Pulls live CryptoCompare news sentiment, macro shock alerts (Fed/FOMC/CPI/etc.), Yahoo Finance intraday moves (S&P 500, Nasdaq, DXY, 10Y Yield, Gold), and the Alternative.me Fear & Greed Index.
- **Full Adaptive Learning:** Online weight updates and historical stats are saved to `bot_learning_history.json`.

## Running Locally
1. `pip install -r requirements.txt`
2. `streamlit run app.py`
