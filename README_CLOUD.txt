KRAKENVADER — READ-ONLY KALSHI SIGNAL DASHBOARD

This build has no live-trading feature, no order placement, no buy/sell execution, and no API-key/private-key settings.

Includes:
- BTC 15-minute public Kalshi market monitoring
- Coinbase/Kraken BTC market data
- Heuristic confidence score and direction
- Crowd quote check during final five minutes
- Ten-minute price displacement and volatility compression
- Candle-volume spike proxy alert (not verified whale trades)
- Flip-risk indicator and signal-only qualification
- Existing prediction lock, learning, and settlement dashboard

LIMITS
BTC only. No ETH/altcoin scan, verified trade-level whale feed, coordinated trader detection, order-book imbalance, funding rates, or liquidation feed are connected.

DEPLOYMENT
1. Upload all files inside this folder to your GitHub repository root.
2. Deploy on Streamlit Community Cloud with main file path: app.py.
3. Install dependencies from requirements.txt.

The app is read-only. A PASS means the signal met the display criteria; it does not place or authorize a trade.
