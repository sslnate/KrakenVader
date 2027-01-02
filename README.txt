KrakenVader — BTC 15-Minute Kalshi Signal Dashboard

READ-ONLY BUILD
This project contains no live-trading feature: no order placement, no buy/sell execution, no trading controls, and no Kalshi credentials or private-key configuration. It reads public market data and displays signals only.

FEATURES
- Coinbase and Kraken BTC spot candles and ticker data.
- Public Kalshi KXBTC15M market lookup.
- Existing technical indicators, reversal detection, prediction lock, settlement tracking, and adaptive learning.
- Advanced read-only assessment with a 0–100 heuristic confidence score and UP/DOWN/NO CLEAR EDGE direction.
- Crowd conviction check using available Kalshi YES quotes (60¢/40¢ thresholds, applied in the final five minutes).
- Ten-minute price displacement and final-five-minute volatility-compression checks.
- Candle-volume anomaly alert at 2x baseline.
- Flip-risk label and signal-only qualification at confidence >=80, low flip risk, and no volume-spike alert.

IMPORTANT LIMITATIONS
- This package currently scans BTC 15-minute markets only; it does not scan ETH or other assets.
- A candle-volume spike is only a proxy. The app does not verify individual large trades, trader identities, coordinated entries, order-book imbalance, liquidation data, or futures funding rates.
- Kalshi crowd direction is inferred from the available YES quote; missing or ambiguous quotes are reported as unavailable.
- Confidence is a heuristic score, not a calibrated probability or guarantee.
- Qualification is informational only and never submits an order.

RUN LOCALLY
1. Install Python 3.10+.
2. In this folder, run: pip install -r requirements.txt
3. Run: streamlit run app.py
4. Open the local URL shown by Streamlit.

CLOUD DEPLOYMENT
Upload the files in this folder to the root of your GitHub repository and deploy app.py with Streamlit Community Cloud.

LEARNING DATA
The app stores prediction history in bot_learning_history.json in its working directory. Some cloud hosts use ephemeral storage, so history may reset after a restart unless persistent storage is configured.
