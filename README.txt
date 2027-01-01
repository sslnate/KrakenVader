# KrakenVader — BTC 15-Minute Kalshi Signal Bot

## What's upgraded
- Coinbase and Kraken 1-minute candles, spot prices, technical indicators and exchange divergence.
- Kalshi KXBTC15M market selection with public order-book top-of-book quotes and depth when available.
- Signal lock, settlement tracking, historical win/loss display and adaptive feature weights.
- New position manager: executable mark, P/L per contract, hard stop, first profit target, final target, opposing-reversal warning, and close-before-expiry rule.
- Bright, responsive Streamlit dashboard suitable for desktop and mobile browsers.

## Important limitations
- Signal confidence is a heuristic indicator-strength score, NOT a calibrated probability of winning.
- Public order-book top-level size is not open interest and is not full-market liquidity. The app displays open interest/volume only if those fields are returned by the market endpoint.
- The profit-taking advisor is advisory only. It does not automatically sell at profit targets or the time exit. The existing hard-stop routine may submit an IOC exit while the dashboard is running.
- A dashboard refresh loop is not a guaranteed stop. Network outages, stale quotes, partial fills, API errors, or thin liquidity can delay/prevent an exit.
- The existing live-entry / stop execution code is retained from the supplied project, but must be tested in Kalshi demo before any real-money use. Keep live trading OFF until the complete order lifecycle, fill accounting, and exits have been independently verified.
- This bot does not promise maximum earnings. Fast BTC markets can gap through stops and lose the full amount at risk.

## GitHub / Streamlit Cloud deployment
1. Upload the files in this folder to the root of your GitHub repository.
2. In Streamlit Community Cloud, deploy the repository with `app.py` as the main file.
3. Leave ENABLE LIVE TRADING unchecked. Confirm the dashboard updates and the Kalshi market/order book appears.
4. For authenticated trading tests, use Kalshi demo credentials and the demo API base URL first.
5. Only add production credentials after demo testing and only if you understand the risk.

## Local run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Secrets
Add credentials through Streamlit Cloud -> App -> Settings -> Secrets. Do not put secrets in GitHub.

```toml
KALSHI_API_KEY_ID = "YOUR_NEW_KEY_ID"
KALSHI_PRIVATE_KEY = """-----BEGIN PRIVATE KEY-----
YOUR_NEW_PRIVATE_KEY
-----END PRIVATE KEY-----"""
KALSHI_BASE_URL = "https://external-api.demo.kalshi.co/trade-api/v2"
```

For production, set KALSHI_BASE_URL to the production API only after demo verification. `.streamlit/secrets.toml` is ignored by Git.

## Exit-plan defaults
- Hard stop: 15¢ adverse move per contract.
- First target: +15¢; consider trimming and protecting the remainder.
- Final target: +25¢; consider closing the remainder.
- Time exit: close/reevaluate with 2 minutes remaining.

These are configurable starting rules, not optimized or guaranteed levels. Fees, spread, fill prices and market liquidity change realized P/L.

## Security
A Kalshi private key was previously pasted into a chat. Revoke that key in Kalshi, create a replacement, and never commit it to GitHub or include it in source files. Use Streamlit Secrets instead.
