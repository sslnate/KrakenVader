# KrakenVader — BTC 15-minute Kalshi bot

This is an upgrade of the supplied Coinbase/Kraken BTC signal dashboard. It preserves the original indicator dashboard and adaptive signal history while adding a conservative, opt-in Kalshi limit-order state machine.

## Configured trading rules

| Rule | Setting |
|---|---:|
| Maximum entry price | 40¢ per outcome contract |
| Take-profit | +8¢ from verified average entry fill |
| Protective stop | −5¢ from verified average entry fill |
| Size | 1 contract per market |
| Daily loss gate | $10 net realized gross P&L (fees excluded) |
| Minimum signal threshold | 70/100 heuristic confidence |
| Concurrent bot positions | 1 |
| Live trading default | OFF |

**UP** enters by bidding for YES at no more than 40¢. **DOWN** enters by asking/selling YES at 60¢ or higher, economically equivalent to acquiring NO for no more than 40¢. The bot uses the Kalshi V2 single-book bid/ask endpoint and fixed-point dollar prices. It separates the trade host for POST/DELETE from the read host for GET requests, following Kalshi's current endpoint routing guidance. Entry orders are GTC limit orders (not market orders), allowing an immediate match only at 40¢ or better and leaving any unfilled remainder resting. If any quantity fills, it cancels the unfilled remainder and uses the exchange's actual fill records to calculate the average price. A take-profit limit is then placed immediately. A stop/expiry/emergency exit uses a marketable IOC limit at the currently displayed executable quote.

## Important limits — read before enabling live trading

1. **A stop is not guaranteed.** The protective stop is monitored by this Streamlit app every refresh. It is not an exchange-hosted stop trigger. If the app sleeps, restarts, loses internet, gets rate-limited, or cannot authenticate, the stop is not evaluated during that interval. When triggered, an IOC limit may still receive no fill or a partial fill if liquidity is unavailable, the market is paused, or the quote moves. The bot retries on later refreshes, but a position can lose more than 5¢ and can lose its entire value at settlement.
2. **Keep the app running.** The order manager is refresh-driven. An open take-profit order rests at Kalshi, but stop-loss, emergency and expiry logic require the app to be awake and refreshing. Streamlit Cloud is not a dedicated always-on trading host and may sleep/restart.
3. **Persistent trading state is required.** Live trading is blocked unless `KRAKENVADER_DATABASE_URL` points to a durable PostgreSQL database. The bot stores entry attempts, order IDs, position journal, daily P&L and emergency-stop latch there. The original learning file `bot_learning_history.json` is still local and may reset on Streamlit Cloud redeploy/restart. Do not use ephemeral local disk as the trading journal.
4. **One account per bot.** The bot refuses to open a market where the Kalshi account already has a non-zero position and flags differences between its fill journal and Kalshi's net market position. Do not manually trade the same market while the bot is managing it.
5. **Ambiguous API timeouts fail closed.** A client order ID is persisted before an order is submitted. If a POST times out, the bot searches the order list by that client ID and does not blindly send another entry/exit. If Kalshi has not yet exposed the order, the status asks for reconciliation; check Kalshi's order page before resetting anything.
6. **Daily loss calculation is approximate.** The $10 gate uses gross realized trade P&L from verified exit fills and does not include exchange fees, funding, manual trades or unrealized losses. Fees can make the actual account loss exceed $10. The daily gate blocks new entries; it does not guarantee liquidation of an open trade.
7. **Market expiry.** The bot cancels an unfilled entry and tries to exit any open bot position during the final 45 seconds. This is best-effort, not a guarantee; never rely on the bot to protect a position through expiry.
8. **Signal score is heuristic.** 70/100 is not a statistically calibrated 70% win probability and does not establish an edge after fees/slippage.

## Setup on Streamlit Cloud

1. Upload the repository contents to the root of your GitHub repository. The Streamlit main file is `app.py`.
2. Create a durable PostgreSQL database (for example, on a managed Postgres provider). Keep its connection URL private. Use SSL (`sslmode=require`) and a dedicated database/user for this bot.
3. In Streamlit Cloud open **App → Settings → Secrets** and add:

```toml
KALSHI_API_KEY_ID = "YOUR_NEW_KALSHI_KEY_ID"
KALSHI_PRIVATE_KEY = """-----BEGIN PRIVATE KEY-----
YOUR_NEW_PRIVATE_KEY_CONTENT
-----END PRIVATE KEY-----"""
KALSHI_BASE_URL = "https://external-api.demo.kalshi.co/trade-api/v2"
KALSHI_READ_BASE_URL = "https://external-api-read.demo.kalshi.co/trade-api/v2"
KRAKENVADER_DATABASE_URL = "postgresql://USER:PASSWORD@HOST:5432/DATABASE?sslmode=require"
```

4. Use a newly created Kalshi **demo** API key first. A private key previously pasted into chat must be revoked and replaced. Do not commit credentials, `.env`, or `.streamlit/secrets.toml` to GitHub.
5. Deploy with live trading OFF. Confirm dashboard data, Postgres journal creation, Kalshi authentication, market ticker, order-book quotes, and that demo limit orders and cancellations behave as expected.
6. Only after extensive demo verification should you consider enabling live trading. The checkbox is deliberately OFF by default and resets OFF on reruns unless Streamlit preserves the widget state.

## Local Windows run

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Put secrets in `.streamlit/secrets.toml` locally (that file is gitignored).

## Tests

```powershell
pip install pytest
pytest -q
```

Tests cover UP/YES and DOWN/NO price-side mapping, the 40¢ entry cap, score gating, duplicate ticker gating, and weighted fill-price calculation. They do not simulate Kalshi's live matching engine or prove profitability.

## Security

Revoke any API key/private key that was pasted into a chat or committed to a repository. Create a new key, keep it in Streamlit Secrets only, and grant only the permissions needed for market reads, order placement/cancellation, fills and positions. Never share your private key with anyone.
