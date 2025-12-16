import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from dataclasses import dataclass

# ================= PARAMETERS =================
@dataclass
class SimParams:
    ticker: str = "SPY"
    start: str = "2020-01-01"
    spread_bps: float = 10.0
    trade_size: int = 1
    quote_every: int = 1
    hold_days: int = 1
    direction: str = "both"  # both / buy / sell


# ================= DATA =================
def download_prices(ticker: str, start: str) -> pd.DataFrame:
    df = yf.download(ticker, start=start, progress=False)
    if df.empty:
        raise ValueError("No data downloaded. Check ticker or internet connection.")

    df = df[["Close"]].rename(columns={"Close": "close"})
    df = df.dropna()
    df.index = pd.to_datetime(df.index)
    return df


# ================= SIMULATION =================
def simulate_market_maker(df: pd.DataFrame, p: SimParams) -> pd.DataFrame:
    df = df.copy()
    df["future_price"] = df["close"].shift(-p.hold_days)
    df.dropna(inplace=True)

    mids = df["close"].to_numpy().ravel()
    futures = df["future_price"].to_numpy().ravel()
    dates = df.index.to_numpy()

    records = []

    for i in range(0, len(df), p.quote_every):
        mid = mids[i]
        future = futures[i]
        date = dates[i]

        spread = mid * (p.spread_bps / 10_000.0)
        bid = mid - spread / 2
        ask = mid + spread / 2

        side = "NONE"
        exec_price = np.nan
        pnl = 0.0

        if future >= ask and p.direction in ["both", "sell"]:
            side = "SELL"
            exec_price = ask
            pnl = (ask - future) * p.trade_size

        elif future <= bid and p.direction in ["both", "buy"]:
            side = "BUY"
            exec_price = bid
            pnl = (future - bid) * p.trade_size

        records.append(
            [date, mid, bid, ask, side, exec_price, future, pnl]
        )

    out = pd.DataFrame(
        records,
        columns=[
            "date", "mid_price", "bid", "ask",
            "side", "exec_price", "future_price", "pnl"
        ],
    ).set_index("date")

    out["cum_pnl"] = out["pnl"].cumsum()
    return out


# ================= STREAMLIT APP =================
st.set_page_config(layout="wide")
st.title("Bid–Ask Quoting and Market Making Using Historical Data")

st.markdown("""
### What this model does

Financial markets operate through **bid–ask quotes**, not single prices.  
Anyone providing liquidity must decide **where to quote** and **how long to remain exposed**.

This model evaluates the **economic outcome of quoting a bid–ask spread**
around observed market prices using real historical data.

For each quote:
- A bid and ask are placed around the market price  
- The quote remains active for a fixed holding period  
- If the market price moves through the quote, a trade occurs  
- Realized profit or loss is computed from the execution price and subsequent price movement  

The objective is to build intuition for how **spread size, quoting frequency,
holding period, and trade size** affect realized P&L — not to predict prices
or optimize trading strategies.
""")

# ================= SIDEBAR =================
st.sidebar.header("Quoting Decisions")

ticker = st.sidebar.text_input("Ticker", "SPY")
start = st.sidebar.text_input("Start date (YYYY-MM-DD)", "2020-01-01")

spread_bps = st.sidebar.slider(
    "Bid–Ask Spread (basis points)", 1.0, 50.0, 10.0, step=1.0
)

trade_size = st.sidebar.slider(
    "Trade Size (shares)", 1, 100, 10, step=1
)

quote_every = st.sidebar.slider(
    "Quote Frequency (days)", 1, 10, 1
)

hold_days = st.sidebar.slider(
    "Holding Period (days)", 1, 10, 1
)

direction = st.sidebar.radio(
    "Quoting Mode",
    ["both", "buy", "sell"]
)

run = st.sidebar.button("Quote Market & Evaluate P&L")

# ================= RUN =================
if run:
    params = SimParams(
        ticker=ticker,
        start=start,
        spread_bps=spread_bps,
        trade_size=trade_size,
        quote_every=quote_every,
        hold_days=hold_days,
        direction=direction,
    )

    with st.spinner("Evaluating quoted prices..."):
        prices = download_prices(ticker, start)
        trades = simulate_market_maker(prices, params)

    # ================= METRICS =================
    st.subheader("Summary Performance Metrics")
    st.write("These metrics summarize overall activity and profitability across the selected period.")

    num_trades = (trades["side"] != "NONE").sum()

    c1, c2, c3 = st.columns(3)
    c1.metric("Trades Executed", int(num_trades))
    c2.metric("Total P&L", f"{trades['pnl'].sum():.2f}")
    c3.metric(
        "Avg P&L / Trade",
        f"{trades.loc[trades['side']!='NONE','pnl'].mean():.4f}"
        if num_trades > 0 else "0.0000"
    )

    # ================= CUMULATIVE PNL =================
    st.subheader("Cumulative Profit and Loss")

    st.write("""
This chart shows the **cumulative profit and loss over time** from all executed trades.

An upward-sloping curve indicates that spread capture dominates adverse price movements,
while drawdowns highlight periods where price moves through the quoted spread
more aggressively than anticipated.

This view helps assess the **long-run sustainability** of a quoting approach.
""")

    fig1 = plt.figure(figsize=(10, 4))
    plt.plot(trades.index, trades["cum_pnl"], label="Cumulative P&L")
    plt.axhline(0, linestyle="--")
    plt.legend()
    st.pyplot(fig1)

    # ================= TRADE-LEVEL PNL =================
    st.subheader("Trade-Level Profit and Loss")

    st.write("""
This chart displays **profit or loss for each quoted period**.

Each bar represents the realized P&L from a single quote, reflecting the interaction
between the quoted spread and subsequent price movement.

Large negative bars correspond to adverse price moves that overwhelm spread capture,
highlighting the **risk inherent in liquidity provision**.
""")

    fig2 = plt.figure(figsize=(10, 4))
    plt.bar(trades.index, trades["pnl"], label="Trade P&L")
    plt.axhline(0, linestyle="--")
    plt.legend()
    st.pyplot(fig2)

    # ================= TRADE LOG =================
    st.subheader("Trade Log (Most Recent Observations)")

    st.write("""
This table provides a **transaction-level view** of recent quotes, executions,
and realized outcomes, showing how individual quoting decisions translate into P&L.
""")

    st.dataframe(trades.tail(30))

else:
    st.info("Adjust the quoting decisions on the left and click **Quote Market & Evaluate P&L**.")
