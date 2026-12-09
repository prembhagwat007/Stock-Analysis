"""SE - Stock Engine: a Streamlit app to track your stock purchases and their P&L."""

import io
import math
import re
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import requests
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="SE", page_icon="📈", layout="wide")

COLUMNS = ["Name", "Amount", "Buy Price", "Buy Date"]

# Dropdown options: Yahoo Finance symbol -> company name. Edit freely.
STOCKS = {
    # NSE (Nifty 50)
    "ADANIENT.NS": "Adani Enterprises", "ADANIPORTS.NS": "Adani Ports",
    "APOLLOHOSP.NS": "Apollo Hospitals", "ASIANPAINT.NS": "Asian Paints",
    "AXISBANK.NS": "Axis Bank", "BAJAJ-AUTO.NS": "Bajaj Auto",
    "BAJFINANCE.NS": "Bajaj Finance", "BAJAJFINSV.NS": "Bajaj Finserv",
    "BEL.NS": "Bharat Electronics", "BHARTIARTL.NS": "Bharti Airtel",
    "CIPLA.NS": "Cipla", "COALINDIA.NS": "Coal India",
    "DRREDDY.NS": "Dr. Reddy's Labs", "EICHERMOT.NS": "Eicher Motors",
    "ETERNAL.NS": "Eternal (Zomato)", "GRASIM.NS": "Grasim Industries",
    "HCLTECH.NS": "HCL Technologies", "HDFCBANK.NS": "HDFC Bank",
    "HDFCLIFE.NS": "HDFC Life", "HEROMOTOCO.NS": "Hero MotoCorp",
    "HINDALCO.NS": "Hindalco", "HINDUNILVR.NS": "Hindustan Unilever",
    "ICICIBANK.NS": "ICICI Bank", "INDUSINDBK.NS": "IndusInd Bank",
    "INFY.NS": "Infosys", "ITC.NS": "ITC", "JIOFIN.NS": "Jio Financial",
    "JSWSTEEL.NS": "JSW Steel", "KOTAKBANK.NS": "Kotak Mahindra Bank",
    "LT.NS": "Larsen & Toubro", "M&M.NS": "Mahindra & Mahindra",
    "MARUTI.NS": "Maruti Suzuki", "NESTLEIND.NS": "Nestle India",
    "NTPC.NS": "NTPC", "ONGC.NS": "ONGC", "POWERGRID.NS": "Power Grid",
    "RELIANCE.NS": "Reliance Industries", "SBILIFE.NS": "SBI Life",
    "SBIN.NS": "State Bank of India", "SHRIRAMFIN.NS": "Shriram Finance",
    "SUNPHARMA.NS": "Sun Pharma", "TATACONSUM.NS": "Tata Consumer",
    "TATAMOTORS.NS": "Tata Motors", "TATASTEEL.NS": "Tata Steel",
    "TCS.NS": "Tata Consultancy Services", "TECHM.NS": "Tech Mahindra",
    "TITAN.NS": "Titan Company", "TRENT.NS": "Trent",
    "ULTRACEMCO.NS": "UltraTech Cement", "WIPRO.NS": "Wipro",
    # US
    "AAPL": "Apple", "MSFT": "Microsoft", "GOOGL": "Alphabet", "AMZN": "Amazon",
    "NVDA": "NVIDIA", "META": "Meta Platforms", "TSLA": "Tesla",
    "NFLX": "Netflix", "AMD": "AMD", "JPM": "JPMorgan Chase",
}
NSE_EQUITY_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
NSE_ETF_URL = "https://nsearchives.nseindia.com/content/equities/eq_etfseclist.csv"
NSE_HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "text/csv,*/*"}

# Built-in fallback for commodity / international funds (symbol -> (name, category)).
FUNDS = {
    "GOLDBEES.NS": ("Nippon India ETF Gold BeES", "Commodity fund"),
    "GOLDCASE.NS": ("Zerodha Gold ETF", "Commodity fund"),
    "GOLD1.NS": ("Gold ETF", "Commodity fund"),
    "SILVERBEES.NS": ("Nippon India ETF Silver BeES", "Commodity fund"),
    "MON100.NS": ("Motilal Oswal Nasdaq 100 ETF", "International fund"),
    "MAFANG.NS": ("Mirae Asset NYSE FANG+ ETF", "International fund"),
    "MASPTOP50.NS": ("Mirae Asset S&P 500 Top 50 ETF", "International fund"),
    "HNGSNGBEES.NS": ("Nippon India ETF Hang Seng BeES", "International fund"),
    "MAHKTECH.NS": ("Mirae Asset Hang Seng TECH ETF", "International fund"),
}
COMMODITY_WORDS = ["gold", "silver", "commodity"]
INTL_WORDS = [
    "nasdaq", "s&p 500", "fang", "hang seng", "nyse", "overseas", "international",
    "global", "china", "world", "msci", "taiwan", "japan", "europe", "u.s.",
]


def _get_csv(url: str) -> pd.DataFrame:
    resp = requests.get(url, headers=NSE_HEADERS, timeout=20)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _fund_category(text: str) -> str:
    t = text.lower()
    if any(w in t for w in COMMODITY_WORDS):
        return "Commodity fund"
    if any(w in t for w in INTL_WORDS):
        return "International fund"
    return "ETF"


@st.cache_data(ttl=24 * 3600, show_spinner="Loading NSE stocks and funds…")
def load_all_stocks():
    """Return ({symbol: label}, note): all NSE equities plus ETFs/funds
    (commodity, international, ...). Falls back to built-in lists offline."""
    stocks, n_eq, n_etf = {}, 0, 0
    try:
        df = _get_csv(NSE_EQUITY_URL)
        df = df[df["SERIES"].str.strip().isin(["EQ", "BE", "BZ", "SM", "ST"])]
        for s, n in zip(df["SYMBOL"], df["NAME OF COMPANY"]):
            stocks[f"{s.strip()}.NS"] = n.strip()
        n_eq = len(stocks)
    except Exception:
        stocks.update(STOCKS)
    try:
        df = _get_csv(NSE_ETF_URL)
        cols = {c.lower().replace(" ", "").replace("_", ""): c for c in df.columns}
        sym_col = next(c for k, c in cols.items() if "symbol" in k)
        name_col = next((c for k, c in cols.items() if "securityname" in k or k == "name"), None)
        for _, r in df.iterrows():
            sym = str(r[sym_col]).strip()
            text = " ".join(str(v) for v in r.values)
            name = str(r[name_col]).strip() if name_col else sym
            stocks[f"{sym}.NS"] = f"{name} ({_fund_category(text)})"
            n_etf += 1
    except Exception:
        pass
    for sym, (name, cat) in FUNDS.items():  # make sure the well-known ones exist
        stocks.setdefault(sym, f"{name} ({cat})")
    if n_eq and n_etf:
        note = f"{n_eq} stocks and {n_etf} ETFs/funds loaded from NSE."
    else:
        note = "Could not fully reach NSE; showing a limited built-in list."
    return stocks, note


ALL_STOCKS, STOCK_NOTE = load_all_stocks()
STOCK_OPTIONS = [f"{s} - {n}" for s, n in sorted(ALL_STOCKS.items())]

if "portfolio" not in st.session_state:
    st.session_state.portfolio = pd.DataFrame(columns=COLUMNS)
if "editor_ver" not in st.session_state:
    st.session_state.editor_ver = 0


# ----------------------------------------------------------------- helpers
@st.cache_resource
def _stamps() -> dict:
    """When each dataset was last downloaded (survives reruns)."""
    return {}


def get_stamp(*key):
    return _stamps().get(key)


def asof_line(last_date, stamp=None, first_date=None) -> str:
    ld = pd.Timestamp(last_date)
    if first_date is not None and pd.Timestamp(first_date).date() != ld.date():
        txt = f"🕒 Latest data considered: daily candles dated **{pd.Timestamp(first_date):%d %b %Y}** to **{ld:%d %b %Y}**"
    else:
        txt = f"🕒 Latest data considered: daily candle of **{ld:%a %d %b %Y}**"
    if stamp:
        txt += f" · downloaded {stamp:%d %b %Y, %H:%M}"
    return txt


@st.cache_data(ttl=900, show_spinner=False)
def fetch_history(symbol: str, start: date, end: date) -> pd.DataFrame:
    """Daily history from yfinance (end is exclusive, so add one day)."""
    df = yf.Ticker(symbol).history(
        start=start, end=end + timedelta(days=1), auto_adjust=False
    )
    if df.empty:
        return df
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


@st.cache_data(ttl=300, show_spinner=False)
def fetch_latest(symbol: str):
    """Latest available close and its date (last trading session with data)."""
    df = yf.Ticker(symbol).history(period="10d", auto_adjust=False).dropna(subset=["Close"])
    _stamps()[("latest", symbol)] = datetime.now()
    if df.empty:
        return None, None
    return float(df["Close"].iloc[-1]), df.index[-1].date()


def clean_upload(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    df = df[COLUMNS].copy()
    df["Name"] = df["Name"].astype(str).str.strip().str.upper()
    df["Amount"] = pd.to_numeric(df["Amount"], errors="raise")
    df["Buy Price"] = pd.to_numeric(df["Buy Price"], errors="raise")
    df["Buy Date"] = pd.to_datetime(df["Buy Date"], errors="raise").dt.date
    return df.reset_index(drop=True)


def clean_edited(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise the list: drop incomplete / invalid rows, fix types."""
    df = df.copy()
    df["Name"] = df["Name"].astype("string").str.strip().str.upper()
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    df["Buy Price"] = pd.to_numeric(df["Buy Price"], errors="coerce")
    df["Buy Date"] = pd.to_datetime(df["Buy Date"], errors="coerce")
    df = df.dropna(subset=COLUMNS)
    df = df[(df["Name"] != "") & (df["Amount"] > 0) & (df["Buy Price"] > 0)]
    df["Name"] = df["Name"].astype(str)
    df["Buy Date"] = df["Buy Date"].dt.date
    return df.reset_index(drop=True)


def current_pf() -> pd.DataFrame:
    """The list including any edits made in the table."""
    ed = st.session_state.get("edited_pf")
    return (ed if ed is not None else st.session_state.portfolio).copy()


def set_portfolio(df: pd.DataFrame):
    """Replace the list from code (add / upload / clear) and reset the editor."""
    df = clean_edited(df)
    st.session_state.portfolio = df
    st.session_state.edited_pf = df.copy()
    st.session_state.editor_ver += 1


# ----------------------------------------------------------------- navigation
today = date.today()
NAV = ["💼 My Portfolio", "🎯 Stock Trading Decision Engine", "📡 Daily Swing Scanner"]
with st.sidebar:
    st.title("📈 SE")
    st.caption("Track, analyse and scan stocks.")
    page = st.radio("Go to", NAV, key="nav", label_visibility="collapsed")
# True on the first run after the user switches to a page (used to re-sync tables)
ARRIVED = st.session_state.get("_last_page") != page
st.session_state["_last_page"] = page


def pnum(box, label, key, default, **kw):
    """number_input whose value survives switching pages."""
    val = box.number_input(label, value=st.session_state.get(key, default), key=f"w_{key}", **kw)
    st.session_state[key] = val
    return val


def psel(label, options, key, default=None, **kw):
    """selectbox whose choice survives switching pages."""
    stored = st.session_state.get(key, default)
    idx = options.index(stored) if stored in options else None
    val = st.selectbox(label, options, index=idx, key=f"w_{key}", **kw)
    st.session_state[key] = val
    return val


def show_timeframe(rows, expanded=True):
    with st.expander("🕒 Time frame of the data used in these calculations", expanded=expanded):
        df = pd.DataFrame(rows, columns=["Data / indicator", "Time frame", "Used for"])
        st.table(df.set_index("Data / indicator"))


# ----------------------------------------------------------------- my portfolio
def render_add_and_load():
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 1. Add a stock")
        with st.form("add_stock", clear_on_submit=True):
            selected = st.selectbox(
                "Stock (click and type to search)", STOCK_OPTIONS, index=None,
                placeholder="Select a stock",
            )
            st.caption(STOCK_NOTE)
            f1, f2_, f3 = st.columns(3)
            amount = f1.number_input("Amount (quantity)", min_value=1.0, value=1.0, step=1.0)
            buy_price = f2_.number_input("Buy price (per share)", min_value=0.01, value=100.0, step=0.5)
            buy_date = f3.date_input("Buy date", value=date.today(), max_value=date.today())
            submitted = st.form_submit_button("➕ Add to list", width="stretch")
        if submitted:
            if selected is None:
                st.error("Select a stock.")
            else:
                symbol_in = selected.split(" - ")[0]
                row = pd.DataFrame([[symbol_in, amount, buy_price, buy_date]], columns=COLUMNS)
                set_portfolio(pd.concat([current_pf(), row], ignore_index=True))
                st.success(f"Added {symbol_in}")
    with c2:
        st.markdown("#### 2. Load saved list")
        uploaded = st.file_uploader("Upload a previously saved CSV", type="csv", key="pf_upload")
        st.caption("Columns: Name, Amount, Buy Price, Buy Date")
        if uploaded is not None and st.button("📂 Load uploaded list", width="stretch"):
            try:
                loaded = clean_upload(pd.read_csv(uploaded))
                set_portfolio(
                    pd.concat([current_pf(), loaded], ignore_index=True).drop_duplicates(ignore_index=True)
                )
                st.success(f"Loaded {len(loaded)} stock(s).")
            except Exception as e:
                st.error(f"Could not read file: {e}")


def render_stock_list() -> pd.DataFrame:
    """Editable, hideable list. Returns the cleaned list."""
    if ARRIVED and st.session_state.get("edited_pf") is not None:
        set_portfolio(st.session_state.edited_pf)  # keep edits made before leaving the page
    pf = pd.DataFrame(columns=COLUMNS)
    if st.session_state.portfolio.empty:
        st.info("No stocks yet. Add one above or load a saved list.")
        return pf
    with st.expander("📋 Your stock list (click to hide / show)", expanded=True):
        view = st.session_state.portfolio.copy()
        view["Name"] = view["Name"].astype(str)
        view["Amount"] = view["Amount"].astype(float)
        view["Buy Price"] = view["Buy Price"].astype(float)
        view["Buy Date"] = pd.to_datetime(view["Buy Date"])
        edited = st.data_editor(
            view,
            num_rows="dynamic",
            hide_index=True,
            width="stretch",
            key=f"editor_{st.session_state.editor_ver}",
            column_config={
                "Name": st.column_config.TextColumn("Name", required=True),
                "Amount": st.column_config.NumberColumn("Amount", min_value=0.0, required=True),
                "Buy Price": st.column_config.NumberColumn("Buy Price", min_value=0.0, format="%.2f", required=True),
                "Buy Date": st.column_config.DateColumn("Buy Date", max_value=date.today(), format="YYYY-MM-DD", required=True),
            },
        )
        pf = clean_edited(edited)
        st.session_state.edited_pf = pf
        st.caption(
            "Double-click a cell to edit. Select a row and press Delete to remove it, "
            "or use the blank bottom row to add one."
        )
        c1, c2, _ = st.columns([1, 1, 4])
        c1.download_button("💾 Download list", pf.to_csv(index=False).encode(),
                           file_name="se_portfolio.csv", mime="text/csv")
        if c2.button("🗑️ Clear list"):
            set_portfolio(pd.DataFrame(columns=COLUMNS))
            st.rerun()
    if pf.empty:
        st.info("The list has no complete rows. Fill in all four columns of a row.")
    return pf


def render_my_portfolio():
    st.header("💼 My Portfolio")
    with st.expander("➕ Add stocks / load a saved list", expanded=True):
        render_add_and_load()
    pf = render_stock_list()
    if pf.empty:
        return
    st.divider()
    render_stock(pf)
    st.divider()
    render_portfolio(pf)




def pnl_banner(label: str, pnl: float, pnl_pct: float):
    if pnl > 0:
        st.success(f"📈 {label}: profit of {pnl:,.2f} ({pnl_pct:+.2f}%)")
    elif pnl < 0:
        st.error(f"📉 {label}: loss of {abs(pnl):,.2f} ({pnl_pct:+.2f}%)")
    else:
        st.info(f"{label}: break-even.")


# ----------------------------------------------------------------- analyse
def render_stock(pf):
    st.subheader("Analyse a stock")
    labels = [
        f"{n} | {float(a):g} @ {float(p):g} | {d}"
        for n, a, p, d in zip(pf["Name"], pf["Amount"], pf["Buy Price"], pf["Buy Date"])
    ]
    choice = st.selectbox(
        "Select a stock from your list", range(len(pf)), format_func=lambda i: labels[i]
    )
    row = pf.iloc[choice]

    symbol = row["Name"]
    qty = float(row["Amount"])
    buy = float(row["Buy Price"])
    bdate = pd.to_datetime(row["Buy Date"]).date()
    start = bdate - timedelta(days=90)  # ~3 months before purchase

    with st.spinner(f"Fetching {symbol} data…"):
        hist = fetch_history(symbol, start, today)
        last_close, last_date = fetch_latest(symbol)

    if hist.empty or last_close is None:
        st.error(
            f"No data found for '{symbol}'. Use the Yahoo Finance symbol "
            "(NSE: RELIANCE.NS, BSE: RELIANCE.BO, US: AAPL)."
        )
        return

    invested = buy * qty
    current = last_close * qty
    pnl = current - invested
    pnl_pct = pnl / invested * 100

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Invested", f"{invested:,.2f}")
    m2.metric("Current value", f"{current:,.2f}")
    m3.metric("Profit / Loss", f"{pnl:,.2f}", f"{pnl_pct:+.2f}%")
    m4.metric("Latest available price", f"{last_close:,.2f}", f"{last_close - buy:+.2f} vs buy")
    st.caption(asof_line(last_date, get_stamp("latest", symbol)))
    pnl_banner(symbol, pnl, pnl_pct)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=hist.index, y=hist["Close"], mode="lines", name="Close", line=dict(width=2))
    )
    fig.add_hline(
        y=buy,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Buy price {buy:,.2f}",
        annotation_position="top left",
    )
    fig.add_vline(x=pd.Timestamp(bdate), line_dash="dot", line_color="gray")
    fig.add_annotation(
        x=pd.Timestamp(bdate), y=1, yref="paper", text="Buy date", showarrow=False, yanchor="bottom"
    )
    fig.update_layout(
        title=f"{symbol}: close price ({start} to {last_date})",
        xaxis_title="Date",
        yaxis_title="Close",
        hovermode="x unified",
        height=520,
    )
    st.plotly_chart(fig, width="stretch")

    with st.expander("Show raw data"):
        st.dataframe(hist[["Open", "High", "Low", "Close", "Volume"]], width="stretch")


# ----------------------------------------------------------------- portfolio
def render_portfolio(pf):
    st.subheader("Portfolio (all stocks in your list)")
    df = pf.copy()
    df["Buy Date"] = pd.to_datetime(df["Buy Date"])
    df["Amount"] = df["Amount"].astype(float)
    df["Buy Price"] = df["Buy Price"].astype(float)
    first = df["Buy Date"].min().date()

    closes, latest, failed = {}, {}, []
    with st.spinner("Fetching prices for all stocks…"):
        for sym in df["Name"].unique():
            h = fetch_history(sym, first, today)
            price, pdate = fetch_latest(sym)
            if h.empty or price is None:
                failed.append(sym)
                continue
            closes[sym] = h["Close"]
            latest[sym] = (price, pdate)

    if failed:
        st.warning(f"No data for: {', '.join(failed)}. Excluded from the totals.")
    df = df[df["Name"].isin(latest)].reset_index(drop=True)
    if df.empty:
        st.error("No price data available for any stock in the list.")
        return

    # Holdings table
    df["Invested"] = df["Amount"] * df["Buy Price"]
    df["Latest Price"] = df["Name"].map(lambda s: latest[s][0])
    df["Price Date"] = df["Name"].map(lambda s: latest[s][1])
    df["Current Value"] = df["Amount"] * df["Latest Price"]
    df["P&L"] = df["Current Value"] - df["Invested"]
    df["P&L %"] = df["P&L"] / df["Invested"] * 100

    total_inv = df["Invested"].sum()
    total_cur = df["Current Value"].sum()
    total_pnl = total_cur - total_inv
    total_pct = total_pnl / total_inv * 100

    m1, m2, m3 = st.columns(3)
    m1.metric("Total invested", f"{total_inv:,.2f}")
    m2.metric("Current amount", f"{total_cur:,.2f}")
    m3.metric("Overall profit / loss", f"{total_pnl:,.2f}", f"{total_pct:+.2f}%")
    pnl_banner("Portfolio", total_pnl, total_pct)
    stamps = [get_stamp("latest", x) for x in latest if get_stamp("latest", x)]
    st.caption(asof_line(df["Price Date"].max(), min(stamps) if stamps else None, first_date=df["Price Date"].min()))

    show = df.copy()
    show["Buy Date"] = show["Buy Date"].dt.date
    st.dataframe(
        show,
        width="stretch",
        hide_index=True,
        column_config={
            "Invested": st.column_config.NumberColumn(format="%.2f"),
            "Latest Price": st.column_config.NumberColumn(format="%.2f"),
            "Current Value": st.column_config.NumberColumn(format="%.2f"),
            "P&L": st.column_config.NumberColumn(format="%.2f"),
            "P&L %": st.column_config.NumberColumn(format="%.2f%%"),
        },
    )

    # Portfolio value over time
    close_df = pd.DataFrame(closes).sort_index().ffill()
    idx = close_df.index
    value = pd.Series(0.0, index=idx)
    invested_line = pd.Series(0.0, index=idx)
    for r in df.itertuples(index=False):
        held = idx >= r[3]  # Buy Date
        value += (close_df[r[0]] * r[1]).where(held, 0).fillna(0)
        invested_line += pd.Series(np.where(held, r[1] * r[2], 0.0), index=idx)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=idx, y=value, mode="lines", name="Portfolio value", line=dict(width=2)))
    fig.add_trace(
        go.Scatter(
            x=idx, y=invested_line, mode="lines", name="Invested",
            line=dict(width=2, dash="dash", color="red", shape="hv"),
        )
    )

    xs, ys, texts, hovers = [], [], [], []
    for r in df.itertuples(index=False):
        pos = min(idx.searchsorted(r[3]), len(idx) - 1)
        xs.append(idx[pos])
        ys.append(value.iloc[pos])
        texts.append(r[0].replace(".NS", "").replace(".BO", ""))
        hovers.append(f"<b>{r[0]}</b><br>Bought {r[1]:g} @ {r[2]:,.2f}<br>on {r[3].date()}")
    fig.add_trace(
        go.Scatter(
            x=xs, y=ys, mode="markers+text", name="Buy points",
            text=texts, textposition="top center", hovertext=hovers, hoverinfo="text",
            marker=dict(size=12, color="orange", line=dict(width=2, color="black")),
        )
    )
    fig.update_layout(
        title="Portfolio value vs invested (dots = stock buy dates)",
        xaxis_title="Date", yaxis_title="Amount", hovermode="x unified", height=560,
    )
    st.plotly_chart(fig, width="stretch")


# ----------------------------------------------------------------- decision engine
NEGATIVE_NEWS = re.compile(
    r"\b(fraud|probe|investigation|default|downgrade[sd]?|resign(s|ation|ed)?|penalty|penalised|"
    r"lawsuit|sues|bankruptcy|insolvency|raids?|scam|plunges?|slumps?|crash(es)?|recall|delisting|"
    r"layoffs?|show-cause|net loss|profit warning)\b",
    re.I,
)
GREEN, RED, AMBER, BLUE = "🟢", "🔴", "🟡", "🔵"


@st.cache_data(ttl=900, show_spinner=False)
def fetch_ohlc(symbol: str, period: str = "1y") -> pd.DataFrame:
    """Daily OHLCV (+ Adj Close) for the last `period`."""
    df = yf.Ticker(symbol).history(period=period, auto_adjust=False)
    _stamps()[("ohlc", symbol, period)] = datetime.now()
    if df.empty:
        return df
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.dropna(subset=["Close"])
    if "Adj Close" not in df.columns:
        df["Adj Close"] = df["Close"]
    return df


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_news_titles(symbol: str):
    """Recent headlines from Yahoo (None if the feed could not be read)."""
    try:
        items = yf.Ticker(symbol).news or []
    except Exception:
        return None
    titles = []
    for it in items:
        t = it.get("title") or (it.get("content") or {}).get("title")
        if t:
            titles.append(t)
    return titles


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["Close"].shift()
    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def swing_points(df: pd.DataFrame, w: int = 5):
    """Confirmed swing highs / lows: extreme of the surrounding 2*w+1 bars."""
    H, L = df["High"].values, df["Low"].values
    highs, lows = [], []
    for i in range(w, len(df) - w):
        if H[i] == H[i - w : i + w + 1].max() and (not highs or highs[-1][1] != H[i]):
            highs.append((df.index[i], float(H[i])))
        if L[i] == L[i - w : i + w + 1].min() and (not lows or lows[-1][1] != L[i]):
            lows.append((df.index[i], float(L[i])))
    return highs, lows


def f2(x) -> str:
    return f"{x:,.2f}"


def render_decision_engine():
    st.subheader("🎯 Stock trading decision engine (swing trading)")
    choice = psel(
        "Select a stock / fund (click and type to search)", STOCK_OPTIONS, "en_symbol",
        placeholder="Select from all equities, commodity and international funds",
    )
    with st.expander("⚙️ Strategy settings"):
        s1, s2, s3 = st.columns(3)
        capital = pnum(s1, "Trading capital", "en_cap", 100000.0, min_value=1000.0, step=10000.0)
        risk_pct = pnum(s2, "Risk per trade (% of capital)", "en_risk", 1.0, min_value=0.1, max_value=10.0, step=0.1)
        max_pos_pct = pnum(s3, "Max position size (% of capital)", "en_maxpos", 25.0, min_value=1.0, max_value=100.0, step=1.0)
        s4, s5 = st.columns(2)
        atr_mult = pnum(s4, "Stop-loss = entry − ATR ×", "en_atr", 1.5, min_value=0.5, max_value=5.0, step=0.25)
        min_value = pnum(
            s5, "Liquidity: min avg daily traded value (20d)", "en_minv", 10_000_000.0,
            min_value=0.0, step=1_000_000.0,
            help="Default 1 crore (10,000,000). Lower it for thinly traded ETFs.",
        )
    if choice is None:
        st.info("Select a stock above to run the analysis.")
        return

    symbol = choice.split(" - ")[0]
    with st.spinner(f"Fetching 1 year of data for {symbol}…"):
        df = fetch_ohlc(symbol, "1y")
        nifty = fetch_ohlc("^NSEI", "1y")
        titles = fetch_news_titles(symbol)

    if df.empty:
        st.error(f"No price data found for {symbol}.")
        return
    if len(df) < 120:
        st.warning(
            f"Only {len(df)} trading days available (6 months ≈ 120 needed). "
            "Indicators may be unreliable."
        )
    if len(df) < 60:
        st.error("Not enough history (need at least 60 trading days) to calculate the indicators.")
        return

    # ---------------- A. historical data
    df = df.copy()
    df["Value Traded"] = df["Close"] * df["Volume"]
    st.markdown("### A. Historical price data")
    st.caption(
        f"{len(df)} trading days: {df.index[0].date()} to {df.index[-1].date()}. "
        "Value Traded = Close × Volume (approximation)."
    )
    st.caption(asof_line(df.index[-1], get_stamp("ohlc", symbol, "1y")))
    cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Value Traded"]
    with st.expander("Show historical data"):
        show = df[cols].copy()
        show.index = show.index.date
        show.index.name = "Date"
        st.dataframe(show.sort_index(ascending=False), width="stretch")
        st.download_button(
            "💾 Download data", show.to_csv().encode(), f"{symbol}_history.csv", "text/csv"
        )

    nf = (f"{nifty.index[0].date()} to {nifty.index[-1].date()} ({len(nifty)} days)"
          if not nifty.empty else "not available")
    show_timeframe([
        ("Price & volume history", f"Daily (1D) candles, last 1 year: {df.index[0].date()} to {df.index[-1].date()} ({len(df)} trading days)", "Every indicator, the chart, support / resistance"),
        ("Latest candle", f"{df.index[-1].date()} (compared with the previous session {df.index[-2].date()})", "Entry price and bullish-candle confirmation"),
        ("EMA 20 / EMA 50", "Exponential averages of the last 20 / 50 daily closes, calculated over the full 1-year series", "Trend conditions"),
        ("RSI 14", "14 daily bars (Wilder smoothing)", "Momentum condition (50 to 65)"),
        ("ATR 14", "14 daily bars (Wilder smoothing)", "Stop-loss distance and position size"),
        ("Average volume / traded value", "Last 20 trading days", "Volume ratio and liquidity"),
        ("Support / resistance", "Swing lows / highs (5 bars either side) across the full 1-year window; support falls back to the 60-day low", "Targets, risk/reward"),
        ("Higher highs / higher lows", "Last two confirmed swing highs and swing lows within the 1-year window", "Supporting condition"),
        ("Nifty 50 trend", f"Daily closes, 1 year: {nf}; EMA20 vs EMA50", "Market-trend condition"),
        ("News check", "Latest headlines returned by Yahoo Finance (no fixed window)", "Corporate-developments condition"),
    ])

    # ---------------- B. indicators
    df["EMA20"] = ema(df["Close"], 20)
    df["EMA50"] = ema(df["Close"], 50)
    df["RSI14"] = rsi(df["Close"], 14)
    df["AvgVol20"] = df["Volume"].rolling(20).mean()
    df["ATR14"] = atr(df, 14)
    df["AvgValue20"] = df["Value Traded"].rolling(20).mean()

    last, prev = df.iloc[-1], df.iloc[-2]
    close = float(last["Close"])
    if df[["EMA20", "EMA50", "RSI14", "AvgVol20", "ATR14"]].iloc[-1].isna().any():
        st.error("Indicators could not be calculated (missing data).")
        return
    atr_v = float(last["ATR14"])

    highs, lows = swing_points(df)
    below = [v for _, v in lows if v < close]
    above = [v for _, v in highs if v > close]
    support = max(below) if below else float(df["Low"].tail(60).min())
    if above:
        resistance, res_note = min(above), "nearest swing high above price"
    else:
        resistance, res_note = None, "no overhead resistance (price at highs)"

    st.markdown("### B. Indicators")
    ind = [
        ("EMA 20", f2(last["EMA20"]), "Short-term trend"),
        ("EMA 50", f2(last["EMA50"]), "Medium-term trend"),
        ("RSI 14", f"{last['RSI14']:.1f}", "Momentum (50 to 65 is the buy zone)"),
        ("ATR 14", f"{f2(atr_v)} ({atr_v / close * 100:.2f}% of price)", "Typical daily range; sets the stop-loss"),
        ("Average volume 20", f"{last['AvgVol20']:,.0f}", "Normal activity (20-day average)"),
        ("Latest volume", f"{last['Volume']:,.0f}", f"{last['Volume'] / last['AvgVol20']:.2f}x the 20-day average"),
        ("Support", f2(support), "Nearest swing low below price (fallback: 60-day low)"),
        ("Resistance", f2(resistance) if resistance else "None", res_note),
    ]
    st.table(pd.DataFrame(ind, columns=["Indicator", "Value", "Note"]).set_index("Indicator"))
    st.caption(f"Latest close {f2(close)} on {df.index[-1].date()}.")

    # ---------------- trade plan
    entry = close
    stop = entry - atr_mult * atr_v
    risk_ps = entry - stop
    if resistance:
        target, target_note = resistance, "resistance"
    else:
        target, target_note = entry + 3 * atr_v, "breakout: entry + 3×ATR"
    rr = (target - entry) / risk_ps
    risk_amt = capital * risk_pct / 100
    max_pos_val = capital * max_pos_pct / 100
    qty_risk = math.floor(risk_amt / risk_ps)
    qty = max(0, min(qty_risk, math.floor(max_pos_val / entry)))

    st.markdown("### Trade plan")
    plan = [
        ("Entry (latest close)", f2(entry), "Latest daily close"),
        ("Stop-loss", f2(stop), f"Entry − {atr_mult:g} × ATR = {f2(risk_ps)} risk per share"),
        ("Target", f2(target), target_note),
        ("Risk : Reward", f"1 : {rr:.2f}", "(Target − Entry) / (Entry − Stop-loss)"),
        ("Suggested quantity", f"{qty:,}", f"Risk-based {qty_risk:,}, limited by the {max_pos_pct:g}% max position"),
        ("Position value", f2(qty * entry), "Quantity × Entry"),
        ("Max loss if stopped", f2(qty * risk_ps), f"{qty * risk_ps / capital * 100:.2f}% of capital"),
    ]
    st.table(pd.DataFrame(plan, columns=["Item", "Value", "Note"]).set_index("Item"))

    # ---------------- qualification
    rng = float(last["High"] - last["Low"])
    pos_in_range = (close - float(last["Low"])) / rng if rng > 0 else 0.0
    bullish = last["Close"] > last["Open"] and last["Close"] > prev["Close"] and pos_in_range >= 0.5

    level1 = [
        (close > last["EMA50"], "Price above 50 EMA",
         f"Close {f2(close)} vs EMA50 {f2(last['EMA50'])}"),
        (last["EMA20"] > last["EMA50"], "20 EMA above 50 EMA",
         f"EMA20 {f2(last['EMA20'])} vs EMA50 {f2(last['EMA50'])}"),
        (50 <= last["RSI14"] <= 65, "RSI between 50 and 65", f"RSI14 = {last['RSI14']:.1f}"),
        (bullish, "Bullish entry confirmation",
         f"Green candle {'yes' if last['Close'] > last['Open'] else 'no'}, "
         f"close > prev close {'yes' if last['Close'] > prev['Close'] else 'no'}, "
         f"close in upper half of range {'yes' if pos_in_range >= 0.5 else 'no'} ({pos_in_range:.0%})"),
        (rr >= 2, "Minimum 1:2 risk/reward",
         f"Risk {f2(risk_ps)} vs reward {f2(target - entry)} → 1:{rr:.2f}"),
        (qty >= 1, "Position size within the risk limit",
         f"Risk budget {f2(risk_amt)} ({risk_pct:g}%) → {qty_risk:,} shares by stop distance; "
         f"{qty:,} after the {max_pos_pct:g}% max-position cap = {f2(qty * entry)}; "
         f"max loss {f2(qty * risk_ps)} ≤ budget"),
    ]

    n_ok = None
    if not nifty.empty and len(nifty) >= 50:
        nc = nifty["Close"]
        n20, n50 = ema(nc, 20).iloc[-1], ema(nc, 50).iloc[-1]
        n_ok = bool(nc.iloc[-1] > n50 and n20 > n50)
        nifty_detail = f"Nifty {nc.iloc[-1]:,.0f}; EMA20 {n20:,.0f} / EMA50 {n50:,.0f}"
    else:
        nifty_detail = "Could not load Nifty data - verify manually"
    vol_ratio = float(last["Volume"] / last["AvgVol20"])
    hh = len(highs) >= 2 and highs[-1][1] > highs[-2][1]
    hl = len(lows) >= 2 and lows[-1][1] > lows[-2][1]
    if titles is None:
        news_ok, news_detail = None, "News feed unavailable - check exchange filings manually"
    else:
        bad = [t for t in titles if NEGATIVE_NEWS.search(t)]
        news_ok = not bad
        news_detail = (
            "Negative headlines: " + "; ".join(bad[:3]) if bad
            else f"No negative headlines in {len(titles)} recent items (best-effort; check filings)"
        )
    avg_value = float(last["AvgValue20"])

    level2 = [
        (n_ok, "Nifty market trend is supportive", nifty_detail + " (Close > EMA50 and EMA20 > EMA50)"),
        (vol_ratio >= 1.2, "Volume at least 1.2× the 20-day average", f"{vol_ratio:.2f}× average"),
        (hh and hl, "Higher highs and higher lows",
         f"Last swing highs {', '.join(f2(v) for _, v in highs[-2:])}; "
         f"swing lows {', '.join(f2(v) for _, v in lows[-2:])}"),
        (news_ok, "No major negative corporate developments", news_detail),
        (avg_value >= min_value, "Stock has good liquidity",
         f"Avg daily traded value (20d) {avg_value:,.0f} vs minimum {min_value:,.0f}"),
    ]

    def flag(ok):
        return AMBER if ok is None else (GREEN if ok else RED)

    def qual_table(items):
        return pd.DataFrame(
            [(flag(None if ok is None else bool(ok)), title, detail) for ok, title, detail in items],
            columns=["Flag", "Condition", "Details"],
        ).set_index("Flag")

    st.markdown("### C. BUY qualification")
    st.markdown("**Level 1: Mandatory conditions** (all must pass)")
    st.table(qual_table(level1))
    st.markdown("**Level 2: Supporting conditions** (improve trade quality)")
    st.table(qual_table(level2))

    l1 = sum(bool(o) for o, _, _ in level1)
    l2 = sum(o is True or o is np.True_ for o, _, _ in level2)
    st.markdown(f"Level 1: **{l1}/6** passed · Level 2: **{l2}/5** passed")
    if l1 == 6 and l2 >= 3:
        st.success(f"{GREEN} BUY: all mandatory conditions met and {l2}/5 supporting conditions. "
                   f"Plan: buy {qty:,} @ {f2(entry)}, stop {f2(stop)}, target {f2(target)}.")
    elif l1 == 6:
        st.warning(f"{AMBER} BUY (lower quality): all mandatory conditions met but only {l2}/5 "
                   "supporting. Consider a smaller size or waiting for confirmation.")
    else:
        st.error(f"{RED} NO TRADE: {6 - l1} mandatory condition(s) failed. Wait for a better setup.")
    st.caption("🟡 = could not be checked automatically. Educational tool, not financial advice.")

    # ---------------- chart
    d = df.tail(150)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], name="Price"))
    fig.add_trace(go.Scatter(x=d.index, y=d["EMA20"], name="EMA 20", line=dict(width=1.5, color="orange")))
    fig.add_trace(go.Scatter(x=d.index, y=d["EMA50"], name="EMA 50", line=dict(width=1.5, color="purple")))
    for y, name, color in [
        (support, "Support", "green"), (entry, "Entry", "blue"),
        (stop, "Stop-loss", "red"), (target, "Target", "green"),
    ]:
        fig.add_hline(y=y, line_dash="dot", line_color=color, annotation_text=f"{name} {f2(y)}",
                      annotation_position="top left")
    if resistance:
        fig.add_hline(y=resistance, line_dash="dash", line_color="red",
                      annotation_text=f"Resistance {f2(resistance)}", annotation_position="bottom left")
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_layout(title=f"{symbol}: price, EMAs and trade levels", height=600,
                      xaxis_rangeslider_visible=False, hovermode="x unified")
    st.plotly_chart(fig, width="stretch")


# ----------------------------------------------------------------- swing scanner
NSE_INDEX_URLS = {
    "NIFTY 50": "https://nsearchives.nseindia.com/content/indices/ind_nifty50list.csv",
    "NIFTY100": "https://nsearchives.nseindia.com/content/indices/ind_nifty100list.csv",
    "NIFTY200": "https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv",
    "NIFTY500": "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
}
FUND_UNIVERSES = {  # option -> fund category (None = every ETF/fund)
    "ETF": None,
    "COMMODITY": "Commodity fund",
    "INTERNATIONAL FUND ETF": "International fund",
}
UNIVERSE_OPTIONS = [
    "NIFTY 50", "SENSEX", "NIFTY100", "NIFTY200", "NIFTY500",
    "ALL NSE", "ALL BSE", "ALL NSE+BSE",
    "ETF", "COMMODITY", "INTERNATIONAL FUND ETF",
]
UCOLS = ["Symbol", "Name", "Exchange", "ISIN", "Kind"]
FUND_TAG = re.compile(r"^(.*) \((ETF|Commodity fund|International fund)\)$")
# Built-in SENSEX 30 (NSE symbols). May differ from the latest index rebalancing.
SENSEX_SYMBOLS = [
    "ADANIPORTS", "ASIANPAINT", "AXISBANK", "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL",
    "ETERNAL", "HCLTECH", "HDFCBANK", "HINDUNILVR", "ICICIBANK", "INFY", "ITC", "KOTAKBANK",
    "LT", "M&M", "MARUTI", "NTPC", "POWERGRID", "RELIANCE", "SBIN", "SUNPHARMA", "TATASTEEL",
    "TCS", "TECHM", "TITAN", "TMPV", "TRENT", "ULTRACEMCO",
]
BSE_LIST_URL = (
    "https://api.bseindia.com/BseIndiaAPI/api/ListofScripData/w"
    "?Group=&Atea=&Segment=Equity&status=Active"
)
HOLDING_PERIOD = "2-15 days"
MAX_HOLD_DAYS = 15
STALL_DAYS = 10  # open this long without reliable profit (below +0.5R) -> exit
MAND_NAMES = [
    "Price above EMA50", "EMA20 above EMA50", "RSI 50-65",
    "Bullish candle", "Risk/reward 1:2", "Position size",
]
MON_COLS = ["Symbol", "Entry Date", "Entry", "Stop", "Target 1", "Target 2", "Qty"]

if "monitor" not in st.session_state:
    st.session_state.monitor = pd.DataFrame(columns=MON_COLS)
    st.session_state.monitor_ver = 0


# ---- universe -------------------------------------------------------------
def _nse_equities() -> pd.DataFrame:
    eq = _get_csv(NSE_EQUITY_URL)
    eq = eq[eq["SERIES"].str.strip() == "EQ"]  # excludes SME, trade-for-trade (BE), etc.
    isin_col = next((c for c in eq.columns if "ISIN" in c.upper()), None)
    return pd.DataFrame({
        "Symbol": eq["SYMBOL"].str.strip() + ".NS",
        "Name": eq["NAME OF COMPANY"].str.strip(),
        "Exchange": "NSE",
        "ISIN": eq[isin_col].astype(str).str.strip() if isin_col else "",
        "Kind": "Equity",
    })


def _bse_equities() -> pd.DataFrame:
    r = requests.get(
        BSE_LIST_URL,
        headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.bseindia.com/",
                 "Accept": "application/json"},
        timeout=25,
    )
    r.raise_for_status()
    b = pd.DataFrame(r.json())
    b.columns = [str(c).strip().upper() for c in b.columns]
    code = next(c for c in b.columns if c in ("SCRIP_CD", "SCRIPCODE"))
    grp = next(c for c in b.columns if c == "GROUP")
    isin = next((c for c in b.columns if c in ("ISIN_NUMBER", "ISIN")), None)
    name = next((c for c in b.columns if c in ("SCRIP_NAME", "ISSUER_NAME")), code)
    b = b[b[grp].astype(str).str.strip().isin(["A", "B"])]  # main board only
    return pd.DataFrame({
        "Symbol": b[code].astype(str).str.strip() + ".BO",
        "Name": b[name].astype(str).str.strip(),
        "Exchange": "BSE",
        "ISIN": b[isin].astype(str).str.strip() if isin else "",
        "Kind": "Equity",
    })


@st.cache_data(ttl=24 * 3600, show_spinner="Building stock universe…")
def build_universe(choice: str):
    """Return (universe DataFrame, notes). Equity universes are main-board only
    (NSE series EQ, BSE groups A/B). In 'ALL NSE+BSE' a company listed on both
    exchanges is kept once, with NSE as primary (matched by ISIN)."""
    notes = []
    empty = pd.DataFrame(columns=UCOLS)

    if choice in FUND_UNIVERSES:
        want = FUND_UNIVERSES[choice]
        rows = []
        for sym, label in ALL_STOCKS.items():
            m = FUND_TAG.match(label)
            if m and (want is None or m.group(2) == want):
                rows.append((sym, m.group(1), "NSE", "", "Fund"))
        if not rows:
            notes.append("No funds found in this category.")
        elif "Could not" in STOCK_NOTE:
            notes.append("NSE ETF list unreachable: using the small built-in fund list.")
        return pd.DataFrame(rows, columns=UCOLS), notes

    if choice == "SENSEX":
        rows = [(f"{x}.NS", ALL_STOCKS.get(f"{x}.NS", x), "NSE", "", "Equity") for x in SENSEX_SYMBOLS]
        notes.append("SENSEX 30 uses a built-in constituents list (it may differ from the latest rebalancing).")
        return pd.DataFrame(rows, columns=UCOLS), notes

    try:
        nse = _nse_equities()
    except Exception:
        base = {s: n for s, n in STOCKS.items() if s.endswith(".NS")}
        nse = pd.DataFrame({"Symbol": list(base), "Name": list(base.values()),
                            "Exchange": "NSE", "ISIN": "", "Kind": "Equity"})
        notes.append("NSE equity list unreachable: using the small built-in list.")

    if choice in NSE_INDEX_URLS:
        try:
            idx = _get_csv(NSE_INDEX_URLS[choice])
            col = next(c for c in idx.columns if c.lower() == "symbol")
            wanted = set(idx[col].astype(str).str.strip() + ".NS")
            sel = nse[nse["Symbol"].isin(wanted)]
            if len(sel) > 20:
                return sel.reset_index(drop=True), notes
        except Exception:
            pass
        notes.append(f"{choice} list unreachable: using the built-in large-cap list.")
        return nse[nse["Symbol"].isin(STOCKS)].reset_index(drop=True), notes

    if choice == "ALL NSE":
        return nse.reset_index(drop=True), notes

    try:
        bse = _bse_equities()
    except Exception:
        bse = None
        notes.append("BSE list unreachable.")
    if choice == "ALL BSE":
        if bse is None:
            return empty, notes
        notes.append(f"{len(bse)} BSE main-board companies (dual-listed companies are traded on BSE here).")
        return bse.reset_index(drop=True), notes
    # ALL NSE+BSE
    if bse is None:
        notes.append("Scanning NSE only.")
        return nse.reset_index(drop=True), notes
    have = set(nse["ISIN"]) - {""}
    bse_only = bse[~bse["ISIN"].isin(have)]
    notes.append(f"{len(bse_only)} BSE-only companies added; dual-listed companies are scanned once on NSE.")
    return pd.concat([nse, bse_only], ignore_index=True), notes


# ---- data -----------------------------------------------------------------
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def download_batch(symbols: tuple) -> dict:
    """1 year of daily OHLCV for a batch of symbols -> {symbol: DataFrame}."""
    out = {}
    _stamps()[("batch", symbols)] = datetime.now()
    try:
        raw = yf.download(list(symbols), period="1y", interval="1d", auto_adjust=False,
                          group_by="ticker", threads=True, progress=False)
    except Exception:
        return out
    if raw is None or raw.empty:
        return out
    for sym in symbols:
        try:
            d = raw[sym] if isinstance(raw.columns, pd.MultiIndex) else raw
            d = d[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
            if d.empty:
                continue
            idx = pd.to_datetime(d.index)
            d.index = idx.tz_localize(None) if idx.tz is not None else idx
            out[sym] = d
        except Exception:
            continue
    return out


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_next_earnings(symbol: str):
    """('ok', date|None) or ('err', None). Best-effort via Yahoo."""
    try:
        cal = yf.Ticker(symbol).calendar
        if isinstance(cal, dict):
            raw = cal.get("Earnings Date")
        elif isinstance(cal, pd.DataFrame) and "Earnings Date" in cal.index:
            raw = cal.loc["Earnings Date"].tolist()
        else:
            return "err", None
        dates = [pd.Timestamp(x).date() for x in (raw or [])]
        future = [x for x in dates if x >= date.today()]
        return "ok", (min(future) if future else None)
    except Exception:
        return "err", None


def market_state() -> dict:
    nifty = fetch_ohlc("^NSEI", "1y")
    if nifty.empty or len(nifty) < 50:
        return {"available": False, "ok": None, "date": None}
    nc = nifty["Close"]
    e20, e50 = float(ema(nc, 20).iloc[-1]), float(ema(nc, 50).iloc[-1])
    c = float(nc.iloc[-1])
    return {"available": True, "ok": bool(c > e50 and e20 > e50), "c50": bool(c > e50),
            "e": bool(e20 > e50), "close": c, "ema20": e20, "ema50": e50, "date": nifty.index[-1],
            "first": nifty.index[0], "n": len(nifty)}


# ---- analysis -------------------------------------------------------------
def analyze_stock(sym: str, df: pd.DataFrame, p: dict, mkt: dict, latest, is_fund: bool = False):
    """Returns (record, None) or (None, exclusion_reason)."""
    if len(df) < p["min_days"]:
        return None, f"Insufficient history (< {p['min_days']} trading days)"
    if df.index[-1] < latest - pd.Timedelta(days=7):
        return None, "Inactive / suspended (no recent trades)"
    close = float(df["Close"].iloc[-1])
    if close < p["min_price"] and not is_fund:  # ETFs/funds are not penny stocks
        return None, "Penny stock (price below minimum)"
    avg_value = float((df["Close"] * df["Volume"]).tail(20).mean())
    if not avg_value >= p["min_value"]:
        return None, "Illiquid (low average traded value)"

    d = df.copy()
    e20, e50 = ema(d["Close"], 20), ema(d["Close"], 50)
    rsi_v = float(rsi(d["Close"]).iloc[-1])
    atr_v = float(atr(d).iloc[-1])
    avg_vol = float(d["Volume"].rolling(20).mean().iloc[-1])
    if any(pd.isna(x) for x in (rsi_v, atr_v, avg_vol)) or atr_v <= 0 or avg_vol <= 0:
        return None, "Indicators could not be calculated"
    last, prev = d.iloc[-1], d.iloc[-2]
    ema20, ema50 = float(e20.iloc[-1]), float(e50.iloc[-1])
    vol_ratio = float(last["Volume"]) / avg_vol

    highs, lows = swing_points(d)
    above = [v for _, v in highs if v > close]
    below = [v for _, v in lows if v < close]
    resistance = min(above) if above else None
    support = max(below) if below else float(d["Low"].tail(60).min())

    # trade plan
    entry = close
    stop = entry - p["atr_mult"] * atr_v
    risk_ps = entry - stop
    t1, t2 = entry + risk_ps, entry + 2 * risk_ps
    risk_amt = p["capital"] * p["risk_pct"] / 100
    max_pos = p["capital"] * p["max_pos_pct"] / 100
    qty_risk = math.floor(risk_amt / risk_ps)
    qty = max(0, min(qty_risk, math.floor(max_pos / entry)))

    # mandatory conditions
    rng = float(last["High"] - last["Low"])
    pos_in_range = (close - float(last["Low"])) / rng if rng > 0 else 0.0
    green = bool(last["Close"] > last["Open"])
    up_close = bool(last["Close"] > prev["Close"])
    bullish = green and up_close and pos_in_range >= 0.5
    rr_ok = resistance is None or resistance >= t2
    size_ok = qty >= 1  # sized to the risk budget and capped by max position
    mand = [close > ema50, ema20 > ema50, 50 <= rsi_v <= 65, bullish, rr_ok, size_ok]
    fails = [n for n, ok in zip(MAND_NAMES, mand) if not ok]

    # supporting
    hh = len(highs) >= 2 and highs[-1][1] > highs[-2][1]
    hl = len(lows) >= 2 and lows[-1][1] > lows[-2][1]
    supporting = [mkt.get("ok") is True, vol_ratio >= 1.2, hh and hl, True]  # liquidity passed by universe filter

    # ---- 100-point score
    spread_pct = max((ema20 - ema50) / ema50 * 100, 0)
    trend = (5 * (close > ema20) + 5 * (close > ema50) + 5 * (ema20 > ema50)
             + 5 * (float(e50.iloc[-1]) > float(e50.iloc[-11])) + 5 * min(spread_pct / 5, 1))
    rsi_pts = max(0.0, 15 * (1 - abs(rsi_v - 57.5) / 12))
    vol_pts = 20 * min(max((vol_ratio - 0.8) / 1.0, 0), 1)
    prior20 = float(d["High"].iloc[-21:-1].max())
    brk = 8 if close > prior20 else (4 if close >= 0.97 * prior20 else 0)
    candle = 3 * green + 2 * up_close + 3 * (pos_in_range >= 0.5)
    hhhl = 4 if (hh and hl) else (2 if (hh or hl) else 0)
    price_pts = brk + candle + hhhl
    mkt_pts = (5 * bool(mkt.get("c50")) + 5 * bool(mkt.get("e"))) if mkt.get("available") else 0
    liq_pts = 5 + 5 * min(max(math.log10(avg_value / p["min_value"]), 0), 1)
    score = round(trend + rsi_pts + vol_pts + price_pts + mkt_pts + liq_pts, 1)
    cls = ("Strong candidate" if score >= 80 else "Good candidate" if score >= 70
           else "Watchlist" if score >= 60 else "Reject")

    if not fails and score >= p["min_buy_score"]:
        decision, reason = "BUY", "All mandatory conditions passed"
    elif not fails and score >= 60:
        decision, reason = "WAIT", f"Score {score} below BUY threshold {p['min_buy_score']}"
    elif len(fails) == 1 and score >= 60:
        decision, reason = "WAIT", "Failed: " + fails[0]
    else:
        decision = "REJECT"
        reason = ("Failed: " + ", ".join(fails)) if fails else f"Score {score} below 60"

    return {
        "Symbol": sym, "Close": close, "EMA20": ema20, "EMA50": ema50, "RSI": rsi_v,
        "ATR": atr_v, "Volume Ratio": vol_ratio, "Support": support,
        "Resistance": resistance if resistance else float("nan"),
        "Entry": entry, "Stop-loss": stop, "Target 1": t1, "Target 2": t2,
        "Risk/Reward": "1:2+" if resistance is None else f"1:{(resistance - entry) / risk_ps:.1f}",
        "Quantity": qty, "Investment": qty * entry, "Risk Amount": qty * risk_ps,
        "Holding Period": HOLDING_PERIOD, "Score": score, "Class": cls,
        "Mandatory Passed": sum(mand), "Supporting Passed": sum(bool(x) for x in supporting),
        "Decision": decision, "Reason": reason, "Last Date": d.index[-1].date(),
        "Rank": pd.NA, "News": "", "Earnings": "",
    }, None


def enrich_candidate(sym: str):
    titles = fetch_news_titles(sym)
    if titles is None:
        news = f"{AMBER} unavailable"
    else:
        bad = [t for t in titles if NEGATIVE_NEWS.search(t)]
        news = f"{RED} {bad[0][:70]}" if bad else f"{GREEN} none found"
    status, ed = fetch_next_earnings(sym)
    if status == "err":
        earn = f"{AMBER} unavailable"
    elif ed is None:
        earn = f"{GREEN} none scheduled"
    elif (ed - date.today()).days <= MAX_HOLD_DAYS:
        earn = f"{RED} {ed} (inside holding window)"
    else:
        earn = f"{GREEN} {ed}"
    return news, earn


def run_scan(p: dict, universe: pd.DataFrame) -> dict:
    bar = st.progress(0.0, text="Downloading daily data…")
    syms = universe["Symbol"].tolist()
    frames, n = {}, len(syms)
    for i in range(0, n, 100):
        frames.update(download_batch(tuple(syms[i : i + 100])))
        done = min(i + 100, n)
        bar.progress(0.8 * done / n, text=f"Downloaded {done} / {n} stocks")
    batch_stamps = [get_stamp("batch", tuple(syms[i : i + 100])) for i in range(0, n, 100)]
    batch_stamps = [x for x in batch_stamps if x]
    data_time = min(batch_stamps) if batch_stamps else datetime.now()
    mkt = market_state()
    latest = mkt["date"] if mkt["available"] else max(
        (d.index[-1] for d in frames.values()), default=pd.Timestamp.today())

    fund_set = set(universe.loc[universe["Kind"] == "Fund", "Symbol"])
    starts = [d.index[0] for d in frames.values()]
    tf = {
        "first": min(starts).date() if starts else None,
        "last": pd.Timestamp(latest).date(),
        "bars": int(np.median([len(d) for d in frames.values()])) if frames else 0,
    }
    records, excluded = [], {}
    excluded["No data from provider"] = n - len(frames)
    for k, (sym, df) in enumerate(frames.items()):
        rec, why = analyze_stock(sym, df, p, mkt, latest, sym in fund_set)
        if rec is None:
            excluded[why] = excluded.get(why, 0) + 1
        else:
            records.append(rec)
        if k % 100 == 0:
            bar.progress(0.8 + 0.2 * k / max(len(frames), 1), text="Calculating indicators and rules…")
    res = pd.DataFrame(records)
    if not res.empty:
        names = dict(zip(universe["Symbol"], universe["Name"]))
        res.insert(1, "Name", res["Symbol"].map(names))
        buy = res[res["Decision"] == "BUY"].sort_values(["Score", "Volume Ratio"], ascending=False)
        res.loc[buy.index, "Rank"] = range(1, len(buy) + 1)
        for idx in buy.index[: p["top_n"]]:
            res.loc[idx, ["News", "Earnings"]] = enrich_candidate(res.loc[idx, "Symbol"])
        order = {"BUY": 0, "WAIT": 1, "REJECT": 2}
        res = res.sort_values(["Decision", "Score"], key=lambda s: s.map(order) if s.name == "Decision" else -s)
    bar.empty()
    keep = set(res.loc[res["Decision"].isin(["BUY", "WAIT"]), "Symbol"]) if not res.empty else set()
    return {
        "time": pd.Timestamp.now(), "universe_n": n, "downloaded_n": len(frames),
        "excluded": {k: v for k, v in excluded.items() if v}, "results": res, "mkt": mkt,
        "hist": {s: frames[s] for s in keep}, "params": p, "tf": tf,
        "data_time": data_time,
    }


# ---- monitor helpers ------------------------------------------------------
def clean_mon(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Symbol"] = df["Symbol"].astype("string").str.strip().str.upper()
    for c in ["Entry", "Stop", "Target 1", "Target 2", "Qty"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Entry Date"] = pd.to_datetime(df["Entry Date"], errors="coerce")
    df = df.dropna(subset=MON_COLS)
    df = df[(df["Symbol"] != "") & (df["Qty"] > 0) & (df["Entry"] > 0) & (df["Stop"] > 0)]
    df["Symbol"] = df["Symbol"].astype(str)
    df["Entry Date"] = df["Entry Date"].dt.date
    return df.reset_index(drop=True)


def current_mon() -> pd.DataFrame:
    ed = st.session_state.get("monitor_edited")
    return (ed if ed is not None else st.session_state.monitor).copy()


def set_mon(df: pd.DataFrame):
    df = clean_mon(df)
    st.session_state.monitor = df
    st.session_state.monitor_edited = df.copy()
    st.session_state.monitor_ver += 1


def evaluate_trade(r, d: pd.DataFrame) -> dict:
    after = d[d.index > pd.Timestamp(r["Entry Date"])]
    status, exit_px, t1_hit = "Open", None, False
    ev_date = t1_date = None
    for dt_, bar in after.iterrows():
        if bar["Low"] <= r["Stop"]:  # stop checked first (conservative)
            status, exit_px, ev_date = "Stopped out", min(float(r["Stop"]), float(bar["Open"])), dt_
            break
        if bar["High"] >= r["Target 2"]:
            status, exit_px, ev_date = "Target 2 hit", float(r["Target 2"]), dt_
            break
        if bar["High"] >= r["Target 1"] and not t1_hit:
            t1_hit, t1_date = True, dt_
    days = len(after)
    last_px = float(d["Close"].iloc[-1])
    if exit_px is None:
        if days > MAX_HOLD_DAYS:
            status = "Time-stop: review"
        elif t1_hit:
            status = "Open, Target 1 reached"
    px = exit_px if exit_px is not None else last_px
    pnl = (px - r["Entry"]) * r["Qty"]
    rmult = (px - r["Entry"]) / (r["Entry"] - r["Stop"])
    flag = {"Stopped out": RED, "Target 2 hit": GREEN}.get(status, "🟠" if status.startswith("Time") else
                                                         (GREEN if t1_hit else "🔵"))

    # ---- decision + reason
    if status == "Stopped out":
        decision = f"{RED} EXIT"
        reason = f"Stop-loss hit on {ev_date:%d %b %Y} (exit {px:,.2f}). Trade closed."
    elif status == "Target 2 hit":
        decision = f"{GREEN} BOOK PROFIT"
        reason = f"Target 2 hit on {ev_date:%d %b %Y} ({r['Target 2']:,.2f}). Trade closed."
    elif days > MAX_HOLD_DAYS:
        if t1_hit or rmult >= 1:
            decision = f"{GREEN} BOOK PROFIT"
            reason = f"Held {days} trading days (more than {MAX_HOLD_DAYS}); profit of {rmult:+.1f}R is on the table, so lock it in."
        else:
            decision = f"{RED} EXIT"
            reason = f"Held {days} trading days (more than {MAX_HOLD_DAYS}) with no reliable profit ({rmult:+.1f}R)."
    elif t1_hit:
        decision = f"{GREEN} BOOK PROFIT"
        reason = (f"Target 1 hit on {t1_date:%d %b %Y} ({r['Target 1']:,.2f}). Book part profit and move the "
                  f"stop to entry; Target 2 is {r['Target 2']:,.2f}.")
    elif days >= STALL_DAYS and rmult < 0.5:
        decision = f"{RED} EXIT"
        reason = f"{days} trading days with no reliable profit ({rmult:+.1f}R, below +0.5R). The setup has stalled."
    else:
        decision = f"{BLUE} HOLD"
        reason = (f"Between stop and Target 1: {(px / r['Stop'] - 1) * 100:.1f}% above the stop, "
                  f"{(r['Target 1'] / px - 1) * 100:.1f}% below Target 1 ({days} trading days held, {rmult:+.1f}R).")
    return {
        "Decision": decision, "Reason": reason,
        "Status": f"{flag} {status}", "Days Held": days, "Latest Price": last_px,
        "Exit/Current": px, "P&L": pnl, "P&L %": (px / r["Entry"] - 1) * 100,
        "R multiple": rmult,
        "Closed": exit_px is not None, "Price Date": d.index[-1].date(),
    }


def plot_trade(sym: str, r: pd.Series, d: pd.DataFrame):
    """Last 120 trading days (more if the entry is older) with entry, stop and targets."""
    entry_ts = pd.Timestamp(r["Entry Date"])
    start = min(d.index[-120] if len(d) >= 120 else d.index[0], entry_ts)
    w = d[d.index >= start]
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=w.index, open=w["Open"], high=w["High"], low=w["Low"],
                                 close=w["Close"], name="Price"))
    for y, nm, col, dash in [(r["Entry"], "Entry", "blue", "solid"), (r["Stop"], "Stop-loss", "red", "dot"),
                             (r["Target 1"], "Target 1", "green", "dot"), (r["Target 2"], "Target 2", "darkgreen", "dash")]:
        fig.add_hline(y=y, line_dash=dash, line_color=col, annotation_text=f"{nm} {f2(y)}",
                      annotation_position="top left")
    fig.add_trace(go.Scatter(x=[entry_ts], y=[r["Entry"]], mode="markers+text", text=["Entry"],
                             textposition="bottom center", name="Entry point",
                             marker=dict(size=14, color="orange", line=dict(width=2, color="black"))))
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_layout(title=f"{sym}: {len(w)} trading days up to {d.index[-1].date()}", height=540,
                      xaxis_rangeslider_visible=False, hovermode="x unified")
    st.plotly_chart(fig, width="stretch")


def plot_candidate(sym: str, rec: pd.Series, df: pd.DataFrame):
    d = df.copy()
    d["EMA20"], d["EMA50"] = ema(d["Close"], 20), ema(d["Close"], 50)
    d = d.tail(120)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"],
                                 close=d["Close"], name="Price"))
    fig.add_trace(go.Scatter(x=d.index, y=d["EMA20"], name="EMA 20", line=dict(width=1.5, color="orange")))
    fig.add_trace(go.Scatter(x=d.index, y=d["EMA50"], name="EMA 50", line=dict(width=1.5, color="purple")))
    for y, nm, col in [(rec["Entry"], "Entry", "blue"), (rec["Stop-loss"], "Stop-loss", "red"),
                       (rec["Target 1"], "Target 1", "green"), (rec["Target 2"], "Target 2", "darkgreen")]:
        fig.add_hline(y=y, line_dash="dot", line_color=col, annotation_text=f"{nm} {f2(y)}",
                      annotation_position="top left")
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_layout(title=f"{sym}: setup", height=520, xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, width="stretch")


# ---- UI -------------------------------------------------------------------
FLAG = {"BUY": f"{GREEN} BUY", "WAIT": f"{AMBER} WAIT", "REJECT": f"{RED} REJECT"}
NUM2 = lambda: st.column_config.NumberColumn(format="%.2f")


def render_scan_results(sc: dict):
    res: pd.DataFrame = sc["results"]
    mkt = sc["mkt"]
    tf = sc["tf"]
    dtime = sc.get("data_time")
    st.caption(
        f"🕒 Latest data considered: market session of **{tf['last']:%a %d %b %Y}** (daily candles)"
        + (f" · price data downloaded {dtime:%d %b %Y, %H:%M}" if dtime else "")
        + f" · scan run {sc['time']:%d %b %Y, %H:%M}"
    )
    if mkt.get("available"):
        st.markdown(
            f"**Market (Nifty 50):** {GREEN + ' supportive' if mkt['ok'] else RED + ' not supportive'} "
            f"(close {mkt['close']:,.0f}, EMA20 {mkt['ema20']:,.0f}, EMA50 {mkt['ema50']:,.0f}, as of {mkt['date'].date()})"
        )
    else:
        st.markdown(f"**Market (Nifty 50):** {AMBER} could not be loaded; market score = 0.")
    if res.empty:
        st.warning("No eligible stocks after filters. Relax the liquidity / price filters or choose a bigger universe.")
        return
    n_buy, n_wait, n_rej = (int((res["Decision"] == x).sum()) for x in ("BUY", "WAIT", "REJECT"))
    m = st.columns(6)
    m[0].metric("Universe", f"{sc['universe_n']:,}")
    m[1].metric("Data downloaded", f"{sc['downloaded_n']:,}")
    m[2].metric("Eligible & scanned", f"{len(res):,}")
    m[3].metric(f"{GREEN} BUY", n_buy)
    m[4].metric(f"{AMBER} WAIT", n_wait)
    m[5].metric(f"{RED} REJECT", n_rej)
    with st.expander("Why were stocks excluded before scanning?"):
        if sc["excluded"]:
            st.dataframe(pd.DataFrame({"Reason": list(sc["excluded"]), "Stocks": list(sc["excluded"].values())}),
                         hide_index=True, width="stretch")
        else:
            st.write("None.")

    # ---- BUY
    st.markdown(f"### {GREEN} BUY: qualified stocks, ranked by score")
    buy = res[res["Decision"] == "BUY"].sort_values("Rank")
    if buy.empty:
        st.info("No stock passed all mandatory conditions with a high enough score today. No trade is also a decision.")
    else:
        cols = ["Rank", "Symbol", "Name", "Score", "Class", "Entry", "Stop-loss", "Target 1", "Target 2",
                "Risk/Reward", "Quantity", "Investment", "Risk Amount", "Holding Period", "RSI",
                "Volume Ratio", "News", "Earnings"]
        st.dataframe(
            buy[cols], hide_index=True, width="stretch",
            column_config={c: NUM2() for c in ["Score", "Entry", "Stop-loss", "Target 1", "Target 2",
                                               "Investment", "Risk Amount", "RSI", "Volume Ratio"]},
        )
        st.caption("News / Earnings are checked only for the top-ranked BUYs (best-effort). "
                   "Verify announcements and surveillance status on the exchange before trading.")
        pick = st.multiselect("Select BUY candidates to track", buy["Symbol"].tolist(), key="sc_pick")
        if st.button("➕ Add selected to trade monitor", disabled=not pick):
            rows = buy[buy["Symbol"].isin(pick)]
            new = pd.DataFrame({
                "Symbol": rows["Symbol"], "Entry Date": rows["Last Date"], "Entry": rows["Entry"],
                "Stop": rows["Stop-loss"], "Target 1": rows["Target 1"], "Target 2": rows["Target 2"],
                "Qty": rows["Quantity"],
            })
            set_mon(pd.concat([current_mon(), new], ignore_index=True))
            st.success(f"Added {len(new)} trade(s). Open the 'Trade monitoring' tab.")

    # ---- setup chart
    cand = res[res["Decision"].isin(["BUY", "WAIT"])].sort_values("Score", ascending=False)
    if not cand.empty:
        with st.expander("📈 Chart a BUY / WAIT setup", expanded=False):
            sym = st.selectbox("Select a BUY / WAIT stock", cand["Symbol"].tolist(), key="sc_chart")
            if sym in sc["hist"]:
                plot_candidate(sym, cand[cand["Symbol"] == sym].iloc[0], sc["hist"][sym])

    # ---- master table (BUY + WAIT + REJECT)
    st.markdown("### Master table: all scanned stocks")
    show = st.multiselect("Show decisions", ["BUY", "WAIT", "REJECT"], default=["BUY", "WAIT", "REJECT"],
                          key="sc_show")
    master = res[res["Decision"].isin(show)][
        ["Symbol", "Name", "Decision", "Score", "Class", "Close", "EMA20", "EMA50", "RSI",
         "Volume Ratio", "Mandatory Passed", "Reason"]
    ].copy()
    master["Decision"] = master["Decision"].map(FLAG)
    master["Mandatory Passed"] = master["Mandatory Passed"].astype(int).astype(str) + "/6"
    st.dataframe(master, hide_index=True, width="stretch",
                 column_config={c: NUM2() for c in ["Close", "EMA20", "EMA50", "RSI", "Volume Ratio", "Score"]})
    st.download_button("💾 Download full scan (CSV)", res.to_csv(index=False).encode(),
                       f"se_scan_{sc['time']:%Y%m%d}.csv", "text/csv")


def scanner_timeframe_rows(sc=None) -> list:
    tf = sc["tf"] if sc else None
    if tf and tf["first"]:
        hist = (f"Daily (1D) candles, 1 year per stock: earliest bar {tf['first']}, latest session {tf['last']} "
                f"(median {tf['bars']} trading days per stock). At least {sc['params'].get('min_days', 120)} trading days required")
        last = (f"{tf['last']} close. Stocks with no bar in the 7 days before it are excluded as inactive")
    else:
        hist = "Daily (1D) candles, 1 year per stock (exact dates appear after a scan). At least your minimum number of trading days (default 120) required"
        last = "Close of the latest completed trading session"
    m = sc["mkt"] if sc else None
    nifty = (f"Nifty 50 daily closes, 1 year ({m['first'].date()} to {m['date'].date()}); EMA20 vs EMA50"
             if m and m.get("available") else "Nifty 50 daily closes, 1 year; EMA20 vs EMA50")
    return [
        ("Price & volume history", hist, "All indicators and rules"),
        ("Entry price reference", last, "Entry, stop-loss, targets, quantity"),
        ("EMA 20 / EMA 50", "Exponential averages of the last 20 / 50 daily closes over the 1-year series", "Trend rules and score"),
        ("RSI 14 / ATR 14", "14 daily bars (Wilder smoothing)", "Momentum rule, stop-loss distance"),
        ("Average volume / traded value", "Last 20 trading days", "Volume ratio, liquidity filter and score"),
        ("Support / resistance", "Swing lows / highs (5 bars either side) within each stock's 1-year window", "Risk/reward rule"),
        ("Score: breakout and trend slope", "Close vs highest high of the prior 20 trading days; EMA50 slope over the last 10 days", "100-point score"),
        ("Market trend", nifty, "Market score (10 points)"),
        ("News / earnings", "Latest Yahoo headlines; next scheduled earnings date within 15 days (top BUYs only)", "Flags beside BUY candidates"),
        ("Trade monitoring", "Daily highs / lows after the entry date; 15-trading-day holding window", "Stop / target / time-stop status"),
    ]


def render_scan_dashboard():
    with st.expander("⚙️ Scanner settings", expanded=True):
        choice = psel(
            "Stock universe", UNIVERSE_OPTIONS, "sc_universe", "NIFTY500",
            help="Index options scan in minutes. ALL NSE / ALL BSE / ALL NSE+BSE cover thousands of stocks "
                 "and can take 10+ minutes. ETF, COMMODITY and INTERNATIONAL FUND ETF scan NSE-listed funds.",
        )
        a = st.columns(4)
        capital = pnum(a[0], "Trading capital", "sc_cap", 100000.0, min_value=1000.0, step=10000.0)
        risk_pct = pnum(a[1], "Risk per trade (%)", "sc_risk", 1.0, min_value=0.1, max_value=10.0, step=0.1)
        max_pos = pnum(a[2], "Max position (% of capital)", "sc_maxpos", 25.0, min_value=1.0, max_value=100.0, step=1.0)
        atr_mult = pnum(a[3], "Stop-loss = entry − ATR ×", "sc_atr", 1.5, min_value=0.5, max_value=5.0, step=0.25)
        b = st.columns(4)
        min_price = pnum(b[0], "Penny-stock filter: min price", "sc_minp", 20.0, min_value=0.0, step=5.0)
        min_value = pnum(b[1], "Min avg daily traded value (20d)", "sc_minv", 10_000_000.0,
                         min_value=0.0, step=1_000_000.0, help="Default 1 crore.")
        min_score = pnum(b[2], "Min score for BUY", "sc_minscore", 70, min_value=0, max_value=100, step=5)
        top_n = pnum(b[3], "News/earnings check for top N BUYs", "sc_topn", 10, min_value=0, max_value=30, step=1)
        c3 = st.columns(4)
        min_days = pnum(c3[0], "Min trading days of history required", "sc_mindays", 120, min_value=60, max_value=250, step=10,
                        help="Stocks with fewer daily candles than this are excluded. The scan downloads 1 year (about 250 days).")
        excl = st.file_uploader("Optional: exclusion / surveillance list (CSV with a 'Symbol' column)",
                                type="csv", key="sc_excl",
                                help="Stocks under ASM/GSM or other restrictions that you want to exclude.")

    if st.button("🔍 Run daily scan", type="primary", key="sc_run"):
        p = {"capital": capital, "risk_pct": risk_pct, "max_pos_pct": max_pos, "atr_mult": atr_mult,
             "min_price": min_price, "min_value": min_value, "min_buy_score": min_score, "top_n": int(top_n),
             "min_days": int(min_days)}
        universe, notes = build_universe(choice)
        if excl is not None:
            try:
                ex = pd.read_csv(excl)
                col = next((c for c in ex.columns if c.strip().lower() in ("symbol", "scrip", "ticker")), ex.columns[0])
                bad = set(ex[col].astype(str).str.strip().str.upper().str.replace(r"\.(NS|BO)$", "", regex=True))
                base = universe["Symbol"].str.replace(r"\.(NS|BO)$", "", regex=True)
                universe = universe[~base.isin(bad)].reset_index(drop=True)
                notes.append(f"{len(bad)} symbols excluded via your list.")
            except Exception as e:
                notes.append(f"Could not read exclusion list: {e}")
        for nt in notes:
            st.info(nt)
        if universe.empty:
            st.error("The universe is empty.")
        else:
            st.session_state.scan = run_scan(p, universe)

    sc = st.session_state.get("scan")
    if sc is None:
        st.info("Choose a universe and click **Run daily scan**. Re-run it each day after market close.")
    else:
        render_scan_results(sc)


def render_trade_monitor():
    st.subheader("Trade monitoring")
    st.caption(
        "Tracks each trade after its entry date: stop-loss and targets are checked against daily highs/lows "
        "(stop first if both fall on one day). Open trades older than 15 days are flagged for review."
    )
    if ARRIVED and st.session_state.get("monitor_edited") is not None:
        set_mon(st.session_state.monitor_edited)  # keep edits made before leaving the page

    # ---- add a trade directly (one line)
    st.markdown("#### Add a trade directly")
    with st.form("mon_add", clear_on_submit=True):
        cols = st.columns([3, 1.7, 1.4, 1.1, 1.4, 1.4, 1.4, 1.4])
        sel = cols[0].selectbox("Stock / fund", STOCK_OPTIONS, index=None, placeholder="Search and select")
        e_date = cols[1].date_input("Entry date", value=date.today(), max_value=date.today())
        e_px = cols[2].number_input("Entry price", min_value=0.01, value=100.0, step=0.5)
        e_qty = cols[3].number_input("Quantity", min_value=1.0, value=1.0, step=1.0)
        e_stop = cols[4].number_input("Stop-loss", min_value=0.01, value=95.0, step=0.5)
        e_t1 = cols[5].number_input("Target 1", min_value=0.01, value=105.0, step=0.5)
        e_t2 = cols[6].number_input("Target 2", min_value=0.01, value=110.0, step=0.5)
        cols[7].markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        add_trade = cols[7].form_submit_button("➕ Add", width="stretch")
    if add_trade:
        if sel is None:
            st.error("Select a stock.")
        elif not e_stop < e_px:
            st.error("Stop-loss must be below the entry price.")
        elif not (e_px < e_t1 <= e_t2):
            st.error("Targets must satisfy: entry < Target 1 <= Target 2.")
        else:
            sym = sel.split(" - ")[0]
            new = pd.DataFrame([[sym, e_date, e_px, e_stop, e_t1, e_t2, e_qty]], columns=MON_COLS)
            set_mon(pd.concat([current_mon(), new], ignore_index=True))
            st.success(f"Now monitoring {sym}")

    # ---- or load a CSV (below)
    st.markdown("#### Or load a CSV")
    u1, u2, u3 = st.columns([3, 1, 1])
    up = u1.file_uploader("Saved monitor list (CSV)", type="csv", key="mon_upload")
    u1.caption("Columns: " + ", ".join(MON_COLS))
    u2.download_button(
        "⬇️ CSV template",
        pd.DataFrame([["RELIANCE.NS", "2026-12-01", 1500.0, 1450.0, 1550.0, 1600.0, 10]],
                     columns=MON_COLS).to_csv(index=False).encode(),
        "se_monitor_template.csv", "text/csv",
    )
    if u3.button("📂 Load monitor list", disabled=up is None):
        try:
            df = pd.read_csv(up)
            miss = [c for c in MON_COLS if c not in df.columns]
            if miss:
                raise ValueError(f"Missing columns: {', '.join(miss)}")
            set_mon(pd.concat([current_mon(), df[MON_COLS]], ignore_index=True).drop_duplicates(ignore_index=True))
            st.success("Loaded.")
        except Exception as e:
            st.error(f"Could not read file: {e}")

    base = st.session_state.monitor
    st.divider()
    if base.empty:
        st.info("No trades tracked yet. Add one above, load a CSV, or add BUY candidates from the scanner dashboard.")
        return

    # ---- editable list + delete
    st.markdown("#### Your monitored trades")
    view = base.copy()
    view["Entry Date"] = pd.to_datetime(view["Entry Date"])
    for c in ["Entry", "Stop", "Target 1", "Target 2", "Qty"]:
        view[c] = view[c].astype(float)
    edited = st.data_editor(
        view, num_rows="dynamic", hide_index=True, width="stretch",
        key=f"mon_editor_{st.session_state.monitor_ver}",
        column_config={
            "Entry Date": st.column_config.DateColumn("Entry Date", format="YYYY-MM-DD"),
            "Entry": st.column_config.NumberColumn(format="%.2f"),
            "Stop": st.column_config.NumberColumn(format="%.2f"),
            "Target 1": st.column_config.NumberColumn(format="%.2f"),
            "Target 2": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    mon = clean_mon(edited)
    st.session_state.monitor_edited = mon
    if mon.empty:
        return
    d1, d2 = st.columns([4, 1])
    to_del = d1.multiselect(
        "Select trades to delete", list(range(len(mon))), placeholder="Choose one or more trades",
        format_func=lambda i: f"{mon.at[i, 'Symbol']} | {mon.at[i, 'Entry Date']} | {mon.at[i, 'Qty']:g} @ {mon.at[i, 'Entry']:.2f}",
    )
    d2.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
    if d2.button("🗑️ Delete selected", disabled=not to_del, width="stretch"):
        set_mon(mon.drop(index=to_del))
        st.rerun()
    c1, c2, _ = st.columns([1, 1, 4])
    c1.download_button("💾 Download list", mon.to_csv(index=False).encode(), "se_monitor.csv", "text/csv")
    if c2.button("🗑️ Clear all"):
        set_mon(pd.DataFrame(columns=MON_COLS))
        st.rerun()

    # ---- latest prices
    st.divider()
    r1, r2 = st.columns([1, 4])
    if r1.button("🔄 Refresh latest prices"):
        fetch_ohlc.clear()
        st.rerun()
    asof_slot = r2.empty()

    rows, failed, hist = [], [], {}
    with st.spinner("Checking latest prices…"):
        for _, r in mon.iterrows():
            d = fetch_ohlc(r["Symbol"], "1y")
            if d.empty:
                failed.append(r["Symbol"])
                continue
            hist[r["Symbol"]] = d
            rows.append({**r.to_dict(), **evaluate_trade(r, d)})
    if failed:
        st.warning(f"No price data for: {', '.join(failed)}")
    if not rows:
        return
    stamps = [get_stamp("ohlc", x, "1y") for x in hist if get_stamp("ohlc", x, "1y")]
    last_dates = [d.index[-1] for d in hist.values()]
    asof_slot.caption(asof_line(max(last_dates), min(stamps) if stamps else None, first_date=min(last_dates)))

    out = pd.DataFrame(rows)
    out["Invested"] = out["Entry"] * out["Qty"]
    out["Current Amount"] = out["Exit/Current"] * out["Qty"]
    opn, closed = out[~out["Closed"]].reset_index(drop=True), out[out["Closed"]]
    tot_inv, tot_cur = out["Invested"].sum(), out["Current Amount"].sum()
    tot_pnl = tot_cur - tot_inv
    st.markdown("#### Summary (all monitored trades)")
    m = st.columns(4)
    m[0].metric("Total invested", f2(tot_inv))
    m[1].metric("Current amount", f2(tot_cur))
    m[2].metric("Current P/L", f2(tot_pnl))
    m[3].metric("P/L %", f"{tot_pnl / tot_inv * 100:+.2f}%")
    m2 = st.columns(4)
    m2[0].metric("Open trades", len(opn))
    m2[1].metric("Open P/L", f2(opn["P&L"].sum()))
    m2[2].metric("Closed trades", len(closed))
    m2[3].metric("Realised P/L", f2(closed["P&L"].sum()))
    st.caption("Current amount = latest close × quantity for open trades, and the exit price × quantity for closed trades.")
    st.dataframe(
        out[["Decision", "Symbol", "Status", "Entry Date", "Entry", "Stop", "Target 1", "Target 2", "Qty",
             "Days Held", "Price Date", "Invested", "Current Amount", "P&L", "P&L %", "R multiple", "Reason"]],
        hide_index=True, width="stretch",
        column_config={
            **{c: NUM2() for c in ["Entry", "Stop", "Target 1", "Target 2", "Invested", "Current Amount",
                                   "P&L", "P&L %", "R multiple"]},
            "Decision": st.column_config.TextColumn("Decision", width="small"),
            "Reason": st.column_config.TextColumn("Reason", width="large"),
        },
    )
    st.caption("Decision rules: 🔴 EXIT = stop-loss hit, or open more than 15 trading days (10+ if below +0.5R) "
               "without reliable profit. 🟢 BOOK PROFIT = Target 1 or Target 2 hit, or profit available after 15 days. "
               "🔵 HOLD = still between the stop and Target 1.")

    # ---- chart of an open trade
    st.markdown("#### Chart an open trade")
    if opn.empty:
        st.info("No open trades to chart.")
    else:
        k = st.selectbox(
            "Select an open trade", range(len(opn)),
            format_func=lambda i: f"{opn.at[i, 'Symbol']} | entry {opn.at[i, 'Entry Date']} | {opn.at[i, 'Qty']:g} @ {opn.at[i, 'Entry']:.2f}",
        )
        row = opn.iloc[k]
        plot_trade(row["Symbol"], row, hist[row["Symbol"]])


def render_scanner():
    st.subheader("📡 Daily Indian Equity Swing Trading Scanner")
    st.caption("Universe → daily data → indicators → BUY rules → score and rank → dashboard → trade monitoring. "
               "Educational tool, not financial advice.")
    t_dash, t_mon = st.tabs(["📊 Scanner dashboard", "📈 Trade monitoring"])
    with t_dash:
        render_scan_dashboard()
    with t_mon:
        render_trade_monitor()


# ----------------------------------------------------------------- must read
INDICATOR_HELP = """
#### Indicator formulas (all on **daily** candles)

| Indicator | Formula | What it tells you |
|---|---|---|
| **EMA n** (20 and 50) | `EMA_today = α × Close_today + (1 − α) × EMA_yesterday`, with `α = 2 / (n + 1)` | Smoothed trend. EMA 20 is the short-term trend, EMA 50 the medium-term trend. Recent days count more than old days. |
| **RSI 14** | `change = Close − previous Close`; `AvgGain` and `AvgLoss` are Wilder averages (α = 1/14) of the up-moves and down-moves; `RS = AvgGain / AvgLoss`; `RSI = 100 − 100 / (1 + RS)` | Momentum from 0 to 100. Above 50 means buyers have been stronger. Above about 70 is stretched; below 30 is weak. |
| **True Range** | `TR = max(High − Low, abs(High − previous Close), abs(Low − previous Close))` | One day's full price range, including overnight gaps. |
| **ATR 14** | Wilder average (α = 1/14) of True Range | Typical daily movement in rupees. Wide-moving stocks get wider stops. |
| **Average volume 20** | Simple average of the last 20 days' volume | Normal trading activity. |
| **Volume ratio** | `latest day's volume / Average volume 20` | Above 1.0 means busier than normal. 1.2 or more is treated as confirmation. |
| **Value traded** | `Close × Volume` (an approximation; Yahoo does not supply the exchange's traded value) | Money changing hands; used for liquidity. |
| **Swing high / swing low** | A day whose High (Low) is the highest (lowest) of the 5 days before it and the 5 days after it | Real turning points. A swing point is confirmed only after 5 further days, so it lags by about a week. |
| **Support** | The nearest swing low **below** the latest close; if none exists, the lowest low of the last 60 days | A price area where buyers stepped in before. |
| **Resistance** | The nearest swing high **above** the latest close; if none exists the stock is at its highs and there is no overhead resistance | A price area where sellers appeared before. |
"""

TRADE_PLAN_HELP = """
#### Trade-plan formulas

```
Entry          = latest close
Risk per share = ATR multiple × ATR 14           (default multiple 1.5)
Stop-loss      = Entry − Risk per share
Risk budget    = Trading capital × Risk per trade %
Quantity (risk)= floor(Risk budget / Risk per share)
Quantity (cap) = floor(Trading capital × Max position % / Entry)
Quantity       = the smaller of the two
Investment     = Quantity × Entry
Max loss       = Quantity × Risk per share        (never more than the risk budget)
```
Example: capital 100,000, risk 1%, entry 500, ATR 10, multiple 1.5. Risk per share is 15 and the stop is 485.
Budget 1,000 gives 66 shares by risk. The 25% cap allows 50 shares. So Quantity = 50, investment 25,000, max loss 750.
"""

DISCLAIMER_HELP = """
#### Limits you should know
- Prices come from **Yahoo Finance**. They are end-of-day, can be delayed or have gaps, and are not an official exchange feed.
  Closing prices are adjusted for stock splits but **not** for dividends.
- The entry price is the **latest close**. Your real fill tomorrow can differ (gaps, slippage). Brokerage, taxes and charges are ignored.
- The rules are a screening aid based on price and volume only. They do not know about results, news flow, promoters or valuation.
- If you run the app while the market is open, the latest candle is that day's live, incomplete candle.
- A 🟡 flag means the item could not be checked automatically. Verify it yourself (exchange announcements, surveillance lists).
- This is an educational tool, **not financial advice**. Past patterns do not guarantee future results.
"""


def must_read_portfolio():
    st.divider()
    with st.expander("📖 Must Read: how My Portfolio works", expanded=False):
        st.markdown("""
#### What you enter
Each row is one purchase: **symbol, amount (quantity), buy price per share, buy date**. The same stock can appear on several rows
(for example two purchases on different dates); each row is analysed separately and the Portfolio totals add them all up.
Use Yahoo Finance symbols: `RELIANCE.NS` (NSE), `RELIANCE.BO` (BSE), `AAPL` (US). You can edit, delete or add rows in the table,
and download or re-upload the list as CSV (columns `Name, Amount, Buy Price, Buy Date`).

#### Profit / loss formulas
```
Invested        = Buy price × Amount
Latest price    = most recent close Yahoo has (the last trading day, not necessarily today)
Current value   = Latest price × Amount
Profit / Loss   = Current value − Invested
P&L %           = Profit / Loss ÷ Invested × 100
Portfolio total = the sum of Invested, Current value and P&L over all rows
```

#### Analyse a stock
The chart shows daily closes from **90 days before your buy date** up to the latest available day. The red dashed line is your buy price
and the grey dotted line is the buy date. Where the price line is above the red line, that purchase is in profit.

#### Portfolio chart
- **Blue line:** portfolio value on each day = sum of `quantity × close` over every purchase **on or after its buy date**.
- **Red stepped line:** money invested so far; it steps up on each buy date.
- **Orange dots:** the buy dates. If you bought on a non-trading day, the dot sits on the next trading day.
- The gap between the blue and red lines is your profit or loss over time.
- Stocks Yahoo has no data for are left out and flagged with a warning.

#### Things to watch
- **Splits and bonuses:** Yahoo's close is adjusted for them. If a split or bonus happened after you bought, enter your buy price and quantity
  on the same post-split basis, otherwise the P&L will be wrong.
- Dividends received are not included in the P&L.
- Amounts are in the stock's own currency. Mixing Indian and foreign stocks adds different currencies together.
- Educational tool, not financial advice.
""")


def must_read_engine():
    st.divider()
    with st.expander("📖 Must Read: how the decision engine works", expanded=False):
        st.markdown("""
#### Purpose and method
This page checks **one stock or fund** against a **swing-trading** setup: buy after a pullback inside an uptrend and hold for roughly
**2 to 15 trading days**. It uses one year of daily candles, calculates the indicators, builds a trade plan, and then tests two sets of conditions.
Every condition shows 🟢 (passed), 🔴 (failed) or 🟡 (could not be checked) with the actual numbers behind it.
""")
        st.markdown(INDICATOR_HELP)
        st.markdown(TRADE_PLAN_HELP)
        st.markdown("""
In this tab the **target** is the nearest resistance. If there is no resistance above the price, the target is `Entry + 3 × ATR`.
`Risk : Reward = (Target − Entry) / (Entry − Stop-loss)`.

#### Level 1: mandatory conditions (all 6 must pass)
| # | Condition | Exact test |
|---|---|---|
| 1 | Price above 50 EMA | `Close > EMA 50` |
| 2 | 20 EMA above 50 EMA | `EMA 20 > EMA 50` (short-term trend stronger than medium-term) |
| 3 | RSI between 50 and 65 | `50 ≤ RSI 14 ≤ 65`: rising momentum that is not yet stretched |
| 4 | Bullish entry confirmation | Latest candle is green (`Close > Open`), `Close > previous Close`, and it closes in the **upper half** of its day range: `(Close − Low) / (High − Low) ≥ 0.5` |
| 5 | Minimum 1:2 risk/reward | `Risk : Reward ≥ 2` |
| 6 | Position size within the risk limit | The final quantity is at least 1 share. It is sized so that the loss at the stop never exceeds your risk budget and the position never exceeds your max position size |

#### Level 2: supporting conditions (improve trade quality)
| # | Condition | Exact test |
|---|---|---|
| 1 | Nifty market trend supportive | Nifty 50 `Close > its EMA 50` **and** `EMA 20 > EMA 50` (daily, 1 year). Applied to every instrument, including international funds |
| 2 | Volume at least 1.2 × average | `Volume ratio ≥ 1.2` |
| 3 | Higher highs and higher lows | The last two swing highs are rising **and** the last two swing lows are rising |
| 4 | No major negative corporate developments | Best effort: Yahoo's recent headlines are scanned for words such as fraud, probe, default, downgrade, penalty, lawsuit, bankruptcy, resignation, plunge. It cannot read exchange filings, so verify manually. 🟡 if the news feed is unavailable |
| 5 | Good liquidity | Average 20-day value traded ≥ your minimum (default 1 crore) |

#### Final verdict
- 🟢 **BUY:** all 6 Level 1 conditions pass **and** at least 3 of 5 Level 2 conditions pass.
- 🟡 **BUY (lower quality):** all 6 Level 1 pass but fewer than 3 Level 2. Consider a smaller size or waiting.
- 🔴 **NO TRADE:** any Level 1 condition failed.

#### Chart
Candlesticks (last 150 days) with EMA 20 (orange), EMA 50 (purple), support, entry, stop-loss and target lines.

#### Settings
Capital, risk per trade, max position size, the ATR multiple for the stop, and the liquidity minimum are in **Strategy settings**.
A higher ATR multiple gives a wider stop, a smaller quantity and a lower risk/reward.
""")
        st.markdown(DISCLAIMER_HELP)


def must_read_scanner():
    st.divider()
    show_timeframe(scanner_timeframe_rows(st.session_state.get("scan")), expanded=False)
    with st.expander("📖 Must Read: how the scanner and trade monitor work", expanded=False):
        st.markdown("""
#### Quick summary of the universe and decision rules
**Universe rules:** NSE main-board equity (EQ) and BSE main-board (groups A/B); SME, trade-for-trade, suspended/inactive, penny (equities only),
illiquid and short-history stocks are excluded. In ALL NSE+BSE dual-listed companies are scanned once on NSE.
**Decision:** BUY = all 6 mandatory conditions and score ≥ the minimum; WAIT = all mandatory but lower score, or exactly 1 failed (score ≥ 60);
REJECT = everything else. The score ranks stocks; it never overrides a failed mandatory rule.

#### Workflow
1. **Build the universe** you chose, apply the eligibility filters.
2. **Download one year of daily candles** for every eligible stock (batches of 100; results are cached for 6 hours).
3. **Calculate the indicators** and test the 6 mandatory conditions.
4. **Score** each stock out of 100, give a final flag (BUY / WAIT / REJECT) and **rank the BUYs**.
5. For the top BUYs, check news and earnings dates, then show the trade plan.
6. Add chosen BUYs to the **trade monitor** and follow them day by day.

Run the scan after the market closes. It runs only when you press **Run daily scan**.

#### Which stocks are scanned
| Universe option | Contents |
|---|---|
| NIFTY 50 / NIFTY100 / NIFTY200 / NIFTY500 | Constituents of the NSE index, read from NSE's index files |
| SENSEX | A built-in list of 30 companies. It may differ from the latest rebalancing |
| ALL NSE | Every NSE main-board equity (series EQ) |
| ALL BSE | Every BSE main-board company (groups A and B) |
| ALL NSE+BSE | NSE plus BSE-only companies. A company on both exchanges is scanned **once, on NSE** (matched by ISIN) to avoid duplicate signals |
| ETF / COMMODITY / INTERNATIONAL FUND ETF | NSE-listed ETFs and funds, grouped by name (gold, silver, Nasdaq, FANG+, Hang Seng and so on) |

**Excluded before scanning** (the dashboard lists the counts):
- SME, trade-for-trade and other non-main-board series
- Stocks with no data, or with **fewer trading days of history than your minimum** (setting *Min trading days of history required*, default 120)
- Inactive or suspended stocks: no candle in the 7 days before the latest market session
- **Penny stocks:** price below your minimum (default ₹20). Funds are exempt from this filter
- **Illiquid stocks:** average 20-day value traded below your minimum (default 1 crore)
- Anything on your uploaded exclusion or surveillance list. Surveillance status (ASM/GSM) is **not** fetched automatically
""")
        st.markdown(INDICATOR_HELP)
        st.markdown(TRADE_PLAN_HELP)
        st.markdown("""
In the scanner the targets are **multiples of the risk**: `Target 1 = Entry + 1 × Risk per share`, `Target 2 = Entry + 2 × Risk per share`.
The risk/reward rule passes when there is no resistance above, or the nearest resistance is at or above Target 2.

#### Mandatory conditions (all 6 needed for a BUY)
1. `Close > EMA 50`
2. `EMA 20 > EMA 50`
3. `50 ≤ RSI 14 ≤ 65`
4. Bullish candle: green, closes above the previous close, closes in the upper half of its range
5. Risk/reward of at least 1:2 (resistance not below Target 2)
6. Position size: at least 1 share after applying the risk budget and the max-position cap

#### The 100-point score
The score **ranks** stocks. It never rescues a stock that fails a mandatory rule.

| Part | Max | How it is calculated |
|---|---|---|
| Trend strength | 25 | 5 if `Close > EMA 20` + 5 if `Close > EMA 50` + 5 if `EMA 20 > EMA 50` + 5 if EMA 50 is higher than 10 days ago + up to 5 for the EMA 20 / EMA 50 gap: `5 × min(gap % / 5, 1)` |
| RSI momentum | 15 | `15 × (1 − abs(RSI − 57.5) / 12)`, never below 0. Best at RSI 57.5; falls toward the edges of the 50 to 65 band |
| Volume confirmation | 20 | `20 × clip((Volume ratio − 0.8) / 1.0, 0, 1)`. 0 at 0.8×, full marks at 1.8× or more |
| Price action / breakout | 20 | Breakout: 8 if the close is above the highest High of the previous 20 sessions, 4 if within 3% of it. Candle: 3 green + 2 closes above previous close + 3 closes in upper half. Structure: 4 for higher highs **and** higher lows, 2 for one of them |
| Market trend | 10 | 5 if Nifty `Close > EMA 50` + 5 if Nifty `EMA 20 > EMA 50` (0 if Nifty data is unavailable) |
| Liquidity | 10 | `5 + 5 × clip(log10(avg value traded / your minimum), 0, 1)`. 5 at the minimum, 10 at ten times the minimum or more |

**Class:** 80 to 100 Strong candidate, 70 to 79 Good candidate, 60 to 69 Watchlist, below 60 Reject.

#### Final decision flag
| Flag | Rule |
|---|---|
| 🟢 **BUY** | All 6 mandatory conditions pass **and** score ≥ your minimum for BUY (default 70) |
| 🟡 **WAIT** | Almost qualified: all mandatory pass but the score is between 60 and the BUY minimum, **or** exactly one mandatory condition failed with a score of 60 or more. The Reason column says which |
| 🔴 **REJECT** | Everything else: two or more mandatory failures, or a score below 60 |

BUYs are ranked by score (ties broken by volume ratio). The **master table** lists every scanned stock with its flag, score, class, key indicators,
mandatory conditions passed (for example `5/6`) and the reason.

#### News and earnings flags (top BUYs only)
- **News:** 🔴 if a recent Yahoo headline contains a negative keyword (it is shown), 🟢 if none found, 🟡 if the feed is unavailable.
- **Earnings:** 🔴 if the next earnings date falls within the 15-day holding window, 🟢 otherwise, 🟡 if unavailable.
These flags are information only; they do not change the BUY / WAIT / REJECT decision. Check exchange announcements before you trade.

#### Trade monitor
Add trades from the scanner, type one in on a single line (stock, entry date, entry price, quantity, stop-loss, two targets),
or load a CSV (`Symbol, Entry Date, Entry, Stop, Target 1, Target 2, Qty`). You can edit the list, or delete trades with **Delete selected**.
**Refresh latest prices** clears the cached prices and downloads them again.
For each trade, every daily candle **after the entry date** is checked in order:
- **Stopped out:** the day's Low touched the stop-loss. The exit price is the stop, or that day's Open if it gapped below the stop.
- **Target 2 hit:** the day's High reached Target 2 (exit at Target 2).
- **Open, Target 1 reached:** High touched Target 1 but the trade is still running.
- **Time-stop: review:** still open after more than 15 trading days.
- If the stop and a target fall on the **same day**, the stop is assumed to have come first (conservative).

```
P&L        = (Exit price, or latest close if still open − Entry) × Quantity
P&L %      = (Exit price or latest close ÷ Entry − 1) × 100
R multiple = (Exit price or latest close − Entry) ÷ (Entry − Stop)
```
An R multiple of +2 means the trade made twice the amount risked; −1 means the full risk was lost.
The monitor uses daily candles only, so intraday order of events is unknown. The list is kept for the session; download it to keep it.

**Decision column (first) and Reason (last):** every trade gets one of three decisions.

| Decision | When it applies |
|---|---|
| 🔴 **EXIT** | The stop-loss was hit; **or** the trade has been open more than 15 trading days without reliable profit (below +1R and Target 1 not reached); **or** it has been open 10 or more trading days and is still below +0.5R (the setup has stalled) |
| 🟢 **BOOK PROFIT** | Target 2 was hit (trade closed); **or** Target 1 was hit (book part profit and move the stop to entry); **or** the trade is older than 15 days but shows at least +1R |
| 🔵 **HOLD** | None of the above: the price is still between the stop-loss and Target 1 and the trade is younger than the time limits |

The checks run in that order for each trade, and the Reason column states the exact trigger, such as *Stop-loss hit on 03 Dec 2026* or *Target 1 hit on 05 Dec 2026*.
Closed trades show the decision that closed them. The decision is based on daily candles and is a guide, not an order.

**Summary figures (all monitored trades):**
```
Total invested = sum of (Entry × Quantity)
Current amount = sum of (Exit price for closed trades, latest close for open trades) × Quantity
Current P/L    = Current amount − Total invested
P/L %          = Current P/L ÷ Total invested × 100
```
**Open-trade chart:** daily candles for the last 120 trading days (longer if the entry is older) with the entry point, entry line, stop-loss, Target 1 and Target 2.
""")
        st.markdown(DISCLAIMER_HELP)


if page == NAV[0]:
    render_my_portfolio()
    must_read_portfolio()
elif page == NAV[1]:
    render_decision_engine()
    must_read_engine()
else:
    render_scanner()
    must_read_scanner()
