# SE

Streamlit app to track stock purchases, chart them and see profit or loss.

## Run

    pip install -r requirements.txt
    streamlit run app.py

## Use

1. Add stocks in the sidebar: symbol, amount (quantity), buy price and buy date.
2. Or upload a CSV saved earlier. Columns: `Name, Amount, Buy Price, Buy Date`.
3. Download your list any time so you can reload it next session.
4. Pick a stock. SE fetches data from 3 months before the buy date to today,
   plots the close price with a red line at your buy price, and shows P&L
   against the latest close.

Use Yahoo Finance symbols: `RELIANCE.NS` (NSE), `RELIANCE.BO` (BSE), `AAPL` (US).
