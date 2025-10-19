# Predicting-Stock-Prices-using-Pandas-and-Sklearn
Precision-first ML backtest for MSFT: trains a classifier to predict tomorrow’s close from today’s data and only buys on high-confidence “up” signals. Walk-forward evaluation, precision as the primary metric.


MSFT Price-Action ML — Precision-First Backtest

A reproducible notebook that downloads Microsoft (MSFT) daily prices from Yahoo Finance, engineers today-only features, and trains a classifier to predict tomorrow’s close direction. We act only on “UP” predictions and optimize for precision to avoid costly false positives. Educational only—not financial advice.

Method

Data: yfinance → MSFT OHLCV

Label: Target = 1 if Close(t+1) > Close(t), else 0

Features: rolling returns/volatility, MAs, momentum (no leakage)

Model: scikit-learn classifier + threshold tuning for high precision

Backtest: expanding (walk-forward) split; 1-day hold PnL

Why Precision?

We buy only on predicted UP days. High precision ⇒ fewer losing trades. We accept low recall (missed winners) to minimize drawdowns.

Repo
├─ Main Code.ipynb
├─ README.md
└─ requirements.txt

Setup
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

Run
jupyter lab   # or: jupyter notebook


Edit the parameters cell (ticker, thresholds, windows) and run all cells.

Backtesting Notes

Expanding window (no future leakage)

Metrics: precision, confusion matrix, trade count, simple PnL

Optional threshold sweep to trade only high-confidence UPs

Extensions

Add indicators (ta), try RF/XGBoost/LightGBM

Cost/slippage modeling

Probability calibration; PR curve

Multi-asset and time-series CV

License

MIT (change as you prefer)

Tags: machine-learning backtesting stocks yfinance scikit-learn time-series precision-recall
