"""Weekly (Monday-cadence) historical backtest for TradingAgents.

The agent is called once per Monday over a 5-year window. On each call the
framework is given only the simulated "current date", so the underlying data
tools filter out anything after that date — the agent cannot see the future.

The backtester itself holds the full price history (that is its job, not the
agent's) and marks the portfolio to market at the next trading session's open
to avoid look-ahead in execution as well.

LLM: Qwen 3.6 for both deep and quick thinking (requires DASHSCOPE_API_KEY).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf
from dotenv import load_dotenv

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.trading_graph import TradingAgentsGraph


BUY_SIGNALS = {"BUY", "OVERWEIGHT"}
SELL_SIGNALS = {"SELL", "UNDERWEIGHT"}
HOLD_SIGNALS = {"HOLD"}


def build_config() -> dict:
    config = DEFAULT_CONFIG.copy()
    config["llm_provider"] = "ollama"
    config["deep_think_llm"] = "qwen3.6:latest"
    config["quick_think_llm"] = "qwen3.6:latest"
    config["backend_url"] = "http://localhost:11434/v1"
    config["max_debate_rounds"] = 1
    config["max_risk_discuss_rounds"] = 1
    return config


def mondays_between(start: date, end: date):
    d = start + timedelta(days=(7 - start.weekday()) % 7)  # advance to Monday
    while d <= end:
        yield d
        d += timedelta(days=7)


def load_price_history(ticker: str, start: date, end: date) -> pd.DataFrame:
    """Download daily OHLC for the full window once."""
    # Pad the end by a week so we can look up the execution open after the
    # final Monday.
    df = yf.download(
        ticker,
        start=start.isoformat(),
        end=(end + timedelta(days=10)).isoformat(),
        auto_adjust=True,
        progress=False,
    )
    if df.empty:
        raise RuntimeError(f"No price data returned for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df


def next_trading_open(prices: pd.DataFrame, after: date) -> Optional[tuple[pd.Timestamp, float]]:
    """Return (timestamp, open price) of the first trading session strictly after `after`."""
    ts = pd.Timestamp(after)
    future = prices.loc[prices.index > ts]
    if future.empty:
        return None
    first = future.iloc[0]
    return future.index[0], float(first["Open"])


def latest_close_on_or_before(prices: pd.DataFrame, d: date) -> Optional[float]:
    ts = pd.Timestamp(d)
    past = prices.loc[prices.index <= ts]
    if past.empty:
        return None
    return float(past.iloc[-1]["Close"])


def normalize_signal(raw: str) -> str:
    if not raw:
        return "HOLD"
    token = raw.strip().upper().split()[0].strip(".,:;!?")
    if token in BUY_SIGNALS:
        return "BUY"
    if token in SELL_SIGNALS:
        return "SELL"
    return "HOLD"


@dataclass
class Portfolio:
    cash: float
    shares: float = 0.0
    trade_log: list = field(default_factory=list)

    def value(self, price: float) -> float:
        return self.cash + self.shares * price

    def go_long(self, ts: pd.Timestamp, price: float):
        if self.cash <= 0 or price <= 0:
            return
        qty = self.cash / price
        self.shares += qty
        self.cash = 0.0
        self.trade_log.append({"time": ts.isoformat(), "side": "BUY", "price": price, "qty": qty})

    def go_flat(self, ts: pd.Timestamp, price: float):
        if self.shares <= 0 or price <= 0:
            return
        proceeds = self.shares * price
        qty = self.shares
        self.cash += proceeds
        self.shares = 0.0
        self.trade_log.append({"time": ts.isoformat(), "side": "SELL", "price": price, "qty": qty})


def max_drawdown(equity: pd.Series) -> float:
    roll_max = equity.cummax()
    dd = equity / roll_max - 1.0
    return float(dd.min())


def sharpe_weekly(equity: pd.Series) -> float:
    rets = equity.pct_change().dropna()
    if rets.std() == 0 or len(rets) < 2:
        return 0.0
    return float((rets.mean() / rets.std()) * math.sqrt(52))


def run_backtest(
    ticker: str,
    start: date,
    end: date,
    initial_cash: float,
    results_path: Path,
    decisions_cache: Path,
) -> dict:
    config = build_config()
    # Crypto tickers (e.g. BTC-USD) have no fundamentals / insider data, so
    # drop analysts that would only produce noise or errors for them.
    if ticker.upper().endswith("-USD"):
        analysts = ["market", "social", "news"]
    else:
        analysts = ["market", "social", "news", "fundamentals"]
    ta = TradingAgentsGraph(selected_analysts=analysts, debug=False, config=config)

    prices = load_price_history(ticker, start, end)

    # Resume from a prior run if the user re-runs after a crash.
    cached: dict[str, str] = {}
    if decisions_cache.exists():
        cached = json.loads(decisions_cache.read_text())

    portfolio = Portfolio(cash=initial_cash)
    equity_rows = []

    for monday in mondays_between(start, end):
        iso = monday.isoformat()
        try:
            if iso in cached:
                raw_decision = cached[iso]
            else:
                _, raw_decision = ta.propagate(ticker, iso)
                cached[iso] = raw_decision
                decisions_cache.write_text(json.dumps(cached, indent=2))
        except Exception as e:  # network / LLM failure — skip the week
            print(f"[{iso}] propagate failed: {e}")
            continue

        signal = normalize_signal(raw_decision)
        execution = next_trading_open(prices, monday)
        if execution is None:
            print(f"[{iso}] no future trading session available")
            break
        exec_ts, exec_price = execution

        if signal == "BUY":
            portfolio.go_long(exec_ts, exec_price)
        elif signal == "SELL":
            portfolio.go_flat(exec_ts, exec_price)
        # HOLD → no change

        mark_price = latest_close_on_or_before(prices, monday) or exec_price
        equity_rows.append(
            {
                "monday": iso,
                "signal": signal,
                "raw_decision": raw_decision,
                "exec_time": exec_ts.isoformat(),
                "exec_price": exec_price,
                "mark_price": mark_price,
                "cash": portfolio.cash,
                "shares": portfolio.shares,
                "equity": portfolio.value(mark_price),
            }
        )
        print(
            f"[{iso}] {signal:4s} exec@{exec_price:.2f} equity={portfolio.value(mark_price):,.2f}"
        )

    results_path.mkdir(parents=True, exist_ok=True)
    equity_df = pd.DataFrame(equity_rows)
    equity_df.to_csv(results_path / "equity.csv", index=False)
    pd.DataFrame(portfolio.trade_log).to_csv(results_path / "trades.csv", index=False)

    # Benchmark: buy-and-hold the same ticker over the same window.
    first_open = next_trading_open(prices, start - timedelta(days=1))
    last_close = latest_close_on_or_before(prices, end)
    buy_hold_return = (last_close / first_open[1]) - 1.0 if first_open and last_close else float("nan")

    if equity_df.empty:
        summary = {"error": "no weeks executed"}
    else:
        eq = equity_df.set_index("monday")["equity"]
        total_return = eq.iloc[-1] / initial_cash - 1.0
        years = (end - start).days / 365.25
        cagr = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0.0
        summary = {
            "ticker": ticker,
            "start": start.isoformat(),
            "end": end.isoformat(),
            "initial_cash": initial_cash,
            "final_equity": float(eq.iloc[-1]),
            "total_return": float(total_return),
            "cagr": float(cagr),
            "max_drawdown": max_drawdown(eq),
            "sharpe_weekly_annualized": sharpe_weekly(eq),
            "buy_and_hold_return": float(buy_hold_return),
            "weeks": int(len(eq)),
            "trades": int(len(portfolio.trade_log)),
        }

    (results_path / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    today = date.today()
    p = argparse.ArgumentParser(description="5-year weekly TradingAgents backtest (Qwen 3.6)")
    p.add_argument("--ticker", default="NVDA")
    p.add_argument("--end", default=today.isoformat(), help="YYYY-MM-DD, default today")
    p.add_argument("--years", type=int, default=5)
    p.add_argument("--cash", type=float, default=100_000.0)
    p.add_argument("--results-dir", default="./backtest_results")
    return p.parse_args()


def main():
    load_dotenv()
    args = parse_args()
    end = datetime.strptime(args.end, "%Y-%m-%d").date()
    start = end - timedelta(days=365 * args.years)
    results_path = Path(args.results_dir) / f"{args.ticker}_{start}_{end}"
    decisions_cache = results_path / "decisions.json"
    results_path.mkdir(parents=True, exist_ok=True)
    run_backtest(args.ticker, start, end, args.cash, results_path, decisions_cache)


if __name__ == "__main__":
    main()
