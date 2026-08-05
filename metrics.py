"""
Risk and performance statistics for grid backtests.

All ratios are computed from cash-consistent closed-trade PnL and the
equity curve. Infinite profit factor is avoided by reporting None / nan
only when there are literally zero losing trades (and is printed clearly).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from position import ClosedTrade, EquitySnapshot
from portfolio import Portfolio


@dataclass
class BacktestMetrics:
    """Full suite of performance and risk statistics."""

    # Core PnL
    net_profit: float
    return_pct: float
    initial_capital: float
    final_equity: float

    # Drawdowns
    max_drawdown_pct: float
    maximum_floating_drawdown_pct: float
    largest_unrealized_loss: float

    # Inventory / capital
    largest_inventory_size: float
    maximum_capital_deployed: float
    lowest_cash_balance: float
    average_position_size: float
    average_open_positions: float
    average_exposure_pct: float

    # Holding times (minutes)
    average_holding_time: float
    median_holding_time: float

    # Trade stats
    number_of_grid_cycles: int
    win_rate: float
    loss_rate: float
    profit_factor: float
    expectancy: float
    largest_winner: float
    largest_loser: float
    average_winner: float
    average_loser: float
    recovery_factor: float

    # Risk-adjusted
    sharpe_ratio: float
    sortino_ratio: float

    # Meta
    total_bars: int
    rejected_buys: int
    open_positions_at_end: int
    execution_mode: str
    period_start: str
    period_end: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialise metrics to a JSON-friendly dict."""
        out: Dict[str, Any] = {}
        for k, v in asdict(self).items():
            if isinstance(v, float):
                if math.isnan(v) or math.isinf(v):
                    out[k] = None
                else:
                    out[k] = v
            else:
                out[k] = v
        return out

    def print_summary(self) -> None:
        """Pretty-print all required risk statistics."""
        def fmt_money(x: float) -> str:
            return f"${x:,.2f}"

        def fmt_pct(x: float) -> str:
            if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
                return "n/a"
            return f"{x:.2f}%"

        def fmt_num(x: float, digits: int = 4) -> str:
            if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
                return "n/a"
            return f"{x:.{digits}f}"

        pf = self.profit_factor
        pf_str = "n/a (no losing trades)" if (math.isinf(pf) or math.isnan(pf)) else f"{pf:.4f}"

        lines = [
            "",
            "=" * 64,
            "BACKTEST RESULTS (realistic simulator)",
            "=" * 64,
            f"Period                     : {self.period_start} → {self.period_end}",
            f"Execution mode             : {self.execution_mode}",
            f"Bars                       : {self.total_bars:,}",
            "-" * 64,
            f"Net Profit                 : {fmt_money(self.net_profit)}",
            f"Return %                   : {fmt_pct(self.return_pct)}",
            f"Initial Capital            : {fmt_money(self.initial_capital)}",
            f"Final Equity               : {fmt_money(self.final_equity)}",
            "-" * 64,
            f"Max Drawdown %             : {fmt_pct(self.max_drawdown_pct)}",
            f"Maximum floating drawdown  : {fmt_pct(self.maximum_floating_drawdown_pct)}",
            f"Largest unrealized loss    : {fmt_money(self.largest_unrealized_loss)}",
            "-" * 64,
            f"Largest inventory size     : {self.largest_inventory_size:.6f} base",
            f"Maximum capital deployed   : {fmt_money(self.maximum_capital_deployed)}",
            f"Lowest cash balance        : {fmt_money(self.lowest_cash_balance)}",
            f"Average holding time       : {fmt_num(self.average_holding_time, 2)} min",
            f"Median holding time        : {fmt_num(self.median_holding_time, 2)} min",
            f"Average position size      : {fmt_money(self.average_position_size)}",
            f"Average open positions     : {fmt_num(self.average_open_positions, 2)}",
            f"Average exposure %         : {fmt_pct(self.average_exposure_pct)}",
            "-" * 64,
            f"Sharpe Ratio               : {fmt_num(self.sharpe_ratio, 4)}",
            f"Sortino Ratio              : {fmt_num(self.sortino_ratio, 4)}",
            f"Profit Factor              : {pf_str}",
            f"Expectancy                 : {fmt_money(self.expectancy)}",
            f"Win Rate                   : {fmt_pct(self.win_rate)}",
            f"Loss Rate                  : {fmt_pct(self.loss_rate)}",
            f"Largest Winner             : {fmt_money(self.largest_winner)}",
            f"Largest Loser              : {fmt_money(self.largest_loser)}",
            f"Average Winner             : {fmt_money(self.average_winner)}",
            f"Average Loser              : {fmt_money(self.average_loser)}",
            f"Recovery Factor            : {fmt_num(self.recovery_factor, 4)}",
            f"Grid cycles completed      : {self.number_of_grid_cycles:,}",
            f"Rejected buys (limits)     : {self.rejected_buys:,}",
            f"Open positions at end      : {self.open_positions_at_end}",
            "-" * 64,
            "Note: high win rate is expected for fixed grids — a level only",
            "closes as a normal cycle when price recovers to the sell target",
            "(by construction a small win). Losers are mostly force-closes of",
            "underwater inventory. Prefer profit factor, expectancy, max DD,",
            "and net profit over win rate for this strategy type.",
            "=" * 64,
            "",
        ]
        print("\n".join(lines))


def equity_curve_to_df(snapshots: Sequence[EquitySnapshot]) -> pd.DataFrame:
    """Convert equity snapshots to a time-indexed DataFrame."""
    if not snapshots:
        return pd.DataFrame(
            columns=[
                "equity", "cash", "invested", "unrealized_pnl",
                "open_positions", "exposure_pct", "inventory_qty", "mark_price",
            ]
        )
    rows = [
        {
            "time": s.timestamp,
            "equity": s.equity,
            "cash": s.cash,
            "invested": s.invested,
            "unrealized_pnl": s.unrealized_pnl,
            "open_positions": s.open_positions,
            "exposure_pct": s.exposure_pct,
            "inventory_qty": s.inventory_qty,
            "mark_price": s.mark_price,
        }
        for s in snapshots
    ]
    df = pd.DataFrame(rows).set_index("time")
    return df


def trades_to_df(trades: Sequence[ClosedTrade]) -> pd.DataFrame:
    """Convert closed trades to a DataFrame."""
    if not trades:
        return pd.DataFrame(
            columns=[
                "level", "qty", "entry_price", "exit_price", "entry_time",
                "exit_time", "buy_commission", "sell_commission", "buy_cost",
                "sell_value", "pnl", "holding_minutes", "sell_target",
                "execution_mode", "return_pct",
            ]
        )
    rows = []
    for t in trades:
        rows.append(
            {
                "level": t.level,
                "qty": t.qty,
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "entry_time": t.entry_time,
                "exit_time": t.exit_time,
                "buy_commission": t.buy_commission,
                "sell_commission": t.sell_commission,
                "buy_cost": t.buy_cost,
                "sell_value": t.sell_value,
                "pnl": t.pnl,
                "holding_minutes": t.holding_minutes,
                "sell_target": t.sell_target,
                "execution_mode": t.execution_mode,
                "return_pct": t.return_pct,
            }
        )
    return pd.DataFrame(rows)


def daily_returns_from_equity(equity_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily returns from the equity curve.

    Uses last equity observation of each calendar day.
    """
    if equity_df.empty:
        return pd.DataFrame(columns=["equity", "daily_return"])
    daily = equity_df["equity"].resample("1D").last().dropna()
    out = pd.DataFrame({"equity": daily})
    out["daily_return"] = out["equity"].pct_change()
    return out


def max_drawdown_pct(equity: pd.Series) -> float:
    """
    Maximum peak-to-trough drawdown as a percentage (negative or zero).

    Returns the most negative drawdown * 100 (e.g. -12.5 for 12.5% DD).
    """
    if equity.empty:
        return 0.0
    peak = equity.cummax()
    dd = (equity - peak) / peak.replace(0, np.nan)
    return float(dd.min() * 100.0) if len(dd) else 0.0


def sharpe_ratio(daily_returns: pd.Series, periods_per_year: int = 365) -> float:
    """
    Annualised Sharpe ratio from daily returns (risk-free = 0).

    Args:
        daily_returns: Series of simple daily returns.
        periods_per_year: 365 for crypto, 252 for equities.
    """
    r = daily_returns.dropna()
    if len(r) < 2:
        return float("nan")
    std = float(r.std(ddof=1))
    if std == 0 or math.isnan(std):
        return float("nan")
    return float(r.mean() / std * math.sqrt(periods_per_year))


def sortino_ratio(daily_returns: pd.Series, periods_per_year: int = 365) -> float:
    """
    Annualised Sortino ratio using downside deviation (risk-free = 0).
    """
    r = daily_returns.dropna()
    if len(r) < 2:
        return float("nan")
    downside = r[r < 0]
    if len(downside) == 0:
        # No downside observations
        return float("inf") if float(r.mean()) > 0 else float("nan")
    down_std = float(downside.std(ddof=1))
    if down_std == 0 or math.isnan(down_std):
        return float("nan")
    return float(r.mean() / down_std * math.sqrt(periods_per_year))


def compute_metrics(
    portfolio: Portfolio,
    snapshots: Sequence[EquitySnapshot],
    execution_mode: str,
    period_start: datetime,
    period_end: datetime,
    total_bars: int,
) -> BacktestMetrics:
    """
    Compute the full institutional metrics suite.

    Args:
        portfolio: Final portfolio state (includes closed trades + trackers).
        snapshots: Equity curve snapshots.
        execution_mode: Mode label for reporting.
        period_start: First bar timestamp.
        period_end: Last bar timestamp.
        total_bars: Number of bars processed.

    Returns:
        BacktestMetrics instance.
    """
    equity_df = equity_curve_to_df(snapshots)
    trades = portfolio.closed_trades
    pnls = np.array([t.pnl for t in trades], dtype=float) if trades else np.array([])
    holdings = (
        np.array([t.holding_minutes for t in trades], dtype=float) if trades else np.array([])
    )

    initial = portfolio.initial_capital
    final_eq = float(equity_df["equity"].iloc[-1]) if not equity_df.empty else initial
    net_profit = final_eq - initial
    return_pct = (final_eq / initial - 1.0) * 100.0 if initial > 0 else 0.0

    mdd = max_drawdown_pct(equity_df["equity"]) if not equity_df.empty else 0.0

    n_cycles = len(trades)
    winners = pnls[pnls > 0] if len(pnls) else np.array([])
    losers = pnls[pnls < 0] if len(pnls) else np.array([])
    flats = pnls[pnls == 0] if len(pnls) else np.array([])

    win_rate = (len(winners) / n_cycles * 100.0) if n_cycles else 0.0
    loss_rate = (len(losers) / n_cycles * 100.0) if n_cycles else 0.0

    gross_profit = float(winners.sum()) if len(winners) else 0.0
    gross_loss = float(abs(losers.sum())) if len(losers) else 0.0
    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = float("inf")
    else:
        profit_factor = float("nan")

    expectancy = float(pnls.mean()) if n_cycles else 0.0
    largest_winner = float(winners.max()) if len(winners) else 0.0
    largest_loser = float(losers.min()) if len(losers) else 0.0
    average_winner = float(winners.mean()) if len(winners) else 0.0
    average_loser = float(losers.mean()) if len(losers) else 0.0

    # Recovery factor = net profit / |max drawdown in $ of peak|
    if not equity_df.empty:
        peak = equity_df["equity"].cummax()
        dd_dollars = (peak - equity_df["equity"]).max()
        recovery = (net_profit / dd_dollars) if dd_dollars > 0 else float("nan")
    else:
        recovery = float("nan")

    avg_hold = float(holdings.mean()) if len(holdings) else 0.0
    med_hold = float(np.median(holdings)) if len(holdings) else 0.0

    avg_pos_size = (
        float(np.mean([t.buy_cost for t in trades])) if trades else 0.0
    )
    avg_open = (
        float(equity_df["open_positions"].mean()) if not equity_df.empty else 0.0
    )
    avg_exp = (
        float(equity_df["exposure_pct"].mean() * 100.0) if not equity_df.empty else 0.0
    )

    daily = daily_returns_from_equity(equity_df)
    sh = sharpe_ratio(daily["daily_return"]) if not daily.empty else float("nan")
    so = sortino_ratio(daily["daily_return"]) if not daily.empty else float("nan")

    return BacktestMetrics(
        net_profit=net_profit,
        return_pct=return_pct,
        initial_capital=initial,
        final_equity=final_eq,
        max_drawdown_pct=mdd,
        maximum_floating_drawdown_pct=portfolio.max_floating_drawdown * 100.0,
        largest_unrealized_loss=portfolio.largest_unrealized_loss,
        largest_inventory_size=portfolio.largest_inventory_qty,
        maximum_capital_deployed=portfolio.max_capital_deployed_seen,
        lowest_cash_balance=portfolio.lowest_cash_seen,
        average_position_size=avg_pos_size,
        average_open_positions=avg_open,
        average_exposure_pct=avg_exp,
        average_holding_time=avg_hold,
        median_holding_time=med_hold,
        number_of_grid_cycles=n_cycles,
        win_rate=win_rate,
        loss_rate=loss_rate,
        profit_factor=profit_factor,
        expectancy=expectancy,
        largest_winner=largest_winner,
        largest_loser=largest_loser,
        average_winner=average_winner,
        average_loser=average_loser,
        recovery_factor=float(recovery) if recovery == recovery else float("nan"),
        sharpe_ratio=sh,
        sortino_ratio=so,
        total_bars=total_bars,
        rejected_buys=portfolio.rejected_buys,
        open_positions_at_end=portfolio.open_count(),
        execution_mode=execution_mode,
        period_start=str(period_start),
        period_end=str(period_end),
    )


def export_results(
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    metrics: BacktestMetrics,
    output_dir: str | Path = ".",
) -> Dict[str, Path]:
    """
    Write equity_curve.csv, trades.csv, daily_returns.csv, summary.json.

    Args:
        equity_df: Equity curve.
        trades_df: Closed trades.
        daily_df: Daily returns.
        metrics: Summary metrics.
        output_dir: Destination directory.

    Returns:
        Mapping of artifact name → path.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths = {
        "equity_curve": out / "equity_curve.csv",
        "trades": out / "trades.csv",
        "daily_returns": out / "daily_returns.csv",
        "summary": out / "summary.json",
    }

    equity_df.to_csv(paths["equity_curve"])
    trades_df.to_csv(paths["trades"], index=False)
    daily_df.to_csv(paths["daily_returns"])
    with open(paths["summary"], "w", encoding="utf-8") as f:
        json.dump(metrics.to_dict(), f, indent=2, default=str)

    return paths
