"""
Chart generation for grid backtest diagnostics.

Produces:
  - Equity curve
  - Drawdown chart
  - Exposure over time
  - Cash vs invested capital
  - Histogram of trade returns
  - Distribution of holding times
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _setup_style() -> None:
    """Apply a clean, readable matplotlib style."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
        }
    )


def plot_equity_curve(equity_df: pd.DataFrame, path: Path) -> None:
    """Plot portfolio equity over time."""
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(equity_df.index, equity_df["equity"], color="#1f77b4", lw=1.2)
    ax.set_title("Equity Curve")
    ax.set_ylabel("Equity (USDT)")
    ax.set_xlabel("Time")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_drawdown(equity_df: pd.DataFrame, path: Path) -> None:
    """Plot underwater (drawdown) chart."""
    peak = equity_df["equity"].cummax()
    dd = (equity_df["equity"] - peak) / peak * 100.0
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.fill_between(dd.index, dd.values, 0, color="#d62728", alpha=0.45)
    ax.plot(dd.index, dd.values, color="#8b0000", lw=0.8)
    ax.set_title("Drawdown (%)")
    ax.set_ylabel("Drawdown %")
    ax.set_xlabel("Time")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_exposure(equity_df: pd.DataFrame, path: Path) -> None:
    """Plot portfolio exposure percentage over time."""
    fig, ax = plt.subplots(figsize=(14, 4))
    exp = equity_df["exposure_pct"] * 100.0
    ax.plot(equity_df.index, exp, color="#ff7f0e", lw=0.9)
    ax.set_title("Exposure Over Time")
    ax.set_ylabel("Exposure %")
    ax.set_xlabel("Time")
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_cash_vs_invested(equity_df: pd.DataFrame, path: Path) -> None:
    """Plot cash versus mark-to-market invested capital."""
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(equity_df.index, equity_df["cash"], label="Cash", color="#2ca02c", lw=1.0)
    ax.plot(
        equity_df.index,
        equity_df["invested"],
        label="Invested (MTM)",
        color="#9467bd",
        lw=1.0,
    )
    ax.set_title("Cash vs Invested Capital")
    ax.set_ylabel("USDT")
    ax.set_xlabel("Time")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_trade_returns_hist(trades_df: pd.DataFrame, path: Path) -> None:
    """Histogram of closed-trade PnL (USDT) and return %."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    if trades_df.empty:
        for ax in axes:
            ax.text(0.5, 0.5, "No closed trades", ha="center", va="center")
            ax.set_axis_off()
    else:
        axes[0].hist(trades_df["pnl"], bins=50, color="#1f77b4", edgecolor="white")
        axes[0].set_title("Histogram of Trade PnL (USDT)")
        axes[0].set_xlabel("PnL (USDT)")
        axes[0].set_ylabel("Count")
        axes[0].axvline(0, color="black", lw=0.8, ls="--")

        rets = trades_df["return_pct"] * 100.0
        axes[1].hist(rets, bins=50, color="#ff7f0e", edgecolor="white")
        axes[1].set_title("Histogram of Trade Returns (%)")
        axes[1].set_xlabel("Return %")
        axes[1].set_ylabel("Count")
        axes[1].axvline(0, color="black", lw=0.8, ls="--")

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_holding_times(trades_df: pd.DataFrame, path: Path) -> None:
    """Distribution of holding times in minutes (and hours)."""
    fig, ax = plt.subplots(figsize=(10, 4))
    if trades_df.empty:
        ax.text(0.5, 0.5, "No closed trades", ha="center", va="center")
        ax.set_axis_off()
    else:
        hours = trades_df["holding_minutes"] / 60.0
        ax.hist(hours, bins=50, color="#17becf", edgecolor="white")
        ax.set_title("Distribution of Holding Times")
        ax.set_xlabel("Holding time (hours)")
        ax.set_ylabel("Count")
        med = float(np.median(hours))
        ax.axvline(med, color="red", ls="--", lw=1.0, label=f"Median={med:.2f}h")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def generate_all_charts(
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    output_dir: str | Path = ".",
) -> Dict[str, Path]:
    """
    Generate all diagnostic charts and save them under ``output_dir``.

    Args:
        equity_df: Equity curve with cash/invested/exposure columns.
        trades_df: Closed trades with pnl, return_pct, holding_minutes.
        output_dir: Destination directory.

    Returns:
        Mapping of chart name → file path.
    """
    _setup_style()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths = {
        "equity_curve": out / "chart_equity_curve.png",
        "drawdown": out / "chart_drawdown.png",
        "exposure": out / "chart_exposure.png",
        "cash_vs_invested": out / "chart_cash_vs_invested.png",
        "trade_returns": out / "chart_trade_returns_hist.png",
        "holding_times": out / "chart_holding_times.png",
    }

    if equity_df.empty:
        # Still create empty placeholders? Prefer skip with message.
        print("Warning: empty equity curve — charts skipped.")
        return {}

    plot_equity_curve(equity_df, paths["equity_curve"])
    plot_drawdown(equity_df, paths["drawdown"])
    plot_exposure(equity_df, paths["exposure"])
    plot_cash_vs_invested(equity_df, paths["cash_vs_invested"])
    plot_trade_returns_hist(trades_df, paths["trade_returns"])
    plot_holding_times(trades_df, paths["holding_times"])

    print("Charts saved:")
    for name, p in paths.items():
        print(f"  {name}: {p}")

    return paths
