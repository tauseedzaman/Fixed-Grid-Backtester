"""
Institutional-grade fixed-grid backtester for any OHLCV series.

Works with Binance Vision monthly klines (ETH, BTC, SOL, …) or your own
CSV files. Designed for realistic, no-look-ahead grid simulation.

Design goals
------------
1. No look-ahead bias: never assume both high and low occurred in a
   favourable order (see execution modes A/B/C).
2. Cash-consistent PnL including entry and exit commissions.
3. Realistic costs: maker/taker fees, slippage, spread.
4. Inventory risk limits.
5. O(log N) grid cross detection — only levels inside the bar path.
6. Full risk metrics, CSV/JSON export, and diagnostic charts.

Entry point
-----------
    python download_binance.py --symbol ETHUSDT --interval 1m --start 2024-01 --end 2024-12
    python backtester.py --data_dir ETHUSDT_1m_data/extracted \\
        --start 2024-01-01 --end 2024-06-01 --mode B
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from exchange import Exchange, ExchangeConfig, FeeType
from execution import ExecutionMode
from grid_strategy import GridConfig, GridStrategy
from metrics import (
    BacktestMetrics,
    compute_metrics,
    daily_returns_from_equity,
    equity_curve_to_df,
    export_results,
    trades_to_df,
)
from plotting import generate_all_charts
from portfolio import Portfolio, RiskLimits
from position import EquitySnapshot


# ======================================================================
# Data loading (any symbol / any OHLCV CSV)
# ======================================================================

_BINANCE_COLS = [
    "timestamp", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades",
    "taker_buy_base", "taker_buy_quote", "ignore",
]

_OHLCV_ALIASES = {
    "timestamp": {"timestamp", "time", "date", "datetime", "open_time", "ts"},
    "open": {"open", "o"},
    "high": {"high", "h"},
    "low": {"low", "l"},
    "close": {"close", "c"},
    "volume": {"volume", "vol", "v", "quote_volume"},
}


def _binance_open_time_to_datetime(series: pd.Series) -> pd.Series:
    """
    Parse Binance kline open_time, which may be ms or us epoch integers.

    Binance Vision monthly CSVs used milliseconds through ~2024 (13 digits)
    and switched to microseconds for later months (16 digits). Mixing units
    in one column is invalid, so callers must convert each file separately.
    """
    sample = series.dropna()
    if sample.empty:
        return pd.to_datetime(series, utc=True, errors="coerce")

    v = abs(int(float(sample.iloc[0])))
    # ~1e12–1e13 → ms; ~1e15–1e16 → us
    if v >= 10**15:
        unit = "us"
    elif v >= 10**11:
        unit = "ms"
    else:
        unit = "s"
    return pd.to_datetime(series.astype("int64"), unit=unit, utc=True)


def _looks_like_binance_headerless(df: pd.DataFrame) -> bool:
    """True if first column looks like a Binance epoch open_time."""
    if df.shape[1] < 6:
        return False
    try:
        v = abs(int(float(df.iloc[0, 0])))
    except (TypeError, ValueError):
        return False
    return v >= 10**11


def _normalize_ohlcv_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Coerce a DataFrame into timestamp-indexed OHLCV with float columns.

    Accepts:
      - headerless Binance kline rows
      - headed CSVs with flexible column names
    """
    if df.empty:
        raise ValueError("Empty CSV")

    # Headerless Binance dump
    if all(isinstance(c, int) or str(c).isdigit() for c in df.columns) or (
        list(df.columns) == list(range(len(df.columns)))
    ):
        n = min(len(df.columns), len(_BINANCE_COLS))
        df = df.iloc[:, :n].copy()
        df.columns = _BINANCE_COLS[:n]
    elif _looks_like_binance_headerless(df) and "open" not in {str(c).lower() for c in df.columns}:
        n = min(len(df.columns), len(_BINANCE_COLS))
        df = df.iloc[:, :n].copy()
        df.columns = _BINANCE_COLS[:n]
    else:
        # Map flexible headers → canonical names
        lower_map = {str(c).strip().lower(): c for c in df.columns}
        rename: dict = {}
        for canon, aliases in _OHLCV_ALIASES.items():
            for a in aliases:
                if a in lower_map:
                    rename[lower_map[a]] = canon
                    break
        df = df.rename(columns=rename)

    required = ["timestamp", "open", "high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"CSV missing columns {missing}. Need timestamp/open/high/low/close "
            f"(volume optional). Got: {list(df.columns)}"
        )

    if "volume" not in df.columns:
        df["volume"] = 0.0

    ts = df["timestamp"]
    if pd.api.types.is_numeric_dtype(ts) or (
        ts.dtype == object and str(ts.iloc[0]).replace(".", "", 1).isdigit()
    ):
        try:
            df["timestamp"] = _binance_open_time_to_datetime(pd.to_numeric(ts, errors="coerce"))
        except Exception:
            df["timestamp"] = pd.to_datetime(ts, utc=True, errors="coerce")
    else:
        df["timestamp"] = pd.to_datetime(ts, utc=True, errors="coerce")

    df = df.dropna(subset=["timestamp"])
    df = df.set_index("timestamp").sort_index()
    out = df[["open", "high", "low", "close", "volume"]].astype(
        {"open": float, "high": float, "low": float, "close": float, "volume": float}
    )
    return out[~out.index.duplicated(keep="first")]


def _month_folder_in_range(month_str: str, start: datetime, end: datetime) -> bool:
    """Return True if parent folder name YYYY-MM overlaps [start, end]."""
    try:
        file_date = datetime.strptime(month_str, "%Y-%m")
    except ValueError:
        return True  # keep non-month folders; filter by timestamp later
    if file_date.year < start.year or (
        file_date.year == start.year and file_date.month < start.month
    ):
        return False
    if file_date.year > end.year or (
        file_date.year == end.year and file_date.month > end.month
    ):
        return False
    return True


def _filter_date_range(
    df: pd.DataFrame,
    start_date: Optional[str],
    end_date: Optional[str],
) -> pd.DataFrame:
    """Optional inclusive date filter on a UTC DatetimeIndex."""
    if start_date:
        start_ts = pd.Timestamp(start_date, tz="UTC")
        df = df.loc[df.index >= start_ts]
    if end_date:
        end_ts = (
            pd.Timestamp(end_date, tz="UTC")
            + pd.Timedelta(days=1)
            - pd.Timedelta(milliseconds=1)
        )
        df = df.loc[df.index <= end_ts]
    return df


def load_csv_file(path: str | Path) -> pd.DataFrame:
    """
    Load a single OHLCV CSV (Binance-style or headed).

    Args:
        path: Path to one .csv file.

    Returns:
        OHLCV DataFrame indexed by UTC timestamp.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV not found: {path}")

    # Peek without assuming a header. Binance dumps have no header row.
    peek = pd.read_csv(path, header=None, nrows=3)
    if _looks_like_binance_headerless(peek):
        raw = pd.read_csv(path, header=None)
    else:
        raw = pd.read_csv(path)
    return _normalize_ohlcv_frame(raw)


def _path_has_csv(path: Path) -> bool:
    """True if path is a usable data root (file or dir containing CSVs)."""
    if not path.exists():
        return False
    if path.is_file():
        return path.suffix.lower() == ".csv"
    return any(path.rglob("*.csv"))


def resolve_data_path(data_path: str | Path) -> Path:
    """
    Resolve a user data path, accepting common layout aliases.

    Canonical layout (from ``download_binance.py``)::

        {SYMBOL}_{INTERVAL}_data/extracted/

    Also accepted if already on disk::

        data/{SYMBOL}_{INTERVAL}/extracted/   (older default)
        {SYMBOL}_{INTERVAL}_data/             (auto-appends extracted/)
        data/{SYMBOL}_{INTERVAL}/             (auto-appends extracted/)
    """
    raw = Path(data_path)
    candidates: List[Path] = [raw]

    # If user passed the download root, try .../extracted
    if raw.suffix.lower() != ".csv":
        candidates.append(raw / "extracted")

    name = raw.name
    parent = raw.parent
    # BTCUSDT_1m_data/extracted  ↔  data/BTCUSDT_1m/extracted
    if name == "extracted":
        root = parent
        root_name = root.name
        if root_name.endswith("_data"):
            stem = root_name[: -len("_data")]  # BTCUSDT_1m
            candidates.append(Path("data") / stem / "extracted")
            candidates.append(Path("data") / stem)
        else:
            candidates.append(Path(f"{root_name}_data") / "extracted")
            candidates.append(Path(f"{root_name}_data"))
        # data/BTCUSDT_1m/extracted → BTCUSDT_1m_data/extracted
        if root.parent.name == "data" or str(root.parent) in (".", ""):
            candidates.append(Path(f"{root_name}_data") / "extracted")
    elif name.endswith("_data"):
        stem = name[: -len("_data")]
        candidates.append(raw / "extracted")
        candidates.append(Path("data") / stem / "extracted")
        candidates.append(Path("data") / stem)
    else:
        # bare BTCUSDT_1m or data/BTCUSDT_1m
        candidates.append(raw / "extracted")
        candidates.append(Path(f"{name}_data") / "extracted")
        candidates.append(Path(f"{name}_data"))
        if parent.name != "data":
            candidates.append(Path("data") / name / "extracted")

    seen: set[str] = set()
    for c in candidates:
        key = str(c)
        if key in seen:
            continue
        seen.add(key)
        if _path_has_csv(c):
            if c != raw:
                print(f"Using data path: {c}")
            return c

    # Nothing found — build a clear error
    hints = [
        f"Data path not found: {raw}",
        "",
        "download_binance.py writes to:  {SYMBOL}_{INTERVAL}_data/extracted",
        "  e.g.  BTCUSDT_1m_data/extracted",
        "  e.g.  ETHUSDT_1m_data/extracted",
        "",
        "Example:",
        "  python download_binance.py --symbol BTCUSDT --interval 1m "
        "--start 2024-01 --end 2024-12",
        "  python backtester.py --data_dir BTCUSDT_1m_data/extracted ...",
    ]
    found: List[str] = []
    for base in (Path("."), Path("data")):
        if not base.exists():
            continue
        for p in base.rglob("extracted"):
            if p.is_dir() and _path_has_csv(p):
                found.append(str(p))
    if found:
        hints.append("")
        hints.append("Found extracted data on disk:")
        hints.extend(f"  {p}" for p in sorted(found)[:8])
    raise FileNotFoundError("\n".join(hints))


def load_ohlcv_data(
    data_path: str = "ETHUSDT_1m_data/extracted",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load OHLCV bars from a file or a directory of CSVs.

    Supported layouts
    -----------------
    1. **Single CSV** — any path ending in ``.csv`` (Binance or headed).
    2. **Binance monthly folders** — ``data_path/YYYY-MM/*.csv`` (from
       ``download_binance.py``).
    3. **Flat directory** — any ``*.csv`` under ``data_path`` (recursive).

    Path aliases are resolved automatically (see :func:`resolve_data_path`).

    Args:
        data_path: File or directory of market data.
        start_date: Inclusive start YYYY-MM-DD (optional).
        end_date: Inclusive end YYYY-MM-DD (optional).

    Returns:
        OHLCV DataFrame indexed by UTC timestamp.
    """
    path = resolve_data_path(data_path)

    if path.is_file():
        print(f"Loading CSV: {path}")
        df = load_csv_file(path)
        df = _filter_date_range(df, start_date, end_date)
        if df.empty:
            raise ValueError(
                f"Data empty after date filter ({start_date} → {end_date})."
            )
        print(f"Loaded {len(df):,} bars from {df.index[0]} to {df.index[-1]}")
        return df

    all_files = sorted(path.rglob("*.csv"))
    if not all_files:
        raise FileNotFoundError(f"No CSV files under {path}")

    start = datetime.strptime(start_date, "%Y-%m-%d") if start_date else None
    end = datetime.strptime(end_date, "%Y-%m-%d") if end_date else None

    dfs: List[pd.DataFrame] = []
    print(f"Loading CSV files from {path} ...")
    for f in tqdm(all_files, desc="Files"):
        if start is not None and end is not None:
            if not _month_folder_in_range(f.parent.name, start, end):
                # Also allow files sitting directly in data_path
                if f.parent != path:
                    continue
        try:
            part = load_csv_file(f)
            dfs.append(part)
        except Exception as e:
            print(f"  skip {f.name}: {e}")

    if not dfs:
        raise ValueError("No data found in the given path / date range!")

    df = pd.concat(dfs).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df = _filter_date_range(df, start_date, end_date)

    if df.empty:
        raise ValueError(
            f"Data empty after date filter ({start_date} → {end_date}). "
            "Check that CSVs cover this range and timestamps parse correctly."
        )

    print(f"Loaded {len(df):,} bars from {df.index[0]} to {df.index[-1]}")
    return df


def load_eth_1m_data(
    data_dir: str = "ETHUSDT_1m_data/extracted",
    start_date: str = "2022-08-01",
    end_date: str = "2026-08-01",
) -> pd.DataFrame:
    """Backward-compatible alias for :func:`load_ohlcv_data`."""
    return load_ohlcv_data(data_dir, start_date, end_date)


# ======================================================================
# Backtest configuration
# ======================================================================

@dataclass
class BacktestConfig:
    """
    Top-level simulator configuration.

    Attributes:
        grid: Grid geometry and size.
        exchange: Fees / spread / slippage.
        risk: Inventory limits.
        mode: Execution mode A/B/C.
        initial_capital: Starting cash (USDT).
        snapshot_every: Record equity every N bars (1 = every bar).
            Use >1 for multi-year runs to reduce memory.
        progress: Show tqdm progress bar.
    """

    grid: GridConfig
    exchange: ExchangeConfig
    risk: RiskLimits
    mode: ExecutionMode = ExecutionMode.CONSERVATIVE
    initial_capital: float = 5000.0
    snapshot_every: int = 1
    progress: bool = True
    # Liquidate residual inventory at final close (taker + slippage) so
    # underwater lots appear as realized losses in trade statistics.
    force_close_at_end: bool = True


# ======================================================================
# Core simulator
# ======================================================================

class GridBacktester:
    """
    Event-driven fixed-grid backtester with realistic fills.

    For each bar:
      1. Build the intrabar price path (mode A/B/C).
      2. Collect only grid levels that the path can cross (binary search).
      3. Walk segments in order, executing buys/sells as a real book would.
      4. Mark portfolio to close; record equity snapshot.
    """

    def __init__(self, config: BacktestConfig) -> None:
        """
        Args:
            config: Full backtest configuration.
        """
        self.config = config
        self.strategy = GridStrategy(config.grid)
        self.exchange = Exchange(config.exchange)
        self.portfolio = Portfolio(
            initial_capital=config.initial_capital,
            limits=config.risk,
        )
        self.snapshots: List[EquitySnapshot] = []
        self._equity_peak: float = config.initial_capital

    def run(self, df: pd.DataFrame) -> Tuple[Portfolio, List[EquitySnapshot]]:
        """
        Run the backtest over an OHLCV frame.

        Args:
            df: DataFrame with open/high/low/close columns, DatetimeIndex.

        Returns:
            (portfolio, equity_snapshots)
        """
        required = {"open", "high", "low", "close"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame missing columns: {missing}")

        n = len(df)
        mode = self.config.mode
        mode_label = mode.value
        snap_every = max(1, self.config.snapshot_every)

        # Extract numpy arrays for speed (avoid iterrows)
        opens = df["open"].to_numpy(dtype=np.float64)
        highs = df["high"].to_numpy(dtype=np.float64)
        lows = df["low"].to_numpy(dtype=np.float64)
        closes = df["close"].to_numpy(dtype=np.float64)
        times = df.index.to_numpy()

        print(
            f"\nGrid: {self.config.grid.lower} → {self.config.grid.upper} | "
            f"Spacing: ${self.config.grid.spacing} | Levels: {self.strategy.n_levels}"
        )
        print(
            f"Size/level: ${self.config.grid.usdt_per_level} | "
            f"Mode: {mode.name} ({mode.value})"
        )
        print(
            f"Fees maker/taker: {self.config.exchange.maker_fee*100:.3f}% / "
            f"{self.config.exchange.taker_fee*100:.3f}% | "
            f"slippage: {self.config.exchange.slippage*100:.3f}% | "
            f"spread: {self.config.exchange.spread*100:.3f}%"
        )
        print(f"Initial capital: ${self.config.initial_capital:,.2f}\n")

        iterator = range(n)
        if self.config.progress:
            iterator = tqdm(iterator, total=n, desc="Backtesting")

        for i in iterator:
            o, h, l, c = float(opens[i]), float(highs[i]), float(lows[i]), float(closes[i])
            ts = pd.Timestamp(times[i]).to_pydatetime()

            # Fast reject: if path range cannot touch any open sell or any
            # empty buy level near price, skip event generation.
            self._process_bar(o, h, l, c, ts, mode, mode_label)

            # Mark-to-market + risk trackers
            self._equity_peak = self.portfolio.update_risk_trackers(c, self._equity_peak)

            if i % snap_every == 0 or i == n - 1:
                self.snapshots.append(self.portfolio.snapshot(ts, c))

        # Realize residual inventory so trade stats include bag-hold losses
        if self.config.force_close_at_end and self.portfolio.positions:
            final_ts = pd.Timestamp(times[-1]).to_pydatetime()
            final_close = float(closes[-1])
            n_open = self.portfolio.open_count()
            self._force_close_all(final_close, final_ts, mode_label)
            print(
                f"Force-closed {n_open} open position(s) at final mark "
                f"{final_close:.2f} (taker fee + slippage)."
            )
            self._equity_peak = self.portfolio.update_risk_trackers(
                final_close, self._equity_peak
            )
            self.snapshots.append(self.portfolio.snapshot(final_ts, final_close))

        return self.portfolio, self.snapshots

    def _process_bar(
        self,
        open_: float,
        high: float,
        low: float,
        close: float,
        ts: datetime,
        mode: ExecutionMode,
        mode_label: str,
    ) -> None:
        """
        Process a single OHLC bar under the configured execution model.

        Only levels actually crossed on the mode's price path are considered.
        """
        # Quick path-range filter — only levels the path can actually visit
        path_lo, path_hi = self.strategy.candidate_window(open_, high, low, close, mode)

        buy_cands = self.strategy.levels_in_range(path_lo, path_hi)
        has_buy_touch = len(buy_cands) > 0

        sell_touch = False
        if self.portfolio.positions:
            for lv, pos in self.portfolio.positions.items():
                st = pos.sell_target
                if path_lo <= st <= path_hi:
                    sell_touch = True
                    break

        if not has_buy_touch and not sell_touch:
            return

        events = self.strategy.events_for_bar(
            open_, high, low, close, mode, self.portfolio.positions
        )
        if not events:
            return

        for side, level in events:
            if side == "sell":
                self._execute_sell(level, ts, mode_label, mark_price=close)
            else:
                self._execute_buy(level, ts, mark_price=close)

    def _execute_buy(self, buy_level: float, ts: datetime, mark_price: float) -> None:
        """
        Attempt a grid buy at ``buy_level`` with realistic fill costs.

        Rejects if already open or risk limits block the order.
        """
        if self.portfolio.has_position_at(buy_level):
            return

        qty = self.strategy.qty_for_level(buy_level)
        fill_price = self.exchange.buy_fill_price(buy_level)
        buy_cost, commission = self.exchange.buy_cash_outlay(qty, fill_price)
        sell_target = self.strategy.sell_target_for(buy_level)

        self.portfolio.open_position(
            level=buy_level,
            qty=qty,
            entry_price=fill_price,
            entry_time=ts,
            entry_commission=commission,
            buy_cost=buy_cost,
            sell_target=sell_target,
            mark_price=mark_price,
        )

    def _execute_sell(
        self,
        sell_target: float,
        ts: datetime,
        mode_label: str,
        mark_price: float,
    ) -> None:
        """
        Attempt to close inventory whose sell target equals ``sell_target``.

        PnL uses full buy_cost (includes entry commission):
            trade_pnl = sell_value - buy_cost
        """
        buy_level = self.strategy.buy_level_for_sell_target(sell_target)
        if buy_level is None:
            return
        pos = self.portfolio.get_position(buy_level)
        if pos is None:
            return

        fill_price = self.exchange.sell_fill_price(sell_target)
        sell_value, commission = self.exchange.sell_cash_proceeds(pos.qty, fill_price)

        self.portfolio.close_position(
            level=buy_level,
            exit_price=fill_price,
            exit_time=ts,
            sell_commission=commission,
            sell_value=sell_value,
            execution_mode=mode_label,
        )

    def _force_close_all(
        self,
        mark_price: float,
        ts: datetime,
        mode_label: str,
    ) -> None:
        """
        Market-liquidate every open lot at ``mark_price``.

        Uses taker fee and adverse slippage (no favourable grid target).
        This converts unrealized inventory risk into realized trade PnL so
        win rate / profit factor are not artificially perfect.
        """
        half_spread = self.config.exchange.spread / 2.0
        # Aggressive sell through the bid
        fill_price = mark_price * (1.0 - half_spread - self.config.exchange.slippage)

        # Copy keys — portfolio mutates during close
        open_levels = list(self.portfolio.positions.keys())
        for buy_level in open_levels:
            pos = self.portfolio.get_position(buy_level)
            if pos is None:
                continue
            sell_value, commission = self.exchange.sell_cash_proceeds(
                pos.qty, fill_price, fee_type=FeeType.TAKER
            )
            self.portfolio.close_position(
                level=buy_level,
                exit_price=fill_price,
                exit_time=ts,
                sell_commission=commission,
                sell_value=sell_value,
                execution_mode=f"{mode_label}+force_close",
            )


# ======================================================================
# Orchestration helpers
# ======================================================================

def run_backtest(
    df: pd.DataFrame,
    config: BacktestConfig,
    output_dir: str | Path = ".",
    make_charts: bool = True,
) -> BacktestMetrics:
    """
    Run a full backtest and export results + charts.

    Args:
        df: OHLCV data.
        config: Simulator configuration.
        output_dir: Where to write CSVs/JSON/charts.
        make_charts: If True, generate PNG diagnostics.

    Returns:
        Computed BacktestMetrics.
    """
    engine = GridBacktester(config)
    portfolio, snapshots = engine.run(df)

    mode_name = f"{config.mode.name} ({config.mode.value})"
    metrics = compute_metrics(
        portfolio=portfolio,
        snapshots=snapshots,
        execution_mode=mode_name,
        period_start=df.index[0].to_pydatetime(),
        period_end=df.index[-1].to_pydatetime(),
        total_bars=len(df),
    )
    metrics.print_summary()

    equity_df = equity_curve_to_df(snapshots)
    trades_df = trades_to_df(portfolio.closed_trades)
    daily_df = daily_returns_from_equity(equity_df)

    paths = export_results(equity_df, trades_df, daily_df, metrics, output_dir)
    print("Exported:")
    for k, p in paths.items():
        print(f"  {k}: {p}")

    if make_charts:
        generate_all_charts(equity_df, trades_df, output_dir)

    return metrics


def build_config_from_args(args: argparse.Namespace) -> BacktestConfig:
    """Translate CLI arguments into a BacktestConfig."""
    mode = ExecutionMode.from_string(args.mode)

    max_open = args.max_open_positions if args.max_open_positions > 0 else None
    max_deployed = args.max_capital_deployed if args.max_capital_deployed > 0 else None
    max_exp = args.max_exposure_pct if args.max_exposure_pct > 0 else None

    return BacktestConfig(
        grid=GridConfig(
            lower=args.lower,
            upper=args.upper,
            spacing=args.spacing,
            usdt_per_level=args.size,
        ),
        exchange=ExchangeConfig(
            maker_fee=args.maker_fee,
            taker_fee=args.taker_fee,
            slippage=args.slippage,
            spread=args.spread,
            grid_orders_as_maker=not args.taker_grid,
        ),
        risk=RiskLimits(
            max_open_positions=max_open,
            max_capital_deployed=max_deployed,
            min_cash_reserve=args.min_cash_reserve,
            max_exposure_pct=max_exp,
        ),
        mode=mode,
        initial_capital=args.capital,
        snapshot_every=args.snapshot_every,
        progress=not args.no_progress,
        force_close_at_end=not args.no_force_close,
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """CLI argument parser."""
    p = argparse.ArgumentParser(
        description=(
            "Realistic fixed-grid backtester for any OHLCV series "
            "(Binance Vision klines or your own CSV)"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data — any symbol; defaults point at ETH layout for convenience
    p.add_argument(
        "--data_dir",
        type=str,
        default="ETHUSDT_1m_data/extracted",
        help=(
            "Directory of monthly CSVs (from download_binance.py) "
            "or a single .csv file path"
        ),
    )
    p.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Optional single OHLCV CSV (overrides --data_dir)",
    )
    p.add_argument("--start", type=str, default=None, help="Inclusive YYYY-MM-DD")
    p.add_argument("--end", type=str, default=None, help="Inclusive YYYY-MM-DD")
    p.add_argument("--output_dir", type=str, default="results")

    # Grid — tune lower/upper to the asset's price range
    p.add_argument("--lower", type=float, default=1500.0, help="Lowest grid buy level")
    p.add_argument("--upper", type=float, default=4000.0, help="Highest grid buy level")
    p.add_argument("--spacing", type=float, default=20.0, help="Distance between levels")
    p.add_argument("--size", type=float, default=50.0, help="Quote notional per grid level")
    p.add_argument("--capital", type=float, default=5000.0, help="Starting cash (quote)")

    # Execution mode
    p.add_argument(
        "--mode",
        type=str,
        default="B",
        help="Execution mode: A/optimistic, B/conservative (default), C/intrabar",
    )

    # Fees / microstructure (fractions). Escape % as %% for help formatter.
    p.add_argument("--maker_fee", type=float, default=0.0002, help="0.0002 = 0.02%%")
    p.add_argument("--taker_fee", type=float, default=0.0005, help="0.0005 = 0.05%%")
    p.add_argument("--slippage", type=float, default=0.0001, help="0.0001 = 0.01%%")
    p.add_argument("--spread", type=float, default=0.0002, help="0.0002 = 0.02%% full spread")
    p.add_argument(
        "--taker_grid",
        action="store_true",
        help="Charge taker fee on grid fills instead of maker",
    )

    # Risk limits (0 / negative = disabled where applicable)
    p.add_argument("--max_open_positions", type=int, default=0, help="0 = unlimited")
    p.add_argument("--max_capital_deployed", type=float, default=0.0, help="0 = unlimited")
    p.add_argument("--min_cash_reserve", type=float, default=0.0)
    p.add_argument(
        "--max_exposure_pct",
        type=float,
        default=0.0,
        help="e.g. 0.9 = 90%%; 0 = unlimited",
    )

    # Performance / output
    p.add_argument(
        "--snapshot_every",
        type=int,
        default=1,
        help="Record equity every N bars (use 60 for multi-year speed/memory)",
    )
    p.add_argument("--no_charts", action="store_true")
    p.add_argument("--no_progress", action="store_true")
    p.add_argument(
        "--no_force_close",
        action="store_true",
        help="Leave inventory open at end (unrealized only; trade stats exclude bag-holds)",
    )

    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point. Returns process exit code."""
    args = parse_args(argv)
    config = build_config_from_args(args)

    data_path = args.csv if args.csv else args.data_dir
    df = load_ohlcv_data(data_path, args.start, args.end)
    run_backtest(
        df,
        config,
        output_dir=args.output_dir,
        make_charts=not args.no_charts,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
