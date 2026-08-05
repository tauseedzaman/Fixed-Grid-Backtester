"""
Portfolio / inventory manager with risk limits.

Tracks cash, open positions, and enforces:
  - maximum open positions
  - maximum capital deployed
  - minimum cash reserve
  - maximum exposure %
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from position import ClosedTrade, EquitySnapshot, FillEvent, Position


@dataclass
class RiskLimits:
    """
    Inventory and capital constraints. None means unlimited for that field.

    Attributes:
        max_open_positions: Cap on concurrent open lots.
        max_capital_deployed: Max sum of buy_cost across open positions.
        min_cash_reserve: Cash that must remain unspent.
        max_exposure_pct: Max invested / equity as a fraction (e.g. 0.9 = 90%).
    """

    max_open_positions: Optional[int] = None
    max_capital_deployed: Optional[float] = None
    min_cash_reserve: float = 0.0
    max_exposure_pct: Optional[float] = None  # e.g. 0.95


@dataclass
class Portfolio:
    """
    Cash + inventory ledger with consistent PnL accounting.

    Equity = cash + mark-to-market value of open positions.
    """

    initial_capital: float
    limits: RiskLimits = field(default_factory=RiskLimits)
    cash: float = field(init=False)
    positions: Dict[float, Position] = field(default_factory=dict)
    closed_trades: List[ClosedTrade] = field(default_factory=list)
    rejected_buys: int = 0
    total_buy_fills: int = 0
    total_sell_fills: int = 0

    # Running risk trackers
    max_open_positions_seen: int = 0
    max_capital_deployed_seen: float = 0.0
    lowest_cash_seen: float = field(init=False)
    largest_inventory_qty: float = 0.0
    largest_unrealized_loss: float = 0.0  # most negative unrealized (as positive magnitude)
    max_floating_drawdown: float = 0.0    # peak-to-trough on equity while open inventory exists

    def __post_init__(self) -> None:
        self.cash = float(self.initial_capital)
        self.lowest_cash_seen = float(self.initial_capital)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def open_count(self) -> int:
        """Number of open positions."""
        return len(self.positions)

    def capital_deployed(self) -> float:
        """Sum of buy_cost for all open positions."""
        return sum(p.buy_cost for p in self.positions.values())

    def inventory_qty(self) -> float:
        """Total base-asset quantity held."""
        return sum(p.qty for p in self.positions.values())

    def invested_value(self, mark_price: float) -> float:
        """Mark-to-market value of open inventory."""
        return sum(p.market_value(mark_price) for p in self.positions.values())

    def unrealized_pnl(self, mark_price: float) -> float:
        """Aggregate unrealized PnL vs full buy costs."""
        return sum(p.unrealized_pnl(mark_price) for p in self.positions.values())

    def equity(self, mark_price: float) -> float:
        """Total equity = cash + MTM inventory."""
        return self.cash + self.invested_value(mark_price)

    def exposure_pct(self, mark_price: float) -> float:
        """Invested / equity. Returns 0 if equity is non-positive."""
        eq = self.equity(mark_price)
        if eq <= 0:
            return 0.0
        return self.invested_value(mark_price) / eq

    def has_position_at(self, level: float) -> bool:
        """True if a lot is open at this exact grid buy level."""
        return level in self.positions

    def get_position(self, level: float) -> Optional[Position]:
        """Return open position at level, or None."""
        return self.positions.get(level)

    # ------------------------------------------------------------------
    # Risk checks
    # ------------------------------------------------------------------

    def can_open_buy(
        self,
        buy_cost: float,
        mark_price: float,
    ) -> Tuple[bool, str]:
        """
        Check whether a new buy of ``buy_cost`` is allowed under risk limits.

        Args:
            buy_cost: Full cash outlay including commission.
            mark_price: Current mark for exposure calculation.

        Returns:
            (allowed, reason_if_rejected)
        """
        if buy_cost <= 0:
            return False, "non_positive_cost"

        # Cash + reserve
        if self.cash - buy_cost < self.limits.min_cash_reserve:
            return False, "insufficient_cash_or_reserve"

        if self.cash < buy_cost:
            return False, "insufficient_cash"

        # Max open positions
        if (
            self.limits.max_open_positions is not None
            and self.open_count() >= self.limits.max_open_positions
        ):
            return False, "max_open_positions"

        # Max capital deployed
        new_deployed = self.capital_deployed() + buy_cost
        if (
            self.limits.max_capital_deployed is not None
            and new_deployed > self.limits.max_capital_deployed
        ):
            return False, "max_capital_deployed"

        # Max exposure % (post-trade estimate)
        if self.limits.max_exposure_pct is not None:
            # Approximate post-trade: cash decreases by buy_cost, invested increases
            # by the notional portion ≈ buy_cost (conservative upper bound).
            eq = self.equity(mark_price)
            if eq > 0:
                post_invested = self.invested_value(mark_price) + buy_cost
                # Equity unchanged at the instant of buy (cash → inventory)
                post_exposure = post_invested / eq
                if post_exposure > self.limits.max_exposure_pct:
                    return False, "max_exposure_pct"

        return True, ""

    # ------------------------------------------------------------------
    # Mutations
    # ------------------------------------------------------------------

    def open_position(
        self,
        level: float,
        qty: float,
        entry_price: float,
        entry_time: datetime,
        entry_commission: float,
        buy_cost: float,
        sell_target: float,
        mark_price: float,
    ) -> Tuple[bool, Optional[FillEvent], str]:
        """
        Attempt to open a position at ``level``.

        Returns:
            (success, fill_event_or_None, reject_reason)
        """
        if level in self.positions:
            return False, None, "level_already_open"

        allowed, reason = self.can_open_buy(buy_cost, mark_price)
        if not allowed:
            self.rejected_buys += 1
            return False, None, reason

        self.cash -= buy_cost
        pos = Position(
            level=level,
            qty=qty,
            entry_price=entry_price,
            entry_time=entry_time,
            entry_commission=entry_commission,
            buy_cost=buy_cost,
            sell_target=sell_target,
        )
        self.positions[level] = pos
        self.total_buy_fills += 1

        # Track extremes
        self.max_open_positions_seen = max(self.max_open_positions_seen, self.open_count())
        self.max_capital_deployed_seen = max(
            self.max_capital_deployed_seen, self.capital_deployed()
        )
        self.lowest_cash_seen = min(self.lowest_cash_seen, self.cash)
        self.largest_inventory_qty = max(self.largest_inventory_qty, self.inventory_qty())

        fill = FillEvent(
            side="buy",
            level=level,
            price=entry_price,
            qty=qty,
            commission=entry_commission,
            fee_type="maker",
            timestamp=entry_time,
            cash_delta=-buy_cost,
            buy_cost=buy_cost,
        )
        return True, fill, ""

    def close_position(
        self,
        level: float,
        exit_price: float,
        exit_time: datetime,
        sell_commission: float,
        sell_value: float,
        execution_mode: str,
    ) -> Tuple[bool, Optional[ClosedTrade], Optional[FillEvent]]:
        """
        Close the open position at ``level`` and record a ClosedTrade.

        trade_pnl = sell_value - buy_cost

        Returns:
            (success, closed_trade, fill_event)
        """
        pos = self.positions.pop(level, None)
        if pos is None:
            return False, None, None

        self.cash += sell_value
        self.total_sell_fills += 1
        self.lowest_cash_seen = min(self.lowest_cash_seen, self.cash)

        holding_minutes = (exit_time - pos.entry_time).total_seconds() / 60.0
        pnl = sell_value - pos.buy_cost

        trade = ClosedTrade(
            level=level,
            qty=pos.qty,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            entry_time=pos.entry_time,
            exit_time=exit_time,
            buy_commission=pos.entry_commission,
            sell_commission=sell_commission,
            buy_cost=pos.buy_cost,
            sell_value=sell_value,
            pnl=pnl,
            holding_minutes=holding_minutes,
            sell_target=pos.sell_target,
            execution_mode=execution_mode,
        )
        self.closed_trades.append(trade)

        fill = FillEvent(
            side="sell",
            level=level,
            price=exit_price,
            qty=pos.qty,
            commission=sell_commission,
            fee_type="maker",
            timestamp=exit_time,
            cash_delta=sell_value,
            sell_value=sell_value,
            pnl=pnl,
        )
        return True, trade, fill

    def update_risk_trackers(self, mark_price: float, equity_peak: float) -> float:
        """
        Update largest unrealized loss and floating drawdown trackers.

        Args:
            mark_price: Current mark.
            equity_peak: Running peak equity before this bar.

        Returns:
            Updated equity peak (max of previous peak and current equity).
        """
        ur = self.unrealized_pnl(mark_price)
        if ur < 0:
            self.largest_unrealized_loss = max(self.largest_unrealized_loss, -ur)

        eq = self.equity(mark_price)
        new_peak = max(equity_peak, eq)
        if new_peak > 0 and self.open_count() > 0:
            dd = (new_peak - eq) / new_peak
            self.max_floating_drawdown = max(self.max_floating_drawdown, dd)
        return new_peak

    def snapshot(self, timestamp: datetime, mark_price: float) -> EquitySnapshot:
        """Build an equity-curve snapshot at ``timestamp``."""
        invested = self.invested_value(mark_price)
        eq = self.cash + invested
        return EquitySnapshot(
            timestamp=timestamp,
            equity=eq,
            cash=self.cash,
            invested=invested,
            unrealized_pnl=self.unrealized_pnl(mark_price),
            open_positions=self.open_count(),
            exposure_pct=self.exposure_pct(mark_price),
            inventory_qty=self.inventory_qty(),
            mark_price=mark_price,
        )
