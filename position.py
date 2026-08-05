"""
Position and trade record data structures for the grid backtester.

A Position represents one open inventory lot at a single grid buy level.
A ClosedTrade is a completed buy→sell cycle with fully commission-aware PnL.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class Position:
    """
    One open long lot purchased at a grid buy level.

    Attributes:
        level: Grid buy price level that triggered the entry.
        qty: Base-asset quantity held.
        entry_price: Actual fill price after spread/slippage.
        entry_time: Timestamp of the entry fill.
        entry_commission: Commission paid on the buy (quote currency).
        buy_cost: Total cash outlay = qty * entry_price + entry_commission.
        sell_target: Grid sell level (typically level + spacing).
    """

    level: float
    qty: float
    entry_price: float
    entry_time: datetime
    entry_commission: float
    buy_cost: float
    sell_target: float

    @property
    def notional_at_entry(self) -> float:
        """Quote notional at entry fill price (excluding commission)."""
        return self.qty * self.entry_price

    def market_value(self, mark_price: float) -> float:
        """Mark-to-market value of this lot at ``mark_price``."""
        return self.qty * mark_price

    def unrealized_pnl(self, mark_price: float) -> float:
        """
        Unrealized PnL vs full buy cost (includes entry commission drag).

        sell_value_if_marked = qty * mark_price  (no exit commission yet)
        unrealized ≈ market_value - buy_cost
        """
        return self.market_value(mark_price) - self.buy_cost


@dataclass
class ClosedTrade:
    """
    A completed grid cycle (buy then sell) with consistent cash PnL.

    PnL definition (institutional, cash-consistent):
        buy_cost   = qty * entry_price + buy_commission
        sell_value = qty * exit_price  - sell_commission
        trade_pnl  = sell_value - buy_cost
    """

    level: float
    qty: float
    entry_price: float
    exit_price: float
    entry_time: datetime
    exit_time: datetime
    buy_commission: float
    sell_commission: float
    buy_cost: float
    sell_value: float
    pnl: float
    holding_minutes: float
    sell_target: float
    execution_mode: str

    @property
    def is_winner(self) -> bool:
        """True if the trade produced positive cash PnL after all costs."""
        return self.pnl > 0.0

    @property
    def return_pct(self) -> float:
        """Trade return as a fraction of buy_cost."""
        if self.buy_cost <= 0:
            return 0.0
        return self.pnl / self.buy_cost


@dataclass
class FillEvent:
    """
    Single fill produced by the exchange simulator.

    Attributes:
        side: \"buy\" or \"sell\".
        level: Grid level associated with the order.
        price: Fill price after spread/slippage.
        qty: Filled quantity.
        commission: Commission charged in quote currency.
        fee_type: \"maker\" or \"taker\".
        timestamp: Bar timestamp of the fill.
        is_rejected: True if inventory/risk limits blocked the order.
        reject_reason: Optional human-readable reject reason.
    """

    side: str
    level: float
    price: float
    qty: float
    commission: float
    fee_type: str
    timestamp: datetime
    is_rejected: bool = False
    reject_reason: Optional[str] = None
    cash_delta: float = 0.0  # negative for buys, positive for sells
    buy_cost: float = 0.0    # set on buys
    sell_value: float = 0.0  # set on sells
    pnl: Optional[float] = None  # set on sells when closing a position


@dataclass
class EquitySnapshot:
    """Point-in-time portfolio snapshot for the equity curve."""

    timestamp: datetime
    equity: float
    cash: float
    invested: float
    unrealized_pnl: float
    open_positions: int
    exposure_pct: float
    inventory_qty: float
    mark_price: float
