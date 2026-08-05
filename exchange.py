"""
Exchange fill model: fees, spread, slippage, and realistic price application.

All costs are configurable. Grid limit orders default to maker fees unless
the chosen execution model treats a touch as aggressive (taker).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Tuple


class FeeType(str, Enum):
    """Fee tier applied to a fill."""

    MAKER = "maker"
    TAKER = "taker"


@dataclass
class ExchangeConfig:
    """
    Configurable exchange microstructure parameters.

    All rate fields are fractions (e.g. 0.0002 = 0.02%).

    Attributes:
        maker_fee: Fee rate for passive (limit) fills.
        taker_fee: Fee rate for aggressive (market / crossed) fills.
        slippage: Adverse price move applied on fill (fraction of price).
        spread: Bid-ask half-spread approximation (full spread = 2 * half
            if modeled as mid±half; here ``spread`` is the full bid-ask
            width as a fraction of mid, applied half to each side).
        grid_orders_as_maker: If True, grid fills use maker_fee; else taker.
    """

    maker_fee: float = 0.0002   # 0.02%
    taker_fee: float = 0.0005   # 0.05%
    slippage: float = 0.0001    # 0.01%
    spread: float = 0.0002      # 0.02% full spread
    grid_orders_as_maker: bool = True

    def fee_rate(self, fee_type: FeeType) -> float:
        """Return the commission rate for the given fee type."""
        if fee_type == FeeType.MAKER:
            return self.maker_fee
        return self.taker_fee


class Exchange:
    """
    Stateless exchange helper that converts grid levels into realistic fills.

    Buy fills pay the ask side of the spread and adverse slippage.
    Sell fills receive the bid side of the spread and adverse slippage.
    """

    def __init__(self, config: ExchangeConfig | None = None) -> None:
        """
        Args:
            config: Exchange microstructure configuration.
        """
        self.config = config or ExchangeConfig()

    def default_fee_type(self) -> FeeType:
        """Fee type used for standard grid limit fills."""
        return FeeType.MAKER if self.config.grid_orders_as_maker else FeeType.TAKER

    def buy_fill_price(self, level: float) -> float:
        """
        Realistic buy fill price at a grid level.

        Assumes limit buy rests at ``level`` but is filled through half-spread
        and slippage against the trader:
            fill = level * (1 + half_spread + slippage)

        Args:
            level: Grid buy level (theoretical limit price).

        Returns:
            Effective purchase price per unit of base asset.
        """
        half_spread = self.config.spread / 2.0
        return level * (1.0 + half_spread + self.config.slippage)

    def sell_fill_price(self, level: float) -> float:
        """
        Realistic sell fill price at a grid sell target.

        fill = level * (1 - half_spread - slippage)

        Args:
            level: Grid sell target level.

        Returns:
            Effective sale price per unit of base asset.
        """
        half_spread = self.config.spread / 2.0
        return level * (1.0 - half_spread - self.config.slippage)

    def commission(self, notional: float, fee_type: FeeType | None = None) -> float:
        """
        Commission in quote currency for a given notional.

        Args:
            notional: Absolute trade notional (qty * price).
            fee_type: Maker or taker; defaults to grid default.

        Returns:
            Commission amount >= 0.
        """
        ft = fee_type if fee_type is not None else self.default_fee_type()
        return abs(notional) * self.config.fee_rate(ft)

    def buy_cash_outlay(
        self,
        qty: float,
        fill_price: float,
        fee_type: FeeType | None = None,
    ) -> Tuple[float, float]:
        """
        Cash required to open a long.

        buy_cost = qty * fill_price + commission

        Args:
            qty: Base quantity.
            fill_price: Effective buy price.
            fee_type: Optional fee override.

        Returns:
            (buy_cost, commission)
        """
        notional = qty * fill_price
        comm = self.commission(notional, fee_type)
        return notional + comm, comm

    def sell_cash_proceeds(
        self,
        qty: float,
        fill_price: float,
        fee_type: FeeType | None = None,
    ) -> Tuple[float, float]:
        """
        Cash received when closing a long.

        sell_value = qty * fill_price - commission

        Args:
            qty: Base quantity.
            fill_price: Effective sell price.
            fee_type: Optional fee override.

        Returns:
            (sell_value, commission)
        """
        notional = qty * fill_price
        comm = self.commission(notional, fee_type)
        return notional - comm, comm
