"""
Intrabar execution models for OHLC candles.

Modes
-----
A – Optimistic
    Process sells on the high path and buys on the low path in the order that
    maximises completed cycles (sells first when inventory exists and high
    reaches targets, then buys on low). This reproduces the classic optimistic
    grid simulator; use only for upper-bound research.

B – Conservative (default, preferred)
    Never allow a free round-trip that depends on both the bar high and low
    in a favourable order. Path is determined solely from open→close direction:
      - Bearish / flat (close <= open): price walks open → low → close.
        Only downward crossings (buys) along this path; sells only if the sell
        target is touched on the open→low→close path (i.e. sell target <= open
        and >= low, reached while walking down, or sell target between low and
        close on the way back up to close if close > low).
      - Bullish (close > open): price walks open → high → close.
        Sells on the way up; buys only if low is not used for free profit —
        buys require the level to be crossed on open→high→close only, which
        means buys are limited to levels between open and close on pullbacks
        that stay within the OC range. Wick extremes that would require the
        opposite wick are ignored.

    Practical conservative rule implemented:
      1. Determine primary path from open to close via the extreme in the
         direction of the bar (O→H→C if close>=open else O→L→C).
      2. Do NOT visit the opposite wick.
      3. Walk segments in order; fill crossed grid levels in path order.
      4. A level cannot be bought and sold within the same bar unless both
         events occur on this single path (no free high+low arbitrage).

C – Intrabar approximation
    Standard bar-path heuristic used in many engines:
      - If close >= open: O → L → H → C
      - If close < open:  O → H → L → C
    Both wicks are visited, but order is fixed by candle colour so the
    simulator never picks the more profitable of two orderings ad hoc.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List, Sequence, Tuple


class ExecutionMode(str, Enum):
    """Supported intrabar execution models."""

    OPTIMISTIC = "A"
    CONSERVATIVE = "B"
    INTRABAR = "C"

    @classmethod
    def from_string(cls, value: str) -> "ExecutionMode":
        """
        Parse user input into an ExecutionMode.

        Accepts: A/B/C, optimistic/conservative/intrabar, and enum names.
        """
        v = value.strip().upper()
        aliases = {
            "A": cls.OPTIMISTIC,
            "OPTIMISTIC": cls.OPTIMISTIC,
            "MODE_A": cls.OPTIMISTIC,
            "B": cls.CONSERVATIVE,
            "CONSERVATIVE": cls.CONSERVATIVE,
            "MODE_B": cls.CONSERVATIVE,
            "C": cls.INTRABAR,
            "INTRABAR": cls.INTRABAR,
            "INTRABAR_APPROXIMATION": cls.INTRABAR,
            "MODE_C": cls.INTRABAR,
        }
        if v not in aliases:
            raise ValueError(
                f"Unknown execution mode '{value}'. Use A/B/C or "
                "optimistic/conservative/intrabar."
            )
        return aliases[v]


@dataclass(frozen=True)
class PathSegment:
    """
    Directed price move from ``start`` to ``end`` within a bar.

    Walking a segment fills buy levels when price moves down through them
    and sell targets when price moves up through them.
    """

    start: float
    end: float

    @property
    def going_up(self) -> bool:
        """True if this segment is an upward move."""
        return self.end > self.start

    @property
    def going_down(self) -> bool:
        """True if this segment is a downward move."""
        return self.end < self.start

    def low(self) -> float:
        """Lower bound of the segment."""
        return min(self.start, self.end)

    def high(self) -> float:
        """Upper bound of the segment."""
        return max(self.start, self.end)


def build_price_path(
    open_: float,
    high: float,
    low: float,
    close: float,
    mode: ExecutionMode,
) -> List[PathSegment]:
    """
    Build the ordered list of price segments for an OHLC bar.

    Args:
        open_: Bar open.
        high: Bar high.
        low: Bar low.
        close: Bar close.
        mode: Execution model A/B/C.

    Returns:
        Ordered path segments to walk for fill simulation.
    """
    # Degenerate bar
    if high < low:
        high, low = low, high

    if mode == ExecutionMode.OPTIMISTIC:
        # Favourable ordering for long grid: take sells on highs first,
        # then buys on lows (classic optimistic grid backtest).
        # Path: open → high → low → close  when that maximises sell-then-buy,
        # else open → low → high → close.
        # We always do high-before-low after open so inventory can sell first
        # then reload — the optimistic free-cycle path.
        return _segments_from_points([open_, high, low, close])

    if mode == ExecutionMode.CONSERVATIVE:
        # Only the body-direction wick; ignore the opposite wick entirely.
        if close >= open_:
            # Bullish/flat: open → high → close (never visits low)
            return _segments_from_points([open_, high, close])
        # Bearish: open → low → close (never visits high)
        return _segments_from_points([open_, low, close])

    if mode == ExecutionMode.INTRABAR:
        # Colour-conditional full wick path (fixed order, not cherry-picked).
        if close >= open_:
            return _segments_from_points([open_, low, high, close])
        return _segments_from_points([open_, high, low, close])

    raise ValueError(f"Unhandled mode: {mode}")


def _segments_from_points(points: Sequence[float]) -> List[PathSegment]:
    """
    Convert a sequence of price waypoints into non-zero segments.

    Duplicate consecutive points are skipped.
    """
    segs: List[PathSegment] = []
    for i in range(len(points) - 1):
        a, b = float(points[i]), float(points[i + 1])
        if a != b:
            segs.append(PathSegment(start=a, end=b))
    return segs


def levels_crossed_down(
    segment: PathSegment,
    candidate_levels: Sequence[float],
) -> List[float]:
    """
    Grid levels crossed downward on ``segment`` (eligible buy triggers).

    A level L is crossed down if the segment moves from strictly above L
    to at or below L:
        start > L and end <= L

    Levels are returned from highest to lowest (order encountered when
    price falls).

    Args:
        segment: Directed price move.
        candidate_levels: Sorted ascending grid levels to consider.

    Returns:
        Levels crossed on this downward move, in encounter order (high→low).
    """
    if not segment.going_down or not candidate_levels:
        return []

    crossed: List[float] = []
    # Encounter order when falling: high levels first
    for level in reversed(list(candidate_levels)):
        if segment.start > level >= segment.end or (
            segment.start > level and segment.end <= level
        ):
            # Unified: start > level and end <= level
            if segment.start > level and segment.end <= level:
                crossed.append(level)
    return crossed


def levels_crossed_up(
    segment: PathSegment,
    candidate_levels: Sequence[float],
) -> List[float]:
    """
    Price levels crossed upward on ``segment`` (eligible sell triggers).

    A target T is crossed up if:
        start < T and end >= T

    Returned in encounter order (low→high).

    Args:
        segment: Directed price move.
        candidate_levels: Sorted ascending sell targets to consider.

    Returns:
        Targets crossed on this upward move, in encounter order.
    """
    if not segment.going_up or not candidate_levels:
        return []

    crossed: List[float] = []
    for level in candidate_levels:
        if segment.start < level and segment.end >= level:
            crossed.append(level)
    return crossed


def bar_range_bounds(
    open_: float,
    high: float,
    low: float,
    close: float,
    mode: ExecutionMode,
) -> Tuple[float, float]:
    """
    Effective [path_low, path_high] visited under the execution mode.

    Used for fast pre-filtering of candidate grid levels without walking
    the full path when nothing is nearby.
    """
    path = build_price_path(open_, high, low, close, mode)
    if not path:
        return min(open_, close), max(open_, close)
    lo = min(s.low() for s in path)
    hi = max(s.high() for s in path)
    return lo, hi
