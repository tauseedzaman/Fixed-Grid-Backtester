"""
Fixed-price grid strategy: level generation and O(log N) cross detection.

Instead of scanning every grid level every minute, we binary-search the
sorted level array for candidates inside the bar's effective price path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from execution import (
    ExecutionMode,
    PathSegment,
    bar_range_bounds,
    build_price_path,
    levels_crossed_down,
    levels_crossed_up,
)


@dataclass
class GridConfig:
    """
    Fixed geometric/arithmetic grid parameters.

    Attributes:
        lower: Lowest buy level.
        upper: Highest buy level (sell targets may extend to upper + spacing).
        spacing: Distance between adjacent levels (quote currency).
        usdt_per_level: Quote notional allocated per buy level (before fees).
    """

    lower: float = 1500.0
    upper: float = 4000.0
    spacing: float = 20.0
    usdt_per_level: float = 50.0

    def validate(self) -> None:
        """Raise ValueError if configuration is inconsistent."""
        if self.spacing <= 0:
            raise ValueError("spacing must be positive")
        if self.upper < self.lower:
            raise ValueError("upper must be >= lower")
        if self.usdt_per_level <= 0:
            raise ValueError("usdt_per_level must be positive")


class GridStrategy:
    """
    Arithmetic grid over [lower, upper] with efficient touch queries.

    Buy levels:  lower, lower+spacing, ..., <= upper
    Sell target for a buy at L: L + spacing
    """

    def __init__(self, config: GridConfig) -> None:
        """
        Args:
            config: Grid geometry and size per level.
        """
        config.validate()
        self.config = config
        self.levels: np.ndarray = self._build_levels(config)
        # Sell targets corresponding 1:1 with buy levels
        self.sell_targets: np.ndarray = np.round(self.levels + config.spacing, 8)
        # Map sell_target → buy level for O(1) reverse lookup of open lots
        self._sell_to_buy: dict[float, float] = {
            float(st): float(lv) for lv, st in zip(self.levels, self.sell_targets)
        }
        # Sorted unique sell targets for binary search
        self._sell_sorted = np.array(sorted(self._sell_to_buy.keys()), dtype=float)

    @staticmethod
    def _build_levels(config: GridConfig) -> np.ndarray:
        """Generate rounded arithmetic grid buy levels."""
        raw = np.arange(config.lower, config.upper + config.spacing * 0.5, config.spacing)
        levels = np.round(raw, 8)
        # Keep only levels within [lower, upper]
        levels = levels[(levels >= config.lower - 1e-12) & (levels <= config.upper + 1e-12)]
        return np.unique(levels)

    @property
    def n_levels(self) -> int:
        """Number of buy levels on the grid."""
        return int(len(self.levels))

    def sell_target_for(self, buy_level: float) -> float:
        """Return the sell target for a given buy level."""
        return float(np.round(buy_level + self.config.spacing, 8))

    def qty_for_level(self, buy_level: float) -> float:
        """
        Base quantity purchased at ``buy_level`` using fixed quote size.

        qty = usdt_per_level / buy_level
        (Notional is sized at the grid level; actual cash uses fill price.)
        """
        return self.config.usdt_per_level / buy_level

    def levels_in_range(self, lo: float, hi: float) -> np.ndarray:
        """
        Buy levels with lo <= level <= hi, via binary search.

        Args:
            lo: Range low.
            hi: Range high.

        Returns:
            Sorted numpy array of candidate buy levels.
        """
        if hi < lo or len(self.levels) == 0:
            return np.array([], dtype=float)
        left = int(np.searchsorted(self.levels, lo, side="left"))
        right = int(np.searchsorted(self.levels, hi, side="right"))
        return self.levels[left:right]

    def sell_targets_in_range(self, lo: float, hi: float) -> np.ndarray:
        """
        Sell targets with lo <= target <= hi, via binary search.
        """
        if hi < lo or len(self._sell_sorted) == 0:
            return np.array([], dtype=float)
        left = int(np.searchsorted(self._sell_sorted, lo, side="left"))
        right = int(np.searchsorted(self._sell_sorted, hi, side="right"))
        return self._sell_sorted[left:right]

    def buy_level_for_sell_target(self, sell_target: float) -> Optional[float]:
        """Map a sell target back to its buy level, if it belongs to the grid."""
        return self._sell_to_buy.get(float(sell_target))

    def path_for_bar(
        self,
        open_: float,
        high: float,
        low: float,
        close: float,
        mode: ExecutionMode,
    ) -> List[PathSegment]:
        """Build the execution path for a bar under the given mode."""
        return build_price_path(open_, high, low, close, mode)

    def candidate_window(
        self,
        open_: float,
        high: float,
        low: float,
        close: float,
        mode: ExecutionMode,
    ) -> Tuple[float, float]:
        """Effective [path_low, path_high] for candidate filtering."""
        return bar_range_bounds(open_, high, low, close, mode)

    def collect_events_on_segment(
        self,
        segment: PathSegment,
        open_buy_levels: Sequence[float],
        open_sell_targets: Sequence[float],
    ) -> List[Tuple[str, float]]:
        """
        Ordered fill events on one path segment.

        Returns a list of (\"sell\", sell_target) and/or (\"buy\", buy_level)
        in the order price would hit them while walking the segment.

        Only levels present in the provided open/available sets are emitted:
          - sells: sell_target must be in open_sell_targets (have inventory)
          - buys: buy_level must NOT be in open_buy_levels (no inventory yet);
            caller filters further by availability.

        Args:
            segment: Directed move.
            open_buy_levels: Levels that currently have open positions
                (excluded from new buys; used only for context).
            open_sell_targets: Sell targets of open positions.

        Returns:
            Ordered events as (side, price_level) tuples.
        """
        events: List[Tuple[str, float]] = []
        open_buy_set = set(float(x) for x in open_buy_levels)
        open_sell_set = set(float(x) for x in open_sell_targets)

        if segment.going_down:
            # Candidate buys: grid levels in segment range, not already open
            cands = self.levels_in_range(segment.end, segment.start)
            # Include levels equal to end (touch)
            crossed = levels_crossed_down(segment, [float(x) for x in cands])
            for lv in crossed:
                if lv not in open_buy_set:
                    events.append(("buy", float(lv)))

        elif segment.going_up:
            # Candidate sells: open sell targets in segment range
            if open_sell_set:
                # Filter open targets in range then determine cross order
                in_range = sorted(
                    t for t in open_sell_set if segment.start < t <= segment.end or (
                        segment.low() <= t <= segment.high()
                    )
                )
                crossed = levels_crossed_up(segment, in_range)
                for st in crossed:
                    events.append(("sell", float(st)))

        return events

    def events_for_bar(
        self,
        open_: float,
        high: float,
        low: float,
        close: float,
        mode: ExecutionMode,
        open_positions: dict,
    ) -> List[Tuple[str, float]]:
        """
        Full ordered list of (side, level) events for one bar.

        For sells, ``level`` is the sell_target.
        For buys, ``level`` is the buy grid level.

        Args:
            open_: Bar open.
            high: Bar high.
            low: Bar low.
            close: Bar close.
            mode: Execution mode A/B/C.
            open_positions: Mapping buy_level → Position (or any truthy value).

        Returns:
            Ordered execution events for this bar.
        """
        path = self.path_for_bar(open_, high, low, close, mode)
        if not path:
            return []

        # Track simulated inventory changes within the bar so a level
        # bought earlier in the path can be sold later on the same path
        # (allowed only if the path itself reaches both prices — no free H+L).
        sim_open: dict = dict(open_positions)
        all_events: List[Tuple[str, float]] = []

        for seg in path:
            open_buy_levels = list(sim_open.keys())
            open_sell_targets = [
                self.sell_target_for(float(lv)) for lv in sim_open.keys()
            ]
            seg_events = self.collect_events_on_segment(
                seg, open_buy_levels, open_sell_targets
            )
            for side, lvl in seg_events:
                if side == "buy":
                    if lvl in sim_open:
                        continue
                    # Tentatively mark open so we don't double-buy on later segs
                    sim_open[lvl] = True
                    all_events.append(("buy", lvl))
                else:
                    # sell: lvl is sell_target
                    buy_lv = self.buy_level_for_sell_target(lvl)
                    if buy_lv is None or buy_lv not in sim_open:
                        continue
                    del sim_open[buy_lv]
                    all_events.append(("sell", lvl))

        return all_events
