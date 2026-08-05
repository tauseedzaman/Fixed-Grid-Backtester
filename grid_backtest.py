"""
Legacy entry point — delegates to the modular backtester.

Prefer::

    python backtester.py --mode B --start 2024-01-01 --end 2024-06-01

See ``backtester.py -h`` and ``download_binance.py -h`` for data + CLI options.
"""

from __future__ import annotations

import sys

from backtester import main


if __name__ == "__main__":
    sys.exit(main())
