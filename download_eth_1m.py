#!/usr/bin/env python3
"""
Convenience wrapper: download ETHUSDT 1m klines from Binance Vision.

For other pairs use::

    python download_binance.py --symbol BTCUSDT --interval 1m --start 2024-01 --end 2024-12

Legacy output layout (compatible with older commands)::

    ETHUSDT_1m_data/zips/
    ETHUSDT_1m_data/extracted/
"""

from __future__ import annotations

import sys
from datetime import datetime

from dateutil.relativedelta import relativedelta

from download_binance import main as binance_main


def main(argv=None) -> int:
    """Download ETHUSDT 1m into ETHUSDT_1m_data/."""
    if argv is None:
        argv = sys.argv[1:]
    argv = list(argv)

    if "--symbol" not in argv:
        argv = ["--symbol", "ETHUSDT"] + argv
    if "--interval" not in argv:
        argv = ["--interval", "1m"] + argv
    if "--data_dir" not in argv:
        argv = ["--data_dir", "ETHUSDT_1m_data"] + argv
    if "--start" not in argv:
        argv = ["--start", "2017-08"] + argv
    if "--end" not in argv:
        today = datetime.utcnow().replace(day=1)
        end = today - relativedelta(months=1)
        argv = ["--end", end.strftime("%Y-%m")] + argv

    return binance_main(argv)


if __name__ == "__main__":
    sys.exit(main())
