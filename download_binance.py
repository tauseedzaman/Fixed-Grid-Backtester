#!/usr/bin/env python3
"""
Download monthly kline archives from Binance Vision (public, free).

Works for any spot symbol and interval published by Binance, e.g.:
  ETHUSDT, BTCUSDT, SOLUSDT, BNBUSDT, …
  1m, 3m, 5m, 15m, 1h, 4h, 1d, …

Examples
--------
    # Default: ETHUSDT 1m, last few years
    python download_binance.py

    # Bitcoin 1-minute for 2024
    python download_binance.py --symbol BTCUSDT --interval 1m \\
        --start 2024-01 --end 2024-12

    # Solana hourly
    python download_binance.py --symbol SOLUSDT --interval 1h \\
        --start 2023-01 --end 2025-12 --data_dir SOLUSDT_1h_data
"""

from __future__ import annotations

import argparse
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence

import requests
from dateutil.relativedelta import relativedelta
from tqdm import tqdm

VISION_BASE = "https://data.binance.vision/data/spot/monthly/klines"


def generate_months(start: datetime, end: datetime) -> List[str]:
    """Return YYYY-MM strings from start through end inclusive."""
    months: List[str] = []
    current = start.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    end_m = end.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    while current <= end_m:
        months.append(current.strftime("%Y-%m"))
        current += relativedelta(months=1)
    return months


def download_file(url: str, save_path: Path, timeout: int = 60) -> bool:
    """Stream-download a URL to disk with a progress bar. Returns success."""
    try:
        with requests.get(url, stream=True, timeout=timeout) as r:
            if r.status_code == 404:
                print(f"  skip (not available): {url.split('/')[-1]}")
                return False
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with open(save_path, "wb") as f, tqdm(
                desc=save_path.name,
                total=total or None,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                leave=False,
            ) as bar:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        bar.update(len(chunk))
        return True
    except Exception as e:
        print(f"  failed: {url} → {e}")
        if save_path.exists():
            save_path.unlink()
        return False


def parse_ym(value: str) -> datetime:
    """Parse YYYY-MM or YYYY-MM-DD into a datetime (day defaults to 1)."""
    value = value.strip()
    for fmt in ("%Y-%m", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    raise argparse.ArgumentTypeError(
        f"Invalid date '{value}'. Use YYYY-MM or YYYY-MM-DD."
    )


def download_klines(
    symbol: str,
    interval: str,
    start: datetime,
    end: datetime,
    data_dir: Path,
    sleep_s: float = 0.4,
) -> int:
    """
    Download and extract monthly kline zips.

    Layout::

        data_dir/
          zips/      SYMBOL-INTERVAL-YYYY-MM.zip
          extracted/ YYYY-MM/SYMBOL-INTERVAL-YYYY-MM.csv

    Returns:
        Number of months successfully extracted.
    """
    symbol = symbol.upper().strip()
    interval = interval.strip()
    zips_dir = data_dir / "zips"
    extracted_dir = data_dir / "extracted"
    zips_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir.mkdir(parents=True, exist_ok=True)

    months = generate_months(start, end)
    base_url = f"{VISION_BASE}/{symbol}/{interval}/"
    print(f"Symbol   : {symbol}")
    print(f"Interval : {interval}")
    print(f"Months   : {len(months)} ({months[0]} → {months[-1]})")
    print(f"Zips     : {zips_dir.resolve()}")
    print(f"Extracted: {extracted_dir.resolve()}")
    print()

    ok = 0
    for month in tqdm(months, desc="Months"):
        zip_name = f"{symbol}-{interval}-{month}.zip"
        zip_url = base_url + zip_name
        zip_path = zips_dir / zip_name

        if not (zip_path.exists() and zip_path.stat().st_size > 1000):
            print(f"Downloading {zip_name} ...")
            if not download_file(zip_url, zip_path):
                continue
            time.sleep(sleep_s)
        else:
            print(f"Cached: {zip_name}")

        extract_folder = extracted_dir / month
        extract_folder.mkdir(parents=True, exist_ok=True)
        target_csv = extract_folder / f"{symbol}-{interval}-{month}.csv"

        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                members = zf.infolist()
                if not members:
                    print(f"  empty zip: {zip_name}")
                    continue
                with zf.open(members[0]) as source, open(target_csv, "wb") as out:
                    out.write(source.read())
            ok += 1
        except Exception as e:
            print(f"  unzip failed {zip_name}: {e}")

    print(f"\nDone. Extracted {ok}/{len(months)} months.")
    print(f"Point the backtester at: {extracted_dir}")
    return ok


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """CLI for Binance Vision downloads."""
    p = argparse.ArgumentParser(
        description="Download Binance Vision monthly klines (any symbol/interval)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--symbol",
        type=str,
        default="ETHUSDT",
        help="Spot pair, e.g. ETHUSDT, BTCUSDT, SOLUSDT",
    )
    p.add_argument(
        "--interval",
        type=str,
        default="1m",
        help="Kline interval: 1m, 5m, 15m, 1h, 4h, 1d, ...",
    )
    p.add_argument(
        "--start",
        type=parse_ym,
        default=None,
        help="First month (YYYY-MM). Default: 2022-01",
    )
    p.add_argument(
        "--end",
        type=parse_ym,
        default=None,
        help="Last month (YYYY-MM). Default: previous calendar month",
    )
    p.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Output root. Default: {SYMBOL}_{INTERVAL}_data",
    )
    p.add_argument(
        "--sleep",
        type=float,
        default=0.4,
        help="Seconds between downloads (be kind to Binance CDN)",
    )
    return p.parse_args(argv)


def default_data_dir(symbol: str, interval: str) -> Path:
    """Canonical layout: BTCUSDT_1m_data/, ETHUSDT_1m_data/, etc."""
    return Path(f"{symbol.upper().strip()}_{interval.strip()}_data")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point. Returns process exit code."""
    args = parse_args(argv)
    symbol = args.symbol.upper().strip()
    interval = args.interval.strip()

    start = args.start or datetime(2022, 1, 1)
    if args.end is not None:
        end = args.end
    else:
        # Previous full month so incomplete current month is not required
        today = datetime.utcnow().replace(day=1)
        end = today - relativedelta(months=1)

    if end < start:
        print("Error: --end must be >= --start", file=sys.stderr)
        return 1

    if args.data_dir:
        data_dir = Path(args.data_dir)
    else:
        data_dir = default_data_dir(symbol, interval)

    n = download_klines(
        symbol=symbol,
        interval=interval,
        start=start,
        end=end,
        data_dir=data_dir,
        sleep_s=args.sleep,
    )
    return 0 if n > 0 else 2


if __name__ == "__main__":
    sys.exit(main())
