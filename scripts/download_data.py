"""CLI script to download MT5 historical OHLCV datasets into data/raw/."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import download_all_data


def main() -> int:
    download_all_data()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
