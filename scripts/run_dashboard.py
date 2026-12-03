"""CLI launcher for the XAUUSD AI Quant Dashboard."""

from __future__ import annotations

import argparse
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch XAUUSD AI Quant Dashboard.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically.")
    return parser.parse_args()


def _open_browser_later(url: str, delay_sec: float = 1.5) -> None:
    def _worker() -> None:
        time.sleep(delay_sec)
        webbrowser.open(url)

    threading.Thread(target=_worker, daemon=True).start()


def main() -> int:
    args = parse_args()
    url = f"http://{args.host}:{args.port}"
    print(f"Starting XAUUSD AI Quant Dashboard at {url}")
    if not args.no_browser:
        _open_browser_later(url)

    uvicorn.run(
        "dashboard.app:app",
        host=args.host,
        port=args.port,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
