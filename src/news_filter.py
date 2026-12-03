"""High-impact USD economic news blackout filter with local caching & CSV fallback."""

from __future__ import annotations

import csv
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

import config


def _parse_event_list(raw_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    parsed: list[dict[str, Any]] = []
    for item in raw_items:
        date_str = item.get("date") or item.get("datetime_utc")
        if not date_str:
            continue
        try:
            dt = pd.to_datetime(date_str, utc=True).to_pydatetime()
        except Exception:
            continue
        parsed.append(
            {
                "datetime_utc": dt,
                "currency": str(item.get("country") or item.get("currency") or "").strip(),
                "impact": str(item.get("impact") or "").strip(),
                "title": str(item.get("title") or "").strip(),
            }
        )
    return parsed


def _load_manual_csv(manual_csv_path: Path) -> list[dict[str, Any]]:
    if not manual_csv_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with manual_csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return _parse_event_list(rows)


def load_economic_events(
    allow_network: bool = True,
    cache_path: Path = config.NEWS_CACHE_PATH,
    manual_csv_path: Path = config.NEWS_MANUAL_CSV_PATH,
    ttl_hours: int = config.NEWS_CACHE_TTL_HOURS,
    feed_url: str = config.NEWS_FEED_URL,
) -> tuple[list[dict[str, Any]], str]:
    """Load economic calendar events from fresh cache, live ForexFactory JSON, stale cache, or CSV."""
    events: list[dict[str, Any]] = []
    source = "unavailable"

    now_ts = datetime.now(timezone.utc).timestamp()
    cache_fresh = (
        cache_path.exists()
        and (now_ts - cache_path.stat().st_mtime) < (ttl_hours * 3600.0)
    )

    if cache_fresh:
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            events.extend(_parse_event_list(raw))
            source = "fresh_cache"
        except Exception:
            cache_fresh = False

    if not cache_fresh and allow_network:
        try:
            req = urllib.request.Request(
                feed_url,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=6) as resp:
                payload = resp.read().decode("utf-8")
            raw = json.loads(payload)
            if isinstance(raw, list):
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(payload, encoding="utf-8")
                events.extend(_parse_event_list(raw))
                source = "live_fetch"
        except Exception:
            pass

    if source == "unavailable" and cache_path.exists():
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            events.extend(_parse_event_list(raw))
            source = "stale_cache"
        except Exception:
            pass

    manual_events = _load_manual_csv(manual_csv_path)
    if manual_events:
        events.extend(manual_events)
        if source == "unavailable":
            source = "local_csv"

    return events, source


def evaluate_news_blackout(
    events: list[dict[str, Any]],
    now_utc: datetime,
    before_min: int = config.NEWS_BLACKOUT_BEFORE_MIN,
    after_min: int = config.NEWS_BLACKOUT_AFTER_MIN,
    upcoming_hours: int = 72,
) -> dict[str, Any]:
    """Evaluate whether now_utc falls inside a High-impact USD news blackout window."""
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    else:
        now_utc = now_utc.astimezone(timezone.utc)

    blocking: list[dict[str, Any]] = []
    upcoming: list[dict[str, Any]] = []

    for ev in events:
        if ev.get("currency", "").upper() != "USD":
            continue
        if ev.get("impact", "").lower() != "high":
            continue

        ev_dt: datetime = ev["datetime_utc"]
        if ev_dt.tzinfo is None:
            ev_dt = ev_dt.replace(tzinfo=timezone.utc)
        else:
            ev_dt = ev_dt.astimezone(timezone.utc)

        delta_min = (ev_dt - now_utc).total_seconds() / 60.0
        item = {
            "time_utc": ev_dt.strftime("%Y-%m-%d %H:%M UTC"),
            "title": ev.get("title", ""),
            "delta_min": round(delta_min, 1),
        }

        # delta_min > 0 means event is in the future (block up to before_min before release).
        # delta_min < 0 means event already passed (block up to after_min after release).
        if -float(after_min) <= delta_min <= float(before_min):
            blocking.append(item)
        elif 0.0 <= delta_min <= float(upcoming_hours) * 60.0:
            upcoming.append(item)

    blocking.sort(key=lambda x: abs(x["delta_min"]))
    upcoming.sort(key=lambda x: x["delta_min"])

    return {
        "is_blocked": len(blocking) > 0,
        "blocking_events": blocking,
        "upcoming_events": upcoming,
    }


def check_news_blackout(
    now_utc: datetime | None = None,
    before_min: int = config.NEWS_BLACKOUT_BEFORE_MIN,
    after_min: int = config.NEWS_BLACKOUT_AFTER_MIN,
    allow_network: bool = True,
) -> dict[str, Any]:
    """Load calendar events and evaluate current High-impact USD blackout status."""
    ref_time = now_utc if now_utc is not None else datetime.now(timezone.utc)
    events, source = load_economic_events(allow_network=allow_network)
    res = evaluate_news_blackout(
        events=events,
        now_utc=ref_time,
        before_min=before_min,
        after_min=after_min,
    )
    res["source"] = source
    res["checked_at_utc"] = ref_time.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    res["window_min"] = f"-{before_min}m / +{after_min}m"
    return res
