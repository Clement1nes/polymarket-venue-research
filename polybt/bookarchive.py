"""Download Polymarket L2 files from a recorded-book archive (recorded live from Polymarket's websocket since 2026-05-25).

Needs BOOK_ARCHIVE_URL and, for most days, BOOK_ARCHIVE_KEY in the environment. A day with no file is
remembered as missing and reported as missing: it is never filled in from another source.
"""
import os
import threading

import pandas as pd
import requests

from . import config

BASE = os.environ.get("BOOK_ARCHIVE_URL", "")   # the archive's address for Polymarket files


class ArchiveAuthError(RuntimeError):
    pass


def fetch(data_type: str, day, symbol: str):
    """Local path of one token-day file, downloading it once. None if the archive has no file for it."""
    day = pd.Timestamp(day)
    dest = config.DATA / "bookarchive" / data_type / f"{day:%Y-%m-%d}" / f"{symbol}.csv.gz"
    missing = dest.with_suffix(".missing")
    if dest.exists():
        return dest
    if missing.exists():
        return None
    key = os.environ.get("BOOK_ARCHIVE_KEY")
    r = requests.get(f"{BASE}/{data_type}/{day:%Y/%m/%d}/{symbol}.csv.gz", timeout=600,
                     headers={"Authorization": f"Bearer {key}"} if key else {})
    dest.parent.mkdir(parents=True, exist_ok=True)
    if r.status_code == 404:
        missing.touch()
        return None
    if r.status_code == 400:  # a day the archive has not exported yet (files appear the next day): missing for now,
        return None           # and not remembered, so a later run picks it up
    if r.status_code in (401, 403):
        raise ArchiveAuthError(f"the archive refused {data_type} {day:%Y-%m-%d} ({r.status_code}): "
                              "set BOOK_ARCHIVE_KEY to a key that covers polymarket for this date")
    r.raise_for_status()
    # a killed download never leaves a half file that looks complete; the temporary name is unique because several
    # threads may ask for the same file at once (on Windows a shared name fails with "file in use")
    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.{threading.get_ident()}.part")
    tmp.write_bytes(r.content)
    try:
        tmp.replace(dest)
    except PermissionError:
        if not dest.exists():   # another thread is not the reason: let it surface
            raise
        tmp.unlink(missing_ok=True)
    return dest


def l2_paths(symbol: str, first_us: int, last_us: int) -> list:
    """Files covering [first, last] for one token; empty if the first day is missing (no book to start from)."""
    days = pd.date_range(pd.Timestamp(first_us, unit="us").normalize(), pd.Timestamp(last_us, unit="us").normalize())
    paths = [fetch("incremental_book_L2", d, symbol) for d in days]
    return [] if paths[0] is None else [p for p in paths if p is not None]
