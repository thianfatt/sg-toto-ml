"""Automated historical seeding (GitHub archive) and live Singapore Pools TOTO scraper."""

from __future__ import annotations

import base64
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Optional

import requests
from bs4 import BeautifulSoup

from toto_ml.config import (
    ERA_649_START_DATE,
    GITHUB_ARCHIVE_CSV_URL,
    SG_POOLS_DRAW_DETAIL_URL,
    SG_POOLS_DRAW_LIST_URL,
)
from toto_ml.data.storage import DrawRecord, PrizeTierRecord, TotoDatabase

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def seed_from_github_archive(
    db: TotoDatabase,
    url: str = GITHUB_ARCHIVE_CSV_URL,
    timeout: int = 20,
) -> dict:
    """Seed modern 6/49 TOTO draw history from the public GitHub archive CSV."""
    resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=timeout)
    resp.raise_for_status()
    draws_upserted, prizes_upserted = db.import_csv_text(resp.text, source="github_archive")
    db.log_sync(
        source="github_archive",
        draws_added=draws_upserted,
        prizes_updated=prizes_upserted,
        status="ok",
        message=f"Seeded {draws_upserted} modern 6/49 draws from archive",
    )
    return {
        "source": "github_archive",
        "draws_upserted": draws_upserted,
        "prizes_upserted": prizes_upserted,
    }


def fetch_sg_pools_draw_list(
    url: str = SG_POOLS_DRAW_LIST_URL,
    timeout: int = 15,
) -> list[tuple[int, str, str]]:
    """Fetch available recent draws from Singapore Pools draw dropdown HTML.

    Returns list of (draw_number, iso_date, query_string) ordered newest-first.
    """
    resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=timeout)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    draws: list[tuple[int, str, str]] = []
    for opt in soup.find_all("option"):
        val = opt.get("value")
        qs = opt.get("querystring") or opt.get("queryString")
        date_text = opt.get_text(strip=True)
        if not val or not val.isdigit():
            continue
        draw_num = int(val)
        if not qs:
            token = base64.b64encode(f"DrawNumber={draw_num}".encode()).decode()
            qs = f"sppl={token}"
        iso_date = _parse_sg_date(date_text)
        if iso_date and iso_date >= ERA_649_START_DATE:
            draws.append((draw_num, iso_date, qs))
    return draws


def parse_sg_pools_draw_html(html: str) -> Optional[DrawRecord]:
    """Parse a Singapore Pools TOTO draw results page into a DrawRecord with Group 1-7 shares."""
    soup = BeautifulSoup(html, "html.parser")

    draw_num_el = soup.select_one("th.drawNumber")
    draw_date_el = soup.select_one("th.drawDate")
    if not draw_num_el or not draw_date_el:
        return None

    m = re.search(r"(\d+)", draw_num_el.get_text(strip=True))
    if not m:
        return None
    draw_number = int(m.group(1))

    iso_date = _parse_sg_date(draw_date_el.get_text(strip=True))
    if not iso_date:
        return None

    win_nums: list[int] = []
    for idx in range(1, 7):
        cell = soup.select_one(f"td.win{idx}")
        if not cell:
            return None
        val_txt = cell.get_text(strip=True)
        if not val_txt.isdigit():
            return None
        win_nums.append(int(val_txt))

    add_el = soup.select_one("td.additional")
    if not add_el or not add_el.get_text(strip=True).isdigit():
        return None
    additional_number = int(add_el.get_text(strip=True))

    jackpot_el = soup.select_one("td.jackpotPrize")
    group1_pool = _parse_money(jackpot_el.get_text(strip=True)) if jackpot_el else None

    prizes: list[PrizeTierRecord] = []
    shares_table = soup.select_one("table.tableWinningShares")
    if shares_table:
        for tr in shares_table.select("tbody tr"):
            tds = [td.get_text(strip=True) for td in tr.find_all("td")]
            if len(tds) != 3:
                continue
            gm = re.search(r"Group\s+(\d+)", tds[0], re.I)
            if not gm:
                continue
            group_num = int(gm.group(1))
            share_amount = _parse_money(tds[1])
            winning_shares = _parse_int(tds[2])
            prizes.append(
                PrizeTierRecord(
                    prize_group=group_num,
                    share_amount=share_amount,
                    winning_shares=winning_shares,
                )
            )

    rec = DrawRecord(
        draw_number=draw_number,
        draw_date=iso_date,
        winning_numbers=tuple(sorted(win_nums)),  # type: ignore[arg-type]
        additional_number=additional_number,
        group1_pool=group1_pool,
        source="singapore_pools",
        prizes=tuple(prizes),
    )
    rec.validate()
    return rec


def fetch_sg_pools_draw_detail(
    draw_number: int,
    query_string: Optional[str] = None,
    timeout: int = 15,
) -> Optional[DrawRecord]:
    """Fetch and parse a single draw's official Singapore Pools result page."""
    if not query_string:
        token = base64.b64encode(f"DrawNumber={draw_number}".encode()).decode()
        query_string = f"sppl={token}"
    url = f"{SG_POOLS_DRAW_DETAIL_URL}?{query_string}"
    resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=timeout)
    resp.raise_for_status()
    return parse_sg_pools_draw_html(resp.text)


def sync_from_singapore_pools(
    db: TotoDatabase,
    max_draws: int = 315,
    only_missing_or_unpriced: bool = True,
    max_workers: int = 8,
    timeout: int = 15,
) -> dict:
    """Incrementally fetch latest draws & Group 1-7 payouts from Singapore Pools."""
    draw_list = fetch_sg_pools_draw_list(timeout=timeout)[:max_draws]
    existing = db.get_existing_draw_numbers()
    priced = db.get_draws_with_prizes()

    targets: list[tuple[int, str]] = []
    for draw_num, _iso_date, qs in draw_list:
        if only_missing_or_unpriced and (draw_num in existing and draw_num in priced):
            continue
        targets.append((draw_num, qs))

    if not targets:
        db.log_sync("singapore_pools", 0, 0, "ok", "Already up to date")
        return {
            "source": "singapore_pools",
            "fetched": 0,
            "draws_upserted": 0,
            "prizes_upserted": 0,
            "errors": 0,
        }

    records: list[DrawRecord] = []
    errors = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(fetch_sg_pools_draw_detail, dn, qs, timeout): dn for dn, qs in targets
        }
        for fut in as_completed(futures):
            try:
                rec = fut.result()
                if rec is not None:
                    records.append(rec)
            except Exception:
                errors += 1

    draws_upserted, prizes_upserted = db.upsert_draws(records, modern_era_only=True)
    db.log_sync(
        source="singapore_pools",
        draws_added=draws_upserted,
        prizes_updated=prizes_upserted,
        status="ok" if errors == 0 else "partial",
        message=f"Synced {draws_upserted} draws ({prizes_upserted} prize rows), {errors} errors",
    )
    return {
        "source": "singapore_pools",
        "fetched": len(records),
        "draws_upserted": draws_upserted,
        "prizes_upserted": prizes_upserted,
        "errors": errors,
    }


def sync_all(
    db: TotoDatabase,
    include_archive_seed: bool = True,
    max_sg_pools_draws: int = 315,
) -> dict:
    """Run full sync: seed 6/49 archive if requested/needed, then sync Singapore Pools latest + payouts."""
    result: dict = {"archive": None, "singapore_pools": None, "warnings": []}
    if include_archive_seed:
        try:
            result["archive"] = seed_from_github_archive(db)
        except Exception as exc:
            result["warnings"].append(f"Archive seed failed: {exc}")

    try:
        result["singapore_pools"] = sync_from_singapore_pools(
            db, max_draws=max_sg_pools_draws, only_missing_or_unpriced=True
        )
    except Exception as exc:
        result["warnings"].append(f"Singapore Pools live sync failed: {exc}")

    result["summary"] = db.get_summary()
    return result


def _parse_sg_date(raw: str) -> Optional[str]:
    text = raw.strip()
    for fmt in ("%a, %d %b %Y", "%d %b %Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _parse_money(raw: str) -> Optional[float]:
    cleaned = raw.strip().replace("$", "").replace(",", "")
    if not cleaned or cleaned == "-":
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_int(raw: str) -> int:
    cleaned = raw.strip().replace(",", "")
    if not cleaned or cleaned == "-":
        return 0
    try:
        return int(cleaned)
    except ValueError:
        return 0
