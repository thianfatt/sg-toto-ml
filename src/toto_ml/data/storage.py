"""SQLite storage layer for Singapore Pools TOTO draws and Group 1-7 prize tables."""

from __future__ import annotations

import csv
import io
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from toto_ml.config import DEFAULT_DB_PATH, ERA_649_START_DATE, MAIN_PICK_COUNT, NUM_BALLS


@dataclass(frozen=True)
class PrizeTierRecord:
    """Winning share and payout details for a single prize group (1..7) of a draw."""

    prize_group: int
    share_amount: Optional[float]  # None if no winners (e.g. snowballed) or unavailable
    winning_shares: int  # 0 if no winners


@dataclass(frozen=True)
class DrawRecord:
    """A single Singapore Pools TOTO 6/49 draw."""

    draw_number: int
    draw_date: str  # ISO YYYY-MM-DD
    winning_numbers: tuple[int, int, int, int, int, int]
    additional_number: int
    group1_pool: Optional[float] = None
    source: str = "manual"
    prizes: tuple[PrizeTierRecord, ...] = field(default_factory=tuple)

    def validate(self) -> None:
        if len(self.winning_numbers) != MAIN_PICK_COUNT:
            raise ValueError(f"Expected {MAIN_PICK_COUNT} winning numbers, got {len(self.winning_numbers)}")
        nums = set(self.winning_numbers)
        if len(nums) != MAIN_PICK_COUNT:
            raise ValueError(f"Duplicate winning numbers in draw {self.draw_number}: {self.winning_numbers}")
        if any(n < 1 or n > NUM_BALLS for n in nums):
            raise ValueError(f"Winning numbers out of 1..{NUM_BALLS} range in draw {self.draw_number}")
        if not (1 <= self.additional_number <= NUM_BALLS):
            raise ValueError(f"Additional number {self.additional_number} out of range in draw {self.draw_number}")
        if self.additional_number in nums:
            raise ValueError(
                f"Additional number {self.additional_number} duplicates winning numbers in draw {self.draw_number}"
            )
        datetime.strptime(self.draw_date, "%Y-%m-%d")


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS draws (
    draw_number INTEGER PRIMARY KEY,
    draw_date TEXT NOT NULL,
    win1 INTEGER NOT NULL,
    win2 INTEGER NOT NULL,
    win3 INTEGER NOT NULL,
    win4 INTEGER NOT NULL,
    win5 INTEGER NOT NULL,
    win6 INTEGER NOT NULL,
    additional_number INTEGER NOT NULL,
    group1_pool REAL,
    source TEXT NOT NULL DEFAULT 'unknown',
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_draws_date ON draws(draw_date);

CREATE TABLE IF NOT EXISTS draw_prizes (
    draw_number INTEGER NOT NULL,
    prize_group INTEGER NOT NULL,
    share_amount REAL,
    winning_shares INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (draw_number, prize_group),
    FOREIGN KEY (draw_number) REFERENCES draws(draw_number) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS sync_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    draws_added INTEGER NOT NULL,
    prizes_updated INTEGER NOT NULL,
    status TEXT NOT NULL,
    message TEXT,
    synced_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


class TotoDatabase:
    """SQLite database manager for historical TOTO 6/49 draws and prize tables."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def upsert_draws(self, records: Iterable[DrawRecord], modern_era_only: bool = True) -> tuple[int, int]:
        """Insert or update draws and optional prize rows. Returns (draws_upserted, prize_rows_upserted)."""
        draws_count = 0
        prizes_count = 0
        with self._connect() as conn:
            for rec in records:
                if modern_era_only and rec.draw_date < ERA_649_START_DATE:
                    continue
                rec.validate()
                w = tuple(sorted(rec.winning_numbers))
                conn.execute(
                    """
                    INSERT INTO draws (
                        draw_number, draw_date, win1, win2, win3, win4, win5, win6,
                        additional_number, group1_pool, source, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(draw_number) DO UPDATE SET
                        draw_date = excluded.draw_date,
                        win1 = excluded.win1,
                        win2 = excluded.win2,
                        win3 = excluded.win3,
                        win4 = excluded.win4,
                        win5 = excluded.win5,
                        win6 = excluded.win6,
                        additional_number = excluded.additional_number,
                        group1_pool = COALESCE(excluded.group1_pool, draws.group1_pool),
                        source = CASE
                            WHEN excluded.source = 'singapore_pools' THEN 'singapore_pools'
                            ELSE draws.source
                        END,
                        updated_at = CURRENT_TIMESTAMP
                    """,
                    (
                        rec.draw_number,
                        rec.draw_date,
                        w[0],
                        w[1],
                        w[2],
                        w[3],
                        w[4],
                        w[5],
                        rec.additional_number,
                        rec.group1_pool,
                        rec.source,
                    ),
                )
                draws_count += 1
                for p in rec.prizes:
                    conn.execute(
                        """
                        INSERT INTO draw_prizes (draw_number, prize_group, share_amount, winning_shares)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(draw_number, prize_group) DO UPDATE SET
                            share_amount = excluded.share_amount,
                            winning_shares = excluded.winning_shares
                        """,
                        (rec.draw_number, p.prize_group, p.share_amount, p.winning_shares),
                    )
                    prizes_count += 1
        return draws_count, prizes_count

    def log_sync(self, source: str, draws_added: int, prizes_updated: int, status: str, message: str = "") -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sync_log (source, draws_added, prizes_updated, status, message)
                VALUES (?, ?, ?, ?, ?)
                """,
                (source, draws_added, prizes_updated, status, message),
            )

    def get_existing_draw_numbers(self) -> set[int]:
        with self._connect() as conn:
            rows = conn.execute("SELECT draw_number FROM draws").fetchall()
            return {int(r["draw_number"]) for r in rows}

    def get_draws_with_prizes(self) -> set[int]:
        with self._connect() as conn:
            rows = conn.execute("SELECT DISTINCT draw_number FROM draw_prizes").fetchall()
            return {int(r["draw_number"]) for r in rows}

    def load_draws_df(self, modern_era_only: bool = True) -> pd.DataFrame:
        """Load draws ordered chronologically by draw_number ascending."""
        query = """
            SELECT draw_number, draw_date, win1, win2, win3, win4, win5, win6,
                   additional_number, group1_pool, source
            FROM draws
        """
        params: tuple[str, ...] = ()
        if modern_era_only:
            query += " WHERE draw_date >= ?"
            params = (ERA_649_START_DATE,)
        query += " ORDER BY draw_number ASC"
        with self._connect() as conn:
            df = pd.read_sql_query(query, conn, params=params)
        return df

    def load_prizes_map(self) -> dict[int, dict[int, PrizeTierRecord]]:
        """Return {draw_number: {prize_group: PrizeTierRecord}}."""
        prizes_map: dict[int, dict[int, PrizeTierRecord]] = {}
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT draw_number, prize_group, share_amount, winning_shares FROM draw_prizes"
            ).fetchall()
        for r in rows:
            dn = int(r["draw_number"])
            pg = int(r["prize_group"])
            prizes_map.setdefault(dn, {})[pg] = PrizeTierRecord(
                prize_group=pg,
                share_amount=float(r["share_amount"]) if r["share_amount"] is not None else None,
                winning_shares=int(r["winning_shares"]),
            )
        return prizes_map

    def get_summary(self) -> dict:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_draws,
                    MIN(draw_number) AS first_draw_number,
                    MAX(draw_number) AS latest_draw_number,
                    MIN(draw_date) AS first_draw_date,
                    MAX(draw_date) AS latest_draw_date
                FROM draws
                WHERE draw_date >= ?
                """,
                (ERA_649_START_DATE,),
            ).fetchone()
            prize_draws = conn.execute(
                """
                SELECT COUNT(DISTINCT dp.draw_number) AS c
                FROM draw_prizes dp
                JOIN draws d ON d.draw_number = dp.draw_number
                WHERE d.draw_date >= ?
                """,
                (ERA_649_START_DATE,),
            ).fetchone()["c"]
            latest_draws = conn.execute(
                """
                SELECT draw_number, draw_date, win1, win2, win3, win4, win5, win6,
                       additional_number, group1_pool, source
                FROM draws
                WHERE draw_date >= ?
                ORDER BY draw_number DESC
                LIMIT 15
                """,
                (ERA_649_START_DATE,),
            ).fetchall()
            last_sync = conn.execute(
                """
                SELECT source, draws_added, prizes_updated, status, message, synced_at
                FROM sync_log
                ORDER BY id DESC
                LIMIT 1
                """
            ).fetchone()

        return {
            "total_draws": int(row["total_draws"] or 0),
            "draws_with_prizes": int(prize_draws or 0),
            "first_draw_number": row["first_draw_number"],
            "latest_draw_number": row["latest_draw_number"],
            "first_draw_date": row["first_draw_date"],
            "latest_draw_date": row["latest_draw_date"],
            "era_start_date": ERA_649_START_DATE,
            "last_sync": dict(last_sync) if last_sync else None,
            "recent_draws": [
                {
                    "draw_number": int(r["draw_number"]),
                    "draw_date": r["draw_date"],
                    "winning_numbers": [r["win1"], r["win2"], r["win3"], r["win4"], r["win5"], r["win6"]],
                    "additional_number": int(r["additional_number"]),
                    "group1_pool": float(r["group1_pool"]) if r["group1_pool"] is not None else None,
                    "source": r["source"],
                }
                for r in latest_draws
            ],
        }

    def export_csv(self) -> str:
        """Export modern 6/49 draws (and optional Group 1-4 payouts) as CSV text."""
        df = self.load_draws_df(modern_era_only=True)
        prizes_map = self.load_prizes_map()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "draw_number", "draw_date", "win1", "win2", "win3", "win4", "win5", "win6",
            "additional_number", "group1_pool",
            "g1_share", "g1_winners", "g2_share", "g2_winners",
            "g3_share", "g3_winners", "g4_share", "g4_winners", "source",
        ])
        for row in df.itertuples(index=False):
            dn = int(row.draw_number)
            pm = prizes_map.get(dn, {})
            extra = []
            for g in (1, 2, 3, 4):
                tier = pm.get(g)
                extra.append(tier.share_amount if tier and tier.share_amount is not None else "")
                extra.append(tier.winning_shares if tier else "")
            writer.writerow([
                dn, row.draw_date, row.win1, row.win2, row.win3, row.win4, row.win5, row.win6,
                row.additional_number,
                "" if pd.isna(row.group1_pool) else row.group1_pool,
                *extra,
                row.source,
            ])
        return buf.getvalue()

    def import_csv_text(self, csv_text: str, source: str = "csv_upload") -> tuple[int, int]:
        """Import draws from either our exported CSV schema or playingmeow's toto_prizes.csv schema."""
        reader = csv.DictReader(io.StringIO(csv_text))
        if not reader.fieldnames:
            raise ValueError("Uploaded CSV is empty or missing a header row.")
        fields = {f.strip().lower(): f for f in reader.fieldnames}
        records: list[DrawRecord] = []

        for row in reader:
            try:
                draw_num = int(str(row[fields["draw_number"]]).strip())
            except (KeyError, ValueError):
                continue

            # Parse date
            raw_date = str(row.get(fields.get("draw_date", fields.get("date", "")), "")).strip()
            iso_date = _parse_flexible_date(raw_date)
            if not iso_date or iso_date < ERA_649_START_DATE:
                continue

            # Parse numbers (either win1..win6 + additional_number OR list column "number")
            if "win1" in fields and "additional_number" in fields:
                wins = tuple(sorted(int(row[fields[f"win{i}"]]) for i in range(1, 7)))
                add = int(row[fields["additional_number"]])
            elif "number" in fields:
                parsed = _parse_number_list(row[fields["number"]])
                if parsed is None:
                    continue
                wins, add = parsed
            else:
                raise ValueError(
                    "CSV must contain either columns (draw_number, draw_date, win1..win6, additional_number) "
                    "or (draw_number, date, number)."
                )

            g1_pool = _parse_optional_float(row.get(fields.get("group1_pool", ""), ""))
            prizes: list[PrizeTierRecord] = []
            for g in (1, 2, 3, 4):
                sh_key = fields.get(f"g{g}_share")
                wn_key = fields.get(f"g{g}_winners")
                if sh_key or wn_key:
                    sh_val = _parse_optional_float(row.get(sh_key, "")) if sh_key else None
                    wn_raw = row.get(wn_key, "") if wn_key else ""
                    if sh_val is not None or str(wn_raw).strip() != "":
                        wn_val = int(float(wn_raw)) if str(wn_raw).strip() else 0
                        prizes.append(PrizeTierRecord(prize_group=g, share_amount=sh_val, winning_shares=wn_val))

            try:
                rec = DrawRecord(
                    draw_number=draw_num,
                    draw_date=iso_date,
                    winning_numbers=wins,  # type: ignore[arg-type]
                    additional_number=add,
                    group1_pool=g1_pool,
                    source=source,
                    prizes=tuple(prizes),
                )
                rec.validate()
                records.append(rec)
            except ValueError:
                continue

        return self.upsert_draws(records, modern_era_only=True)


def _parse_flexible_date(raw: str) -> Optional[str]:
    if not raw:
        return None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%a, %d %b %Y", "%d %b %Y"):
        try:
            return datetime.strptime(raw.strip(), fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _parse_number_list(raw: str) -> Optional[tuple[tuple[int, ...], int]]:
    import ast

    if not raw or "NaN" in raw or "nan" in raw:
        return None
    try:
        items = ast.literal_eval(raw.strip())
    except (SyntaxError, ValueError):
        return None
    if not isinstance(items, (list, tuple)) or len(items) != 7:
        return None
    try:
        nums = [int(x) for x in items]
    except (TypeError, ValueError):
        return None
    wins = tuple(sorted(nums[:6]))
    add = nums[6]
    return wins, add


def _parse_optional_float(raw: str | None) -> Optional[float]:
    if raw is None:
        return None
    cleaned = str(raw).strip().replace("$", "").replace(",", "")
    if not cleaned or cleaned == "-":
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None
