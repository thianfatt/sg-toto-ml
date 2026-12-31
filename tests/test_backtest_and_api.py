"""Integration tests for walk-forward backtest engine and FastAPI web endpoints."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
from fastapi.testclient import TestClient

from toto_ml.backtest.engine import run_walk_forward_backtest
from toto_ml.data.storage import DrawRecord, PrizeTierRecord, TotoDatabase
from toto_ml.web.app import create_app


def _populate_test_db(db: TotoDatabase, n: int = 85) -> None:
    rng = np.random.default_rng(321)
    start = date(2022, 1, 3)
    records = []
    for i in range(n):
        pick = rng.choice(np.arange(1, 50), size=7, replace=False)
        wins = tuple(sorted(int(x) for x in pick[:6]))
        add = int(pick[6])
        records.append(
            DrawRecord(
                draw_number=3800 + i,
                draw_date=(start + timedelta(days=3 * i)).isoformat(),
                winning_numbers=wins,  # type: ignore[arg-type]
                additional_number=add,
                group1_pool=1_200_000.0,
                source="synthetic",
                prizes=(
                    PrizeTierRecord(1, None, 0),
                    PrizeTierRecord(2, 150_000.0, 2),
                    PrizeTierRecord(3, 1_800.0, 60),
                    PrizeTierRecord(4, 350.0, 200),
                    PrizeTierRecord(5, 50.0, 4000),
                    PrizeTierRecord(6, 25.0, 6000),
                    PrizeTierRecord(7, 10.0, 80000),
                ),
            )
        )
    db.upsert_draws(records)


def test_walk_forward_backtest_end_to_end(tmp_path):
    db = TotoDatabase(tmp_path / "bt.db")
    _populate_test_db(db, n=85)
    cache_path = tmp_path / "cache.json"

    res = run_walk_forward_backtest(
        db=db,
        eval_draws=25,
        retrain_stride=15,
        tickets_per_draw=3,
        seeds=(42, 99),
        model_ids=["uniform_random", "ewma_hot", "logistic_regression", "lightgbm", "anti_popularity"],
        cache_path=cache_path,
    )
    assert cache_path.exists()
    assert res["config"]["eval_draws"] == 25
    assert res["config"]["draws_with_real_payouts"] == 25
    assert len(res["leaderboard"]) == 5
    for row in res["leaderboard"]:
        assert 0.25 < row["log_loss"] < 0.60
        assert len(res["equity_curves"][row["model_id"]]) == 25


def test_fastapi_endpoints(tmp_path):
    db_path = tmp_path / "api.db"
    cache_path = tmp_path / "bt_cache.json"
    _populate_test_db(TotoDatabase(db_path), n=85)

    app = create_app(db_path=db_path, cache_path=cache_path)
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200
    assert client.get("/").status_code == 200

    summary = client.get("/api/summary").json()
    assert summary["summary"]["total_draws"] == 85
    assert len(summary["models"]) == 8

    audit = client.get("/api/audit").json()
    assert audit["n_draws"] == 85
    assert len(audit["tests"]) == 9

    csv_resp = client.get("/api/export-csv")
    assert csv_resp.status_code == 200
    assert "draw_number,draw_date" in csv_resp.text

    upload_resp = client.post(
        "/api/import-csv",
        files={"file": ("draws.csv", csv_resp.text.encode("utf-8"), "text/csv")},
    )
    assert upload_resp.status_code == 200
    assert upload_resp.json()["draws_upserted"] == 85

    pred = client.post(
        "/api/predict",
        json={
            "weights": {"lightgbm": 1.0},
            "anti_popularity_strength": 0.3,
            "n_tickets": 4,
            "temperature": 1.0,
            "max_overlap": 2,
            "seed": 7,
        },
    )
    assert pred.status_code == 200
    body = pred.json()
    assert body["sampling_mode"] == "probabilistic"
    assert len(body["tickets"]) == 4
    assert len(body["ball_probabilities"]) == 49

    det_pred = client.post(
        "/api/predict",
        json={
            "weights": {"lightgbm": 1.0},
            "anti_popularity_strength": 0.0,
            "sampling_mode": "deterministic_top",
            "n_tickets": 3,
            "max_overlap": 2,
        },
    )
    assert det_pred.status_code == 200
    det_body = det_pred.json()
    assert det_body["sampling_mode"] == "deterministic_top"
    assert len(det_body["tickets"]) == 3
    top6_expected = sorted(b["number"] for b in det_body["top_balls"][:6])
    assert det_body["tickets"][0]["numbers"] == top6_expected

    bt = client.post(
        "/api/backtest/run",
        json={
            "eval_draws": 30,
            "retrain_stride": 20,
            "tickets_per_draw": 2,
            "model_ids": ["uniform_random", "ewma_hot", "anti_popularity"],
        },
    )
    assert bt.status_code == 200
    assert len(bt.json()["result"]["leaderboard"]) == 3
    assert client.get("/api/backtest").json()["cached"] is True


def test_build_static_site_exports_complete_pwa(tmp_path):
    import json
    from toto_ml.static_export import build_static_site

    db_path = tmp_path / "static.db"
    docs_dir = tmp_path / "docs"
    cache_path = tmp_path / "bt_cache.json"
    _populate_test_db(TotoDatabase(db_path), n=85)

    res = build_static_site(
        db_path=db_path,
        docs_dir=docs_dir,
        cache_path=cache_path,
        run_sync=False,
        run_backtest=True,
        eval_draws=25,
        retrain_stride=20,
        tickets_per_draw=2,
        model_ids=["uniform_random", "ewma_hot", "lightgbm", "anti_popularity"],
    )
    assert res["total_draws"] == 85

    for rel in (
        "index.html",
        "tokens.css",
        "styles.css",
        "app.js",
        "fonts/roboto-400.woff2",
        "fonts/material-symbols-rounded.woff2",
        "manifest.webmanifest",
        "sw.js",
        ".nojekyll",
        "icons/icon-192.png",
        "icons/icon-512.png",
        "data/summary.json",
        "data/backtest.json",
        "data/predictions.json",
        "data/sg_toto_649_history.csv",
    ):
        assert (docs_dir / rel).exists(), f"Missing exported file: {rel}"

    html = (docs_dir / "index.html").read_text(encoding="utf-8")
    assert 'data-app-mode="static"' in html
    assert "./tokens.css" in html
    assert "./styles.css" in html
    assert "./app.js" in html
    assert "./manifest.webmanifest" in html
    assert "/static/" not in html

    # Verify PNG magic header on generated icons
    assert (docs_dir / "icons/icon-192.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert (docs_dir / "icons/icon-512.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    preds = json.loads((docs_dir / "data/predictions.json").read_text(encoding="utf-8"))
    assert len(preds["anti_popularity_weights"]) == 49
    for mid in ("uniform_random", "ewma_hot", "lightgbm", "anti_popularity"):
        probs = preds["model_probabilities"][mid]
        assert len(probs) == 49
        assert abs(sum(probs) - 6.0) < 1e-3
