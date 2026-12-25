"""FastAPI backend serving the TOTO ML API and static zero-build dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from toto_ml.analysis.randomness import run_randomness_audit
from toto_ml.backtest.engine import load_cached_backtest, run_walk_forward_backtest
from toto_ml.config import (
    DEFAULT_BACKTEST_CACHE_PATH,
    DEFAULT_DB_PATH,
    DEFAULT_EVAL_DRAWS,
    DEFAULT_RETRAIN_STRIDE,
    DEFAULT_TICKETS_PER_DRAW,
)
from toto_ml.data.storage import TotoDatabase
from toto_ml.data.sync import sync_all
from toto_ml.models.base import DrawHistory, build_feature_tensor
from toto_ml.models.registry import MODEL_FACTORIES, blend_probabilities, create_model, list_model_specs
from toto_ml.sampling.generator import generate_deterministic_top_tickets, sample_diversified_tickets

STATIC_DIR = Path(__file__).resolve().parent / "static"


class SyncRequest(BaseModel):
    include_archive_seed: bool = False
    max_sg_pools_draws: int = Field(default=315, ge=1, le=400)


class BacktestRequest(BaseModel):
    eval_draws: int = Field(default=DEFAULT_EVAL_DRAWS, ge=30, le=600)
    retrain_stride: int = Field(default=DEFAULT_RETRAIN_STRIDE, ge=1, le=100)
    tickets_per_draw: int = Field(default=DEFAULT_TICKETS_PER_DRAW, ge=1, le=20)
    temperature: float = Field(default=1.0, ge=0.2, le=2.5)
    max_overlap: int = Field(default=2, ge=0, le=5)
    model_ids: Optional[list[str]] = None


class PredictRequest(BaseModel):
    weights: dict[str, float] = Field(default_factory=lambda: {"lightgbm": 1.0})
    anti_popularity_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    sampling_mode: Literal["probabilistic", "deterministic_top"] = "probabilistic"
    n_tickets: int = Field(default=5, ge=1, le=25)
    temperature: float = Field(default=1.0, ge=0.2, le=2.5)
    max_overlap: int = Field(default=2, ge=0, le=5)
    avoid_popular_patterns: bool = False
    seed: Optional[int] = None


def create_app(
    db_path: Path | str = DEFAULT_DB_PATH,
    cache_path: Path | str = DEFAULT_BACKTEST_CACHE_PATH,
) -> FastAPI:
    app = FastAPI(
        title="SG Pools TOTO 6/49 ML Lab",
        description="Statistical randomness audit, walk-forward ML backtester, and diversified ticket generator.",
        version="0.1.0",
    )

    db = TotoDatabase(db_path)
    bt_cache_path = Path(cache_path)

    # In-memory cache of fitted next-draw ball probabilities keyed by (latest_draw_number, model_id)
    prob_cache: dict[tuple[int, str], np.ndarray] = {}

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _get_model_next_probs(history: DrawHistory, feature_tensor: np.ndarray, model_id: str) -> np.ndarray:
        latest_dn = int(history.draw_numbers[-1])
        key = (latest_dn, model_id)
        if key not in prob_cache:
            model = create_model(model_id)
            model.fit(history, end_idx=len(history), feature_tensor=feature_tensor)
            prob_cache[key] = model.predict_proba(history, target_idx=len(history), feature_tensor=feature_tensor)
        return prob_cache[key]

    @app.get("/")
    def serve_index() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Dashboard frontend not found.")
        return FileResponse(index_file)

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/api/summary")
    def api_summary() -> dict:
        summary = db.get_summary()
        return {
            "summary": summary,
            "models": list_model_specs(),
            "has_cached_backtest": bt_cache_path.exists(),
        }

    @app.post("/api/sync")
    def api_sync(req: SyncRequest) -> dict:
        prob_cache.clear()
        summary_before = db.get_summary()
        need_seed = req.include_archive_seed or summary_before["total_draws"] < 500
        res = sync_all(
            db,
            include_archive_seed=need_seed,
            max_sg_pools_draws=req.max_sg_pools_draws,
        )
        return res

    @app.get("/api/export-csv")
    def api_export_csv() -> Response:
        csv_text = db.export_csv()
        return Response(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="sg_toto_649_history.csv"'},
        )

    @app.post("/api/import-csv")
    async def api_import_csv(file: UploadFile = File(...)) -> dict:
        raw = await file.read()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        try:
            draws_upserted, prizes_upserted = db.import_csv_text(text, source="csv_upload")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        prob_cache.clear()
        db.log_sync("csv_upload", draws_upserted, prizes_upserted, "ok", f"Uploaded {file.filename}")
        return {
            "draws_upserted": draws_upserted,
            "prizes_upserted": prizes_upserted,
            "summary": db.get_summary(),
        }

    @app.get("/api/audit")
    def api_audit() -> dict:
        df = db.load_draws_df(modern_era_only=True)
        if len(df) < 20:
            raise HTTPException(
                status_code=400,
                detail=f"At least 20 modern 6/49 draws are required for randomness audit (found {len(df)}). Sync data first.",
            )
        return run_randomness_audit(df)

    @app.get("/api/backtest")
    def api_get_backtest() -> dict:
        cached = load_cached_backtest(bt_cache_path)
        if cached is None:
            return {"cached": False, "result": None}
        return {"cached": True, "result": cached}

    @app.post("/api/backtest/run")
    def api_run_backtest(req: BacktestRequest) -> dict:
        if req.model_ids:
            invalid = [m for m in req.model_ids if m not in MODEL_FACTORIES]
            if invalid:
                raise HTTPException(status_code=400, detail=f"Unknown model IDs: {invalid}")
        try:
            result = run_walk_forward_backtest(
                db=db,
                eval_draws=req.eval_draws,
                retrain_stride=req.retrain_stride,
                tickets_per_draw=req.tickets_per_draw,
                temperature=req.temperature,
                max_overlap=req.max_overlap,
                model_ids=req.model_ids,
                cache_path=bt_cache_path,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"cached": False, "result": result}

    @app.post("/api/predict")
    def api_predict(req: PredictRequest) -> dict:
        df = db.load_draws_df(modern_era_only=True)
        if len(df) < 35:
            raise HTTPException(
                status_code=400,
                detail=f"Need at least 35 draws to train models and generate tickets (found {len(df)}).",
            )

        active_ids = [mid for mid, w in req.weights.items() if float(w) > 0]
        if not active_ids:
            raise HTTPException(status_code=400, detail="Select at least one model with weight > 0.")
        invalid = [m for m in active_ids if m not in MODEL_FACTORIES]
        if invalid:
            raise HTTPException(status_code=400, detail=f"Unknown model IDs: {invalid}")

        history = DrawHistory.from_dataframe(df)
        feature_tensor = build_feature_tensor(history)

        model_probs: dict[str, np.ndarray] = {}
        for mid in active_ids:
            model_probs[mid] = _get_model_next_probs(history, feature_tensor, mid)

        blended = blend_probabilities(
            model_probs=model_probs,
            weights=req.weights,
            anti_popularity_strength=req.anti_popularity_strength,
        )
        if req.sampling_mode == "deterministic_top":
            tickets = generate_deterministic_top_tickets(
                ball_probs=blended,
                n_tickets=req.n_tickets,
                max_overlap=req.max_overlap,
                avoid_popular_patterns=req.avoid_popular_patterns,
            )
        else:
            tickets = sample_diversified_tickets(
                ball_probs=blended,
                n_tickets=req.n_tickets,
                temperature=req.temperature,
                max_overlap=req.max_overlap,
                avoid_popular_patterns=req.avoid_popular_patterns,
                seed=req.seed,
            )

        # Rank top-12 highest probability balls for quick inspection
        ranked_idx = np.argsort(blended)[::-1]
        ball_probabilities = [
            {
                "number": int(i + 1),
                "probability": round(float(blended[i]), 5),
                "pct": round(float(blended[i] * 100.0), 2),
                "lift_vs_uniform": round(float(blended[i] / (6.0 / 49.0)), 3),
            }
            for i in range(49)
        ]

        return {
            "latest_draw_number": int(history.draw_numbers[-1]),
            "latest_draw_date": str(history.draw_dates[-1]),
            "next_draw_number": int(history.draw_numbers[-1]) + 1,
            "sampling_mode": req.sampling_mode,
            "active_weights": {mid: float(req.weights[mid]) for mid in active_ids},
            "anti_popularity_strength": req.anti_popularity_strength,
            "tickets": tickets,
            "ball_probabilities": ball_probabilities,
            "top_balls": [ball_probabilities[int(i)] for i in ranked_idx[:12]],
        }

    return app


app = create_app()
