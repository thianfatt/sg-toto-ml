"""Expanding-window walk-forward backtest engine with calibration metrics and Group 1-7 ROI."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy import stats

from toto_ml.backtest.prizes import calculate_ticket_payout, match_prize_group
from toto_ml.config import (
    DEFAULT_BACKTEST_CACHE_PATH,
    DEFAULT_EVAL_DRAWS,
    DEFAULT_RETRAIN_STRIDE,
    DEFAULT_SEEDS,
    DEFAULT_TICKETS_PER_DRAW,
    MAIN_PICK_COUNT,
    NUM_BALLS,
    ORDINARY_TICKET_COST,
)
from toto_ml.data.storage import TotoDatabase
from toto_ml.models.base import DrawHistory, build_feature_tensor
from toto_ml.models.registry import MODEL_FACTORIES, MODEL_SPECS, create_model
from toto_ml.sampling.generator import sample_diversified_tickets


def _binary_log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))


def _brier_score(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def _paired_pvalue(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    if np.allclose(diff, 0.0):
        return 1.0
    _, pval = stats.ttest_rel(a, b)
    if np.isnan(pval):
        return 1.0
    return float(pval)


def run_walk_forward_backtest(
    db: TotoDatabase,
    eval_draws: int = DEFAULT_EVAL_DRAWS,
    retrain_stride: int = DEFAULT_RETRAIN_STRIDE,
    tickets_per_draw: int = DEFAULT_TICKETS_PER_DRAW,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    temperature: float = 1.0,
    max_overlap: int = 2,
    model_ids: Optional[list[str]] = None,
    cache_path: Optional[Path | str] = DEFAULT_BACKTEST_CACHE_PATH,
) -> dict[str, Any]:
    """Run strict leak-free expanding-window walk-forward evaluation across benchmark models."""
    t0 = time.perf_counter()
    df = db.load_draws_df(modern_era_only=True)
    prizes_map = db.load_prizes_map()
    history = DrawHistory.from_dataframe(df)
    total_draws = len(history)

    if total_draws < 60:
        raise ValueError(f"Need at least 60 draws to run walk-forward backtest, found {total_draws}.")

    eval_n = min(int(eval_draws), total_draws - 45)
    start_idx = total_draws - eval_n
    stride = max(1, int(retrain_stride))
    n_tickets = max(1, int(tickets_per_draw))

    selected_ids = list(model_ids) if model_ids else list(MODEL_FACTORIES.keys())
    if "uniform_random" not in selected_ids:
        selected_ids.insert(0, "uniform_random")

    # Precompute leak-free features once for all draws
    feature_tensor = build_feature_tensor(history)

    # Pre-extract group1 pools aligned with df_sorted
    df_sorted = df.sort_values("draw_number").reset_index(drop=True)
    g1_pools = [
        None if np.isnan(val) else float(val)
        for val in df_sorted["group1_pool"].to_numpy(dtype=float)
    ]

    eval_draw_numbers = [int(history.draw_numbers[t]) for t in range(start_idx, total_draws)]
    eval_draw_dates = [str(history.draw_dates[t]) for t in range(start_idx, total_draws)]
    draws_with_real_payouts = sum(1 for dn in eval_draw_numbers if dn in prizes_map)

    per_model_ll: dict[str, np.ndarray] = {}
    per_model_brier: dict[str, np.ndarray] = {}
    per_model_top6: dict[str, np.ndarray] = {}
    per_model_matches: dict[str, np.ndarray] = {}
    per_model_results: dict[str, dict[str, Any]] = {}
    equity_curves: dict[str, list[float]] = {}

    for mid in selected_ids:
        m_start = time.perf_counter()
        model = create_model(mid)
        ll_arr = np.zeros(eval_n, dtype=np.float64)
        brier_arr = np.zeros(eval_n, dtype=np.float64)
        top6_arr = np.zeros(eval_n, dtype=np.float64)
        mean_match_arr = np.zeros(eval_n, dtype=np.float64)
        hit3plus_count = 0.0
        total_ticket_evals = eval_n * n_tickets * len(seeds)

        tier_counts = {g: 0.0 for g in range(1, 8)}
        net_by_draw = np.zeros(eval_n, dtype=np.float64)
        total_payout_all_seeds = 0.0
        total_cost_all_seeds = float(total_ticket_evals) * ORDINARY_TICKET_COST
        uniqueness_scores: list[float] = []

        for step, t in enumerate(range(start_idx, total_draws)):
            if model.needs_periodic_retrain:
                if step % stride == 0:
                    model.fit(history, end_idx=t, feature_tensor=feature_tensor)
            else:
                model.fit(history, end_idx=t, feature_tensor=feature_tensor)

            probs_t = model.predict_proba(history, target_idx=t, feature_tensor=feature_tensor)
            y_t = history.presence[t].astype(np.float64)
            wins_t = set(int(x) for x in history.wins[t])
            add_t = int(history.add_nums[t])
            dn_t = int(history.draw_numbers[t])

            ll_arr[step] = _binary_log_loss(probs_t, y_t)
            brier_arr[step] = _brier_score(probs_t, y_t)
            top6_balls = set(int(idx + 1) for idx in np.argsort(probs_t)[-MAIN_PICK_COUNT:])
            top6_arr[step] = float(len(top6_balls & wins_t))

            draw_matches_sum = 0.0
            draw_payout_sum = 0.0
            for s_idx, base_seed in enumerate(seeds):
                tickets = sample_diversified_tickets(
                    probs_t,
                    n_tickets=n_tickets,
                    temperature=temperature,
                    max_overlap=max_overlap,
                    avoid_popular_patterns=(mid == "anti_popularity"),
                    seed=base_seed * 10000 + dn_t + s_idx,
                )
                for tk in tickets:
                    m_cnt, _has_add, p_group = match_prize_group(tk["numbers"], wins_t, add_t)
                    draw_matches_sum += m_cnt
                    if m_cnt >= 3:
                        hit3plus_count += 1.0
                    if p_group is not None:
                        tier_counts[p_group] += 1.0
                    payout = calculate_ticket_payout(
                        p_group,
                        draw_prizes=prizes_map.get(dn_t),
                        group1_pool=g1_pools[t],
                    )
                    draw_payout_sum += payout
                    if s_idx == 0:
                        uniqueness_scores.append(tk["uniqueness_score"])

            mean_match_arr[step] = draw_matches_sum / (n_tickets * len(seeds))
            avg_draw_payout = draw_payout_sum / len(seeds)
            avg_draw_cost = float(n_tickets) * ORDINARY_TICKET_COST
            net_by_draw[step] = avg_draw_payout - avg_draw_cost
            total_payout_all_seeds += draw_payout_sum

        per_model_ll[mid] = ll_arr
        per_model_brier[mid] = brier_arr
        per_model_top6[mid] = top6_arr
        per_model_matches[mid] = mean_match_arr
        cum_net = np.cumsum(net_by_draw)
        equity_curves[mid] = [round(float(x), 2) for x in cum_net]

        avg_cost = total_cost_all_seeds / len(seeds)
        avg_payout = total_payout_all_seeds / len(seeds)
        net_profit = avg_payout - avg_cost
        roi_pct = ((avg_payout - avg_cost) / avg_cost) * 100.0 if avg_cost > 0 else 0.0

        spec = MODEL_SPECS[mid]
        per_model_results[mid] = {
            "model_id": mid,
            "display_name": spec["display_name"],
            "family": spec["family"],
            "description": spec["description"],
            "log_loss": round(float(ll_arr.mean()), 5),
            "brier_score": round(float(brier_arr.mean()), 5),
            "mean_matches_per_ticket": round(float(mean_match_arr.mean()), 4),
            "top6_mean_matches": round(float(top6_arr.mean()), 4),
            "hit_3plus_rate_pct": round(float(hit3plus_count / total_ticket_evals * 100.0), 3),
            "avg_uniqueness_score": round(float(np.mean(uniqueness_scores)), 1) if uniqueness_scores else 50.0,
            "total_cost_sgd": round(avg_cost, 2),
            "total_payout_sgd": round(avg_payout, 2),
            "net_profit_sgd": round(net_profit, 2),
            "roi_pct": round(roi_pct, 2),
            "tier_hits_avg": {f"G{g}": round(tier_counts[g] / len(seeds), 2) for g in range(1, 8)},
            "runtime_sec": round(time.perf_counter() - m_start, 2),
        }

    # Add paired statistical significance vs. Uniform Random baseline
    base_ll = per_model_ll["uniform_random"]
    base_matches = per_model_matches["uniform_random"]
    theoretical_ll = -(
        (MAIN_PICK_COUNT / NUM_BALLS) * np.log(MAIN_PICK_COUNT / NUM_BALLS)
        + (1.0 - MAIN_PICK_COUNT / NUM_BALLS) * np.log(1.0 - MAIN_PICK_COUNT / NUM_BALLS)
    )
    theoretical_matches = MAIN_PICK_COUNT * MAIN_PICK_COUNT / NUM_BALLS

    leaderboard = []
    for mid in selected_ids:
        row = per_model_results[mid]
        if mid == "uniform_random":
            row["log_loss_vs_random_p"] = 1.0
            row["matches_vs_random_p"] = 1.0
            row["beats_random_statistically"] = False
        else:
            ll_p = _paired_pvalue(per_model_ll[mid], base_ll)
            m_p = _paired_pvalue(per_model_matches[mid], base_matches)
            row["log_loss_vs_random_p"] = round(ll_p, 4)
            row["matches_vs_random_p"] = round(m_p, 4)
            # Beats random only if significantly lower log-loss OR significantly higher matches at alpha=0.05
            row["beats_random_statistically"] = bool(
                (per_model_ll[mid].mean() < base_ll.mean() and ll_p < 0.05)
                or (per_model_matches[mid].mean() > base_matches.mean() and m_p < 0.05)
            )
        leaderboard.append(row)

    leaderboard.sort(key=lambda r: r["log_loss"])

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
        "config": {
            "eval_draws": eval_n,
            "total_draws_in_db": total_draws,
            "first_eval_draw": eval_draw_numbers[0],
            "last_eval_draw": eval_draw_numbers[-1],
            "first_eval_date": eval_draw_dates[0],
            "last_eval_date": eval_draw_dates[-1],
            "draws_with_real_payouts": draws_with_real_payouts,
            "retrain_stride": stride,
            "tickets_per_draw": n_tickets,
            "seeds": list(seeds),
            "temperature": temperature,
            "max_overlap": max_overlap,
        },
        "theoretical_benchmarks": {
            "uniform_log_loss": round(float(theoretical_ll), 5),
            "uniform_brier": round(float((MAIN_PICK_COUNT / NUM_BALLS) * (1.0 - MAIN_PICK_COUNT / NUM_BALLS)), 5),
            "expected_matches_per_ticket": round(float(theoretical_matches), 4),
            "expected_3plus_rate_pct": 1.864,
        },
        "leaderboard": leaderboard,
        "draw_numbers": eval_draw_numbers,
        "draw_dates": eval_draw_dates,
        "equity_curves": equity_curves,
    }

    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def load_cached_backtest(cache_path: Path | str = DEFAULT_BACKTEST_CACHE_PATH) -> Optional[dict[str, Any]]:
    cp = Path(cache_path)
    if not cp.exists():
        return None
    try:
        return json.loads(cp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
