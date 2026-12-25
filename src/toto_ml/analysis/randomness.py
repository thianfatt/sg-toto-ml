"""Comprehensive statistical randomness & bias audit for Singapore Pools TOTO (6/49)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from toto_ml.config import MAIN_PICK_COUNT, NUM_BALLS


def _benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Return Benjamini-Hochberg FDR-adjusted q-values."""
    m = len(p_values)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(p_values)
    ranked = p_values[order]
    q_ranked = ranked * m / np.arange(1, m + 1)
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0.0, 1.0)
    q = np.empty(m, dtype=float)
    q[order] = q_ranked
    return q


def _wald_wolfowitz_runs_test(series: np.ndarray) -> tuple[float, float, int, float]:
    """Runs test around median. Returns (z_stat, p_value, observed_runs, expected_runs)."""
    med = float(np.median(series))
    binary = series[series != med] > med
    n1 = int(np.sum(binary))
    n2 = int(len(binary) - n1)
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0, 1, 1.0
    runs = int(1 + np.sum(binary[1:] != binary[:-1]))
    exp_runs = 1.0 + (2.0 * n1 * n2) / (n1 + n2)
    var_runs = (2.0 * n1 * n2 * (2.0 * n1 * n2 - n1 - n2)) / (((n1 + n2) ** 2) * (n1 + n2 - 1))
    if var_runs <= 0:
        return 0.0, 1.0, runs, exp_runs
    z = (runs - exp_runs) / math.sqrt(var_runs)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return float(z), p, runs, float(exp_runs)


def run_randomness_audit(df: pd.DataFrame, alpha: float = 0.05) -> dict[str, Any]:
    """Run the full statistical randomness audit on modern 6/49 draws."""
    n_draws = len(df)
    if n_draws < 20:
        raise ValueError(f"Need at least 20 draws for randomness audit, got {n_draws}.")

    win_cols = ["win1", "win2", "win3", "win4", "win5", "win6"]
    wins = df[win_cols].to_numpy(dtype=int)  # (N, 6)
    adds = df["additional_number"].to_numpy(dtype=int)  # (N,)

    # Binary presence matrix (N, 49) for main 6 numbers
    presence = np.zeros((n_draws, NUM_BALLS), dtype=np.int32)
    rows_idx = np.repeat(np.arange(n_draws), MAIN_PICK_COUNT)
    presence[rows_idx, wins.ravel() - 1] = 1

    # 1. Main 6 numbers uniformity (exact finite-population corrected chi-square)
    counts = presence.sum(axis=0).astype(float)
    p_main = MAIN_PICK_COUNT / NUM_BALLS
    expected_main = n_draws * p_main
    # Hypergeometric covariance adjustment: factor = (M - 1) / (M - k) = 48 / 43
    adj_factor = (NUM_BALLS - 1) / (NUM_BALLS - MAIN_PICK_COUNT)
    chi2_main = float(adj_factor * np.sum(((counts - expected_main) ** 2) / expected_main))
    p_chi2_main = float(stats.chi2.sf(chi2_main, df=NUM_BALLS - 1))

    ball_std = math.sqrt(n_draws * p_main * (1.0 - p_main))
    ball_z = (counts - expected_main) / ball_std
    ball_p = 2.0 * stats.norm.sf(np.abs(ball_z))
    ball_q = _benjamini_hochberg(ball_p)

    # 2. Additional number uniformity (standard chi-square, df=48)
    add_counts = np.bincount(adds, minlength=NUM_BALLS + 1)[1:].astype(float)
    expected_add = n_draws / NUM_BALLS
    chi2_add = float(np.sum(((add_counts - expected_add) ** 2) / expected_add))
    p_chi2_add = float(stats.chi2.sf(chi2_add, df=NUM_BALLS - 1))

    # 3. Runs test, lag-1 autocorrelation, and repeat-ball rate
    draw_sums = wins.sum(axis=1).astype(float)
    runs_z, runs_p, obs_runs, exp_runs = _wald_wolfowitz_runs_test(draw_sums)
    lag1_r, lag1_p = stats.pearsonr(draw_sums[:-1], draw_sums[1:])

    repeats = np.sum(presence[1:] * presence[:-1], axis=1).astype(float)
    exp_repeats = MAIN_PICK_COUNT * MAIN_PICK_COUNT / NUM_BALLS  # 36/49 ≈ 0.7347
    # Hypergeometric variance for drawing 6 balls with 6 successes in population 49
    var_repeats = (
        MAIN_PICK_COUNT
        * (MAIN_PICK_COUNT / NUM_BALLS)
        * (1.0 - MAIN_PICK_COUNT / NUM_BALLS)
        * ((NUM_BALLS - MAIN_PICK_COUNT) / (NUM_BALLS - 1))
    )
    rep_z = float((repeats.mean() - exp_repeats) / math.sqrt(var_repeats / len(repeats)))
    rep_p = float(2.0 * stats.norm.sf(abs(rep_z)))

    # 4. KS tests on draw sums and inter-appearance gaps
    rng = np.random.default_rng(2026)
    sim_sums = np.array(
        [rng.choice(np.arange(1, NUM_BALLS + 1), size=MAIN_PICK_COUNT, replace=False).sum() for _ in range(15000)],
        dtype=float,
    )
    ks_sum_stat, ks_sum_p = stats.ks_2samp(draw_sums, sim_sums)

    # Inter-appearance gaps across all 49 balls
    gaps: list[int] = []
    for b in range(NUM_BALLS):
        idx = np.flatnonzero(presence[:, b])
        if len(idx) >= 2:
            gaps.extend(np.diff(idx).tolist())
    gaps_arr = np.array(gaps, dtype=float)
    sim_gaps = rng.geometric(p=p_main, size=30000).astype(float)
    ks_gap_stat, ks_gap_p = stats.ks_2samp(gaps_arr, sim_gaps)

    # 5. Pair co-occurrence z-scores + Benjamini-Hochberg FDR
    cooc = (presence.T @ presence).astype(float)  # (49, 49)
    p_pair = (MAIN_PICK_COUNT * (MAIN_PICK_COUNT - 1)) / (NUM_BALLS * (NUM_BALLS - 1))
    exp_pair = n_draws * p_pair
    std_pair = math.sqrt(n_draws * p_pair * (1.0 - p_pair))

    pair_records = []
    pair_pvals = []
    lift_matrix = np.ones((NUM_BALLS, NUM_BALLS), dtype=float)
    for i in range(NUM_BALLS):
        for j in range(i + 1, NUM_BALLS):
            obs = int(cooc[i, j])
            z = float((obs - exp_pair) / std_pair)
            pval = float(stats.binomtest(obs, n_draws, p_pair).pvalue)
            lift = float(obs / exp_pair) if exp_pair > 0 else 1.0
            lift_matrix[i, j] = lift
            lift_matrix[j, i] = lift
            pair_pvals.append(pval)
            pair_records.append(
                {
                    "a": i + 1,
                    "b": j + 1,
                    "observed": obs,
                    "expected": round(exp_pair, 2),
                    "lift": round(lift, 3),
                    "z_score": round(z, 3),
                    "p_value": pval,
                }
            )
    pair_qvals = _benjamini_hochberg(np.array(pair_pvals, dtype=float))
    for rec, qv in zip(pair_records, pair_qvals):
        rec["q_value"] = float(qv)

    raw_sig_pairs = sum(1 for r in pair_records if r["p_value"] < alpha)
    fdr_sig_pairs = sum(1 for r in pair_records if r["q_value"] < alpha)
    top_pairs = sorted(pair_records, key=lambda r: r["z_score"], reverse=True)[:15]
    bottom_pairs = sorted(pair_records, key=lambda r: r["z_score"])[:10]

    # 6. Year-over-year distribution drift check (7 equal buckets of 7 numbers)
    df_y = df.copy()
    df_y["year"] = df_y["draw_date"].str.slice(0, 4).astype(int)
    year_counts = df_y["year"].value_counts()
    valid_years = sorted(year_counts[year_counts >= 20].index.tolist())

    bucket_table = []
    yearly_trends = []
    for yr in valid_years:
        sub = df_y[df_y["year"] == yr]
        sub_wins = sub[win_cols].to_numpy(dtype=int)
        flat = sub_wins.ravel()
        # 7 buckets: 1-7, 8-14, ..., 43-49
        buckets = np.histogram(flat, bins=[1, 8, 15, 22, 29, 36, 43, 50])[0]
        bucket_table.append(buckets.tolist())
        odd_ratio = float(np.mean(sub_wins % 2 == 1))
        high_ratio = float(np.mean(sub_wins >= 25))
        yearly_trends.append(
            {
                "year": int(yr),
                "draws": int(len(sub)),
                "mean_sum": round(float(sub_wins.sum(axis=1).mean()), 2),
                "odd_ratio": round(odd_ratio, 4),
                "high_ratio": round(high_ratio, 4),
                "bucket_counts": [int(x) for x in buckets],
            }
        )

    if len(bucket_table) >= 2:
        chi2_drift, p_drift, dof_drift, _ = stats.chi2_contingency(np.array(bucket_table))
        chi2_drift = float(chi2_drift)
        p_drift = float(p_drift)
        dof_drift = int(dof_drift)
    else:
        chi2_drift, p_drift, dof_drift = 0.0, 1.0, 0

    tests_summary = [
        {
            "id": "main_uniformity",
            "name": "Main 6-Number Uniformity (Finite-Pop χ²)",
            "statistic": round(chi2_main, 3),
            "p_value": round(p_chi2_main, 4),
            "passed": bool(p_chi2_main >= alpha),
            "interpretation": (
                "Consistent with uniform 6/49 draws."
                if p_chi2_main >= alpha
                else "Deviates from uniformity at α=0.05 — inspect ball frequencies."
            ),
        },
        {
            "id": "additional_uniformity",
            "name": "Additional Number Uniformity (χ²)",
            "statistic": round(chi2_add, 3),
            "p_value": round(p_chi2_add, 4),
            "passed": bool(p_chi2_add >= alpha),
            "interpretation": (
                "Additional numbers are consistent with uniform selection."
                if p_chi2_add >= alpha
                else "Additional number counts show statistically notable skew."
            ),
        },
        {
            "id": "runs_test",
            "name": "Draw Sum Independence (Wald-Wolfowitz Runs)",
            "statistic": round(runs_z, 3),
            "p_value": round(runs_p, 4),
            "passed": bool(runs_p >= alpha),
            "interpretation": f"Observed {obs_runs} runs vs {exp_runs:.1f} expected.",
        },
        {
            "id": "lag1_autocorr",
            "name": "Draw Sum Lag-1 Autocorrelation",
            "statistic": round(float(lag1_r), 4),
            "p_value": round(float(lag1_p), 4),
            "passed": bool(lag1_p >= alpha),
            "interpretation": (
                "No meaningful serial correlation between consecutive draws."
                if lag1_p >= alpha
                else "Non-zero lag-1 correlation detected; verify if transient."
            ),
        },
        {
            "id": "repeat_rate",
            "name": "Consecutive Draw Repeat-Ball Rate",
            "statistic": round(rep_z, 3),
            "p_value": round(rep_p, 4),
            "passed": bool(rep_p >= alpha),
            "interpretation": f"Observed {repeats.mean():.3f} repeats/draw vs {exp_repeats:.3f} expected.",
        },
        {
            "id": "ks_draw_sum",
            "name": "Draw Sum Distribution (2-Sample KS)",
            "statistic": round(float(ks_sum_stat), 4),
            "p_value": round(float(ks_sum_p), 4),
            "passed": bool(ks_sum_p >= alpha),
            "interpretation": f"Mean sum {draw_sums.mean():.2f} (theoretical 150.00), std {draw_sums.std():.2f} (32.79).",
        },
        {
            "id": "ks_gaps",
            "name": "Inter-Appearance Gap Distribution (KS vs Geometric)",
            "statistic": round(float(ks_gap_stat), 4),
            "p_value": round(float(ks_gap_p), 4),
            "passed": bool(ks_gap_p >= alpha),
            "interpretation": f"Mean gap {gaps_arr.mean():.2f} draws vs {1.0/p_main:.2f} theoretical.",
        },
        {
            "id": "pair_fdr",
            "name": "Pair Co-Occurrence (1,176 Pairs, BH-FDR)",
            "statistic": int(fdr_sig_pairs),
            "p_value": round(float(np.min(pair_qvals)), 4) if len(pair_qvals) else 1.0,
            "passed": bool(fdr_sig_pairs == 0),
            "interpretation": (
                f"{raw_sig_pairs} pairs have raw p<0.05 (~{int(round(1176*alpha))} expected by chance), "
                f"and {fdr_sig_pairs} survive Benjamini-Hochberg FDR correction."
            ),
        },
        {
            "id": "yoy_drift",
            "name": f"Year-over-Year Bucket Drift (χ², df={dof_drift})",
            "statistic": round(chi2_drift, 3),
            "p_value": round(p_drift, 4),
            "passed": bool(p_drift >= alpha),
            "interpretation": (
                "No significant year-over-year regime shift across 7 number bands."
                if p_drift >= alpha
                else "Year-over-year band distribution differs at α=0.05."
            ),
        },
    ]

    passed_count = sum(1 for t in tests_summary if t["passed"])
    verdict = (
        "Consistent with Fair Randomness"
        if passed_count >= len(tests_summary) - 1
        else "Some Statistical Anomalies Observed (Inspect Multiple-Testing Context)"
    )

    ball_stats = [
        {
            "number": b + 1,
            "main_count": int(counts[b]),
            "expected_main": round(expected_main, 2),
            "z_score": round(float(ball_z[b]), 3),
            "p_value": round(float(ball_p[b]), 4),
            "q_value": round(float(ball_q[b]), 4),
            "additional_count": int(add_counts[b]),
            "expected_additional": round(expected_add, 2),
        }
        for b in range(NUM_BALLS)
    ]

    # Histogram of draw sums for plotting
    sum_hist_counts, sum_hist_edges = np.histogram(draw_sums, bins=18, range=(40, 260))

    return {
        "n_draws": n_draws,
        "alpha": alpha,
        "verdict": verdict,
        "passed_tests": passed_count,
        "total_tests": len(tests_summary),
        "tests": tests_summary,
        "ball_stats": ball_stats,
        "sum_distribution": {
            "mean": round(float(draw_sums.mean()), 2),
            "std": round(float(draw_sums.std()), 2),
            "theoretical_mean": 150.0,
            "theoretical_std": 32.79,
            "bin_centers": [round(float(0.5 * (sum_hist_edges[i] + sum_hist_edges[i + 1])), 1) for i in range(len(sum_hist_counts))],
            "counts": [int(c) for c in sum_hist_counts],
        },
        "pair_analysis": {
            "total_pairs": len(pair_records),
            "expected_cooccurrence": round(exp_pair, 2),
            "raw_significant_count": raw_sig_pairs,
            "fdr_significant_count": fdr_sig_pairs,
            "top_pairs": [
                {**r, "p_value": round(r["p_value"], 5), "q_value": round(r["q_value"], 4)}
                for r in top_pairs
            ],
            "bottom_pairs": [
                {**r, "p_value": round(r["p_value"], 5), "q_value": round(r["q_value"], 4)}
                for r in bottom_pairs
            ],
            "lift_matrix": np.round(lift_matrix, 3).tolist(),
        },
        "yearly_trends": yearly_trends,
    }
