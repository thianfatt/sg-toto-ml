"""Command-line interface for sg-toto-ml (sync, audit, backtest, predict, serve)."""

from __future__ import annotations

import argparse
import json
import sys

import uvicorn

from toto_ml.analysis.randomness import run_randomness_audit
from toto_ml.backtest.engine import run_walk_forward_backtest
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
from toto_ml.models.registry import MODEL_FACTORIES, blend_probabilities, create_model
from toto_ml.sampling.generator import generate_deterministic_top_tickets, sample_diversified_tickets


def _cmd_sync(args: argparse.Namespace) -> None:
    db = TotoDatabase(args.db)
    res = sync_all(
        db,
        include_archive_seed=not args.no_archive,
        max_sg_pools_draws=args.max_draws,
    )
    if args.json:
        print(json.dumps(res, indent=2))
        return
    s = res["summary"]
    print(f"Synced modern 6/49 TOTO database at {db.db_path}")
    print(
        f"  Total draws: {s['total_draws']} "
        f"(#{s['first_draw_number']} {s['first_draw_date']} -> #{s['latest_draw_number']} {s['latest_draw_date']})"
    )
    print(f"  Draws with actual Group 1-7 payouts: {s['draws_with_prizes']}")
    if res["warnings"]:
        for w in res["warnings"]:
            print(f"  Warning: {w}", file=sys.stderr)


def _cmd_audit(args: argparse.Namespace) -> None:
    db = TotoDatabase(args.db)
    df = db.load_draws_df(modern_era_only=True)
    report = run_randomness_audit(df)
    if args.json:
        print(json.dumps(report, indent=2))
        return
    print(f"\nStatistical Randomness Audit ({report['n_draws']} modern 6/49 draws)")
    print(f"Verdict: {report['verdict']} ({report['passed_tests']}/{report['total_tests']} passed at α={report['alpha']})\n")
    for t in report["tests"]:
        badge = "PASS" if t["passed"] else "FLAG"
        print(f"  [{badge}] {t['name']:<48} stat={str(t['statistic']):<8} p={t['p_value']:<7} | {t['interpretation']}")


def _cmd_backtest(args: argparse.Namespace) -> None:
    db = TotoDatabase(args.db)
    model_ids = [m.strip() for m in args.models.split(",")] if args.models else None
    result = run_walk_forward_backtest(
        db=db,
        eval_draws=args.eval_draws,
        retrain_stride=args.stride,
        tickets_per_draw=args.tickets,
        temperature=args.temperature,
        max_overlap=args.max_overlap,
        model_ids=model_ids,
        cache_path=args.cache,
    )
    if args.json:
        print(json.dumps(result, indent=2))
        return
    cfg = result["config"]
    print(
        f"\nWalk-Forward Backtest: {cfg['eval_draws']} draws "
        f"(#{cfg['first_eval_draw']}..#{cfg['last_eval_draw']}, {cfg['draws_with_real_payouts']} with live payouts) "
        f"| {cfg['tickets_per_draw']} tickets/draw | stride={cfg['retrain_stride']} | {result['total_runtime_sec']}s\n"
    )
    header = f"{'Model':<30} {'LogLoss':>8} {'Brier':>8} {'Matches':>8} {'3+ %':>7} {'ROI %':>8} {'Net SGD':>10} {'p(LL)':>7}"
    print(header)
    print("-" * len(header))
    for row in result["leaderboard"]:
        print(
            f"{row['display_name']:<30} "
            f"{row['log_loss']:>8.5f} "
            f"{row['brier_score']:>8.5f} "
            f"{row['mean_matches_per_ticket']:>8.4f} "
            f"{row['hit_3plus_rate_pct']:>6.2f}% "
            f"{row['roi_pct']:>7.1f}% "
            f"{row['net_profit_sgd']:>10.2f} "
            f"{row['log_loss_vs_random_p']:>7.4f}"
        )


def _cmd_predict(args: argparse.Namespace) -> None:
    db = TotoDatabase(args.db)
    df = db.load_draws_df(modern_era_only=True)
    history = DrawHistory.from_dataframe(df)
    feats = build_feature_tensor(history)

    weights: dict[str, float] = {}
    if args.ensemble:
        for pair in args.ensemble.split(","):
            mid, w = pair.split(":")
            weights[mid.strip()] = float(w.strip())
    else:
        weights[args.model] = 1.0

    model_probs = {}
    for mid in weights:
        if mid not in MODEL_FACTORIES:
            raise SystemExit(f"Unknown model '{mid}'. Choose from: {', '.join(MODEL_FACTORIES)}")
        m = create_model(mid)
        m.fit(history, end_idx=len(history), feature_tensor=feats)
        model_probs[mid] = m.predict_proba(history, target_idx=len(history), feature_tensor=feats)

    blended = blend_probabilities(model_probs, weights, anti_popularity_strength=args.anti_pop)
    if args.deterministic:
        tickets = generate_deterministic_top_tickets(
            blended,
            n_tickets=args.tickets,
            max_overlap=args.max_overlap,
        )
        mode_desc = "Deterministic Top-6"
    else:
        tickets = sample_diversified_tickets(
            blended,
            n_tickets=args.tickets,
            temperature=args.temperature,
            max_overlap=args.max_overlap,
            seed=args.seed,
        )
        mode_desc = f"Probabilistic (Temp: {args.temperature})"
    if args.json:
        print(
            json.dumps(
                {
                    "next_draw": int(history.draw_numbers[-1]) + 1,
                    "sampling_mode": "deterministic_top" if args.deterministic else "probabilistic",
                    "tickets": tickets,
                },
                indent=2,
            )
        )
        return

    print(
        f"\nGenerated {len(tickets)} Ordinary 6/49 Tickets for Next Draw "
        f"(after #{history.draw_numbers[-1]} on {history.draw_dates[-1]})"
    )
    print(
        f"Mode: {mode_desc} | Weights: {weights} | Anti-Popularity Overlay: {args.anti_pop:.0%} | Max Overlap: {args.max_overlap}\n"
    )
    for tk in tickets:
        balls_str = "  ".join(f"{n:02d}" for n in tk["numbers"])
        print(
            f"  Ticket #{tk['ticket_index']:02d}: [ {balls_str} ]  "
            f"sum={tk['sum']:<3} odd={tk['odd_count']}/6  >31={tk['above_31_count']}  uniq={tk['uniqueness_score']:>5.1f}"
        )


def _cmd_serve(args: argparse.Namespace) -> None:
    uvicorn.run("toto_ml.web.app:app", host=args.host, port=args.port, reload=args.reload)


def _cmd_build_static(args: argparse.Namespace) -> None:
    from toto_ml.static_export import build_static_site

    model_ids = [m.strip() for m in args.models.split(",")] if args.models else None
    res = build_static_site(
        db_path=args.db,
        docs_dir=args.out_dir,
        cache_path=args.cache,
        run_sync=not args.skip_sync,
        run_backtest=args.force_backtest,
        eval_draws=args.eval_draws,
        retrain_stride=args.stride,
        tickets_per_draw=args.tickets,
        model_ids=model_ids,
    )
    if args.json:
        print(json.dumps(res, indent=2))
        return
    print(f"Exported static Android PWA site to {res['docs_dir']}")
    print(
        f"  Draws: {res['total_draws']} (latest #{res['latest_draw_number']} on {res['latest_draw_date']})"
    )
    print(f"  Models precomputed: {', '.join(res['models_exported'])}")
    print("  Next step: git add docs/ && git commit -m 'Update TOTO data' && git push")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="toto-ml",
        description="Singapore Pools TOTO (6/49) ML experimentation, randomness audit, and backtest CLI",
    )
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Path to SQLite database")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sync = sub.add_parser("sync", help="Seed 6/49 archive and sync latest Singapore Pools draws & payouts")
    p_sync.add_argument("--no-archive", action="store_true", help="Skip GitHub archive seed")
    p_sync.add_argument("--max-draws", type=int, default=315, help="Max recent draws to fetch from Singapore Pools")
    p_sync.add_argument("--json", action="store_true")
    p_sync.set_defaults(func=_cmd_sync)

    p_audit = sub.add_parser("audit", help="Run comprehensive statistical randomness audit")
    p_audit.add_argument("--json", action="store_true")
    p_audit.set_defaults(func=_cmd_audit)

    p_bt = sub.add_parser("backtest", help="Run expanding-window walk-forward backtest across models")
    p_bt.add_argument("--eval-draws", type=int, default=DEFAULT_EVAL_DRAWS)
    p_bt.add_argument("--stride", type=int, default=DEFAULT_RETRAIN_STRIDE)
    p_bt.add_argument("--tickets", type=int, default=DEFAULT_TICKETS_PER_DRAW)
    p_bt.add_argument("--temperature", type=float, default=1.0)
    p_bt.add_argument("--max-overlap", type=int, default=2)
    p_bt.add_argument("--models", type=str, default=None, help="Comma-separated model IDs")
    p_bt.add_argument("--cache", type=str, default=str(DEFAULT_BACKTEST_CACHE_PATH))
    p_bt.add_argument("--json", action="store_true")
    p_bt.set_defaults(func=_cmd_backtest)

    p_pred = sub.add_parser("predict", help="Generate diversified Ordinary 6/49 tickets for the next draw")
    p_pred.add_argument("--model", type=str, default="lightgbm", choices=list(MODEL_FACTORIES.keys()))
    p_pred.add_argument("--ensemble", type=str, default=None, help='e.g. "lightgbm:0.5,causal_transformer:0.5"')
    p_pred.add_argument("--anti-pop", type=float, default=0.0, help="Anti-popularity overlay strength (0.0-1.0)")
    p_pred.add_argument("--deterministic", action="store_true", help="Pick exact highest-probability Top-6 combinations deterministically")
    p_pred.add_argument("--tickets", type=int, default=5)
    p_pred.add_argument("--temperature", type=float, default=1.0)
    p_pred.add_argument("--max-overlap", type=int, default=2)
    p_pred.add_argument("--seed", type=int, default=None)
    p_pred.add_argument("--json", action="store_true")
    p_pred.set_defaults(func=_cmd_predict)

    p_static = sub.add_parser(
        "build-static",
        help="Sync draws, fit all models, and export static GitHub Pages / Android PWA site into docs/",
    )
    p_static.add_argument("--out-dir", default="docs", help="Output directory for static site (default: docs)")
    p_static.add_argument("--skip-sync", action="store_true", help="Skip live Singapore Pools sync before export")
    p_static.add_argument("--force-backtest", action="store_true", help="Re-run walk-forward backtest even if cache is up to date")
    p_static.add_argument("--eval-draws", type=int, default=DEFAULT_EVAL_DRAWS)
    p_static.add_argument("--stride", type=int, default=DEFAULT_RETRAIN_STRIDE)
    p_static.add_argument("--tickets", type=int, default=DEFAULT_TICKETS_PER_DRAW)
    p_static.add_argument("--models", type=str, default=None, help="Comma-separated model IDs")
    p_static.add_argument("--cache", type=str, default=str(DEFAULT_BACKTEST_CACHE_PATH))
    p_static.add_argument("--json", action="store_true")
    p_static.set_defaults(func=_cmd_build_static)

    p_srv = sub.add_parser("serve", help="Start the FastAPI web dashboard server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--reload", action="store_true")
    p_srv.set_defaults(func=_cmd_serve)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
