# SG Pools TOTO 6/49 — ML & Randomness Lab

An experimental machine learning, statistical randomness audit, leak-free walk-forward backtesting, and diversified ticket-generation toolkit for **Singapore Pools TOTO (modern 6/49 era, Oct 2014–present)**.

> **Statistical Ground Truth:** Singapore Pools TOTO draws 6 main balls + 1 additional ball from 1–49 without replacement. Physical ball draws are designed to be independent and uniform ($p = 6/49 \approx 12.24\%$), so no ML model can reliably beat random chance on hit rate. This project exists to rigorously test historical draws for statistical anomalies, evaluate ML & deep learning architectures honestly out-of-sample against a Uniform Random baseline, and explore game-theoretic anti-popularity selection (reducing jackpot-sharing risk).

## Features

- **SQLite Storage & Live Sync (`toto-ml sync`)**
  - Seeds the complete modern 6/49 archive (Draw #2995 on 2014-10-09 onward) from the public GitHub archive (`playingmeow/SingaporePools`).
  - Incrementally scrapes official Singapore Pools TOTO results and **actual Group 1–7 winning share tables** for the latest ~314 draws.
  - Supports CSV import and export directly from the web dashboard or CLI.
- **Comprehensive Randomness Audit (`toto-ml audit`)**
  - Finite-population-adjusted $\chi^2$ uniformity test on the 6 main balls + $\chi^2$ test on the Additional Number.
  - Wald-Wolfowitz runs test, lag-1 draw-sum autocorrelation, and consecutive draw repeat-ball rate test.
  - Two-sample Kolmogorov-Smirnov tests on draw sums and inter-appearance gaps.
  - Full 1,176-pair co-occurrence analysis with **Benjamini-Hochberg FDR** multiple-testing correction + 49×49 lift heatmap.
  - Year-over-year distribution drift check across 7 number bands.
- **8 Benchmarked Models**
  1. `uniform_random` — Theoretical Uniform Random baseline ($p_i = 6/49$)
  2. `ewma_hot` — EWMA Hot / Recency frequency heuristic
  3. `overdue_gap` — Overdue / Gap-since-last-seen heuristic
  4. `markov_cooc` — Smoothed Markov transition & pair co-occurrence model
  5. `logistic_regression` — L2-regularized tabular Logistic Regression over 20 leak-free features
  6. `lightgbm` — Regularized LightGBM gradient-boosted trees
  7. `causal_transformer` — 2-layer PyTorch Causal Transformer Encoder over 16-draw sequences
  8. `anti_popularity` — Game-theoretic payout-split strategy penalizing 1–31 birthdays & popular digits
- **Expanding-Window Walk-Forward Backtest (`toto-ml backtest`)**
  - Strictly leak-free evaluation over the last 250 draws with periodic retraining (default stride: 20 draws) for LightGBM & PyTorch and multi-seed averaging.
  - Scores both **ML calibration** (binary log-loss, Brier score, mean matches, ≥3-match rate, paired p-value vs. Uniform Random) and **SG Pools Group 1–7 ROI** using real historical prize pools with pari-mutuel share dilution (`pool / (existing_winners + 1)`).
- **Diversified Ticket Generator & Interactive Dashboard (`toto-ml serve`)**
  - FastAPI backend + zero-build modern HTML/CSS/JS + Plotly dashboard.
  - Pick any benchmark model, layer on the Anti-Popularity overlay (0–100%), and switch between **Probabilistic** (temperature-scaled) and **Deterministic Top-6** (exact highest-probability combinations) generation with `N` tickets and max pairwise overlap controls.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate

# Install CPU-only PyTorch (fast, lightweight) and project dependencies
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -e ".[dev]"

# 1. Seed 6/49 history and sync official Singapore Pools payouts
toto-ml sync

# 2. Run statistical randomness diagnostics
toto-ml audit

# 3. Run expanding-window walk-forward backtest (last 250 draws)
toto-ml backtest --eval-draws 250 --stride 20 --tickets 5

# 4. Generate diversified Ordinary 6/49 tickets (probabilistic or --deterministic)
toto-ml predict --ensemble "lightgbm:0.5,causal_transformer:0.5" --anti-pop 0.3 --tickets 5
toto-ml predict --model lightgbm --deterministic --tickets 5

# 5. Export static Android PWA site into docs/ (for GitHub Pages)
toto-ml build-static
git add docs/ && git commit -m "Update TOTO data" && git push

# 6. Or launch the live local FastAPI dashboard on your computer
toto-ml serve --host 127.0.0.1 --port 8000
```

## GitHub Pages & Android Phone Install (Zero Server)

This repository publishes a self-contained static **Android PWA** in `docs/`:

1. Enable **GitHub Pages** in repository **Settings → Pages → Source: Deploy from a branch (`main` / `/docs`)**.
2. Open `https://<your-username>.github.io/sg-toto-ml/` in **Chrome on Android** and tap **Menu (⋮) → Install app** (or **Add to Home screen**).
3. Whenever you want fresh Singapore Pools draws and retrained model probabilities, run manually on your computer:
   ```bash
   toto-ml build-static
   git add docs/ && git commit -m "Update TOTO data" && git push
   ```
   The **Ticket Generator** (both **Probabilistic** and **Deterministic Top-6** modes, Anti-Popularity overlay, temperature, and max overlap) runs 100% locally in JavaScript on your phone—even offline.

## Running Tests

```bash
pytest -v
```
