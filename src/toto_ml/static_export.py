"""Static site & Android PWA exporter for zero-server GitHub Pages hosting."""

from __future__ import annotations

import json
import math
import shutil
import struct
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from toto_ml.backtest.engine import load_cached_backtest, run_walk_forward_backtest
from toto_ml.config import (
    DEFAULT_BACKTEST_CACHE_PATH,
    DEFAULT_DB_PATH,
    DEFAULT_EVAL_DRAWS,
    DEFAULT_RETRAIN_STRIDE,
    DEFAULT_TICKETS_PER_DRAW,
    PROJECT_ROOT,
)
from toto_ml.data.storage import TotoDatabase
from toto_ml.data.sync import sync_all
from toto_ml.models.base import DrawHistory, build_feature_tensor
from toto_ml.models.heuristics import compute_anti_popularity_weights
from toto_ml.models.registry import MODEL_FACTORIES, create_model, list_model_specs

STATIC_SRC_DIR = Path(__file__).resolve().parent / "web" / "static"
DEFAULT_DOCS_DIR = PROJECT_ROOT / "docs"


def _write_png_rgba(path: Path, width: int, height: int, rgba_bytes: bytes) -> None:
    """Write an RGBA PNG file using only stdlib zlib/struct (no Pillow required)."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw_rows = bytearray()
    stride = width * 4
    for y in range(height):
        raw_rows.append(0)  # filter type 0 (None)
        raw_rows.extend(rgba_bytes[y * stride : (y + 1) * stride])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(raw_rows), level=9))
        + _chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


# 5x7 crisp bitmap glyphs for '4' and '9'
_GLYPH_4 = [
    "00110",
    "01010",
    "10010",
    "11111",
    "00010",
    "00010",
    "00010",
]
_GLYPH_9 = [
    "01110",
    "10001",
    "10001",
    "01111",
    "00001",
    "10001",
    "01110",
]


def generate_pwa_icon(path: Path, size: int) -> None:
    """Generate a crisp anti-aliased crimson TOTO '49' ball PNG icon for Android PWA."""
    buf = bytearray(size * size * 4)
    cx = (size - 1) / 2.0
    cy = (size - 1) / 2.0
    outer_r = size * 0.44
    inner_r = size * 0.37

    # Warm ivory background (#f6f5f0) with subtle maskable safe padding
    bg_r, bg_g, bg_b = 246, 245, 240
    # Crimson ball (#c2352c) with subtle top-left highlight
    for y in range(size):
        dy = y - cy
        for x in range(size):
            dx = x - cx
            dist = math.hypot(dx, dy)
            idx = (y * size + x) * 4
            if dist <= outer_r:
                # Radial lighting for tactile ball sheen
                hl_dist = math.hypot((x - (cx - size * 0.14)), (y - (cy - size * 0.14)))
                shade = max(0.0, min(1.0, 1.0 - hl_dist / (size * 0.65)))
                cr = int(min(255, 168 + 64 * shade))
                cg = int(min(255, 36 + 44 * shade))
                cb = int(min(255, 30 + 36 * shade))

                # Subtle crisp inner ring
                if inner_r - 1.5 <= dist <= inner_r + 1.5:
                    mix = 0.22
                    cr = int(cr * (1 - mix) + 255 * mix)
                    cg = int(cg * (1 - mix) + 255 * mix)
                    cb = int(cb * (1 - mix) + 255 * mix)

                # Anti-aliased outer edge
                edge_alpha = max(0.0, min(1.0, outer_r - dist + 0.5))
                r = int(bg_r * (1.0 - edge_alpha) + cr * edge_alpha)
                g = int(bg_g * (1.0 - edge_alpha) + cg * edge_alpha)
                b = int(bg_b * (1.0 - edge_alpha) + cb * edge_alpha)
                buf[idx : idx + 4] = bytes((r, g, b, 255))
            else:
                buf[idx : idx + 4] = bytes((bg_r, bg_g, bg_b, 255))

    # Draw crisp centered white "49" text
    pixel_scale = max(2, int(round(size * 0.048)))
    glyph_w = 5 * pixel_scale
    glyph_h = 7 * pixel_scale
    gap = max(2, int(round(pixel_scale * 1.1)))
    total_w = glyph_w * 2 + gap
    start_x = int(round((size - total_w) / 2.0))
    start_y = int(round((size - glyph_h) / 2.0))

    for g_idx, glyph in enumerate((_GLYPH_4, _GLYPH_9)):
        gx0 = start_x + g_idx * (glyph_w + gap)
        for row_i, row_str in enumerate(glyph):
            for col_i, ch in enumerate(row_str):
                if ch != "1":
                    continue
                for py in range(pixel_scale):
                    yy = start_y + row_i * pixel_scale + py
                    if not (0 <= yy < size):
                        continue
                    for px in range(pixel_scale):
                        xx = gx0 + col_i * pixel_scale + px
                        if 0 <= xx < size:
                            idx = (yy * size + xx) * 4
                            buf[idx : idx + 4] = b"\xff\xff\xff\xff"

    _write_png_rgba(path, size, size, bytes(buf))


MANIFEST_JSON = {
    "name": "SG Pools TOTO 6/49 ML Lab",
    "short_name": "TOTO ML",
    "description": "Singapore Pools TOTO 6/49 historical data, walk-forward ML backtests, and offline ticket generator.",
    "start_url": "./",
    "scope": "./",
    "display": "standalone",
    "background_color": "#f6f5f0",
    "theme_color": "#c2352c",
    "orientation": "portrait-primary",
    "icons": [
        {"src": "./icons/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
        {"src": "./icons/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
    ],
}

SERVICE_WORKER_JS = """/* SG Pools TOTO ML Lab — Offline-Capable Android PWA Service Worker */
const CACHE_NAME = "sg-toto-ml-v1";
const APP_SHELL = [
  "./",
  "./index.html",
  "./styles.css",
  "./app.js",
  "./manifest.webmanifest",
  "./icons/icon-192.png",
  "./icons/icon-512.png"
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(APP_SHELL)).then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    ).then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  // Network-first for JSON data snapshots so manual git pushes refresh immediately on Android
  if (url.pathname.includes("/data/")) {
    event.respondWith(
      fetch(req)
        .then((res) => {
          const clone = res.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(req, clone));
          return res;
        })
        .catch(() => caches.match(req))
    );
    return;
  }

  // Stale-while-revalidate for app shell assets
  event.respondWith(
    caches.match(req).then((cached) => {
      const networkFetch = fetch(req)
        .then((res) => {
          const clone = res.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(req, clone));
          return res;
        })
        .catch(() => cached);
      return cached || networkFetch;
    })
  );
});
"""


def build_static_site(
    db_path: Path | str = DEFAULT_DB_PATH,
    docs_dir: Path | str = DEFAULT_DOCS_DIR,
    cache_path: Path | str = DEFAULT_BACKTEST_CACHE_PATH,
    run_sync: bool = True,
    run_backtest: bool = False,
    eval_draws: int = DEFAULT_EVAL_DRAWS,
    retrain_stride: int = DEFAULT_RETRAIN_STRIDE,
    tickets_per_draw: int = DEFAULT_TICKETS_PER_DRAW,
    model_ids: Optional[list[str]] = None,
) -> dict:
    """Sync draws (optional), fit all models, and export a self-contained static PWA into `docs/`."""
    db = TotoDatabase(db_path)
    out_dir = Path(docs_dir)
    data_out = out_dir / "data"
    icons_out = out_dir / "icons"
    data_out.mkdir(parents=True, exist_ok=True)
    icons_out.mkdir(parents=True, exist_ok=True)

    sync_result = None
    if run_sync:
        before = db.get_summary()
        sync_result = sync_all(
            db,
            include_archive_seed=(before["total_draws"] < 500),
            max_sg_pools_draws=315,
        )

    df = db.load_draws_df(modern_era_only=True)
    if len(df) < 35:
        raise ValueError(f"Need at least 35 modern 6/49 draws to export static site (found {len(df)}).")

    # Load or run walk-forward backtest
    bt_result = None if run_backtest else load_cached_backtest(cache_path)
    if bt_result is None or bt_result.get("config", {}).get("last_eval_draw") != int(df["draw_number"].max()):
        bt_result = run_walk_forward_backtest(
            db=db,
            eval_draws=eval_draws,
            retrain_stride=retrain_stride,
            tickets_per_draw=tickets_per_draw,
            model_ids=model_ids,
            cache_path=cache_path,
        )

    # Fit selected/all models on the full modern history to export next-draw ball probabilities
    history = DrawHistory.from_dataframe(df)
    feature_tensor = build_feature_tensor(history)
    selected_ids = list(model_ids) if model_ids else list(MODEL_FACTORIES.keys())
    model_probs: dict[str, list[float]] = {}
    for mid in selected_ids:
        model = create_model(mid)
        model.fit(history, end_idx=len(history), feature_tensor=feature_tensor)
        probs = model.predict_proba(history, target_idx=len(history), feature_tensor=feature_tensor)
        model_probs[mid] = [round(float(x), 6) for x in probs]

    exported_at = datetime.now(timezone.utc).isoformat()
    summary = db.get_summary()

    # 1. Write JSON snapshots & CSV export
    (data_out / "summary.json").write_text(
        json.dumps(
            {
                "exported_at": exported_at,
                "mode": "static",
                "summary": summary,
                "models": [m for m in list_model_specs() if m["id"] in selected_ids],
                "has_cached_backtest": bt_result is not None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (data_out / "backtest.json").write_text(
        json.dumps({"cached": True, "exported_at": exported_at, "result": bt_result}, indent=2),
        encoding="utf-8",
    )
    (data_out / "predictions.json").write_text(
        json.dumps(
            {
                "exported_at": exported_at,
                "latest_draw_number": int(history.draw_numbers[-1]),
                "latest_draw_date": str(history.draw_dates[-1]),
                "next_draw_number": int(history.draw_numbers[-1]) + 1,
                "anti_popularity_weights": [round(float(w), 6) for w in compute_anti_popularity_weights()],
                "model_probabilities": model_probs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (data_out / "sg_toto_649_history.csv").write_text(db.export_csv(), encoding="utf-8")

    # 2. Copy static frontend assets and rewrite /static/ paths to relative ./ paths for GitHub Pages
    index_html = (STATIC_SRC_DIR / "index.html").read_text(encoding="utf-8")
    index_html = (
        index_html.replace('<html lang="en">', '<html lang="en" data-app-mode="static">')
        .replace('href="/static/styles.css"', 'href="./styles.css"')
        .replace('src="/static/app.js"', 'src="./app.js"')
        .replace('href="/static/manifest.webmanifest"', 'href="./manifest.webmanifest"')
        .replace('href="/api/export-csv"', 'href="./data/sg_toto_649_history.csv"')
    )
    (out_dir / "index.html").write_text(index_html, encoding="utf-8")
    shutil.copyfile(STATIC_SRC_DIR / "styles.css", out_dir / "styles.css")
    shutil.copyfile(STATIC_SRC_DIR / "app.js", out_dir / "app.js")

    # 3. Write Android PWA manifest, service worker, icons, and .nojekyll
    (out_dir / "manifest.webmanifest").write_text(json.dumps(MANIFEST_JSON, indent=2), encoding="utf-8")
    (out_dir / "sw.js").write_text(SERVICE_WORKER_JS, encoding="utf-8")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    generate_pwa_icon(icons_out / "icon-192.png", 192)
    generate_pwa_icon(icons_out / "icon-512.png", 512)

    # Also keep manifest + icons in src/toto_ml/web/static so FastAPI local preview supports PWA too
    (STATIC_SRC_DIR / "manifest.webmanifest").write_text(
        json.dumps(
            {
                **MANIFEST_JSON,
                "start_url": "/",
                "scope": "/",
                "icons": [
                    {"src": "/static/icons/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
                    {"src": "/static/icons/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    generate_pwa_icon(STATIC_SRC_DIR / "icons" / "icon-192.png", 192)
    generate_pwa_icon(STATIC_SRC_DIR / "icons" / "icon-512.png", 512)

    return {
        "docs_dir": str(out_dir),
        "exported_at": exported_at,
        "total_draws": summary["total_draws"],
        "latest_draw_number": int(history.draw_numbers[-1]),
        "latest_draw_date": str(history.draw_dates[-1]),
        "models_exported": selected_ids,
        "sync": sync_result is not None,
    }
