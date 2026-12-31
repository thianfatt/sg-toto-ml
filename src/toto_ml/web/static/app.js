/* SG Pools TOTO ML Lab — Interactive Dashboard Client (Android M3 · Live FastAPI + Static PWA) */

const THEME_STORAGE_KEY = "toto-m3-theme";

const state = {
  models: [],
  summary: null,
  backtest: null,
  predictions: null,
  lastPrediction: null,
  samplingMode: "probabilistic",
  staticMode: document.documentElement.dataset.appMode === "static",
  exportedAt: null,
  activeTab: "overview",
  loadingCount: 0,
  lastFocus: null,
  errorRetryFn: null,
};

const PLOT_CONFIG = { responsive: true, displayModeBar: false };

const SHORT_MODEL_LABELS = {
  uniform_random: "Uniform Random",
  logistic_regression: "Logistic Reg.",
  lightgbm: "LightGBM",
  markov_cooc: "Markov Co-oc",
  causal_transformer: "Transformer",
  overdue_gap: "Overdue Gap",
  ewma_hot: "EWMA Hot",
  anti_popularity: "Anti-Popularity",
};

const NON_BASE_DASHES = [
  { plotly: "solid", svg: "" },
  { plotly: "solid", svg: "" },
  { plotly: "solid", svg: "" },
  { plotly: "dot", svg: "2 3" },
  { plotly: "dashdot", svg: "6 3 2 3" },
  { plotly: "longdash", svg: "10 4" },
  { plotly: "dot", svg: "2 4" },
];

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function getChartHostWidth(id, fallback = 600) {
  const el = document.getElementById(id);
  const w = el ? Math.floor(el.getBoundingClientRect().width) : 0;
  if (w > 120) return w;
  return window.innerWidth < 600 ? Math.max(280, window.innerWidth - 66) : fallback;
}

function getModelDisplayName(id) {
  const found = (state.models || []).find((m) => m.id === id);
  return found ? found.display_name : id;
}

function getModelShortLabel(row) {
  if (SHORT_MODEL_LABELS[row.model_id]) return SHORT_MODEL_LABELS[row.model_id];
  const name = String(row.display_name || row.model_id || "");
  return name.length > 16 ? `${name.slice(0, 15)}…` : name;
}

function getChartPalette() {
  const isDark = getEffectiveTheme() === "dark";
  if (isDark) {
    return [
      cssVar("--md-sys-color-on-surface"),
      cssVar("--md-sys-color-primary"),
      cssVar("--md-sys-color-tertiary"),
      cssVar("--md-sys-color-error"),
      cssVar("--md-sys-color-inverse-primary"),
      cssVar("--md-sys-color-outline"),
      cssVar("--md-sys-color-on-tertiary-container"),
      cssVar("--md-sys-color-secondary"),
    ];
  }
  return [
    cssVar("--md-sys-color-on-surface"),
    cssVar("--md-sys-color-primary"),
    cssVar("--md-sys-color-tertiary"),
    cssVar("--md-sys-color-error"),
    cssVar("--md-sys-color-secondary"),
    cssVar("--md-sys-color-outline"),
    cssVar("--md-sys-color-on-error-container"),
    cssVar("--md-sys-color-on-primary-container"),
  ];
}

function buildEquitySeriesStyles(leaderboard, palette) {
  let nonBaseIdx = 0;
  return leaderboard.map((row) => {
    if (row.model_id === "uniform_random") {
      return {
        color: palette[0],
        plotlyDash: "dash",
        svgDash: "6 4",
        plotlyWidth: 2.6,
        svgWidth: 2.4,
      };
    }
    const colorIdx = 1 + (nonBaseIdx % Math.max(1, palette.length - 1));
    const dash = NON_BASE_DASHES[nonBaseIdx % NON_BASE_DASHES.length];
    nonBaseIdx++;
    return {
      color: palette[colorIdx],
      plotlyDash: dash.plotly,
      svgDash: dash.svg,
      plotlyWidth: 1.9,
      svgWidth: 1.7,
    };
  });
}

function renderLegendLineItem(color, label, { width = 2, dashSvg = "" } = {}) {
  const dashAttr = dashSvg ? ` stroke-dasharray="${dashSvg}"` : "";
  return `<span class="m3-legend-item"><svg width="18" height="8" viewBox="0 0 18 8" aria-hidden="true" style="flex-shrink:0"><line x1="1" y1="4" x2="17" y2="4" stroke="${color}" stroke-width="${width}"${dashAttr} stroke-linecap="round"/></svg><span>${escapeHtml(label)}</span></span>`;
}

function renderLegendBarItem(color, label) {
  return `<span class="m3-legend-item"><svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true" style="flex-shrink:0"><rect x="1" y="1" width="10" height="10" rx="2" fill="${color}"/></svg><span>${escapeHtml(label)}</span></span>`;
}

function ensurePlotlyMount(hostId, legendHtml = "") {
  const host = document.getElementById(hostId);
  if (!host) return null;
  let plotEl = host.querySelector(".plotly-mount");
  if (!plotEl) {
    host.innerHTML = "";
    plotEl = document.createElement("div");
    plotEl.className = "plotly-mount";
    plotEl.style.width = "100%";
    host.appendChild(plotEl);
  }
  let legendEl = host.querySelector(".m3-svg-legend");
  if (legendHtml) {
    if (!legendEl) {
      legendEl = document.createElement("div");
      legendEl.className = "m3-svg-legend";
      host.appendChild(legendEl);
    }
    legendEl.innerHTML = legendHtml;
  } else if (legendEl) {
    legendEl.remove();
  }
  return plotEl;
}

function getPlotLayoutBase() {
  const onSurface = cssVar("--md-sys-color-on-surface");
  const onSurfaceVariant = cssVar("--md-sys-color-on-surface-variant");
  const grid = cssVar("--md-sys-color-outline-variant");
  const fontFamily = cssVar("--md-ref-typeface-plain") || "Roboto, sans-serif";

  return {
    paper_bgcolor: "transparent",
    plot_bgcolor: "transparent",
    font: { family: fontFamily, size: 12, color: onSurface },
    margin: { t: 16, r: 16, b: 52, l: 64 },
    xaxis: {
      gridcolor: grid,
      zeroline: false,
      automargin: true,
      tickfont: { size: 11, color: onSurfaceVariant },
      title: { font: { size: 11, color: onSurfaceVariant }, standoff: 10 },
    },
    yaxis: {
      gridcolor: grid,
      zeroline: false,
      automargin: true,
      tickfont: { size: 11, color: onSurfaceVariant },
      title: { font: { size: 11, color: onSurfaceVariant }, standoff: 10 },
    },
  };
}

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function setButtonLabel(btn, label) {
  if (!btn) return;
  const span = btn.querySelector("span:last-child");
  if (span && btn.querySelector(".material-symbols-rounded")) {
    span.textContent = label;
  } else {
    btn.textContent = label;
  }
}

/* ---------- Theme Manager (System Default + Persisted Override) ---------- */
function getEffectiveTheme() {
  const explicit = document.documentElement.getAttribute("data-theme");
  if (explicit === "light" || explicit === "dark") return explicit;
  return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
    ? "dark"
    : "light";
}

function applyThemeUI() {
  const theme = getEffectiveTheme();
  const isDark = theme === "dark";
  const icon = document.getElementById("theme-toggle-icon");
  const btn = document.getElementById("btn-theme-toggle");
  const metaTheme = document.getElementById("meta-theme-color");

  if (icon) icon.textContent = isDark ? "light_mode" : "dark_mode";
  if (btn) {
    const label = isDark ? "Switch to light mode" : "Switch to dark mode";
    btn.setAttribute("aria-label", label);
    btn.setAttribute("title", label);
  }
  if (metaTheme) {
    metaTheme.setAttribute("content", cssVar("--md-sys-color-surface"));
  }

  if (state.activeTab === "backtest" && state.backtest) {
    renderBacktestCharts(state.backtest);
  }
  if (state.activeTab === "generator" && state.lastPrediction) {
    renderNextProbsChart(state.lastPrediction);
  }
}

function toggleTheme() {
  const next = getEffectiveTheme() === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  try {
    localStorage.setItem(THEME_STORAGE_KEY, next);
  } catch (_err) {}
  applyThemeUI();
}

/* ---------- Loading, Error Banner, Empty States & Snackbar ---------- */
function setLoading(isLoading) {
  state.loadingCount = Math.max(0, state.loadingCount + (isLoading ? 1 : -1));
  const bar = document.getElementById("app-progress");
  if (bar) {
    bar.classList.toggle("hidden", state.loadingCount === 0);
  }
}

function showErrorBanner(msg, retryFn = null) {
  const banner = document.getElementById("app-error-banner");
  const text = document.getElementById("error-banner-text");
  const retryBtn = document.getElementById("error-banner-retry");
  if (!banner || !text) return;

  text.textContent = msg;
  state.errorRetryFn = typeof retryFn === "function" ? retryFn : null;
  if (retryBtn) {
    retryBtn.classList.toggle("hidden", !state.errorRetryFn);
  }
  banner.classList.remove("hidden");
}

function hideErrorBanner() {
  const banner = document.getElementById("app-error-banner");
  if (banner) banner.classList.add("hidden");
  state.errorRetryFn = null;
}

function renderEmptyState({ icon, title, body, ctaId = "", ctaLabel = "" }) {
  const ctaHtml =
    ctaId && ctaLabel
      ? `<button type="button" id="${escapeHtml(ctaId)}" class="btn btn-tonal">${escapeHtml(ctaLabel)}</button>`
      : "";
  return `
    <div class="m3-empty-state">
      <div class="empty-icon-circle" aria-hidden="true">
        <span class="material-symbols-rounded">${escapeHtml(icon)}</span>
      </div>
      <h3 class="md-title-medium">${escapeHtml(title)}</h3>
      <p class="md-body-medium">${escapeHtml(body)}</p>
      ${ctaHtml}
    </div>`;
}

function showToast(msg, isError = false) {
  const el = document.getElementById("toast");
  const text = document.getElementById("toast-text");
  if (!el || !text) return;

  text.textContent = msg;
  el.classList.remove("hidden", "is-error");
  if (isError) el.classList.add("is-error");

  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.add("hidden"), 4500);
}

function dismissToast() {
  const el = document.getElementById("toast");
  if (el) el.classList.add("hidden");
  clearTimeout(showToast._t);
}

/* ---------- Modal Bottom Sheet (<600px) / Centered Dialog (>=600px) ---------- */
function openSheet({ icon = "info", title = "Details", bodyHtml = "", actions = [] }) {
  const backdrop = document.getElementById("detail-sheet-backdrop");
  const sheet = document.getElementById("detail-sheet");
  const iconEl = document.getElementById("sheet-icon");
  const titleEl = document.getElementById("sheet-title");
  const bodyEl = document.getElementById("sheet-body");
  const actionsEl = document.getElementById("sheet-actions");
  if (!backdrop || !sheet) return;

  state.lastFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
  if (iconEl) iconEl.textContent = icon;
  if (titleEl) titleEl.textContent = title;
  if (bodyEl) bodyEl.innerHTML = bodyHtml;

  if (actionsEl) {
    actionsEl.innerHTML = "";
    actions.forEach((act) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = act.variant === "filled" ? "btn btn-filled" : "btn btn-text";
      btn.textContent = act.label;
      btn.addEventListener("click", () => {
        if (typeof act.onClick === "function") act.onClick();
        if (act.close !== false) closeSheet();
      });
      actionsEl.appendChild(btn);
    });

    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "btn btn-text";
    closeBtn.textContent = "Close";
    closeBtn.addEventListener("click", closeSheet);
    actionsEl.appendChild(closeBtn);
  }

  backdrop.classList.remove("hidden");
  sheet.focus();
}

function closeSheet() {
  const backdrop = document.getElementById("detail-sheet-backdrop");
  if (!backdrop || backdrop.classList.contains("hidden")) return;
  backdrop.classList.add("hidden");
  if (state.lastFocus && typeof state.lastFocus.focus === "function") {
    state.lastFocus.focus();
    state.lastFocus = null;
  }
}

function openInfoSheet() {
  openSheet({
    icon: "science",
    title: "Statistical Ground Truth",
    bodyHtml: `
      <p>Singapore Pools TOTO draws 6 main balls and 1 additional ball uniformly from 1–49 without replacement. Each draw is designed to be physically independent.</p>
      <ul class="sheet-list">
        <li><strong>Theoretical hit probability:</strong> 6/49 = 12.24% per ball (exact uniform log-loss = 0.37178).</li>
        <li><strong>Honest evaluation:</strong> All 8 models are benchmarked strictly out-of-sample with expanding-window walk-forward validation against Uniform Random.</li>
        <li><strong>Anti-popularity strategy:</strong> Penalizing common birthday numbers (1–31) and patterns cannot change win odds, but aims to reduce pari-mutuel jackpot splitting.</li>
      </ul>
    `,
  });
}

function openDrawDetailSheet(draw) {
  if (!draw) return;
  const nums = draw.winning_numbers || [];
  const sum = nums.reduce((acc, n) => acc + n, 0);
  const oddCount = nums.filter((n) => n % 2 === 1).length;
  const above31 = nums.filter((n) => n > 31).length;
  const copyText = `Draw #${draw.draw_number} (${draw.draw_date}): ${nums.map(pad2).join(" - ")} + Add. ${pad2(draw.additional_number)}`;

  openSheet({
    icon: "confirmation_number",
    title: `Draw #${draw.draw_number} Breakdown`,
    bodyHtml: `
      <p>Official 6/49 draw recorded on <strong class="mono">${escapeHtml(draw.draw_date)}</strong> (${escapeHtml(formatSourceLabel(draw.source))}).</p>
      <div class="balls-row">
        ${nums.map((n) => `<span class="ball${n > 31 ? " ball-high" : ""}">${pad2(n)}</span>`).join("")}
        <span class="ball ball-add" title="Additional number">${pad2(draw.additional_number)}</span>
      </div>
      <div class="sheet-detail-grid">
        <div class="sheet-detail-tile">
          <span class="md-label-small">Group 1 Pool</span>
          <strong class="md-title-medium mono">${escapeHtml(fmtMoney(draw.group1_pool))}</strong>
        </div>
        <div class="sheet-detail-tile">
          <span class="md-label-small">Main Ball Sum</span>
          <strong class="md-title-medium mono">${sum}</strong>
        </div>
        <div class="sheet-detail-tile">
          <span class="md-label-small">Odd / Even Split</span>
          <strong class="md-title-medium mono">${oddCount} / ${nums.length - oddCount}</strong>
        </div>
        <div class="sheet-detail-tile">
          <span class="md-label-small">Non-Birthday (&gt;31)</span>
          <strong class="md-title-medium mono">${above31} / ${nums.length}</strong>
        </div>
      </div>
    `,
    actions: [
      {
        label: "Copy Numbers",
        close: false,
        onClick: () => {
          navigator.clipboard.writeText(copyText).then(
            () => showToast(`Copied Draw #${draw.draw_number} numbers.`),
            () => showToast("Clipboard copy failed.", true)
          );
        },
      },
    ],
  });
}

/* ---------- Formatters ---------- */
function fmtMoney(val) {
  if (val === null || val === undefined || Number.isNaN(val)) return "—";
  const sign = val < 0 ? "-" : "";
  return `${sign}S$${Math.abs(val).toLocaleString("en-SG", { maximumFractionDigits: 0 })}`;
}

function fmtMoneySigned(val) {
  if (val === null || val === undefined) return "—";
  const sign = val > 0 ? "+" : val < 0 ? "-" : "";
  return `${sign}S$${Math.abs(val).toLocaleString("en-SG", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

function pad2(n) {
  return String(n).padStart(2, "0");
}

function formatSourceLabel(src) {
  if (!src) return "Unknown";
  const key = String(src).toLowerCase();
  const labels = {
    singapore_pools: "SG Pools",
    sg_pools: "SG Pools",
    archive: "Archive",
    archive_seed: "Archive",
    github_archive: "Archive",
    csv: "CSV Import",
    csv_import: "CSV Import",
    csv_upload: "CSV Import",
    manual: "Manual",
    synthetic: "Synthetic",
  };
  if (labels[key]) return labels[key];
  return String(src)
    .replace(/[_-]+/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

function renderBalls(nums, highlightAbove31 = false) {
  return `<div class="balls-row">${nums
    .map((n) => `<span class="ball${highlightAbove31 && n > 31 ? " ball-high" : ""}">${pad2(n)}</span>`)
    .join("")}</div>`;
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

/* ---------- Static PWA Mode Helpers ---------- */
function applyStaticModeUI(exportedAt) {
  const syncSg = document.getElementById("btn-sync-sg");
  const syncFull = document.getElementById("btn-sync-full");
  const uploadLbl = document.getElementById("csv-upload-label");
  const exportBtn = document.getElementById("btn-export-csv");
  const pipeTitle = document.getElementById("data-pipeline-title");
  const pipeDesc = document.getElementById("data-pipeline-desc");
  const btForm = document.getElementById("backtest-form");
  const modeChip = document.getElementById("app-mode-chip");

  if (syncSg) syncSg.classList.add("hidden");
  if (syncFull) syncFull.classList.add("hidden");
  if (uploadLbl) uploadLbl.classList.add("hidden");
  if (exportBtn) exportBtn.setAttribute("href", "./data/sg_toto_649_history.csv");

  if (modeChip) {
    modeChip.classList.add("is-static");
    modeChip.innerHTML =
      `<span class="material-symbols-rounded chip-icon" aria-hidden="true">cloud_done</span>` +
      `<span>Offline PWA</span>`;
  }

  const stamp = exportedAt ? new Date(exportedAt).toLocaleString() : "latest export";
  if (pipeTitle) pipeTitle.textContent = "Published Snapshot (Offline-Ready PWA)";
  if (pipeDesc) {
    pipeDesc.textContent =
      `Snapshot exported ${stamp}. Ticket Generator runs 100% locally on your device. ` +
      `To refresh draws & models, run "toto-ml build-static && git push" on your computer.`;
  }
  if (btForm) btForm.classList.add("hidden");
  syncFabVisibility();
}

function registerServiceWorker() {
  if (!state.staticMode || !("serviceWorker" in navigator)) return;
  navigator.serviceWorker.register("./sw.js").catch(() => {});
}

/* ---------- Client-Side Ticket Generator Math (Matches Python 1:1) ---------- */
function normalizeBallProbs(rawScores, targetSum = 6.0) {
  let p = rawScores.map((v) => (Number.isFinite(v) ? Math.max(v, 1e-6) : targetSum / 49.0));
  const total = p.reduce((a, b) => a + b, 0);
  if (total <= 0) return Array(49).fill(targetSum / 49.0);
  p = p.map((v) => v * (targetSum / total));

  for (let iter = 0; iter < 12; iter++) {
    const clipped = p.map((v) => Math.min(0.99, Math.max(1e-4, v)));
    const diff = targetSum - clipped.reduce((a, b) => a + b, 0);
    if (Math.abs(diff) < 1e-9) {
      p = clipped;
      break;
    }
    const freeIdx = [];
    let freeSum = 0;
    for (let i = 0; i < 49; i++) {
      if (clipped[i] > 1e-4 + 1e-9 && clipped[i] < 0.99 - 1e-9) {
        freeIdx.push(i);
        freeSum += clipped[i];
      }
    }
    if (!freeIdx.length || freeSum <= 0) {
      p = clipped;
      break;
    }
    for (const i of freeIdx) {
      clipped[i] += diff * (clipped[i] / freeSum);
    }
    p = clipped;
  }
  return p.map((v) => Math.min(0.99, Math.max(1e-4, v)));
}

function isArithmeticSequence(nums) {
  const diff = nums[1] - nums[0];
  for (let i = 2; i < nums.length; i++) {
    if (nums[i] - nums[i - 1] !== diff) return false;
  }
  return true;
}

function scoreTicketUniquenessClient(nums, apWeights) {
  const sorted = [...nums].sort((a, b) => a - b);
  const rawAp = sorted.reduce((acc, n) => acc + apWeights[n - 1], 0) / sorted.length;
  const apComp = Math.min(1, Math.max(0, (rawAp - 0.65) / (1.42 - 0.65))) * 70.0;

  let bonus = 0.0;
  const above31 = sorted.filter((n) => n > 31).length;
  if (above31 >= 3) bonus += 12.0;
  else if (above31 >= 2) bonus += 7.0;

  let consecPairs = 0;
  for (let i = 0; i < sorted.length - 1; i++) {
    if (sorted[i + 1] - sorted[i] === 1) consecPairs++;
  }
  if (consecPairs <= 1) bonus += 8.0;
  if (!isArithmeticSequence(sorted)) bonus += 5.0;
  if (sorted[sorted.length - 1] - sorted[0] >= 25) bonus += 5.0;

  return Math.round(Math.min(100, Math.max(0, apComp + bonus)) * 10) / 10;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function countOverlap(arrA, setB) {
  let c = 0;
  for (const x of arrA) {
    if (setB.has(x)) c++;
  }
  return c;
}

function formatTicketRecordsClient(chosenSorted, ballProbs, apWeights) {
  const sets = chosenSorted.map((nums) => new Set(nums));
  return chosenSorted.map((nums, idx) => {
    let maxOv = 0;
    for (let j = 0; j < sets.length; j++) {
      if (j === idx) continue;
      const ov = countOverlap(nums, sets[j]);
      if (ov > maxOv) maxOv = ov;
    }
    const meanProb = nums.reduce((acc, n) => acc + ballProbs[n - 1], 0) / nums.length;
    return {
      ticket_index: idx + 1,
      numbers: nums,
      sum: nums.reduce((a, b) => a + b, 0),
      odd_count: nums.filter((n) => n % 2 === 1).length,
      high_count: nums.filter((n) => n >= 25).length,
      above_31_count: nums.filter((n) => n > 31).length,
      mean_ball_prob: Math.round(meanProb * 10000) / 10000,
      uniqueness_score: scoreTicketUniquenessClient(nums, apWeights),
      max_overlap_with_set: maxOv,
    };
  });
}

function weightedSample6(weights, rand) {
  const availBalls = Array.from({ length: 49 }, (_, i) => i + 1);
  const availW = [...weights];
  const pick = [];
  for (let k = 0; k < 6; k++) {
    let total = 0;
    for (let i = 0; i < availW.length; i++) total += availW[i];
    let r = rand() * total;
    let chosenIdx = availW.length - 1;
    for (let i = 0; i < availW.length; i++) {
      r -= availW[i];
      if (r <= 0) {
        chosenIdx = i;
        break;
      }
    }
    pick.push(availBalls[chosenIdx]);
    availBalls.splice(chosenIdx, 1);
    availW.splice(chosenIdx, 1);
  }
  return pick.sort((a, b) => a - b);
}

function sampleDiversifiedTicketsClient(ballProbs, nTickets, temperature, maxOverlap, seed, apWeights) {
  const n = Math.min(50, Math.max(1, Math.round(nTickets)));
  const temp = Math.min(3.0, Math.max(0.15, temperature));
  const overlapCap = Math.min(5, Math.max(0, Math.round(maxOverlap)));

  const logits = ballProbs.map((v) => Math.log(Math.max(v, 1e-6)) / temp);
  const maxL = Math.max(...logits);
  const expW = logits.map((v) => Math.exp(v - maxL));
  const sumW = expW.reduce((a, b) => a + b, 0);
  const weights = expW.map((v) => v / sumW);

  const rand = seed !== null && seed !== undefined && !Number.isNaN(seed) ? mulberry32(seed) : Math.random;
  const chosenSets = [];
  const chosenSorted = [];
  const seenKeys = new Set();
  let currentCap = overlapCap;

  while (chosenSorted.length < n) {
    let accepted = false;
    for (let attempt = 0; attempt < 250 && chosenSorted.length < n; attempt++) {
      const pick = weightedSample6(weights, rand);
      const key = pick.join(",");
      if (seenKeys.has(key)) continue;
      if (chosenSets.some((prev) => countOverlap(pick, prev) > currentCap)) continue;
      seenKeys.add(key);
      chosenSets.push(new Set(pick));
      chosenSorted.push(pick);
      accepted = true;
    }
    if (!accepted && chosenSorted.length < n) {
      if (currentCap < 5) {
        currentCap++;
      } else {
        const pick = weightedSample6(weights, rand);
        const key = pick.join(",");
        if (!seenKeys.has(key)) {
          seenKeys.add(key);
          chosenSets.push(new Set(pick));
          chosenSorted.push(pick);
        }
      }
    }
  }
  return formatTicketRecordsClient(chosenSorted, ballProbs, apWeights);
}

class MaxHeap {
  constructor() {
    this.items = [];
  }
  push(node) {
    this.items.push(node);
    this._siftUp(this.items.length - 1);
  }
  pop() {
    if (!this.items.length) return null;
    const top = this.items[0];
    const last = this.items.pop();
    if (this.items.length) {
      this.items[0] = last;
      this._siftDown(0);
    }
    return top;
  }
  _higher(a, b) {
    return a.ub > b.ub || (a.ub === b.ub && a.tie < b.tie);
  }
  _siftUp(i) {
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (this._higher(this.items[i], this.items[p])) {
        [this.items[i], this.items[p]] = [this.items[p], this.items[i]];
        i = p;
      } else break;
    }
  }
  _siftDown(i) {
    const n = this.items.length;
    while (true) {
      let best = i;
      const l = 2 * i + 1;
      const r = 2 * i + 2;
      if (l < n && this._higher(this.items[l], this.items[best])) best = l;
      if (r < n && this._higher(this.items[r], this.items[best])) best = r;
      if (best !== i) {
        [this.items[i], this.items[best]] = [this.items[best], this.items[i]];
        i = best;
      } else break;
    }
  }
}

function findBestValidCombinationClient(order, logScores, prefixSums, chosenSets, seenKeys, overlapCap) {
  const n = order.length;
  const heap = new MaxHeap();
  heap.push({ ub: prefixSums[6] - prefixSums[0], tie: 0, score: 0, nextIdx: 0, idxs: [] });
  let counter = 1;
  let expansions = 0;

  while (heap.items.length && expansions < 30000) {
    const node = heap.pop();
    expansions++;
    const k = node.idxs.length;
    if (k === 6) {
      const pick = node.idxs.map((i) => order[i]).sort((a, b) => a - b);
      const key = pick.join(",");
      if (seenKeys.has(key)) continue;
      if (chosenSets.some((prev) => countOverlap(pick, prev) > overlapCap)) continue;
      return pick;
    }
    const rem = 6 - k;
    if (node.nextIdx + rem > n) continue;

    // Branch 1: Include order[node.nextIdx]
    const nextBalls = node.idxs.map((i) => order[i]);
    nextBalls.push(order[node.nextIdx]);
    if (!chosenSets.some((prev) => countOverlap(nextBalls, prev) > overlapCap)) {
      const newScore = node.score + logScores[node.nextIdx];
      const remAfter = rem - 1;
      if (remAfter === 0) {
        heap.push({
          ub: newScore,
          tie: counter++,
          score: newScore,
          nextIdx: node.nextIdx + 1,
          idxs: [...node.idxs, node.nextIdx],
        });
      } else if (node.nextIdx + 1 + remAfter <= n) {
        const ubInc = newScore + (prefixSums[node.nextIdx + 1 + remAfter] - prefixSums[node.nextIdx + 1]);
        heap.push({
          ub: ubInc,
          tie: counter++,
          score: newScore,
          nextIdx: node.nextIdx + 1,
          idxs: [...node.idxs, node.nextIdx],
        });
      }
    }

    // Branch 2: Exclude order[node.nextIdx]
    if (node.nextIdx + 1 + rem <= n) {
      const ubExc = node.score + (prefixSums[node.nextIdx + 1 + rem] - prefixSums[node.nextIdx + 1]);
      heap.push({
        ub: ubExc,
        tie: counter++,
        score: node.score,
        nextIdx: node.nextIdx + 1,
        idxs: node.idxs,
      });
    }
  }
  return null;
}

function generateDeterministicTopTicketsClient(ballProbs, nTickets, maxOverlap, apWeights) {
  const n = Math.min(50, Math.max(1, Math.round(nTickets)));
  const overlapCap = Math.min(5, Math.max(0, Math.round(maxOverlap)));
  const order = Array.from({ length: 49 }, (_, i) => i + 1).sort(
    (a, b) => ballProbs[b - 1] - ballProbs[a - 1] || a - b
  );
  const logScores = order.map((b) => Math.log(Math.max(ballProbs[b - 1], 1e-6)));
  const prefixSums = [0.0];
  for (const s of logScores) prefixSums.push(prefixSums[prefixSums.length - 1] + s);

  const chosenSets = [];
  const chosenSorted = [];
  const seenKeys = new Set();
  let currentCap = overlapCap;

  while (chosenSorted.length < n) {
    const cand = findBestValidCombinationClient(order, logScores, prefixSums, chosenSets, seenKeys, currentCap);
    if (cand) {
      seenKeys.add(cand.join(","));
      chosenSets.push(new Set(cand));
      chosenSorted.push(cand);
    } else if (currentCap < 5) {
      currentCap++;
    } else {
      break;
    }
  }
  return formatTicketRecordsClient(chosenSorted, ballProbs, apWeights);
}

async function predictClientSide(payload) {
  if (!state.predictions) {
    state.predictions = await apiJson("./data/predictions.json");
  }
  const pred = state.predictions;
  const activeIds = Object.keys(payload.weights).filter((k) => payload.weights[k] > 0);
  const modelId = activeIds[0];
  const baseProbs = pred.model_probabilities[modelId];
  if (!baseProbs) {
    throw new Error(`Model '${modelId}' not found in exported snapshot.`);
  }
  const apWeights = pred.anti_popularity_weights;
  const apStrength = Math.min(1.0, Math.max(0.0, payload.anti_popularity_strength || 0));
  const scaled = baseProbs.map((p, i) => (apStrength > 0 ? p * Math.pow(apWeights[i], apStrength) : p));
  const blended = normalizeBallProbs(scaled, 6.0);

  const tickets =
    payload.sampling_mode === "deterministic_top"
      ? generateDeterministicTopTicketsClient(blended, payload.n_tickets, payload.max_overlap, apWeights)
      : sampleDiversifiedTicketsClient(
          blended,
          payload.n_tickets,
          payload.temperature,
          payload.max_overlap,
          payload.seed,
          apWeights
        );

  const ballProbabilities = blended.map((p, i) => ({
    number: i + 1,
    probability: Math.round(p * 100000) / 100000,
    pct: Math.round(p * 10000) / 100,
    lift_vs_uniform: Math.round((p / (6.0 / 49.0)) * 1000) / 1000,
  }));

  return {
    latest_draw_number: pred.latest_draw_number,
    latest_draw_date: pred.latest_draw_date,
    next_draw_number: pred.next_draw_number,
    sampling_mode: payload.sampling_mode,
    active_weights: payload.weights,
    anti_popularity_strength: apStrength,
    tickets,
    ball_probabilities: ballProbabilities,
  };
}

/* ---------- Adaptive Navigation & FAB Coordination ---------- */
function syncFabVisibility() {
  const mobileFab = document.getElementById("fab-generate");
  const railFab = document.getElementById("rail-fab-generate");
  // Strictly one primary CTA per view: in live mode Data & Backtest each have their own Filled Button.
  const fabVisible = state.staticMode || state.activeTab === "generator";

  if (mobileFab) mobileFab.classList.toggle("hidden", !fabVisible);
  if (railFab) railFab.classList.toggle("hidden", !fabVisible);
  document.body.classList.toggle("has-fab", fabVisible);
}

function handleFabAction() {
  if (state.activeTab !== "generator") {
    const hadPrediction = Boolean(state.lastPrediction);
    switchTab("generator");
    if (hadPrediction && state.summary?.total_draws >= 35) {
      generateTickets();
    }
    return;
  }
  generateTickets();
}

function switchTab(tabId) {
  state.activeTab = tabId;

  document.querySelectorAll("[data-tab]").forEach((btn) => {
    const active = btn.dataset.tab === tabId;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
    if (active) {
      btn.setAttribute("aria-current", "page");
    } else {
      btn.removeAttribute("aria-current");
    }
    const icon = btn.querySelector(".material-symbols-rounded");
    if (icon) icon.classList.toggle("is-filled", active);
  });

  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `panel-${tabId}`);
  });

  syncFabVisibility();

  if (tabId === "backtest" && !state.backtest) {
    loadBacktest();
  } else if (tabId === "backtest" && state.backtest) {
    setTimeout(() => renderBacktestCharts(state.backtest), 40);
  }

  if (tabId === "generator" && !state.lastPrediction && state.summary?.total_draws >= 35) {
    generateTickets();
  } else if (tabId === "generator" && state.lastPrediction) {
    setTimeout(() => renderNextProbsChart(state.lastPrediction), 40);
  }
}

/* ---------- Overview & Sync ---------- */
async function loadSummary() {
  setLoading(true);
  try {
    let data;
    if (state.staticMode) {
      data = await apiJson("./data/summary.json");
    } else {
      try {
        data = await apiJson("/api/summary");
      } catch (_liveErr) {
        data = await apiJson("./data/summary.json");
        state.staticMode = true;
      }
    }
    hideErrorBanner();
    state.summary = data.summary;
    state.models = data.models || [];
    state.exportedAt = data.exported_at || null;
    if (state.staticMode) {
      applyStaticModeUI(state.exportedAt);
      registerServiceWorker();
    } else {
      syncFabVisibility();
    }
    renderOverview(data.summary);
    initGeneratorControls(state.models);
    loadBacktest({ silent: true });
    if (state.summary?.total_draws >= 35) {
      generateTickets({ silent: true });
    }
  } catch (err) {
    const msg = `Failed to load summary: ${err.message}`;
    showErrorBanner(msg, loadSummary);
    showToast(msg, true);
    const tbody = document.getElementById("recent-draws-body");
    if (tbody) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">${renderEmptyState({
        icon: "cloud_off",
        title: "Unable to load draw history",
        body: "Check your connection or retry fetching the latest TOTO 6/49 archive.",
        ctaId: "btn-empty-retry-summary",
        ctaLabel: "Retry",
      })}</td></tr>`;
      const retry = document.getElementById("btn-empty-retry-summary");
      if (retry) retry.addEventListener("click", loadSummary);
    }
  } finally {
    setLoading(false);
  }
}

function renderOverview(s) {
  document.getElementById("kpi-total-draws").textContent = (s.total_draws || 0).toLocaleString();
  document.getElementById("kpi-date-range").textContent = s.first_draw_date
    ? `#${s.first_draw_number}\u2013#${s.latest_draw_number} (${s.first_draw_date})`
    : "No draws synced yet";

  document.getElementById("kpi-prize-draws").textContent = (s.draws_with_prizes || 0).toLocaleString();
  document.getElementById("kpi-latest-draw").textContent = s.latest_draw_number ? `#${s.latest_draw_number}` : "—";
  document.getElementById("kpi-latest-date").textContent = s.latest_draw_date || "—";

  const latest = s.recent_draws && s.recent_draws[0];
  document.getElementById("kpi-latest-pool").textContent = latest ? fmtMoney(latest.group1_pool) : "—";
  document.getElementById("kpi-sync-status").textContent = s.last_sync
    ? `Last sync: ${formatSourceLabel(s.last_sync.source)}\u00a0\u00b7\u00a0${s.last_sync.status}`
    : "Not synced yet";

  const tbody = document.getElementById("recent-draws-body");
  if (!s.recent_draws || !s.recent_draws.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">${renderEmptyState({
      icon: "database",
      title: "No draws synced yet",
      body: state.staticMode
        ? "This static snapshot contains no draw rows."
        : "Sync the 6/49 archive and latest Singapore Pools draws to start exploring.",
      ctaId: state.staticMode ? "" : "btn-empty-sync-full",
      ctaLabel: state.staticMode ? "" : "Full Archive + SG Sync",
    })}</td></tr>`;
    const cta = document.getElementById("btn-empty-sync-full");
    if (cta) cta.addEventListener("click", () => triggerSync(true));
    return;
  }

  tbody.innerHTML = s.recent_draws
    .map(
      (d, idx) => `
      <tr class="draw-row" tabindex="0" data-draw-idx="${idx}" aria-label="Inspect Draw #${d.draw_number}">
        <td class="mono"><strong>#${d.draw_number}</strong></td>
        <td class="mono">${escapeHtml(d.draw_date)}</td>
        <td>${renderBalls(d.winning_numbers)}</td>
        <td class="center"><span class="ball ball-add">${pad2(d.additional_number)}</span></td>
        <td class="num">${escapeHtml(fmtMoney(d.group1_pool))}</td>
        <td class="col-source"><span class="status-badge badge-neutral">${escapeHtml(formatSourceLabel(d.source))}</span></td>
      </tr>`
    )
    .join("");

  tbody.querySelectorAll(".draw-row").forEach((row) => {
    const open = () => {
      const idx = Number(row.dataset.drawIdx);
      openDrawDetailSheet(s.recent_draws[idx]);
    };
    row.addEventListener("click", open);
    row.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        open();
      }
    });
  });
}

async function triggerSync(includeArchive) {
  if (state.staticMode) return;
  const btn = document.getElementById(includeArchive ? "btn-sync-full" : "btn-sync-sg");
  const orig = includeArchive ? "Full Archive + SG Sync" : "Sync Latest SG Pools";
  btn.disabled = true;
  setButtonLabel(btn, "Syncing…");
  setLoading(true);
  try {
    const res = await apiJson("/api/sync", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ include_archive_seed: includeArchive, max_sg_pools_draws: 315 }),
    });
    hideErrorBanner();
    state.summary = res.summary;
    renderOverview(res.summary);
    const sg = res.singapore_pools;
    showToast(
      `Synced ${res.summary.total_draws} draws (${sg ? sg.draws_upserted : 0} live SG Pools updates).`
    );
  } catch (err) {
    const msg = `Sync failed: ${err.message}`;
    showErrorBanner(msg, () => triggerSync(includeArchive));
    showToast(msg, true);
  } finally {
    btn.disabled = false;
    setButtonLabel(btn, orig);
    setLoading(false);
  }
}

async function handleCsvUpload(ev) {
  if (state.staticMode) return;
  const file = ev.target.files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  setLoading(true);
  try {
    const res = await apiJson("/api/import-csv", { method: "POST", body: form });
    hideErrorBanner();
    state.summary = res.summary;
    renderOverview(res.summary);
    showToast(`Imported ${res.draws_upserted} draws (${res.prizes_upserted} prize rows) from ${file.name}.`);
  } catch (err) {
    const msg = `CSV import failed: ${err.message}`;
    showErrorBanner(msg);
    showToast(msg, true);
  } finally {
    ev.target.value = "";
    setLoading(false);
  }
}

/* ---------- Walk-Forward Backtest ---------- */
async function loadBacktest({ silent = false } = {}) {
  if (!silent) setLoading(true);
  try {
    const url = state.staticMode ? "./data/backtest.json" : "/api/backtest";
    const data = await apiJson(url);
    if (!silent) hideErrorBanner();
    if (data.cached && data.result) {
      state.backtest = data.result;
      renderBacktest(data.result);
    } else {
      document.getElementById("backtest-leaderboard-body").innerHTML =
        `<tr><td colspan="11" class="empty-cell">${renderEmptyState({
          icon: "monitoring",
          title: "No cached backtest yet",
          body: "Run a leak-free expanding-window walk-forward backtest across all 8 models to compare calibration and payout ROI.",
          ctaId: state.staticMode ? "" : "btn-empty-run-bt",
          ctaLabel: state.staticMode ? "" : "Run Backtest",
        })}</td></tr>`;
      const cta = document.getElementById("btn-empty-run-bt");
      if (cta) {
        cta.addEventListener("click", () => {
          document.getElementById("btn-run-backtest")?.click();
        });
      }
    }
  } catch (err) {
    const tbody = document.getElementById("backtest-leaderboard-body");
    if (tbody) {
      tbody.innerHTML =
        `<tr><td colspan="11" class="empty-cell">${renderEmptyState({
          icon: "cloud_off",
          title: "Unable to load backtest",
          body: "Check your connection or retry loading walk-forward benchmark results.",
          ctaId: "btn-empty-retry-bt",
          ctaLabel: "Retry",
        })}</td></tr>`;
      document.getElementById("btn-empty-retry-bt")?.addEventListener("click", () => loadBacktest());
    }
    if (!silent) {
      const msg = `Failed to load backtest: ${err.message}`;
      showErrorBanner(msg, () => loadBacktest());
      showToast(msg, true);
    }
  } finally {
    if (!silent) setLoading(false);
  }
}

async function runBacktest(ev) {
  ev.preventDefault();
  if (state.staticMode) return;
  const btn = document.getElementById("btn-run-backtest");
  btn.disabled = true;
  setButtonLabel(btn, "Running Backtest…");
  setLoading(true);
  try {
    const payload = {
      eval_draws: Number(document.getElementById("bt-eval-draws").value),
      retrain_stride: Number(document.getElementById("bt-stride").value),
      tickets_per_draw: Number(document.getElementById("bt-tickets").value),
      temperature: Number(document.getElementById("bt-temp").value),
      max_overlap: Number(document.getElementById("bt-overlap").value),
    };
    const data = await apiJson("/api/backtest/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    hideErrorBanner();
    state.backtest = data.result;
    renderBacktest(data.result);
    showToast(`Backtest completed in ${data.result.total_runtime_sec}s across ${data.result.config.eval_draws} draws.`);
  } catch (err) {
    const msg = `Backtest failed: ${err.message}`;
    showErrorBanner(msg);
    showToast(msg, true);
  } finally {
    btn.disabled = false;
    setButtonLabel(btn, "Run Walk-Forward Backtest");
    setLoading(false);
  }
}

function renderBacktest(bt) {
  const cfg = bt.config;
  const th = bt.theoretical_benchmarks;
  document.getElementById("bt-meta-line").textContent =
    `Evaluated ${cfg.eval_draws} draws (#${cfg.first_eval_draw} ${cfg.first_eval_date} → #${cfg.last_eval_draw} ${cfg.last_eval_date}) · ` +
    `${cfg.draws_with_real_payouts}/${cfg.eval_draws} draws using live SG Pools prize tables · ${cfg.tickets_per_draw} tickets/draw · stride ${cfg.retrain_stride} · ${bt.total_runtime_sec}s.`;
  document.getElementById("bt-theory-line").textContent =
    `Theoretical Uniform Random benchmarks: Log-Loss ${th.uniform_log_loss.toFixed(5)} · Brier ${th.uniform_brier.toFixed(5)} · Expected Matches ${th.expected_matches_per_ticket.toFixed(4)} · 3+ Hit Rate ${th.expected_3plus_rate_pct}%.`;

  document.getElementById("backtest-leaderboard-body").innerHTML = bt.leaderboard
    .map((row) => {
      const isBase = row.model_id === "uniform_random";
      const edgeBadge = isBase
        ? `<span class="status-badge badge-primary">Baseline</span>`
        : row.beats_random_statistically
        ? `<span class="status-badge badge-pass">Yes (p&lt;0.05)</span>`
        : `<span class="status-badge badge-neutral">No Edge</span>`;
      const netCls = row.net_profit_sgd >= 0 ? "pos-val" : "neg-val";
      return `
        <tr class="${isBase ? "row-highlight" : ""}">
          <td><strong>${escapeHtml(row.display_name)}</strong></td>
          <td><span class="status-badge badge-neutral">${escapeHtml(row.family)}</span></td>
          <td class="num">${row.log_loss.toFixed(5)}</td>
          <td class="num">${row.brier_score.toFixed(5)}</td>
          <td class="num">${row.mean_matches_per_ticket.toFixed(4)}</td>
          <td class="num">${row.hit_3plus_rate_pct.toFixed(2)}%</td>
          <td class="num">${row.avg_uniqueness_score.toFixed(1)}</td>
          <td class="num ${netCls}">${escapeHtml(fmtMoneySigned(row.net_profit_sgd))}</td>
          <td class="num ${netCls}">${row.roi_pct > 0 ? "+" : ""}${row.roi_pct.toFixed(1)}%</td>
          <td class="num">${row.log_loss_vs_random_p.toFixed(4)}</td>
          <td>${edgeBadge}</td>
        </tr>`;
    })
    .join("");

  document.getElementById("backtest-tiers-body").innerHTML = bt.leaderboard
    .map((row) => {
      const ths = row.tier_hits_avg;
      return `
        <tr>
          <td><strong>${escapeHtml(row.display_name)}</strong></td>
          <td class="num">${ths.G1}</td>
          <td class="num">${ths.G2}</td>
          <td class="num">${ths.G3}</td>
          <td class="num">${ths.G4}</td>
          <td class="num">${ths.G5}</td>
          <td class="num">${ths.G6}</td>
          <td class="num">${ths.G7}</td>
          <td class="num">${row.runtime_sec.toFixed(2)}s</td>
        </tr>`;
    })
    .join("");

  renderBacktestCharts(bt);
}

function renderBacktestSvgFallback(bt, palette, seriesStyles) {
  const eqHost = document.getElementById("chart-equity-curves");
  const calHost = document.getElementById("chart-calibration");
  const gridColor = cssVar("--md-sys-color-outline-variant");
  const onSurfaceVariant = cssVar("--md-sys-color-on-surface-variant");
  const onSurface = cssVar("--md-sys-color-on-surface");
  const primary = cssVar("--md-sys-color-primary");
  const error = cssVar("--md-sys-color-error");
  const styles = seriesStyles || buildEquitySeriesStyles(bt.leaderboard, palette);

  if (eqHost) {
    const W = Math.max(300, Math.min(680, getChartHostWidth("chart-equity-curves", 600)));
    const isNarrow = W < 440;
    const H = isNarrow ? 250 : 280;
    const allVals = [0];
    bt.leaderboard.forEach((row) => {
      (bt.equity_curves[row.model_id] || []).forEach((v) => allVals.push(v));
    });
    const minY = Math.min(...allVals);
    const maxY = Math.max(...allVals);
    const spanY = Math.max(10, maxY - minY);
    const yLo = minY - spanY * 0.08;
    const yHi = maxY + spanY * 0.08;
    const maxTickStr = fmtMoney(Math.round(Math.abs(yLo) > Math.abs(yHi) ? yLo : yHi));
    const estTickW = Math.max(38, maxTickStr.length * 6.5);
    const padL = Math.max(isNarrow ? 70 : 78, Math.ceil(28 + estTickW + 10));
    const padR = 16;
    const padT = 16;
    const padB = 46;
    const innerW = W - padL - padR;
    const innerH = H - padT - padB;
    const nPts = Math.max(2, (bt.draw_dates || []).length);
    const xScale = (i) => padL + (i / (nPts - 1)) * innerW;
    const yScale = (v) => padT + innerH - ((v - yLo) / (yHi - yLo)) * innerH;

    const yTicks = [yLo, (yLo + yHi) / 2, yHi];
    const gridSvg = yTicks
      .map((t) => {
        const y = yScale(t).toFixed(1);
        return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${gridColor}" stroke-width="1" />
          <text x="${padL - 8}" y="${(Number(y) + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="${onSurfaceVariant}">${escapeHtml(fmtMoney(Math.round(t)))}</text>`;
      })
      .join("");

    const zeroSvg =
      yLo < 0 && yHi > 0
        ? `<line x1="${padL}" y1="${yScale(0).toFixed(1)}" x2="${W - padR}" y2="${yScale(0).toFixed(1)}" stroke="${onSurfaceVariant}" stroke-width="1" stroke-dasharray="3 3" />`
        : "";

    const linesSvg = bt.leaderboard
      .map((row, i) => {
        const ys = bt.equity_curves[row.model_id] || [];
        const pts = ys.map((v, idx) => `${xScale(idx).toFixed(1)},${yScale(v).toFixed(1)}`).join(" ");
        const st = styles[i];
        const dashAttr = st.svgDash ? ` stroke-dasharray="${st.svgDash}"` : "";
        return `<polyline fill="none" stroke="${st.color}" stroke-width="${st.svgWidth}"${dashAttr} points="${pts}"><title>${escapeHtml(row.display_name)}</title></polyline>`;
      })
      .join("");

    const dates = bt.draw_dates || [];
    const midDate =
      !isNarrow && dates.length >= 3
        ? `<text x="${(padL + innerW / 2).toFixed(1)}" y="${H - 24}" text-anchor="middle" font-size="11" fill="${onSurfaceVariant}">${escapeHtml(dates[Math.floor((dates.length - 1) / 2)])}</text>`
        : "";
    const dateLabels = dates.length
      ? `<text x="${padL}" y="${H - 24}" text-anchor="start" font-size="11" fill="${onSurfaceVariant}">${escapeHtml(dates[0])}</text>
         ${midDate}
         <text x="${W - padR}" y="${H - 24}" text-anchor="end" font-size="11" fill="${onSurfaceVariant}">${escapeHtml(dates[dates.length - 1])}</text>`
      : "";
    const yAxisTitle = isNarrow ? "Net P&amp;L (S$)" : "Cumulative Net P&amp;L (S$)";

    const legendHtml = bt.leaderboard
      .map((row, i) => {
        const st = styles[i];
        return renderLegendLineItem(st.color, row.display_name, {
          width: st.svgWidth,
          dashSvg: st.svgDash,
        });
      })
      .join("");

    eqHost.innerHTML = `
      <svg class="m3-svg-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Cumulative Net P&amp;L curves across evaluated draws">
        <text transform="translate(14 ${(padT + innerH / 2).toFixed(1)}) rotate(-90)" text-anchor="middle" font-size="11" fill="${onSurfaceVariant}">${yAxisTitle}</text>
        ${gridSvg}
        ${zeroSvg}
        ${linesSvg}
        ${dateLabels}
        <text x="${(padL + innerW / 2).toFixed(1)}" y="${H - 6}" text-anchor="middle" font-size="11" fill="${onSurfaceVariant}">Draw Date</text>
      </svg>
      <div class="m3-svg-legend">${legendHtml}</div>`;
  }

  if (calHost) {
    const sorted = [...bt.leaderboard].sort((a, b) => b.log_loss - a.log_loss);
    const theoryLL = bt.theoretical_benchmarks.uniform_log_loss;
    const minLL = Math.max(0.35, Math.min(theoryLL, ...sorted.map((r) => r.log_loss)) - 0.002);
    const maxLL = Math.max(theoryLL, ...sorted.map((r) => r.log_loss)) + 0.002;
    const W = Math.max(300, Math.min(680, getChartHostWidth("chart-calibration", 600)));
    const isNarrow = W < 480;
    const isTiny = W < 360;
    const labels = sorted.map((r) => (isNarrow ? getModelShortLabel(r) : r.display_name));
    const maxLabelChars = Math.max(...labels.map((s) => s.length));
    const padL = isNarrow
      ? Math.min(118, Math.max(96, Math.ceil(maxLabelChars * 5.8 + 12)))
      : Math.min(192, Math.max(168, Math.ceil(maxLabelChars * 5.8 + 14)));
    const padR = 58;
    const padT = 24;
    const padB = 42;
    const rowH = isNarrow ? 28 : 30;
    const H = padT + padB + sorted.length * rowH;
    const innerW = W - padL - padR;
    const xScale = (v) => padL + ((v - minLL) / Math.max(1e-6, maxLL - minLL)) * innerW;

    const barsSvg = sorted
      .map((row, idx) => {
        const y = padT + idx * rowH + Math.floor((rowH - 18) / 2);
        const barW = Math.max(4, xScale(row.log_loss) - padL);
        const isBase = row.model_id === "uniform_random";
        const color = isBase ? onSurfaceVariant : primary;
        const valX = Math.min(W - 48, padL + barW + 6).toFixed(1);
        return `
          <text x="${padL - 8}" y="${y + 13}" text-anchor="end" font-size="11" fill="${onSurface}">${escapeHtml(labels[idx])}</text>
          <rect x="${padL}" y="${y}" width="${barW.toFixed(1)}" height="18" rx="3" fill="${color}"><title>${escapeHtml(row.display_name)}: ${row.log_loss.toFixed(5)}</title></rect>
          <text x="${valX}" y="${y + 13}" text-anchor="start" font-size="11" fill="${onSurfaceVariant}">${row.log_loss.toFixed(5)}</text>`;
      })
      .join("");

    const refXNum = xScale(theoryLL);
    const refX = refXNum.toFixed(1);
    const uniformTextW = 96;
    let uniformAnchor = "middle";
    let uniformTextX = refXNum;
    if (refXNum - uniformTextW / 2 < padL) {
      uniformAnchor = "start";
      uniformTextX = Math.max(8, padL);
    } else if (refXNum + uniformTextW / 2 > W - padR) {
      uniformAnchor = "end";
      uniformTextX = Math.min(W - 8, W - padR);
    }

    const xTicks = [minLL, (minLL + maxLL) / 2, maxLL];
    const xTicksSvg = xTicks
      .map((t, idx) => {
        const anchor = idx === 0 ? "start" : idx === xTicks.length - 1 ? "end" : "middle";
        return `<text x="${xScale(t).toFixed(1)}" y="${H - padB + 15}" text-anchor="${anchor}" font-size="11" fill="${onSurfaceVariant}">${t.toFixed(3)}</text>`;
      })
      .join("");

    const xTitle = isTiny ? "Log-Loss (lower = better)" : "Binary Log-Loss (lower = better)";
    const titlePad = isTiny ? 72 : 95;
    const titleX = Math.min(W - titlePad, Math.max(titlePad, padL + innerW / 2)).toFixed(1);

    calHost.innerHTML = `
      <svg class="m3-svg-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Binary Log-Loss calibration comparison">
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="${gridColor}" stroke-width="1" />
        <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="${gridColor}" stroke-width="1" />
        ${barsSvg}
        <line x1="${refX}" y1="${padT - 6}" x2="${refX}" y2="${H - padB + 2}" stroke="${error}" stroke-width="2" stroke-dasharray="5 4" />
        <text x="${uniformTextX.toFixed(1)}" y="13" text-anchor="${uniformAnchor}" font-size="11" font-weight="500" fill="${error}">Uniform ${theoryLL.toFixed(5)}</text>
        ${xTicksSvg}
        <text x="${titleX}" y="${H - 6}" text-anchor="middle" font-size="11" fill="${onSurfaceVariant}">${xTitle}</text>
      </svg>`;
  }
}

function renderBacktestCharts(bt) {
  const palette = getChartPalette();
  const seriesStyles = buildEquitySeriesStyles(bt.leaderboard, palette);

  if (typeof Plotly === "undefined") {
    renderBacktestSvgFallback(bt, palette, seriesStyles);
    return;
  }

  const base = getPlotLayoutBase();

  const eqW = getChartHostWidth("chart-equity-curves", 526);
  const eqNarrow = eqW < 440;
  const eqLegendHtml = bt.leaderboard
    .map((row, i) => {
      const st = seriesStyles[i];
      return renderLegendLineItem(st.color, row.display_name, {
        width: st.svgWidth,
        dashSvg: st.svgDash,
      });
    })
    .join("");
  const eqPlotEl = ensurePlotlyMount("chart-equity-curves", eqLegendHtml);

  const traces = bt.leaderboard.map((row, i) => {
    const st = seriesStyles[i];
    return {
      x: bt.draw_dates,
      y: bt.equity_curves[row.model_id],
      type: "scatter",
      mode: "lines",
      name: row.display_name,
      line: {
        width: st.plotlyWidth,
        dash: st.plotlyDash,
        color: st.color,
      },
      hovertemplate: "%{fullData.name}<br>%{x}: S$%{y:,.2f}<extra></extra>",
    };
  });

  if (eqPlotEl) {
    Plotly.newPlot(
      eqPlotEl,
      traces,
      {
        ...base,
        height: eqNarrow ? 250 : 280,
        showlegend: false,
        margin: { t: 16, r: 16, b: 52, l: 72 },
        xaxis: {
          ...base.xaxis,
          nticks: eqNarrow ? 4 : 6,
          title: { ...base.xaxis.title, text: "Draw Date", standoff: 10 },
          automargin: true,
        },
        yaxis: {
          ...base.yaxis,
          nticks: eqNarrow ? 5 : 6,
          separatethousands: true,
          title: {
            ...base.yaxis.title,
            text: eqNarrow ? "Net P&L (S$)" : "Cumulative Net P&L (S$)",
            standoff: 10,
          },
          automargin: true,
        },
      },
      PLOT_CONFIG
    );
  }

  const sorted = [...bt.leaderboard].sort((a, b) => b.log_loss - a.log_loss);
  const theoryLL = bt.theoretical_benchmarks.uniform_log_loss;
  const minLL = Math.min(theoryLL, ...sorted.map((r) => r.log_loss));
  const maxLL = Math.max(theoryLL, ...sorted.map((r) => r.log_loss));
  const calW = getChartHostWidth("chart-calibration", 526);
  const calNarrow = calW < 480;
  const calTiny = calW < 360;
  const calPrimary = cssVar("--md-sys-color-primary");
  const calBaseColor = cssVar("--md-sys-color-on-surface-variant");
  const calRefColor = cssVar("--md-sys-color-error");

  const calLegendHtml = [
    renderLegendBarItem(calPrimary, "Model Log-Loss"),
    renderLegendBarItem(calBaseColor, "Uniform Baseline"),
    renderLegendLineItem(calRefColor, `Uniform ${theoryLL.toFixed(5)}`, {
      width: 2,
      dashSvg: "5 4",
    }),
  ].join("");
  const calPlotEl = ensurePlotlyMount("chart-calibration", calLegendHtml);

  if (calPlotEl) {
    Plotly.newPlot(
      calPlotEl,
      [
        {
          y: sorted.map((r) => (calNarrow ? getModelShortLabel(r) : r.display_name)),
          x: sorted.map((r) => r.log_loss),
          customdata: sorted.map((r) => r.display_name),
          type: "bar",
          orientation: "h",
          marker: {
            color: sorted.map((r) =>
              r.model_id === "uniform_random" ? calBaseColor : calPrimary
            ),
          },
          hovertemplate: "%{customdata}<br>Log-Loss: %{x:.5f}<extra></extra>",
        },
      ],
      {
        ...base,
        height: calNarrow ? 290 : 300,
        showlegend: false,
        margin: { t: 12, r: calNarrow ? 18 : 22, b: 52, l: calNarrow ? 108 : 178 },
        xaxis: {
          ...base.xaxis,
          title: {
            ...base.xaxis.title,
            text: calTiny ? "Log-Loss (lower = better)" : "Binary Log-Loss (lower = better)",
            standoff: 10,
          },
          nticks: calNarrow ? 4 : 5,
          tickformat: ".3f",
          range: [Math.max(0.35, minLL - 0.002), maxLL + 0.002],
          automargin: true,
        },
        yaxis: {
          ...base.yaxis,
          automargin: true,
        },
        shapes: [
          {
            type: "line",
            xref: "x",
            yref: "paper",
            x0: theoryLL,
            x1: theoryLL,
            y0: 0,
            y1: 1,
            line: { color: calRefColor, width: 2, dash: "dash" },
          },
        ],
      },
      PLOT_CONFIG
    );
  }
}

/* ---------- Ticket Generator ---------- */
function initGeneratorControls(models) {
  const select = document.getElementById("gen-single-model");
  if (!models.length || select.options.length > 0) return;

  select.innerHTML = models
    .map(
      (m) =>
        `<option value="${escapeHtml(m.id)}" ${m.id === "lightgbm" ? "selected" : ""}>${escapeHtml(m.display_name)} (${escapeHtml(m.family)})</option>`
    )
    .join("");
}

function setSamplingMode(mode) {
  state.samplingMode = mode;
  const isDet = mode === "deterministic_top";
  const probBtn = document.getElementById("strat-probabilistic");
  const detBtn = document.getElementById("strat-deterministic");

  probBtn.classList.toggle("active", !isDet);
  probBtn.setAttribute("aria-pressed", String(!isDet));
  probBtn.querySelector(".seg-check")?.classList.toggle("hidden", isDet);

  detBtn.classList.toggle("active", isDet);
  detBtn.setAttribute("aria-pressed", String(isDet));
  detBtn.querySelector(".seg-check")?.classList.toggle("hidden", !isDet);

  document.getElementById("temp-control-block").classList.toggle("hidden", isDet);
  document.getElementById("seed-control-block").classList.toggle("hidden", isDet);
  document.getElementById("det-mode-hint").classList.toggle("hidden", !isDet);
  setButtonLabel(
    document.getElementById("btn-generate"),
    isDet ? "Generate Top-6 Tickets" : "Generate Diversified Tickets"
  );
}

function collectModelWeights() {
  const id = document.getElementById("gen-single-model").value;
  return id ? { [id]: 1.0 } : {};
}

async function generateTickets({ silent = false } = {}) {
  const btn = document.getElementById("btn-generate");
  if (!silent && btn) {
    btn.disabled = true;
    setButtonLabel(btn, "Generating…");
    setLoading(true);
  }
  try {
    const weights = collectModelWeights();
    if (!Object.keys(weights).length) {
      throw new Error("Select a model to generate tickets.");
    }
    const seedRaw = document.getElementById("gen-seed").value.trim();
    const isDet = state.samplingMode === "deterministic_top";
    const payload = {
      weights,
      anti_popularity_strength: Number(document.getElementById("gen-anti-pop").value) / 100.0,
      sampling_mode: state.samplingMode,
      n_tickets: Number(document.getElementById("gen-n-tickets").value),
      temperature: Number(document.getElementById("gen-temp").value),
      max_overlap: Number(document.getElementById("gen-overlap").value),
      seed: !isDet && seedRaw !== "" ? Number(seedRaw) : null,
    };
    const data = state.staticMode
      ? await predictClientSide(payload)
      : await apiJson("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
    if (!silent) hideErrorBanner();
    state.lastPrediction = data;
    renderGeneratedTickets(data);
  } catch (err) {
    if (!silent) {
      const msg = `Generation failed: ${err.message}`;
      showErrorBanner(msg, () => generateTickets());
      showToast(msg, true);
    }
  } finally {
    if (!silent && btn) {
      btn.disabled = false;
      setButtonLabel(
        btn,
        state.samplingMode === "deterministic_top"
          ? "Generate Top-6 Tickets"
          : "Generate Diversified Tickets"
      );
      setLoading(false);
    }
  }
}

function renderGeneratedTickets(data) {
  const isDet = data.sampling_mode === "deterministic_top";
  document.getElementById("gen-output-title").textContent =
    `Ordinary 6/49 Portfolio for Next Draw #${data.next_draw_number}`;
  const activeSummary = Object.keys(data.active_weights)
    .map((id) => getModelDisplayName(id))
    .join(", ");
  const modeLabel = isDet
    ? "Mode: Deterministic Top-6"
    : `Mode: Probabilistic (T=${Number(document.getElementById("gen-temp").value).toFixed(1)})`;
  document.getElementById("gen-output-meta").textContent =
    `Trained through Draw #${data.latest_draw_number} (${data.latest_draw_date}) · ${modeLabel} · Model: ${activeSummary} · ` +
    `Anti-Popularity overlay ${Math.round(data.anti_popularity_strength * 100)}% (teal balls = numbers >31).`;

  document.getElementById("tickets-list").innerHTML = data.tickets
    .map(
      (tk) => `
      <div class="ticket-card">
        <div class="ticket-left">
          <span class="ticket-id mono">#${pad2(tk.ticket_index)}</span>
          ${renderBalls(tk.numbers, true)}
        </div>
        <div class="ticket-metrics">
          <span>Avg Prob <strong class="mono">${(tk.mean_ball_prob * 100).toFixed(2)}%</strong></span>
          <span>Sum <strong class="mono">${tk.sum}</strong></span>
          <span>Odd <strong class="mono">${tk.odd_count}/6</strong></span>
          <span>&gt;31 <strong class="mono">${tk.above_31_count}</strong></span>
          <span>Max Overlap <strong class="mono">${tk.max_overlap_with_set}</strong></span>
          <span>Uniqueness <strong class="mono">${tk.uniqueness_score.toFixed(1)}/100</strong></span>
        </div>
      </div>`
    )
    .join("");

  renderNextProbsChart(data);
}

function buildNextProbsLegendHtml(palette, isDet, uniformPct) {
  const items = [];
  if (isDet) {
    items.push(renderLegendBarItem(palette.primary, "Ticket #01 Top-6"));
  }
  items.push(renderLegendBarItem(palette.secondary, "Balls 1–31"));
  items.push(renderLegendBarItem(palette.tertiary, "Balls >31 (non-birthday)"));
  items.push(
    renderLegendLineItem(palette.error, `Uniform ${uniformPct.toFixed(2)}%`, {
      width: 2,
      dashSvg: "6 4",
    })
  );
  return items.join("");
}

function renderNextProbsSvgFallback(data, palette) {
  const host = document.getElementById("chart-next-probs");
  if (!host) return;
  const bp = data.ball_probabilities || [];
  if (!bp.length) {
    host.innerHTML = "";
    return;
  }
  const uniformPct = (6 / 49) * 100;
  const isDet = data.sampling_mode === "deterministic_top";
  const top6Set = new Set(data.tickets[0]?.numbers || []);

  const W = Math.max(300, Math.min(680, getChartHostWidth("chart-next-probs", 680)));
  const isNarrow = W < 440;
  const H = isNarrow ? 250 : 285;
  const padL = isNarrow ? 56 : 64;
  const padR = 14;
  const padT = 26;
  const padB = 46;
  const innerW = W - padL - padR;
  const innerH = H - padT - padB;
  const maxPct = Math.max(uniformPct * 1.25, ...bp.map((b) => b.pct)) * 1.05;
  const minPct = 0;
  const yScale = (v) => padT + innerH - ((v - minPct) / (maxPct - minPct)) * innerH;
  const step = innerW / bp.length;
  const barW = Math.max(2, step - (isNarrow ? 1 : 2));

  const ticks = [0, 5, 10, 15, 20].filter((t) => t <= maxPct);
  const gridLines = ticks
    .map((t) => {
      const y = yScale(t).toFixed(1);
      return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${palette.grid}" stroke-width="1" />
        <text x="${padL - 8}" y="${(Number(y) + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="${palette.onSurfaceVariant}">${t}%</text>`;
    })
    .join("");

  const bars = bp
    .map((b, idx) => {
      const x = (padL + idx * step + (step - barW) / 2).toFixed(1);
      const y = yScale(b.pct).toFixed(1);
      const h = Math.max(1, padT + innerH - yScale(b.pct)).toFixed(1);
      const color =
        isDet && top6Set.has(b.number)
          ? palette.primary
          : b.number > 31
          ? palette.tertiary
          : palette.secondary;
      const showLabel = isNarrow
        ? b.number === 1 || (b.number - 1) % 8 === 0
        : b.number === 1 || (b.number - 1) % 4 === 0;
      const xLabel = showLabel
        ? `<text x="${(padL + idx * step + step / 2).toFixed(1)}" y="${H - padB + 16}" text-anchor="middle" font-size="11" fill="${palette.onSurfaceVariant}">${b.number}</text>`
        : "";
      return `<rect x="${x}" y="${y}" width="${barW.toFixed(1)}" height="${h}" rx="2" fill="${color}"><title>Ball ${b.number}: ${b.pct.toFixed(2)}%</title></rect>${xLabel}`;
    })
    .join("");

  const refY = yScale(uniformPct).toFixed(1);
  const yAxisTitle = isNarrow ? "Probability (%)" : "Marginal Probability (%)";
  const legendHtml = buildNextProbsLegendHtml(palette, isDet, uniformPct);

  host.innerHTML = `
    <svg class="m3-svg-chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Active ball probability profile for balls 1 to 49">
      <text transform="translate(14 ${(padT + innerH / 2).toFixed(1)}) rotate(-90)" text-anchor="middle" font-size="11" fill="${palette.onSurfaceVariant}">${yAxisTitle}</text>
      ${gridLines}
      ${bars}
      <line x1="${padL}" y1="${refY}" x2="${W - padR}" y2="${refY}" stroke="${palette.error}" stroke-width="2" stroke-dasharray="6 4" />
      <text x="${W - padR}" y="14" text-anchor="end" font-size="11" font-weight="500" fill="${palette.error}">Uniform ${uniformPct.toFixed(2)}%</text>
      <text x="${(padL + innerW / 2).toFixed(1)}" y="${H - 8}" text-anchor="middle" font-size="11" fill="${palette.onSurfaceVariant}">Ball Number (1–49)</text>
    </svg>
    <div class="m3-svg-legend">${legendHtml}</div>`;
}

function renderNextProbsChart(data) {
  const palette = {
    primary: cssVar("--md-sys-color-primary"),
    secondary: cssVar("--md-sys-color-secondary"),
    tertiary: cssVar("--md-sys-color-tertiary"),
    error: cssVar("--md-sys-color-error"),
    grid: cssVar("--md-sys-color-outline-variant"),
    onSurfaceVariant: cssVar("--md-sys-color-on-surface-variant"),
  };

  if (typeof Plotly === "undefined") {
    renderNextProbsSvgFallback(data, palette);
    return;
  }
  const base = getPlotLayoutBase();
  const bp = data.ball_probabilities;
  const uniformPct = (6 / 49) * 100;
  const isDet = data.sampling_mode === "deterministic_top";
  const top6Set = new Set(data.tickets[0]?.numbers || []);
  const npW = getChartHostWidth("chart-next-probs", 680);
  const npNarrow = npW < 440;
  const legendHtml = buildNextProbsLegendHtml(palette, isDet, uniformPct);
  const plotEl = ensurePlotlyMount("chart-next-probs", legendHtml);
  if (!plotEl) return;

  Plotly.newPlot(
    plotEl,
    [
      {
        x: bp.map((b) => b.number),
        y: bp.map((b) => b.pct),
        type: "bar",
        marker: {
          color: bp.map((b) => {
            if (isDet && top6Set.has(b.number)) return palette.primary;
            return b.number > 31 ? palette.tertiary : palette.secondary;
          }),
        },
        hovertemplate: "Ball %{x}<br>Prob: %{y:.2f}%<extra></extra>",
      },
    ],
    {
      ...base,
      height: npNarrow ? 250 : 285,
      showlegend: false,
      margin: { t: 16, r: 14, b: 50, l: 64 },
      xaxis: {
        ...base.xaxis,
        title: {
          ...base.xaxis.title,
          text: "Ball Number (1–49)",
          standoff: 10,
        },
        dtick: npNarrow ? 8 : 4,
        tick0: 1,
        range: [0.3, 49.7],
        automargin: true,
      },
      yaxis: {
        ...base.yaxis,
        title: {
          ...base.yaxis.title,
          text: npNarrow ? "Probability (%)" : "Marginal Probability (%)",
          standoff: 10,
        },
        ticksuffix: "%",
        rangemode: "tozero",
        automargin: true,
      },
      shapes: [
        {
          type: "line",
          xref: "paper",
          yref: "y",
          x0: 0,
          x1: 1,
          y0: uniformPct,
          y1: uniformPct,
          line: { color: palette.error, width: 2, dash: "dash" },
        },
      ],
    },
    PLOT_CONFIG
  );
}

function copyTicketsToClipboard() {
  if (!state.lastPrediction || !state.lastPrediction.tickets.length) {
    showToast("Generate tickets first.", true);
    return;
  }
  const text = state.lastPrediction.tickets
    .map((t) => `Ticket #${pad2(t.ticket_index)}: ${t.numbers.map(pad2).join(" - ")}`)
    .join("\n");
  navigator.clipboard.writeText(text).then(
    () => showToast("Copied generated tickets to clipboard."),
    () => showToast("Clipboard copy failed.", true)
  );
}

/* ---------- Boot ---------- */
window.addEventListener("DOMContentLoaded", () => {
  applyThemeUI();

  if (window.matchMedia) {
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
      const explicit = document.documentElement.getAttribute("data-theme");
      if (!explicit) applyThemeUI();
    });
  }

  document.querySelectorAll("[data-tab]").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.getElementById("btn-theme-toggle")?.addEventListener("click", toggleTheme);
  document.getElementById("btn-info-sheet")?.addEventListener("click", openInfoSheet);
  document.getElementById("btn-reality-more")?.addEventListener("click", openInfoSheet);
  document.getElementById("fab-generate")?.addEventListener("click", handleFabAction);
  document.getElementById("rail-fab-generate")?.addEventListener("click", handleFabAction);

  document.getElementById("toast-dismiss")?.addEventListener("click", dismissToast);
  document.getElementById("error-banner-dismiss")?.addEventListener("click", hideErrorBanner);
  document.getElementById("error-banner-retry")?.addEventListener("click", () => {
    if (typeof state.errorRetryFn === "function") state.errorRetryFn();
  });

  const backdrop = document.getElementById("detail-sheet-backdrop");
  if (backdrop) {
    backdrop.addEventListener("click", (ev) => {
      if (ev.target === backdrop) closeSheet();
    });
  }
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") closeSheet();
  });

  const topBar = document.getElementById("top-app-bar");
  window.addEventListener(
    "scroll",
    () => {
      if (topBar) topBar.classList.toggle("is-scrolled", window.scrollY > 4);
    },
    { passive: true }
  );

  document.getElementById("btn-sync-sg").addEventListener("click", () => triggerSync(false));
  document.getElementById("btn-sync-full").addEventListener("click", () => triggerSync(true));
  document.getElementById("csv-upload-input").addEventListener("change", handleCsvUpload);
  document.getElementById("backtest-form").addEventListener("submit", runBacktest);

  document.getElementById("strat-probabilistic").addEventListener("click", () => setSamplingMode("probabilistic"));
  document.getElementById("strat-deterministic").addEventListener("click", () => setSamplingMode("deterministic_top"));
  document.getElementById("btn-generate").addEventListener("click", generateTickets);
  document.getElementById("btn-copy-tickets").addEventListener("click", copyTicketsToClipboard);

  const bindRange = (id, outId, fmt) => {
    const el = document.getElementById(id);
    const out = document.getElementById(outId);
    el.addEventListener("input", () => {
      out.textContent = fmt(el.value);
    });
  };
  bindRange("gen-anti-pop", "val-anti-pop", (v) => `${v}%`);
  bindRange("gen-n-tickets", "val-n-tickets", (v) => v);
  bindRange("gen-temp", "val-temp", (v) => Number(v).toFixed(1));
  bindRange("gen-overlap", "val-overlap", (v) => `${v} ${Number(v) === 1 ? "ball" : "balls"}`);

  let lastViewportW = window.innerWidth;
  let resizeTimer = null;
  window.addEventListener(
    "resize",
    () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        if (window.innerWidth === lastViewportW) return;
        lastViewportW = window.innerWidth;
        if (state.activeTab === "backtest" && state.backtest) {
          renderBacktestCharts(state.backtest);
        }
        if (state.activeTab === "generator" && state.lastPrediction) {
          renderNextProbsChart(state.lastPrediction);
        }
      }, 180);
    },
    { passive: true }
  );

  syncFabVisibility();
  loadSummary();
});
