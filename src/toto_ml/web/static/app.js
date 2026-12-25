/* SG Pools TOTO ML Lab — Interactive Dashboard Client */

const state = {
  models: [],
  summary: null,
  audit: null,
  backtest: null,
  lastPrediction: null,
  generatorMode: "single",
  samplingMode: "probabilistic",
};

const PLOT_LAYOUT_BASE = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "#ffffff",
  font: { family: "Plus Jakarta Sans, sans-serif", size: 12, color: "#161a1e" },
  margin: { t: 18, r: 18, b: 44, l: 50 },
  xaxis: { gridcolor: "#ece9e1", zeroline: false },
  yaxis: { gridcolor: "#ece9e1", zeroline: false },
};

const PLOT_CONFIG = { responsive: true, displayModeBar: false };

function showToast(msg, isError = false) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.remove("hidden", "error");
  if (isError) el.classList.add("error");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.add("hidden"), 4200);
}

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

/* ---------- Navigation ---------- */
function switchTab(tabId) {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    const active = btn.dataset.tab === tabId;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `panel-${tabId}`);
  });

  if (tabId === "audit" && !state.audit) {
    loadAudit();
  } else if (tabId === "audit" && state.audit) {
    setTimeout(() => renderAuditCharts(state.audit), 40);
  }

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
  try {
    const data = await apiJson("/api/summary");
    state.summary = data.summary;
    state.models = data.models || [];
    renderOverview(data.summary);
    initGeneratorControls(state.models);
  } catch (err) {
    showToast(`Failed to load summary: ${err.message}`, true);
  }
}

function renderOverview(s) {
  document.getElementById("kpi-total-draws").textContent = (s.total_draws || 0).toLocaleString();
  document.getElementById("kpi-date-range").textContent = s.first_draw_date
    ? `#${s.first_draw_number} (${s.first_draw_date}) → #${s.latest_draw_number}`
    : "No draws synced yet";

  document.getElementById("kpi-prize-draws").textContent = (s.draws_with_prizes || 0).toLocaleString();
  document.getElementById("kpi-latest-draw").textContent = s.latest_draw_number ? `#${s.latest_draw_number}` : "—";
  document.getElementById("kpi-latest-date").textContent = s.latest_draw_date || "—";

  const latest = s.recent_draws && s.recent_draws[0];
  document.getElementById("kpi-latest-pool").textContent = latest ? fmtMoney(latest.group1_pool) : "—";
  document.getElementById("kpi-sync-status").textContent = s.last_sync
    ? `Last sync: ${s.last_sync.source} (${s.last_sync.status})`
    : "Not synced yet";

  const tbody = document.getElementById("recent-draws-body");
  if (!s.recent_draws || !s.recent_draws.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">No draws found. Click "Full Archive + SG Sync" above.</td></tr>`;
    return;
  }

  tbody.innerHTML = s.recent_draws
    .map(
      (d) => `
      <tr>
        <td class="mono"><strong>#${d.draw_number}</strong></td>
        <td class="mono">${d.draw_date}</td>
        <td>${renderBalls(d.winning_numbers)}</td>
        <td><span class="ball ball-add">${pad2(d.additional_number)}</span></td>
        <td class="num">${fmtMoney(d.group1_pool)}</td>
        <td><span class="status-badge badge-neutral">${d.source}</span></td>
      </tr>`
    )
    .join("");
}

async function triggerSync(includeArchive) {
  const btn = document.getElementById(includeArchive ? "btn-sync-full" : "btn-sync-sg");
  const orig = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Syncing…";
  try {
    const res = await apiJson("/api/sync", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ include_archive_seed: includeArchive, max_sg_pools_draws: 315 }),
    });
    state.summary = res.summary;
    state.audit = null;
    renderOverview(res.summary);
    const sg = res.singapore_pools;
    showToast(
      `Synced ${res.summary.total_draws} draws (${sg ? sg.draws_upserted : 0} live SG Pools updates).`
    );
  } catch (err) {
    showToast(`Sync failed: ${err.message}`, true);
  } finally {
    btn.disabled = false;
    btn.textContent = orig;
  }
}

async function handleCsvUpload(ev) {
  const file = ev.target.files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  try {
    const res = await apiJson("/api/import-csv", { method: "POST", body: form });
    state.summary = res.summary;
    state.audit = null;
    renderOverview(res.summary);
    showToast(`Imported ${res.draws_upserted} draws (${res.prizes_upserted} prize rows) from ${file.name}.`);
  } catch (err) {
    showToast(`CSV import failed: ${err.message}`, true);
  } finally {
    ev.target.value = "";
  }
}

/* ---------- Randomness Audit ---------- */
async function loadAudit() {
  const btn = document.getElementById("btn-refresh-audit");
  btn.disabled = true;
  btn.textContent = "Computing…";
  try {
    const report = await apiJson("/api/audit");
    state.audit = report;
    renderAudit(report);
  } catch (err) {
    const badge = document.getElementById("audit-verdict-badge");
    badge.textContent = "Audit Failed — Retry";
    badge.className = "status-badge badge-crimson";
    showToast(`Audit error: ${err.message}`, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Recompute Audit";
  }
}

function renderAudit(r) {
  document.getElementById("audit-subtitle").textContent =
    `Evaluated ${r.n_draws.toLocaleString()} modern 6/49 draws at significance threshold α = ${r.alpha}.`;
  const badge = document.getElementById("audit-verdict-badge");
  badge.textContent = `${r.verdict} (${r.passed_tests}/${r.total_tests} passed)`;
  badge.className = `status-badge ${r.passed_tests >= r.total_tests - 1 ? "badge-pass" : "badge-warn"}`;

  document.getElementById("audit-tests-body").innerHTML = r.tests
    .map(
      (t) => `
      <tr>
        <td><span class="status-badge ${t.passed ? "badge-pass" : "badge-warn"}">${t.passed ? "PASS" : "FLAG"}</span></td>
        <td><strong>${t.name}</strong></td>
        <td class="num">${t.statistic}</td>
        <td class="num">${typeof t.p_value === "number" ? t.p_value.toFixed(4) : t.p_value}</td>
        <td>${t.interpretation}</td>
      </tr>`
    )
    .join("");

  document.getElementById("pair-fdr-caption").textContent =
    `${r.pair_analysis.raw_significant_count} of ${r.pair_analysis.total_pairs} pairs have raw p < 0.05 (~59 expected by chance); ` +
    `${r.pair_analysis.fdr_significant_count} survive Benjamini-Hochberg FDR.`;

  document.getElementById("top-pairs-body").innerHTML = r.pair_analysis.top_pairs
    .map(
      (p) => `
      <tr>
        <td class="mono"><strong>${pad2(p.a)} &amp; ${pad2(p.b)}</strong></td>
        <td class="num">${p.observed} / ${p.expected}</td>
        <td class="num">${p.lift.toFixed(2)}×</td>
        <td class="num">${p.z_score > 0 ? "+" : ""}${p.z_score.toFixed(2)}</td>
        <td class="num">${p.p_value.toFixed(4)}</td>
        <td class="num"><span class="status-badge ${p.q_value < 0.05 ? "badge-crimson" : "badge-neutral"}">${p.q_value.toFixed(3)}</span></td>
      </tr>`
    )
    .join("");

  renderAuditCharts(r);
}

function renderAuditCharts(r) {
  if (typeof Plotly === "undefined") return;

  // 1. Ball frequency chart
  const nums = r.ball_stats.map((b) => b.number);
  const counts = r.ball_stats.map((b) => b.main_count);
  const exp = r.ball_stats[0].expected_main;
  const std = Math.sqrt(r.n_draws * (6 / 49) * (43 / 49));
  const colors = r.ball_stats.map((b) =>
    Math.abs(b.z_score) > 1.96 ? "#c2352c" : "#25588a"
  );

  Plotly.newPlot(
    "chart-ball-freq",
    [
      {
        x: nums,
        y: counts,
        type: "bar",
        marker: { color: colors },
        hovertemplate: "Ball %{x}<br>Count: %{y}<extra></extra>",
      },
      {
        x: [1, 49],
        y: [exp, exp],
        type: "scatter",
        mode: "lines",
        line: { color: "#161a1e", width: 1.5, dash: "solid" },
        name: `Expected (${exp.toFixed(1)})`,
      },
      {
        x: [1, 49],
        y: [exp + 1.96 * std, exp + 1.96 * std],
        type: "scatter",
        mode: "lines",
        line: { color: "#b36612", width: 1.2, dash: "dot" },
        name: "+1.96σ",
      },
      {
        x: [1, 49],
        y: [exp - 1.96 * std, exp - 1.96 * std],
        type: "scatter",
        mode: "lines",
        line: { color: "#b36612", width: 1.2, dash: "dot" },
        name: "-1.96σ",
      },
    ],
    {
      ...PLOT_LAYOUT_BASE,
      showlegend: false,
      xaxis: { ...PLOT_LAYOUT_BASE.xaxis, title: "Ball Number (1–49)", dtick: 4 },
      yaxis: { ...PLOT_LAYOUT_BASE.yaxis, title: "Observed Appearances" },
    },
    PLOT_CONFIG
  );

  // 2. Sum distribution vs theoretical normal approx
  const sd = r.sum_distribution;
  const binWidth = sd.bin_centers.length > 1 ? sd.bin_centers[1] - sd.bin_centers[0] : 12;
  const xsCurve = [];
  const ysCurve = [];
  for (let x = 45; x <= 255; x += 2) {
    xsCurve.push(x);
    const pdf =
      (1 / (sd.theoretical_std * Math.sqrt(2 * Math.PI))) *
      Math.exp(-0.5 * ((x - sd.theoretical_mean) / sd.theoretical_std) ** 2);
    ysCurve.push(pdf * r.n_draws * binWidth);
  }

  Plotly.newPlot(
    "chart-sum-dist",
    [
      {
        x: sd.bin_centers,
        y: sd.counts,
        type: "bar",
        marker: { color: "rgba(37, 88, 138, 0.78)" },
        name: "Observed Draws",
      },
      {
        x: xsCurve,
        y: ysCurve,
        type: "scatter",
        mode: "lines",
        line: { color: "#c2352c", width: 2.4 },
        name: "Theoretical (μ=150, σ=32.8)",
      },
    ],
    {
      ...PLOT_LAYOUT_BASE,
      legend: { orientation: "h", y: 1.12, x: 0 },
      xaxis: { ...PLOT_LAYOUT_BASE.xaxis, title: "Sum of 6 Winning Numbers" },
      yaxis: { ...PLOT_LAYOUT_BASE.yaxis, title: "Draw Count" },
    },
    PLOT_CONFIG
  );

  // 3. Pair lift heatmap
  const labels = Array.from({ length: 49 }, (_, i) => i + 1);
  Plotly.newPlot(
    "chart-pair-heatmap",
    [
      {
        z: r.pair_analysis.lift_matrix,
        x: labels,
        y: labels,
        type: "heatmap",
        zmin: 0.4,
        zmax: 1.6,
        colorscale: [
          [0, "#25588a"],
          [0.5, "#f6f5f0"],
          [1, "#c2352c"],
        ],
        hovertemplate: "Pair (%{x}, %{y})<br>Lift: %{z:.2f}×<extra></extra>",
      },
    ],
    {
      ...PLOT_LAYOUT_BASE,
      margin: { t: 10, r: 20, b: 44, l: 44 },
      xaxis: { title: "Ball B", dtick: 6 },
      yaxis: { title: "Ball A", dtick: 6, autorange: "reversed" },
    },
    PLOT_CONFIG
  );

  // 4. Year-over-Year drift
  const yrs = r.yearly_trends.map((y) => y.year);
  Plotly.newPlot(
    "chart-yoy-drift",
    [
      {
        x: yrs,
        y: r.yearly_trends.map((y) => y.mean_sum),
        type: "scatter",
        mode: "lines+markers",
        name: "Mean Draw Sum",
        line: { color: "#25588a", width: 2.5 },
        marker: { size: 7 },
      },
      {
        x: [yrs[0], yrs[yrs.length - 1]],
        y: [150, 150],
        type: "scatter",
        mode: "lines",
        name: "Theoretical Sum (150)",
        line: { color: "#c2352c", width: 1.5, dash: "dash" },
      },
    ],
    {
      ...PLOT_LAYOUT_BASE,
      legend: { orientation: "h", y: 1.12, x: 0 },
      xaxis: { ...PLOT_LAYOUT_BASE.xaxis, title: "Year", dtick: 1 },
      yaxis: { ...PLOT_LAYOUT_BASE.yaxis, title: "Mean Sum of 6 Numbers", range: [130, 170] },
    },
    PLOT_CONFIG
  );
}

/* ---------- Walk-Forward Backtest ---------- */
async function loadBacktest() {
  try {
    const data = await apiJson("/api/backtest");
    if (data.cached && data.result) {
      state.backtest = data.result;
      renderBacktest(data.result);
    } else {
      document.getElementById("backtest-leaderboard-body").innerHTML =
        `<tr><td colspan="11" class="empty-cell">No cached backtest yet. Click "Run Walk-Forward Backtest" above.</td></tr>`;
    }
  } catch (err) {
    showToast(`Failed to load backtest: ${err.message}`, true);
  }
}

async function runBacktest(ev) {
  ev.preventDefault();
  const btn = document.getElementById("btn-run-backtest");
  btn.disabled = true;
  btn.textContent = "Running Backtest…";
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
    state.backtest = data.result;
    renderBacktest(data.result);
    showToast(`Backtest completed in ${data.result.total_runtime_sec}s across ${data.result.config.eval_draws} draws.`);
  } catch (err) {
    showToast(`Backtest failed: ${err.message}`, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Walk-Forward Backtest";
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
        ? `<span class="status-badge badge-neutral">Baseline</span>`
        : row.beats_random_statistically
        ? `<span class="status-badge badge-pass">Yes (p&lt;0.05)</span>`
        : `<span class="status-badge badge-neutral">No Edge</span>`;
      const netCls = row.net_profit_sgd >= 0 ? "pos-val" : "neg-val";
      return `
        <tr class="${isBase ? "row-highlight" : ""}">
          <td><strong>${row.display_name}</strong></td>
          <td><span class="status-badge badge-neutral">${row.family}</span></td>
          <td class="num">${row.log_loss.toFixed(5)}</td>
          <td class="num">${row.brier_score.toFixed(5)}</td>
          <td class="num">${row.mean_matches_per_ticket.toFixed(4)}</td>
          <td class="num">${row.hit_3plus_rate_pct.toFixed(2)}%</td>
          <td class="num">${row.avg_uniqueness_score.toFixed(1)}</td>
          <td class="num ${netCls}">${fmtMoneySigned(row.net_profit_sgd)}</td>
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
          <td><strong>${row.display_name}</strong></td>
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

function renderBacktestCharts(bt) {
  if (typeof Plotly === "undefined") return;

  const palette = ["#161a1e", "#c2352c", "#25588a", "#137855", "#b36612", "#4b7f8c", "#8f4b32", "#6b7280"];
  const traces = bt.leaderboard.map((row, i) => ({
    x: bt.draw_dates,
    y: bt.equity_curves[row.model_id],
    type: "scatter",
    mode: "lines",
    name: row.display_name,
    line: {
      width: row.model_id === "uniform_random" ? 2.6 : 1.8,
      dash: row.model_id === "uniform_random" ? "dash" : "solid",
      color: palette[i % palette.length],
    },
  }));

  Plotly.newPlot(
    "chart-equity-curves",
    traces,
    {
      ...PLOT_LAYOUT_BASE,
      legend: { orientation: "h", y: -0.36, x: 0, font: { size: 11 } },
      margin: { t: 16, r: 18, b: 130, l: 66 },
      xaxis: { ...PLOT_LAYOUT_BASE.xaxis, title: { text: "Draw Date", standoff: 10 }, automargin: true },
      yaxis: { ...PLOT_LAYOUT_BASE.yaxis, title: "Cumulative Net P&L (S$)" },
    },
    PLOT_CONFIG
  );

  const sorted = [...bt.leaderboard].sort((a, b) => b.log_loss - a.log_loss);
  const theoryLL = bt.theoretical_benchmarks.uniform_log_loss;
  const minLL = Math.min(...sorted.map((r) => r.log_loss));
  const maxLL = Math.max(...sorted.map((r) => r.log_loss));
  Plotly.newPlot(
    "chart-calibration",
    [
      {
        y: sorted.map((r) => r.display_name),
        x: sorted.map((r) => r.log_loss),
        type: "bar",
        orientation: "h",
        marker: {
          color: sorted.map((r) => (r.model_id === "uniform_random" ? "#161a1e" : "#25588a")),
        },
        hovertemplate: "%{y}<br>Log-Loss: %{x:.5f}<extra></extra>",
      },
      {
        x: [theoryLL, theoryLL],
        y: [sorted[0].display_name, sorted[sorted.length - 1].display_name],
        type: "scatter",
        mode: "lines",
        line: { color: "#c2352c", width: 2, dash: "dash" },
        name: "Theoretical Uniform",
      },
    ],
    {
      ...PLOT_LAYOUT_BASE,
      showlegend: false,
      margin: { t: 16, r: 22, b: 48, l: 175 },
      xaxis: {
        ...PLOT_LAYOUT_BASE.xaxis,
        title: "Binary Log-Loss (Lower = Better; Dashed = Uniform 0.37178)",
        range: [Math.max(0.35, minLL - 0.002), maxLL + 0.002],
      },
      yaxis: { ...PLOT_LAYOUT_BASE.yaxis, automargin: true },
    },
    PLOT_CONFIG
  );
}

/* ---------- Ticket Generator ---------- */
function initGeneratorControls(models) {
  const select = document.getElementById("gen-single-model");
  const slidersWrap = document.getElementById("ensemble-sliders");
  if (!models.length || select.options.length > 0) return;

  select.innerHTML = models
    .map((m) => `<option value="${m.id}" ${m.id === "lightgbm" ? "selected" : ""}>${m.display_name} (${m.family})</option>`)
    .join("");

  const defaults = { lightgbm: 40, causal_transformer: 35, markov_cooc: 15, uniform_random: 10 };
  slidersWrap.innerHTML = models
    .map((m) => {
      const initVal = defaults[m.id] ?? 0;
      return `
        <div class="weight-row">
          <label for="w-${m.id}">${m.display_name}</label>
          <input type="range" id="w-${m.id}" data-model-weight="${m.id}" min="0" max="100" step="5" value="${initVal}" />
          <span class="mono" id="wval-${m.id}">${initVal}%</span>
        </div>`;
    })
    .join("");

  slidersWrap.querySelectorAll("input[data-model-weight]").forEach((inp) => {
    inp.addEventListener("input", () => {
      document.getElementById(`wval-${inp.dataset.modelWeight}`).textContent = `${inp.value}%`;
    });
  });
}

function setGeneratorMode(mode) {
  state.generatorMode = mode;
  document.getElementById("mode-single").classList.toggle("active", mode === "single");
  document.getElementById("mode-ensemble").classList.toggle("active", mode === "ensemble");
  document.getElementById("single-model-group").classList.toggle("hidden", mode !== "single");
  document.getElementById("ensemble-weights-group").classList.toggle("hidden", mode !== "ensemble");
}

function setSamplingMode(mode) {
  state.samplingMode = mode;
  const isDet = mode === "deterministic_top";
  document.getElementById("strat-probabilistic").classList.toggle("active", !isDet);
  document.getElementById("strat-deterministic").classList.toggle("active", isDet);
  document.getElementById("temp-control-block").classList.toggle("hidden", isDet);
  document.getElementById("seed-control-block").classList.toggle("hidden", isDet);
  document.getElementById("det-mode-hint").classList.toggle("hidden", !isDet);
  document.getElementById("btn-generate").textContent = isDet
    ? "Generate Deterministic Top-6 Tickets"
    : "Generate Diversified Tickets";
}

function collectModelWeights() {
  if (state.generatorMode === "single") {
    const id = document.getElementById("gen-single-model").value;
    return { [id]: 1.0 };
  }
  const weights = {};
  document.querySelectorAll("input[data-model-weight]").forEach((inp) => {
    const val = Number(inp.value);
    if (val > 0) weights[inp.dataset.modelWeight] = val / 100.0;
  });
  return weights;
}

async function generateTickets() {
  const btn = document.getElementById("btn-generate");
  btn.disabled = true;
  btn.textContent = "Generating…";
  try {
    const weights = collectModelWeights();
    if (!Object.keys(weights).length) {
      throw new Error("Set at least one model weight above 0%.");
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
      avoid_popular_patterns: document.getElementById("gen-avoid-patterns").checked,
      seed: !isDet && seedRaw !== "" ? Number(seedRaw) : null,
    };
    const data = await apiJson("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.lastPrediction = data;
    renderGeneratedTickets(data);
  } catch (err) {
    showToast(`Generation failed: ${err.message}`, true);
  } finally {
    btn.disabled = false;
    btn.textContent =
      state.samplingMode === "deterministic_top"
        ? "Generate Deterministic Top-6 Tickets"
        : "Generate Diversified Tickets";
  }
}

function renderGeneratedTickets(data) {
  const isDet = data.sampling_mode === "deterministic_top";
  document.getElementById("gen-output-title").textContent =
    `Ordinary 6/49 Portfolio for Next Draw #${data.next_draw_number}`;
  const activeSummary = Object.entries(data.active_weights)
    .map(([k, v]) => `${k} (${Math.round(v * 100)}%)`)
    .join(" + ");
  const modeLabel = isDet
    ? "Mode: Deterministic Top-6"
    : `Mode: Probabilistic (T=${Number(document.getElementById("gen-temp").value).toFixed(1)})`;
  document.getElementById("gen-output-meta").textContent =
    `Trained through Draw #${data.latest_draw_number} (${data.latest_draw_date}) · ${modeLabel} · ${activeSummary} · ` +
    `Anti-Popularity overlay ${Math.round(data.anti_popularity_strength * 100)}% (green rings = numbers >31).`;

  document.getElementById("tickets-list").innerHTML = data.tickets
    .map(
      (tk) => `
      <div class="ticket-card">
        <div class="ticket-left">
          <span class="ticket-id">#${pad2(tk.ticket_index)}</span>
          ${renderBalls(tk.numbers, true)}
        </div>
        <div class="ticket-metrics">
          <span>Avg Prob <strong>${(tk.mean_ball_prob * 100).toFixed(2)}%</strong></span>
          <span>Sum <strong>${tk.sum}</strong></span>
          <span>Odd <strong>${tk.odd_count}/6</strong></span>
          <span>&gt;31 <strong>${tk.above_31_count}</strong></span>
          <span>Max Overlap <strong>${tk.max_overlap_with_set}</strong></span>
          <span>Uniqueness <strong>${tk.uniqueness_score.toFixed(1)}/100</strong></span>
        </div>
      </div>`
    )
    .join("");

  renderNextProbsChart(data);
}

function renderNextProbsChart(data) {
  if (typeof Plotly === "undefined") return;
  const bp = data.ball_probabilities;
  const uniformPct = (6 / 49) * 100;
  const isDet = data.sampling_mode === "deterministic_top";
  const top6Set = new Set((data.tickets[0]?.numbers) || []);
  Plotly.newPlot(
    "chart-next-probs",
    [
      {
        x: bp.map((b) => b.number),
        y: bp.map((b) => b.pct),
        type: "bar",
        marker: {
          color: bp.map((b) => {
            if (isDet && top6Set.has(b.number)) return "#c2352c";
            return b.number > 31 ? "#137855" : "#25588a";
          }),
        },
        hovertemplate: "Ball %{x}<br>Prob: %{y:.2f}%<extra></extra>",
      },
      {
        x: [1, 49],
        y: [uniformPct, uniformPct],
        type: "scatter",
        mode: "lines",
        line: { color: "#c2352c", width: 1.8, dash: "dash" },
        name: "Uniform 12.24%",
      },
    ],
    {
      ...PLOT_LAYOUT_BASE,
      showlegend: false,
      xaxis: {
        ...PLOT_LAYOUT_BASE.xaxis,
        title: isDet
          ? "Ball Number (1–49; crimson = Ticket #01 Top-6, green = >31)"
          : "Ball Number (1–49; green = >31 non-birthday)",
        dtick: 4,
      },
      yaxis: { ...PLOT_LAYOUT_BASE.yaxis, title: "Marginal Probability (%)" },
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
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.getElementById("btn-sync-sg").addEventListener("click", () => triggerSync(false));
  document.getElementById("btn-sync-full").addEventListener("click", () => triggerSync(true));
  document.getElementById("csv-upload-input").addEventListener("change", handleCsvUpload);
  document.getElementById("btn-refresh-audit").addEventListener("click", loadAudit);
  document.getElementById("backtest-form").addEventListener("submit", runBacktest);

  document.getElementById("mode-single").addEventListener("click", () => setGeneratorMode("single"));
  document.getElementById("mode-ensemble").addEventListener("click", () => setGeneratorMode("ensemble"));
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

  loadSummary();
});
