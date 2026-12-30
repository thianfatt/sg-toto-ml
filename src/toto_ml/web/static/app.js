/* SG Pools TOTO ML Lab — Interactive Dashboard Client (Live FastAPI + Static Android PWA) */

const state = {
  models: [],
  summary: null,
  backtest: null,
  predictions: null,
  lastPrediction: null,
  samplingMode: "probabilistic",
  staticMode: document.documentElement.dataset.appMode === "static",
  exportedAt: null,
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

  if (syncSg) syncSg.classList.add("hidden");
  if (syncFull) syncFull.classList.add("hidden");
  if (uploadLbl) uploadLbl.classList.add("hidden");
  if (exportBtn) exportBtn.setAttribute("href", "./data/sg_toto_649_history.csv");

  const stamp = exportedAt ? new Date(exportedAt).toLocaleString() : "latest export";
  if (pipeTitle) pipeTitle.textContent = "Published Snapshot (Offline-Ready PWA)";
  if (pipeDesc) {
    pipeDesc.textContent =
      `Snapshot exported ${stamp}. Ticket Generator runs 100% locally on your device. ` +
      `To refresh draws & models, run "toto-ml build-static && git push" on your computer.`;
  }
  if (btForm) btForm.classList.add("hidden");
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
    state.summary = data.summary;
    state.models = data.models || [];
    state.exportedAt = data.exported_at || null;
    if (state.staticMode) {
      applyStaticModeUI(state.exportedAt);
      registerServiceWorker();
    }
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
    ? `Last sync: ${formatSourceLabel(s.last_sync.source)} (${s.last_sync.status})`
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
        <td class="center"><span class="ball ball-add">${pad2(d.additional_number)}</span></td>
        <td class="num">${fmtMoney(d.group1_pool)}</td>
        <td class="col-source"><span class="status-badge badge-neutral">${formatSourceLabel(d.source)}</span></td>
      </tr>`
    )
    .join("");
}

async function triggerSync(includeArchive) {
  if (state.staticMode) return;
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
  if (state.staticMode) return;
  const file = ev.target.files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  try {
    const res = await apiJson("/api/import-csv", { method: "POST", body: form });
    state.summary = res.summary;
    renderOverview(res.summary);
    showToast(`Imported ${res.draws_upserted} draws (${res.prizes_upserted} prize rows) from ${file.name}.`);
  } catch (err) {
    showToast(`CSV import failed: ${err.message}`, true);
  } finally {
    ev.target.value = "";
  }
}

/* ---------- Walk-Forward Backtest ---------- */
async function loadBacktest() {
  try {
    const url = state.staticMode ? "./data/backtest.json" : "/api/backtest";
    const data = await apiJson(url);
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
  if (state.staticMode) return;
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
  if (!models.length || select.options.length > 0) return;

  select.innerHTML = models
    .map((m) => `<option value="${m.id}" ${m.id === "lightgbm" ? "selected" : ""}>${m.display_name} (${m.family})</option>`)
    .join("");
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
  const id = document.getElementById("gen-single-model").value;
  return id ? { [id]: 1.0 } : {};
}

async function generateTickets() {
  const btn = document.getElementById("btn-generate");
  btn.disabled = true;
  btn.textContent = "Generating…";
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
  const activeSummary = Object.keys(data.active_weights).join(", ");
  const modeLabel = isDet
    ? "Mode: Deterministic Top-6"
    : `Mode: Probabilistic (T=${Number(document.getElementById("gen-temp").value).toFixed(1)})`;
  document.getElementById("gen-output-meta").textContent =
    `Trained through Draw #${data.latest_draw_number} (${data.latest_draw_date}) · ${modeLabel} · Model: ${activeSummary} · ` +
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
  const top6Set = new Set(data.tickets[0]?.numbers || []);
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

  loadSummary();
});
