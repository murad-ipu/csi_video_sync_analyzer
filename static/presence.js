// Presence view: three slow features that may tell a still person from an empty room,
// computed once by analyze.py (frequency.compute_presence). They change slowly, so the
// charts show the whole recording with the video cursor, and a click jumps the video there.
// The empty-room baseline is chosen here and saved by the server, which also compares
// every point with it. Times are CSI time; the sync offset is added when drawing.
// The decision (PRESENCE / NO PRESENCE) is also computed by the server from the baseline
// and the hysteresis settings; the page only draws it and shows the state at the cursor.
// Loaded before app.js and uses its state and helpers, only from inside functions.
"use strict";

const PRES_SERIES = "#3987e5";
const PRES_REFERENCE = "#a8a7a1";
const PRES_BASELINE_FILL = "rgba(25, 158, 112, 0.18)";
const PRES_BASELINE_TEXT = "#5fc49b";
const PRES_STATE_FILL = { 1: "rgba(29, 94, 72, 0.35)", 2: "rgba(184, 70, 31, 0.35)" };
const PRES_STATE_STRIP = { 1: "#1d5e48", 2: "#b8461f" };
const PRES_STATE_NAME = { 0: "UNKNOWN", 1: "NO PRESENCE", 2: "PRESENCE" };
const PRES_STATE_KEY = { 0: "unknown", 1: "absent", 2: "present" };

const pres = {
  loaded: false, loading: false, error: "",
  t: null, breathing: null, breathingHz: null, level: null,
  baseline: null, distance: null, floor: null,
  decision: null, floors: null, score: null, driver: null, state: null, combined: null,
  plots: {},
};

// uPlot breaks a line at null, which is how a point without a full window is shown.
function nullable(values) {
  return Array.from(values, (v) => (v == null || Number.isNaN(v) ? null : v));
}

function presRange(values, fallback) {
  let low = Infinity, high = -Infinity;
  for (const v of values) if (v != null && Number.isFinite(v)) { low = Math.min(low, v); high = Math.max(high, v); }
  return Number.isFinite(low) ? [low, high] : fallback;
}

// --- Loading ----------------------------------------------------------------------
async function loadPresence() {
  if (pres.loaded || pres.loading) return;
  if (!meta.presence) {
    pres.error = "This session has no presence results. Restart the player with --recompute.";
    setPresenceStatus();
    return;
  }
  pres.loading = true;
  setPresenceStatus();
  try {
    [pres.t, pres.breathing, pres.breathingHz, pres.level] = await Promise.all(
      ["pres_t", "pres_breathing", "pres_breathing_hz", "pres_level"].map(fetchArray),
    );
    applyBaseline(await (await fetch("api/presence/baseline")).json());
    pres.loaded = true;
  } catch (error) {
    pres.error = `Could not load the presence results: ${error.message}`;
  } finally {
    pres.loading = false;
    setPresenceStatus();
    buildPresencePlots();
    updateBadges();
    queueRender();
  }
}

function applyBaseline(result) {
  pres.baseline = result.baseline;
  pres.distance = result.distance;
  pres.floor = result.level_floor;
  pres.decision = result.decision;
  pres.floors = result.floors;
  pres.score = result.score;
  pres.driver = result.driver;
  pres.state = result.state;
  pres.combined = result.combined;
  $("presOn").value = result.decision.on_ratio;
  $("presOff").value = result.decision.off_ratio;
  $("presHoldOn").value = result.decision.min_on_s;
  $("presHoldOff").value = result.decision.min_off_s;
  $("presExport").hidden = !result.state;
}

function sendBaseline(body) { return sendPresence("api/presence/baseline", body); }

async function sendPresence(url, body) {
  $("presStatus").textContent = "Saving...";
  try {
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "The server rejected this stretch");
    applyBaseline(result);
    setPresenceStatus();
    buildPresencePlots();
    queueRender();
  } catch (error) {
    $("presStatus").textContent = `Not saved: ${error.message}`;
  }
}

function setPresenceStatus() {
  const status = $("presStatus");
  if (pres.error) { status.textContent = pres.error; return; }
  if (pres.loading) { status.textContent = "Loading..."; return; }
  if (!pres.baseline) {
    status.textContent = "No empty-room baseline yet: move the video to a moment when the room is empty, then click the button.";
    return;
  }
  const [start, end] = pres.baseline.map((t) => (t + state.offsetS).toFixed(1));
  let boards = "";
  if (pres.combined) {
    const left = pres.combined.boards.filter((b) => b.status !== "ok").map((b) => `${b.name}: ${b.status}`);
    boards = ` All boards: ${pres.combined.n_used + 1} of ${pres.combined.boards.length + 1} used${left.length ? ` (${left.join("; ")})` : ""}.`;
  }
  status.textContent = `Empty baseline: ${start} to ${end} s (green band).${boards} A heuristic, not a validated detector: check it against the video.`;
}

// --- State at the cursor ------------------------------------------------------------
function stateAtCursor(states) {
  if (!states || !pres.t || pres.t.length === 0) return null;
  const t = cursorTime() - state.offsetS, i = nearest(pres.t, t);
  return Math.abs(pres.t[i] - t) <= 1.0 ? states[i] : 0;
}

function setBadge(element, code, prefix) {
  if (code == null) {
    element.dataset.state = "none";
    element.textContent = `${prefix}NOT CALIBRATED`;
    return;
  }
  element.dataset.state = PRES_STATE_KEY[code];
  element.textContent = `${prefix}${PRES_STATE_NAME[code]}`;
}

function updateBadges() {
  const header = $("infoPresenceBox");
  header.hidden = !pres.loaded;
  if (pres.loaded) {
    const own = stateAtCursor(pres.state);
    const all = pres.combined ? stateAtCursor(pres.combined.state) : null;
    setBadge($("infoPresence"), own, "");
    if (all != null) $("infoPresence").textContent += ` · all ${PRES_STATE_NAME[all]}`;
  }
  setBadge($("presBadge"), stateAtCursor(pres.state), "");
  const combined = $("presCombinedBadge");
  combined.hidden = !pres.combined;
  if (pres.combined) setBadge(combined, stateAtCursor(pres.combined.state), "All boards: ");
}

// --- Charts -------------------------------------------------------------------------
function drawBaselineBand(plot) {
  if (!pres.baseline) return;
  const ctx = plot.ctx, box = plot.bbox, ratio = window.devicePixelRatio || 1;
  const x1 = plot.valToPos(pres.baseline[0] + state.offsetS, "x", true);
  const x2 = plot.valToPos(pres.baseline[1] + state.offsetS, "x", true);
  ctx.save();
  ctx.fillStyle = PRES_BASELINE_FILL;
  ctx.fillRect(x1, box.top, Math.max(1, x2 - x1), box.height);
  ctx.fillStyle = PRES_BASELINE_TEXT;
  ctx.font = `${11 * ratio}px system-ui, 'Segoe UI', sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText("empty baseline", (x1 + x2) / 2, box.top + 4 * ratio);
  ctx.restore();
}

function drawPlotMessage(text) {
  return (plot) => {
    const ctx = plot.ctx, box = plot.bbox, ratio = window.devicePixelRatio || 1;
    ctx.save();
    ctx.fillStyle = COLORS.muted;
    ctx.font = `${12 * ratio}px system-ui, 'Segoe UI', sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, box.left + box.width / 2, box.top + box.height / 2);
    ctx.restore();
  };
}

function presenceX() {
  return Float64Array.from(pres.t, (t) => t + state.offsetS);
}

function makePresencePlot(id, { series, data, y, logValues, yFormat, hover, extraDraw, underDraw }) {
  const element = $(id);
  const axis = { stroke: COLORS.muted, grid: { stroke: COLORS.line, width: 1 }, ticks: { show: false }, font: "11px system-ui" };
  // A log chart plots log10 of its values on a plain axis and labels the ticks with the real values.
  const yValues = yFormat
    ? (u, ticks) => ticks.map(yFormat)
    : logValues
    ? (u, ticks) => ticks.map((t) => (10 ** t).toExponential(1))
    : (u, ticks) => ticks.map((t) => Number(t.toPrecision(3)));
  const plot = new uPlot({
    width: element.clientWidth, height: element.clientHeight,
    padding: [4, 8, 0, 0],
    legend: { show: false },
    cursor: { y: false, points: { show: false }, drag: { x: false, y: false, setScale: false } },
    scales: { x: { time: false, auto: false }, y: { auto: false, range: y } },
    axes: [
      { ...axis, size: 18, values: (u, ticks) => ticks.map((t) => `${t} s`) },
      { ...axis, size: 46, grid: { show: false }, values: yValues },
    ],
    series: [{}, ...series],
    hooks: {
      drawClear: underDraw ? [underDraw] : [],
      draw: [drawBaselineBand, ...(extraDraw ? [extraDraw] : []), drawCursorLine],
      setCursor: [(u) => {
        const i = u.cursor.idx;
        $(hover.id).textContent = i == null ? "" : `${u.data[0][i].toFixed(1)} s · ${hover.text(i)}`;
      }],
    },
  }, data, element);
  // Click a chart to jump the video to that moment.
  element.onclick = () => {
    if (plot.cursor.left == null || plot.cursor.left < 0) return;
    state.pinnedCsi = null;
    seekToFrame(nearest(frameT, plot.posToVal(plot.cursor.left, "x")));
  };
  plot.setScale("x", presenceXRange());
  return plot;
}

function presenceXRange() {
  return { min: pres.t[0] + state.offsetS, max: pres.t[pres.t.length - 1] + state.offsetS };
}

function buildPresencePlots() {
  for (const plot of Object.values(pres.plots)) plot.destroy();
  pres.plots = {};
  if (!pres.loaded || state.mode !== "presence") return;  // a hidden chart would measure zero
  const x = presenceX(), info = meta.presence;
  const fmtShare = (v) => (v == null ? "--" : v.toFixed(3));

  buildDecisionPlot(x);

  const breathing = nullable(pres.breathing);
  const flat = new Array(x.length).fill(info.flat_share);
  pres.plots.breathing = makePresencePlot("chartBreathing", {
    series: [
      { stroke: PRES_SERIES, width: 1.6, points: { show: false } },
      { stroke: PRES_REFERENCE, width: 1, dash: [4, 4], points: { show: false } },
    ],
    data: [x, breathing, flat],
    y: [0, Math.max(0.3, presRange(breathing, [0, 0.3])[1] * 1.1)],
    hover: {
      id: "hoverBreathing",
      text: (i) => {
        const hz = pres.breathingHz[i];
        const rate = Number.isNaN(hz) ? "" : ` · peak ${(hz * 60).toFixed(1)} per min (${hz.toFixed(2)} Hz)`;
        return `share ${fmtShare(breathing[i])}${rate}`;
      },
    },
  });

  const distance = pres.distance ? nullable(pres.distance) : new Array(x.length).fill(null);
  pres.plots.shape = makePresencePlot("chartShape", {
    series: [{ stroke: PRES_SERIES, width: 1.6, points: { show: false } }],
    data: [x, distance],
    y: [0, Math.max(1, presRange(distance, [0, 1])[1] * 1.1)],
    hover: { id: "hoverShape", text: (i) => (distance[i] == null ? "no value" : `${distance[i].toFixed(2)} % from the baseline`) },
    extraDraw: pres.baseline ? null : drawPlotMessage("Choose an empty-room baseline to see this chart"),
  });

  const level = nullable(pres.level).map((v) => (v != null && v > 0 ? v : null));  // a log needs > 0
  const logLevel = level.map((v) => (v == null ? null : Math.log10(v)));
  const [low, high] = presRange(logLevel, [-5, -1]);
  const floorLog = pres.floor != null && pres.floor > 0 ? Math.log10(pres.floor) : null;
  pres.plots.level = makePresencePlot("chartLevel", {
    series: [
      { stroke: PRES_SERIES, width: 1.6, points: { show: false } },
      { stroke: PRES_REFERENCE, width: 1, dash: [4, 4], points: { show: false } },
    ],
    data: [x, logLevel, new Array(x.length).fill(floorLog)],
    y: [low - 0.2, high + 0.2],
    logValues: true,
    hover: {
      id: "hoverLevel",
      text: (i) => {
        if (level[i] == null) return "no value";
        const ratio = pres.floor ? ` · ${(level[i] / pres.floor).toFixed(2)}× the baseline floor` : "";
        return `${level[i].toExponential(2)}${ratio}`;
      },
    },
  });
  $("breathingNote").textContent = `dashed: no peak at all (${info.flat_share.toFixed(3)})`;
  $("levelNote").textContent = pres.floor ? `dashed: the baseline's ${info.floor_percentile}th percentile` : "";
  updateBadges();
}

// Background: this board's state per point; top strip: all boards combined.
function drawStates(plot) {
  if (!pres.state) return;
  const ctx = plot.ctx, box = plot.bbox, ratio = window.devicePixelRatio || 1;
  const step = meta.presence.step_s;
  const span = (states, top, height, colors) => {
    for (let i = 0; i < states.length; i++) {
      const color = colors[states[i]];
      if (!color) continue;
      const x1 = plot.valToPos(pres.t[i] - step / 2 + state.offsetS, "x", true);
      const x2 = plot.valToPos(pres.t[i] + step / 2 + state.offsetS, "x", true);
      ctx.fillStyle = color;
      ctx.fillRect(x1, top, Math.max(1, x2 - x1), height);
    }
  };
  ctx.save();
  ctx.beginPath();
  ctx.rect(box.left, box.top, box.width, box.height);
  ctx.clip();
  span(pres.state, box.top, box.height, PRES_STATE_FILL);
  if (pres.combined) span(pres.combined.state, box.top, 6 * ratio, PRES_STATE_STRIP);
  ctx.restore();
}

function buildDecisionPlot(x) {
  const score = pres.score ? nullable(pres.score).map((v) => (v != null && v > 0 ? Math.log10(v) : null)) : new Array(x.length).fill(null);
  const on = pres.decision ? Math.log10(pres.decision.on_ratio) : null;
  const off = pres.decision ? Math.log10(pres.decision.off_ratio) : null;
  const [low, high] = presRange(score, [-1, 1]);
  const names = { level: "motion level", breathing: "breathing", shape: "channel shape" };
  pres.plots.decision = makePresencePlot("chartDecision", {
    series: [
      { stroke: PRES_SERIES, width: 1.6, points: { show: false } },
      { stroke: "#e8a33b", width: 1, dash: [4, 4], points: { show: false } },
      { stroke: PRES_REFERENCE, width: 1, dash: [4, 4], points: { show: false } },
    ],
    data: [x, score, new Array(x.length).fill(on), new Array(x.length).fill(off)],
    y: [Math.min(low, off ?? 0, -0.3) - 0.1, Math.max(high, on ?? 0.3) + 0.1],
    yFormat: (t) => `${Number((10 ** t).toPrecision(2))}×`,
    hover: {
      id: "hoverDecision",
      text: (i) => {
        if (!pres.state) return "choose a baseline first";
        const value = pres.score[i] == null ? "no score" : `score ${pres.score[i].toFixed(2)} (${names[pres.driver[i]]})`;
        const all = pres.combined ? ` · all boards ${PRES_STATE_NAME[pres.combined.state[i]]}` : "";
        return `${value} · ${PRES_STATE_NAME[pres.state[i]]}${all}`;
      },
    },
    underDraw: drawStates,
    extraDraw: pres.baseline ? null : drawPlotMessage("Choose an empty-room baseline to see the presence state"),
  });
  $("decisionNote").textContent = pres.decision
    ? `orange dashed: on at ${pres.decision.on_ratio}×, grey: off below ${pres.decision.off_ratio}×, hold ${pres.decision.min_on_s} s on, ${pres.decision.min_off_s} s off`
    : "";
}

function sendDecision() {
  const on = Number($("presOn").value), off = Number($("presOff").value);
  const holdOn = Number($("presHoldOn").value), holdOff = Number($("presHoldOff").value);
  if (!(on > 1) || !(off >= 1) || !(holdOn >= 0) || !(holdOff >= 0)) {
    $("presStatus").textContent = "Not saved: on must be above 1, off at least 1, hold times 0 or more.";
    return;
  }
  if (off > on) { $("presStatus").textContent = "Not saved: off must not be above on."; return; }
  sendPresence("api/presence/decision", { on_ratio: on, off_ratio: off, min_on_s: holdOn, min_off_s: holdOff });
}

// The other boards are moved onto this board's time with both offsets, so a new
// offset changes the combined state: ask the server again once it is saved.
async function presenceOffsetSaved() {
  if (!pres.loaded || !pres.combined) return;
  try {
    applyBaseline(await (await fetch("api/presence/baseline")).json());
    if (presencePlotsVisible()) buildPresencePlots();
    updateBadges();
    queueRender();
  } catch { /* the next load shows it */ }
}

// --- Hooks called by app.js -----------------------------------------------------------
function initPresence() {
  $("presBaselineSet").onclick = (event) => {
    event.target.blur();
    if (!pres.loaded) return;
    const center = cursorTime() - state.offsetS, half = meta.presence.baseline_window_s / 2;
    sendBaseline({ start_s: center - half, end_s: center + half });
  };
  $("presBaselineClear").onclick = (event) => { event.target.blur(); sendBaseline({}); };
  for (const id of ["presOn", "presOff", "presHoldOn", "presHoldOff"]) $(id).onchange = sendDecision;
  // The header badge shows the call in every view, so the results load right away.
  if (meta.presence) loadPresence();
  $("presBaselineSet").title = meta.presence
    ? `Uses the ${meta.presence.baseline_window_s} s centered on the current video frame`
    : "";
}

function showPresence() {
  if (!pres.loaded) { loadPresence(); return; }
  setPresenceStatus();
  buildPresencePlots();
}

function presencePlotsVisible() {
  return state.mode === "presence" && Object.keys(pres.plots).length > 0;
}

// Called on every frame in every view: keeps the header badge on the cursor.
function updatePresenceBadge() {
  if (pres.loaded) updateBadges();
}

// Redraws the cursor line; the data and axes stay as they are.
function updatePresence() {
  if (!presencePlotsVisible()) return;
  updateBadges();
  for (const plot of Object.values(pres.plots)) plot.redraw(false, false);
}

function applyPresenceOffset() {
  if (!presencePlotsVisible()) return;
  setPresenceStatus();
  buildPresencePlots();
}

function resizePresencePlots() {
  if (!presencePlotsVisible()) return;
  for (const [name, id] of [["decision", "chartDecision"], ["breathing", "chartBreathing"], ["shape", "chartShape"], ["level", "chartLevel"]]) {
    const element = $(id);
    pres.plots[name].setSize({ width: element.clientWidth, height: element.clientHeight });
  }
}
