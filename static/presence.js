// Presence vs empty room: a badge in the header and a strip over the whole session.
// Loaded before app.js and uses its state and helpers, only from inside functions.
// Window times are CSI time: adding state.offsetS places them on the video's clock.
"use strict";

const PRESENCE_COLORS = { present: "#e09a2b", empty: "#34506e", unknown: "#2b2b29", score: "#f2f1ed", calibration: "rgba(57, 135, 229, 0.35)" };
const STRIP_SCORE_MAX = 3;  // the score line tops out at this many times the enter threshold

const pr = { result: null, error: "", busy: false, settings: null };

function presenceIndexAt(time) {
  const t = pr.result && pr.result.t;
  if (!t || !t.length) return -1;
  const query = time - state.offsetS;
  const hop = t.length > 1 ? t[1] - t[0] : 1;
  const index = nearest(t, query);
  return Math.abs(t[index] - query) <= hop ? index : -1;
}

function sessionEnd() {
  return Math.max(frameT[frameT.length - 1], csiT[csiT.length - 1] + state.offsetS);
}

function drawPresence() {
  const { ctx, width, height } = prepareCanvas($("presenceStrip"));
  const end = Math.max(1e-6, sessionEnd());
  const toX = (time) => (time / end) * width;
  if (!pr.result) {
    ctx.fillStyle = COLORS.muted;
    ctx.textAlign = "left";
    ctx.fillText(pr.error || (pr.busy ? "Computing presence..." : ""), 6, height / 2);
    drawStripCursor(ctx, toX, height);
    return;
  }
  const { t, state: states, score, thresholds, calibration } = pr.result;
  const hop = t.length > 1 ? t[1] - t[0] : 0.5;
  const bandTop = height - 12;

  // Calibration stretch, behind everything.
  ctx.fillStyle = PRESENCE_COLORS.calibration;
  ctx.fillRect(toX(calibration.start_s + state.offsetS), 0, toX(calibration.end_s - calibration.start_s), bandTop);

  // State band along the bottom.
  for (let i = 0; i < t.length; i++) {
    ctx.fillStyle = states[i] === 1 ? PRESENCE_COLORS.present : states[i] === 0 ? PRESENCE_COLORS.empty : PRESENCE_COLORS.unknown;
    const x0 = toX(t[i] - hop / 2 + state.offsetS), x1 = toX(t[i] + hop / 2 + state.offsetS);
    ctx.fillRect(x0, bandTop, Math.max(1, x1 - x0 + 0.5), 12);
  }

  // Score line with the two thresholds, above the band.
  const top = STRIP_SCORE_MAX * Math.max(thresholds.enter, 1);
  const toY = (value) => bandTop - 2 - (Math.min(top, Math.max(0, value)) / top) * (bandTop - 4);
  ctx.strokeStyle = COLORS.line;
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 3]);
  for (const level of [thresholds.enter, thresholds.exit]) {
    ctx.beginPath(); ctx.moveTo(0, Math.round(toY(level)) + 0.5); ctx.lineTo(width, Math.round(toY(level)) + 0.5); ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.strokeStyle = PRESENCE_COLORS.score;
  ctx.beginPath();
  let drawing = false;
  for (let i = 0; i < t.length; i++) {
    if (score[i] === null) { drawing = false; continue; }
    const x = toX(t[i] + state.offsetS), y = toY(score[i]);
    if (drawing) ctx.lineTo(x, y); else ctx.moveTo(x, y);
    drawing = true;
  }
  ctx.stroke();
  drawStripCursor(ctx, toX, height);
}

function drawStripCursor(ctx, toX, height) {
  ctx.fillStyle = COLORS.cursor;
  ctx.fillRect(Math.round(toX(cursorTime())) - 1, 0, 2, height);
}

function updatePresenceBadge() {
  const badge = $("presenceBadge");
  const index = presenceIndexAt(cursorTime());
  const value = index < 0 ? -1 : pr.result.state[index];
  badge.dataset.state = value === 1 ? "present" : value === 0 ? "empty" : "unknown";
  badge.textContent = value === 1 ? "PRESENCE" : value === 0 ? "NO PRESENCE" : "--";
  const score = index < 0 ? null : pr.result.score[index];
  $("presenceScore").textContent = score === null ? "" : `score ${score.toFixed(1)}`;
}

// --- Settings --------------------------------------------------------------------------
function fillPresenceForm(settings, calibration) {
  $("calStart").value = calibration.start_s.toFixed(1);
  $("calEnd").value = calibration.end_s.toFixed(1);
  $("presEnter").value = settings.enter_threshold;
  $("presExit").value = settings.exit_threshold;
  $("presMinOn").value = settings.min_on_s;
  $("presMinOff").value = settings.min_off_s;
  for (const name of ["motion", "breathing", "profile"]) $(`feat_${name}`).checked = settings.features.includes(name);
}

function readPresenceForm() {
  return {
    calibration_start_s: Number($("calStart").value),
    calibration_end_s: Number($("calEnd").value),
    enter_threshold: Number($("presEnter").value),
    exit_threshold: Number($("presExit").value),
    min_on_s: Number($("presMinOn").value),
    min_off_s: Number($("presMinOff").value),
    features: ["motion", "breathing", "profile"].filter((name) => $(`feat_${name}`).checked),
  };
}

async function loadPresence(settings) {
  pr.busy = true;
  $("presenceStatus").textContent = "computing...";
  queueRender();
  try {
    const response = settings
      ? await fetch("api/presence", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(settings) })
      : await fetch("api/presence");
    const body = await response.json();
    if (!response.ok) {
      const detail = typeof body.detail === "string" ? body.detail : "invalid settings";
      throw new Error(detail);
    }
    pr.result = body;
    pr.error = "";
    fillPresenceForm(body.settings, body.calibration);
    const missing = ["motion", "breathing", "profile"].filter((name) => body.settings.features.includes(name) && !body.enabled.includes(name));
    $("presenceStatus").textContent = `calibrated on ${body.calibration.n_windows} windows` +
      (missing.length ? ` · ${missing.join(", ")} not calibrated (stretch too short or too close to the start)` : "");
  } catch (error) {
    pr.error = `Presence: ${error.message}`;
    $("presenceStatus").textContent = error.message;
  } finally {
    pr.busy = false;
    queueRender();
  }
}

function initPresence() {
  $("presenceApply").onclick = () => loadPresence(readPresenceForm());
  $("presenceMarkEmpty").onclick = () => {
    // The 30 s from the current video time, in CSI time.
    const start = Math.max(0, cursorTime() - state.offsetS);
    $("calStart").value = start.toFixed(1);
    $("calEnd").value = (start + 30).toFixed(1);
  };
  $("presenceStrip").addEventListener("click", (event) => {
    const box = event.target.getBoundingClientRect();
    const time = ((event.clientX - box.left) / box.width) * sessionEnd();
    video.pause();
    state.pinnedCsi = null;
    seekToFrame(nearest(frameT, time));
  });
  $("presenceStrip").addEventListener("mousemove", (event) => {
    const box = event.target.getBoundingClientRect();
    const time = ((event.clientX - box.left) / box.width) * sessionEnd();
    const index = presenceIndexAt(time);
    if (index < 0) { $("presenceHover").textContent = `${time.toFixed(1)} s`; return; }
    const { score, z } = pr.result;
    const parts = ["motion", "breathing", "profile"].map((name) => `${name} ${z[name][index] === null ? "--" : z[name][index].toFixed(1)}`);
    $("presenceHover").textContent = `${time.toFixed(1)} s · score ${score[index] === null ? "--" : score[index].toFixed(1)} · ${parts.join(" · ")}`;
  });
  $("presenceStrip").addEventListener("mouseleave", () => { $("presenceHover").textContent = ""; });
  loadPresence(null);
}
