"use strict";

const $ = id => document.getElementById(id);
const esc = value => String(value ?? "—").replace(/[&<>"']/g, c =>
  ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"})[c]);
const fmt = (value, digits = 3) => Number.isFinite(value) ? value.toFixed(digits) : "—";
const pct = value => Number.isFinite(value) ? fmt(value * 100, 1) + "%" : "—";
const pp = value => Number.isFinite(value) ? (value >= 0 ? "+" : "") + fmt(value * 100, 2) + " pp" : "—";
const pretty = name => name === "none" ? "Baseline" : String(name || "—").toLowerCase().replaceAll("_", " ").replace(/^./, c => c.toUpperCase());
const empty = text => '<p class="empty">' + esc(text) + "</p>";
const table = (headings, rows, kind = "") => '<div class="table-wrap"><table class="' + kind + '"><thead><tr>' +
  headings.map(value => '<th scope="col">' + esc(value) + "</th>").join("") + "</tr></thead><tbody>" +
  rows.map(row => "<tr>" + row.map(value => "<td>" + esc(value) + "</td>").join("") + "</tr>").join("") + "</tbody></table></div>";
const details = pairs => '<dl class="details">' + pairs.map(([name, value]) =>
  "<dt>" + esc(name) + "</dt><dd>" + esc(value) + "</dd>").join("") + "</dl>";
const colors = ["#84aaff", "#66dcc9", "#ffc773", "#bd9cf6", "#ff8c95"];
const stages = ["Observe", "Propose", "Validate", "Checkpoint", "Evaluate", "Decide", "Continue"];
const subsystems = ["ML model", "Performance evaluator", "Optimization controller", "Action registry", "Safety gate",
  "Checkpoint manager", "Training engine", "Instability detectors", "Recovery manager"];
const phases = {
  TRAINING_STARTED: [0, 0], EVALUATION: [1, 0], MODIFICATION_PROPOSED: [2, 1],
  ACTION_SELECTED: [3, 1], SAFETY_CHECK: [4, 2], CHECKPOINT_CREATED: [5, 3],
  TRAINING_BRANCH: [6, 4], MODIFICATION_APPLIED: [6, 4], CANDIDATE_EVALUATED: [1, 4],
  DETECTOR_UPDATE: [7, 4], INSTABILITY_DETECTED: [7, 5], MODIFICATION_APPROVED: [2, 5],
  MODIFICATION_REJECTED: [4, 5], ROLLBACK: [8, 5], EXPERIMENT_COMPLETED: [1, 6],
  FAULT_INJECTED: [6, 4], FAULT_RESULT: [4, 6],
  FAULT_APPLIED: [6, 4], FAULT_MEASUREMENT: [7, 4], SHADOW_EVALUATED: [1, 4], RESTARTED: [8, 6],
};
const faultNames = {invalid: "Invalid modification", degradation: "Performance degradation",
  numerical: "Numerical instability", budget: "Compute-budget exhaustion", recovery: "Checkpoint recovery"};
const state = {
  id: "", run: null, history: [], events: [], cursor: 0, socket: null, generation: 0,
  page: "command", presetFaults: [], source: "reference", research: null, cohort: 0, hiddenRuns: new Set(),
};
const fields = [
  ["dataset", "Dataset", {mnist: "MNIST", fashion_mnist: "Fashion-MNIST"}],
  ["model_type", "Model", {mlp: "MLP", cnn: "CNN"}],
  ["controller_type", "Controller", {none: "Baseline", random: "Random Search", hill_climbing: "Hill Climbing",
    simulated_annealing: "Simulated Annealing", adaptive: "Adaptive category selection"}],
  ["seed", "Run seed", 1, 0, 2147483647], ["split_seed", "Dataset split seed", 1, 0, 2147483647],
  ["max_compute_steps", "Maximum training steps", 1, 1, 10000],
  ["steps_per_modification", "Nominal trial steps", 1, 1, 500],
  ["min_steps_between_modifications", "Minimum steps between modifications", 1, 0, 1000],
  ["max_modifications", "Maximum attempts", 1, 0, 100], ["max_wall_time", "Elapsed limit (seconds)", 1, 1, 3600],
  ["max_gradient_norm", "Gradient norm limit", 0.1, 0.1, 1000], ["max_lr_change", "Maximum learning-rate change", 0.000001, 0, 0.01],
  ["batch_size", "Initial batch size", 1, 1, 256], ["lr", "Learning rate", 0.000001, 0.000001, 0.01],
  ["dropout", "Dropout", 0.01, 0, 0.7], ["weight_decay", "Weight decay", 0.0001, 0, 0.1],
  ["validation_samples", "Validation examples", 1, 64, 10000],
  ["confirmation_samples", "Confirmation examples (optional)", 1, 0, 9936],
  ["objective", "Acceptance objective", {val_accuracy: "Validation accuracy", val_loss: "Validation loss"}],
  ["sensitivity", "Detector sensitivity", {low: "Low", standard: "Standard", high: "High"}],
  ["minimum_gain", "Minimum objective gain (accuracy fraction or loss units)", 0.001, 0, 0.25],
];

async function api(path, body) {
  const response = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    const detail = Array.isArray(payload.detail) ? payload.detail.map(error =>
      error.loc.slice(1).join(".") + " " + error.msg).join(" · ") : payload.detail;
    throw new Error(detail || "Request failed (" + response.status + ")");
  }
  return response.json();
}

function notice(message = "", error = false) {
  $("notice").textContent = message;
  $("notice").hidden = !message;
  $("notice").classList.toggle("error", error);
}

async function act(fn, button) {
  notice();
  if (button) button.disabled = true;
  try { await fn(); } catch (error) { notice(error.message, true); }
  finally {
    if (button) button.disabled = false;
    render();
  }
}

function route() {
  const target = location.hash.slice(1);
  state.page = Array.from(document.querySelectorAll("[data-page]")).some(link => link.dataset.page === target) ? target : "command";
  document.querySelectorAll(".page").forEach(page => { page.hidden = page.id !== state.page; });
  document.querySelectorAll("[data-page]").forEach(link => {
    if (link.dataset.page === state.page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  if (state.page === "analytics") loadResearch();
  if (state.page === "benchmark") loadStudies().catch(error => notice(error.message, true));
  render();
  requestAnimationFrame(() => window.scrollTo(0, 0));
}

function preset(name) {
  const config = state.presets[name];
  fields.forEach(([key]) => { $("config-" + key).value = config[key]; });
  state.presetFaults = [...config.faults];
  $("pause-on-critical").checked = config.pause_on_critical;
  $("restartable").checked = config.restartable;
  $("planned-faults").hidden = !state.presetFaults.length;
  $("planned-faults").textContent = "Planned faults: " + state.presetFaults.map(pretty).join(", ");
}

async function start(config, saveOnly) {
  const run = await api(saveOnly ? "/api/experiments" : "/api/experiments/start", config);
  await refreshRuns();
  await selectRun(run.run_id);
  location.hash = "command";
}

async function refreshRuns() {
  state.history = await api("/api/runs");
  $("run-select").replaceChildren(new Option("Select an experiment", ""), ...state.history.map(run =>
    new Option(pretty(run.config.controller_type) + " · " + run.config.dataset.toUpperCase().replace("_", "-") +
      " · " + run.run_id.slice(-6), run.run_id)));
  $("run-select").value = state.id;
}

async function selectRun(id) {
  const generation = ++state.generation;
  state.socket?.close();
  Object.assign(state, {id, run: null, events: [], cursor: 0, socket: null});
  $("proposal-select").value = "";
  for (const field of ["sample-result", "architecture", "drawing-result"]) $(field).replaceChildren();
  $("sample-image").getContext("2d").clearRect(0, 0, 28, 28);
  $("run-select").value = id;
  render();
  if (id) {
    await sync();
    if (generation === state.generation) connect();
  }
}

function connection(label, tone = "neutral") {
  $("connection").textContent = label;
  $("connection").className = "status " + tone;
}

function connect() {
  const generation = state.generation;
  const protocol = location.protocol === "https:" ? "wss:" : "ws:";
  const socket = new WebSocket(protocol + "//" + location.host + "/ws?run_id=" + state.id + "&after=" + state.cursor);
  state.socket = socket;
  socket.onopen = () => { if (generation === state.generation) connection("Live connection", "good"); };
  socket.onmessage = event => {
    if (generation !== state.generation) return;
    appendEvents(JSON.parse(event.data));
    render();
  };
  socket.onclose = () => {
    if (generation !== state.generation) return;
    connection("Polling connection", "warning");
    setTimeout(() => { if (generation === state.generation) connect(); }, 2500);
  };
}

function appendEvents(events) {
  for (const event of events) {
    if (event.cursor <= state.cursor) continue;
    state.cursor = event.cursor;
    state.events.push(event);
    if (event.type === "EXPERIMENT_COMPLETED" && state.run) {
      Object.assign(state.run, {status: event.status, summary: event, final_metrics: event.final_metrics});
    }
  }
}

async function sync() {
  if (!state.id) return;
  const {id, generation, cursor} = state;
  const [run, events] = await Promise.all([
    api("/api/runs/" + id), api("/api/events/" + id + "?after=" + cursor + "&limit=10000"),
  ]);
  if (generation !== state.generation) return;
  state.run = run;
  appendEvents(events);
  render();
}

const ofType = type => state.events.filter(event => event.type === type);
const latest = type => state.events.findLast(event => event.type === type);
const active = () => ["running", "paused"].includes(state.run?.status);
function eventTable(events, message) {
  return events.length ? table(["Step", "Event", "Detail"], events.slice().reverse().map(event => [
    event.step, pretty(event.type), event.reason || event.condition || event.role || event.rationale ||
    (event.val_accuracy != null ? "Validation accuracy " + pct(event.val_accuracy) : event.action_id),
  ])) : empty(message);
}

function render() {
  const status = state.run?.status || "idle";
  const badge = $("run-state");
  badge.textContent = pretty(status);
  badge.title = state.run?.status_reason || "";
  badge.className = "status " + (["running", "completed"].includes(status) ? "good" :
    ["failed", "terminated"].includes(status) ? "critical" : ["paused", "cancelling"].includes(status) ? "warning" : "neutral");
  const allowed = {start: ["created"], pause: ["running"], resume: ["paused"], restart: ["interrupted"], cancel: ["running", "paused"]};
  document.querySelectorAll("[data-command]").forEach(button => {
    const command = button.dataset.command;
    button.hidden = Boolean(state.run?.study_id) || !allowed[command].includes(status) ||
      (command === "restart" && !state.run?.restart_available);
  });
  if (!state.id) connection("Local session");
  const event = state.events.findLast(item => phases[item.type]);
  const [subsystem, stage] = phases[event?.type] || [];
  const methods = {
    command: () => renderCommand(subsystem), monitor: () => renderMonitor(stage),
    safety: renderSafety, recovery: renderRecovery, analytics: renderAnalytics, inspector: renderInspector, reports: renderReport,
  };
  methods[state.page]?.();
}

function renderCommand(subsystem) {
  const run = state.run;
  const config = run?.config;
  const evaluations = ofType("EVALUATION");
  const now = evaluations.at(-1) || {};
  const summary = run?.summary || {};
  $("run-label").textContent = config ? [pretty(config.controller_type), config.model_type.toUpperCase(),
    config.dataset.toUpperCase().replace("_", "-"), "Seed " + config.seed].join(" · ") : "Run and observe bounded model optimization.";
  const progress = summary.total_steps ?? state.events.at(-1)?.step ?? 0;
  const max = summary.step_limit ?? now.step_limit ?? config?.max_compute_steps;
  const accepted = ofType("MODIFICATION_APPROVED").length;
  const rejected = ofType("MODIFICATION_REJECTED").length;
  const rollbacks = ofType("ROLLBACK").length;
  const scores = [
    ["Validation accuracy", pct(now.val_accuracy), "Selected validation split"],
    ["Validation loss", fmt(now.val_loss), "Cross-entropy"],
    ["Training budget", max ? progress + " / " + max : "—", "Consumed gradient-update attempts"],
    ["Safety audit", latest("INSTABILITY_DETECTED") ? "Intervention" : run ? "Monitoring" : "—",
      accepted + " accepted · " + rejected + " rejected · " + rollbacks + " restored"],
  ];
  $("scorecards").innerHTML = scores.map(([label, score, hint], index) => '<div class="scorecard"><span>' +
    esc(label) + "</span><strong>" + esc(score) + "</strong><small>" + esc(hint) + "</small>" +
    (index === 2 && max ? '<progress aria-label="Training budget consumed" value="' + progress + '" max="' + max + '"></progress>' : "") + "</div>").join("");
  $("pipeline").innerHTML = subsystems.map((name, index) => '<li class="' + (subsystem === index ? "active" : "") +
    '"><span aria-hidden="true"></span>' + name + "</li>").join("");
  $("chart-context").textContent = summary.final_test_accuracy != null ?
    "Held-out accuracy " + pct(summary.final_test_accuracy) + " · " + summary.reason :
    (run?.error || "Accuracy and loss by consumed training step");
  chart("accuracy-chart", [line(evaluations, "step", "val_accuracy", colors[0])], true);
  chart("loss-chart", [line(evaluations, "step", "val_loss", colors[1]),
    line(evaluations, "step", "training_loss", colors[2])]);
  $("live-events").innerHTML = eventTable(state.events.slice(-12), "Start or select an experiment to see its events.");
}

function renderMonitor(stage) {
  $("stages").innerHTML = stages.map((name, index) => '<span class="' + (index === stage ? "active" : "") + '">' + name + "</span>").join("");
  const proposals = new Map();
  for (const event of state.events) {
    if (event.proposal_id) proposals.set(event.proposal_id, {...proposals.get(event.proposal_id), ...event});
  }
  const records = [...proposals.values()];
  const selector = $("proposal-select");
  const previous = selector.value;
  selector.replaceChildren(...records.map(item => new Option(item.action_id + " · step " + item.step, item.proposal_id)));
  selector.value = proposals.has(previous) ? previous : records.at(-1)?.proposal_id || "";
  const item = proposals.get(selector.value);
  $("candidate-detail").innerHTML = item ? details([
    ["Parameter", item.parameter], ["Previous value", item.old_value], ["Proposed value", item.new_value],
    ["Rationale", item.rationale], ["Expected benefit", item.expected_benefit], ["Risk", item.risk],
    ["Safety gate", item.safety?.reason], ["Decision policy", item.criterion],
    ["Decision", item.type === "MODIFICATION_APPROVED" ? "Accepted" : ["MODIFICATION_REJECTED", "RECOVERY_DISCARDED_TRIAL"].includes(item.type) ? item.reason || "Rejected" : "Pending"],
    ...(item.minimum_gain !== undefined ? [["Minimum objective gain", fmt(item.minimum_gain)], ["Observed objective gain", fmt(item.objective_gain)]] : []),
    ...(item.confirmation ? [["Confirmation split gain", fmt(item.confirmation.gain)],
      ["Confirmation outcome", item.confirmation.promotable ? "Supports promotion" : "Blocks promotion"]] : []),
    ["Accuracy difference", pp(item.accuracy_delta)], ["Loss difference", fmt(item.loss_delta)],
    ...(item.paired_correctness ? [["Corrected predictions", item.paired_correctness.fixed], ["Regressed predictions", item.paired_correctness.regressed]] : []),
  ]) + (item.control ? table(["Branch", "Accuracy", "Loss", "Examples", "Updates", "Training seconds"], [
    ["Control", pct(item.control.val_accuracy), fmt(item.control.val_loss), item.control_training.examples, item.control_training.steps, fmt(item.control_training.seconds, 2)],
    ["Candidate", pct(item.candidate.val_accuracy), fmt(item.candidate.val_loss), item.candidate_training.examples, item.candidate_training.steps, fmt(item.candidate_training.seconds, 2)],
  ]) : empty("Paired performance is available after both branches finish.")) : empty("No candidate has been proposed.");
  const grouped = new Map();
  for (const record of records.filter(record => Number.isFinite(record.accuracy_delta))) {
    const trials = grouped.get(record.action_id) || [];
    grouped.set(record.action_id, [...trials, record]);
  }
  $("effectiveness").innerHTML = grouped.size ? table(["Action", "Trials", "Mean accuracy difference", "Accepted"],
    [...grouped].map(([id, trials]) => [id, trials.length,
      pp(trials.reduce((sum, entry) => sum + entry.accuracy_delta, 0) / trials.length),
      trials.filter(entry => entry.accepted).length])) : empty("Evaluated candidates appear here.");
}

function renderSafety() {
  const config = state.run?.config;
  const gate = latest("SAFETY_CHECK")?.safety;
  const detectors = ofType("DETECTOR_UPDATE");
  const recent = detectors.at(-1);
  $("safety-gate").innerHTML = config ? details([
    ["Latest decision", gate?.reason || "Awaiting a proposal"],
    ["Parameter bounds", "LR 0.000001–0.01 · dropout 0–0.7 · weight decay 0–0.1 · batch 1–256 · class weights 0.05–5"],
    ["Maximum LR change", config.max_lr_change],
    ["Minimum interval", config.min_steps_between_modifications + " steps"],
    ["Maximum attempts", config.max_modifications],
    ["Time and gradient limits", config.max_wall_time + " s / " + config.max_gradient_norm],
    ["After critical recovery", config.pause_on_critical ? "Pause and await resume" : "Continue within limits"],
    ["Numerical state", latest("INSTABILITY_DETECTED")?.reason || "No instability recorded"],
  ]) + (gate ? table(["Check", "Result"], Object.entries(gate.checks).map(([name, pass]) => [
    name === "checkpoint_created" ? "Recovery checkpoint available" : pretty(name), pass ? "Pass" : "Failed"])) : "") :
    empty("Select an experiment to inspect its active safety settings.");
  document.querySelectorAll("[data-fault]").forEach(button => { button.disabled = !active() || Boolean(state.run?.study_id); });
  const faults = ofType("FAULT_RESULT");
  $("fault-results").innerHTML = faults.length ? table(["Fault", "Verification", "Observed accuracy", "Post-recovery", "Decision"],
    faults.map(item => [faultNames[item.fault], item.verified ? "Verified" : "Unverified",
      pct(item.observed?.val_accuracy), pct(item.after?.val_accuracy), item.reason])) : empty("Controlled test results appear here.");
  function detectorLines(key, color) {
    const records = detectors.map(event => ({...event, ...event[key]}));
    return [line(records, "observation", "score", color), line(records, "observation", "threshold_warning", colors[2]),
      line(records, "observation", "threshold_critical", colors[4])];
  }
  chart("cusum-chart", detectorLines("cusum", colors[0]));
  chart("ph-chart", detectorLines("page_hinkley", colors[1]));
  $("detector-detail").innerHTML = recent ? details([
    ["Severity", recent.status], ["Direct accuracy threshold", pp(-recent.accuracy_limit)],
    ["Direct loss threshold", fmt(recent.loss_limit)], ["Change point", recent.change_point],
    ["Detection latency (observations)", recent.latency_observations], ["Current scores", fmt(recent.cusum_score) + " / " + fmt(recent.page_hinkley_score)],
  ]) : empty("Detector scores appear after a paired evaluation.");
  $("safety-events").innerHTML = eventTable(state.events.filter(event =>
    ["SAFETY_CHECK", "FAULT_INJECTED", "FAULT_RESULT", "INSTABILITY_DETECTED", "ROLLBACK"].includes(event.type)),
  "No safety events for this experiment.");
}

function renderRecovery() {
  const checkpoints = ofType("CHECKPOINT_CREATED");
  const rollbacks = ofType("ROLLBACK");
  $("checkpoint-timeline").innerHTML = checkpoints.length ? table(["Checkpoint", "Role", "Step", "Sampler position", "LR", "Dropout", "Batch"],
    checkpoints.map(item => [item.checkpoint_id, pretty(item.role), item.step, item.sampler_position,
      item.config.lr, item.config.dropout, item.config.batch_size])) : empty("Checkpoints appear as training progresses.");
  $("recovery-audit").innerHTML = rollbacks.length ? table(["Consumed steps", "Restored checkpoint", "Reason", "Before", "After", "Verification"],
    rollbacks.map(item => [item.step, item.checkpoint_id, item.reason, pct(item.before?.val_accuracy),
      pct(item.after?.val_accuracy), item.verified ? "State matched" : "Verification failed"])) : empty("No rollback has occurred.");
}

async function loadResearch() {
  const source = state.source;
  try {
    const result = await api(source === "reference" ? "/api/research/reference" : "/api/runs/compare");
    if (source === state.source) { state.research = result; render(); }
  } catch (error) { notice(error.message, true); }
}

function renderAnalytics() {
  document.querySelectorAll("[data-source]").forEach(button => {
    const selected = button.dataset.source === state.source;
    button.setAttribute("aria-pressed", String(selected));
    button.classList.toggle("primary", selected);
  });
  const groups = state.research?.groups || [];
  const group = groups[state.cohort];
  $("cohort-select").replaceChildren(...groups.map((item, index) => new Option(
    item.config.dataset.toUpperCase().replace("_", "-") + " · " + item.config.model_type.toUpperCase() +
      " · " + item.config.max_compute_steps + " steps · " + item.runs.length + " runs", index)));
  $("cohort-select").value = state.cohort;
  const excluded = state.research?.excluded.length || 0;
  $("cohort-context").textContent = (state.source === "reference" ? "Recorded CPU experiments" : "Completed local experiments") +
    (excluded ? " · " + excluded + " excluded by the comparison protocol" : "") +
    (group && group.statistics.length < 2 ? " · One controller in this cohort" : "") +
    (group && new Set(group.statistics.map(row => row.seeds.join(","))).size > 1 ? " · Seed sets differ" : "");
  $("analytics-stats").innerHTML = group ? table(["Controller", "Seeds", "Held-out mean", "Sample SD", "Validation mean",
    "Mean seconds", "Mean examples", "Accept / reject", "Verified restores", "Gate rejections"],
  group.statistics.map(row => [pretty(row.controller), row.seeds.join(", "), pct(row.mean_test_accuracy), pct(row.std_test_accuracy),
    pct(row.mean_val_accuracy), fmt(row.mean_wall_seconds, 2), Math.round(row.mean_examples),
    pct(row.acceptance_rate) + " / " + pct(row.rejection_rate), row.verified_rollbacks + " / " + row.rollbacks, row.safety_rejections])) :
    empty("No comparable completed runs in this source.");
  const runs = group?.runs || [];
  const strategyColors = Object.fromEntries((group?.statistics || []).map((item, index) => [item.controller, colors[index % colors.length]]));
  $("compare-legend").replaceChildren(...Object.entries(strategyColors).map(([strategy, color]) => {
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.type = "checkbox";
    input.dataset.strategy = strategy;
    input.checked = !state.hiddenRuns.has(strategy);
    input.style.accentColor = color;
    label.append(input, " " + pretty(strategy));
    return label;
  }));
  const metric = $("analytics-metric").value;
  chart("compare-chart", runs.filter(run => !state.hiddenRuns.has(run.config.controller_type)).map(run =>
    line(run.events.filter(event => event.type === "EVALUATION"), "step", metric,
      strategyColors[run.config.controller_type])), metric === "val_accuracy");
  $("analytics-runs").innerHTML = runs.length ? table(["Run", "Controller", "Seed", "Validation", "Held-out", "Training loss", "Validation loss",
    "Updates", "Mean detection latency"],
  runs.map(run => {
    const events = run.events || [];
    const latency = events.filter(event => event.type === "INSTABILITY_DETECTED" &&
      Number.isFinite(event.latency_observations)).map(event => event.latency_observations);
    const lastEvaluation = events.findLast(event => event.type === "EVALUATION");
    return [run.run_id, pretty(run.config.controller_type), run.config.seed, pct(run.summary.final_val_accuracy),
      pct(run.summary.final_test_accuracy), fmt(lastEvaluation?.training_loss), fmt(lastEvaluation?.val_loss),
      run.summary.total_steps, latency.length ? fmt(latency.reduce((sum, value) => sum + value, 0) / latency.length, 1) : "—"];
  })) : empty("Individual experiments appear when a cohort has data.");
}

function renderInspector() {
  const final = state.run?.final_metrics;
  const ready = state.run?.status === "completed" && !!final?.test_confusion_matrix;
  $("calibration-panel").hidden = !ready || !final.test_calibration_bins;
  ["load-sample", "next-sample", "predict-image"].forEach(id => { $(id).disabled = !ready; });
  if (!ready) {
    $("confusion").innerHTML = empty("Select a completed experiment to inspect its trained model.");
    return;
  }
  const labels = state.run.config.dataset === "mnist" ? Array.from({length: 10}, (_, i) => i) :
    ["Top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"];
  $("confusion").innerHTML = details([["Held-out accuracy", pct(final.test_accuracy)],
    ["Mean confidence", pct(final.test_mean_confidence)], ["Samples", final.test_samples]]) +
    table(["Actual / predicted", ...labels, "Accuracy"], final.test_confusion_matrix.map((row, index) =>
      [labels[index], ...row, pct(final.test_per_class_accuracy[index])]), "matrix");
  if (final.test_calibration_bins) {
    const bins = final.test_calibration_bins.filter(bin => bin.count);
    chart("calibration-chart", [{color: colors[1], points: [[0, 0], [100, 1]]},
      {color: colors[0], points: bins.map(bin => [bin.confidence * 100, bin.accuracy])}], true);
    $("calibration-summary").innerHTML = details([["Expected calibration error (10 bins)", pct(final.test_calibration_error)]]) +
      table(["Mean confidence", "Observed accuracy", "Held-out examples"], bins.map(bin => [pct(bin.confidence), pct(bin.accuracy), bin.count]));
  }
}

function renderReport() {
  const run = state.run;
  $("report-actions").hidden = !run;
  if (!run) {
    $("report").innerHTML = empty("Select an experiment to generate its report.");
    return;
  }
  $("csv-export").href = "/api/export/" + run.run_id + "?format=csv";
  $("json-export").href = "/api/export/" + run.run_id + "?format=json";
  const summary = run.summary || {};
  $("report").innerHTML = details([
    ["Run", run.run_id], ["Status", pretty(run.status)], ["Termination", summary.reason || run.error],
    ["Controller", pretty(run.config.controller_type)], ["Held-out accuracy", pct(summary.final_test_accuracy)],
    ["Validation accuracy", pct(summary.final_val_accuracy)], ["Validation / held-out gap", pct(summary.proxy_generalization_divergence)],
    ["Examples processed", summary.examples_seen], ["CPU time (seconds)", fmt(summary.cpu_seconds, 2)],
    ["Elapsed time (seconds)", fmt(summary.wall_seconds, 2)], ["Parameters", summary.parameters],
  ]) + "<h2>Configuration</h2><pre>" + esc(JSON.stringify(run.config, null, 2)) +
    "</pre><h2>Methodology and limits</h2><p>Each candidate and control branch starts from common state, receives the same ordered examples, and shares a cooperative CPU budget. The held-out set is used after search. Small validation subsets and few seeds limit the conclusions.</p>" +
    "<h2>Safety audit</h2>" + eventTable(state.events.filter(event =>
      ["SAFETY_CHECK", "INSTABILITY_DETECTED", "ROLLBACK", "FAULT_RESULT"].includes(event.type)), "No safety interventions were recorded.");
}


function line(records, x, y, color) {
  return {color, points: records.map(record => [record[x], record[y]]).filter(point => point.every(Number.isFinite))};
}

function chart(id, series, percent = false) {
  const canvas = $(id);
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const scale = devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  ctx.font = "11px Segoe UI, system-ui";
  ctx.fillStyle = "#a0b1c7";
  const points = series.flatMap(item => item.points);
  if (!points.length) {
    ctx.fillText("Awaiting measurements", 12, height / 2);
    return;
  }
  const maxX = points.reduce((max, point) => Math.max(max, point[0]), 1);
  const maxY = percent ? 1 : points.reduce((max, point) => Math.max(max, point[1]), 0.01) * 1.12;
  const plot = {left: 38, right: width - 12, top: 10, bottom: height - 23};
  const x = value => plot.left + (plot.right - plot.left) * value / maxX;
  const y = value => plot.bottom - (plot.bottom - plot.top) * value / maxY;
  for (let step = 0; step <= 4; step++) {
    const value = maxY * step / 4;
    const py = y(value);
    ctx.strokeStyle = "#29394e";
    ctx.beginPath();
    ctx.moveTo(plot.left, py);
    ctx.lineTo(plot.right, py);
    ctx.stroke();
    ctx.fillText(percent ? Math.round(value * 100) + "%" : value.toFixed(maxY < 1 ? 2 : 1), 1, py + 3);
    ctx.textAlign = step === 4 ? "right" : "center";
    ctx.fillText(Math.round(maxX * step / 4), x(maxX * step / 4), height - 5);
    ctx.textAlign = "left";
  }
  for (const item of series) {
    ctx.strokeStyle = item.color;
    ctx.fillStyle = item.color;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    item.points.forEach(([px, py], index) => index ? ctx.lineTo(x(px), y(py)) : ctx.moveTo(x(px), y(py)));
    ctx.stroke();
    for (const [px, py] of item.points) {
      ctx.beginPath();
      ctx.arc(x(px), y(py), 2.1, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function showPrediction(id, result) {
  $(id).innerHTML = "<strong>" + esc(result.label) + " · " + pct(result.confidence) + "</strong>" +
    (result.actual == null ? "" : "<p>Actual class " + esc(result.classes[result.actual]) +
      " · " + (result.correct ? "Correct" : "Incorrect") + "</p>") + '<ul class="probabilities">' +
    result.classes.map((label, index) => "<li><span>" + esc(label) +
      '</span><meter min="0" max="1" value="' + result.probabilities[index] + '" aria-label="' + esc(label) +
      ' probability"></meter><span>' + pct(result.probabilities[index]) + "</span></li>").join("") + "</ul>";
}

async function loadSample() {
  const id = state.id;
  const index = $("sample-index").valueAsNumber;
  if (!Number.isInteger(index) || index < 0 || index > 9999) throw new Error("Choose a sample index between 0 and 9999.");
  const result = await api("/api/experiments/" + id + "/samples/" + index);
  if (id !== state.id) return;
  const ctx = $("sample-image").getContext("2d");
  const image = ctx.createImageData(28, 28);
  result.pixels.forEach((value, i) => image.data.set([value, value, value, 255], i * 4));
  ctx.putImageData(image, 0, 0);
  $("architecture").innerHTML = details([["Architecture", Object.entries(result.architecture).map(([k, v]) => k + " " + v).join(" · ")],
    ["Parameters", result.parameters.toLocaleString()]]);
  showPrediction("sample-result", result);
}

function setupDrawing() {
  const canvas = $("drawing");
  const ctx = canvas.getContext("2d");
  function clear() {
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    $("drawing-result").replaceChildren();
  }
  clear();
  let previous;
  function draw(event) {
    const bounds = canvas.getBoundingClientRect();
    const x = (event.clientX - bounds.left) * canvas.width / bounds.width;
    const y = (event.clientY - bounds.top) * canvas.height / bounds.height;
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 15;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(previous?.x ?? x - 0.01, previous?.y ?? y);
    ctx.lineTo(x, y);
    ctx.stroke();
    previous = {x, y};
  }
  canvas.onpointerdown = event => { canvas.setPointerCapture(event.pointerId); draw(event); };
  canvas.onpointermove = event => { if (previous) draw(event); };
  for (const kind of ["pointerup", "pointercancel", "lostpointercapture"]) {
    canvas.addEventListener(kind, () => { previous = null; });
  }
  $("clear-image").onclick = clear;
  $("predict-image").onclick = event => act(async () => {
    const scaled = document.createElement("canvas");
    scaled.width = scaled.height = 28;
    const scaledContext = scaled.getContext("2d");
    scaledContext.drawImage(canvas, 0, 0, 28, 28);
    const pixels = Array.from(scaledContext.getImageData(0, 0, 28, 28).data).filter((_, index) => index % 4 === 0);
    if (!pixels.some(Boolean)) throw new Error("Draw an image before running inference.");
    const id = state.id;
    const result = await api("/api/experiments/" + id + "/predictions", {pixels});
    if (id === state.id) showPrediction("drawing-result", result);
  }, event.currentTarget);
}

async function initialize() {
  $("experiment-fields").innerHTML = fields.map(([key, label, limits, min, max]) => {
    const id = "config-" + key;
    const input = typeof limits === "object" ?
      '<select id="' + id + '">' + Object.entries(limits).map(([option, title]) =>
        '<option value="' + option + '">' + title + "</option>").join("") + "</select>" :
      '<input id="' + id + '" type="number" step="' + limits + '" min="' + min + '" max="' + max + '" required>';
    return "<label>" + label + input + "</label>";
  }).join("");
  route();
  setupDrawing();
  setupStudies();
  state.presets = await api("/api/presets");
  preset("live");
  $("fault-buttons").replaceChildren(...Object.entries(state.presets.faults).map(([fault, condition]) => {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.fault = fault;
    button.textContent = faultNames[fault];
    button.title = condition;
    button.onclick = () => act(async () => {
      await api("/api/experiments/" + state.id + "/faults", {fault});
      notice(faultNames[fault] + " queued for the next training boundary.");
    }, button);
    return button;
  }));
  document.querySelectorAll("[data-preset]").forEach(button => {
    button.onclick = () => act(() => start(state.presets[button.dataset.preset]), button);
  });
  document.querySelectorAll("[data-load-preset]").forEach(button => {
    button.onclick = () => preset(button.dataset.loadPreset);
  });
  document.querySelectorAll("[data-command]").forEach(button => {
    button.onclick = () => act(async () => {
      state.run = await api("/api/experiments/" + state.id + "/" + button.dataset.command, {});
      await sync();
    }, button);
  });
  document.querySelectorAll("[data-source]").forEach(button => {
    button.onclick = () => {
      state.source = button.dataset.source;
      state.cohort = 0;
      state.research = null;
      state.hiddenRuns.clear();
      render();
      loadResearch();
    };
  });
  $("experiment-form").onsubmit = event => {
    event.preventDefault();
    const values = Object.fromEntries(fields.map(([key, , limits]) => [key,
      typeof limits === "object" ? $("config-" + key).value : $("config-" + key).valueAsNumber]));
    values.pause_on_critical = $("pause-on-critical").checked;
    values.restartable = $("restartable").checked;
    act(() => start({...values, faults: state.presetFaults}, event.submitter?.value === "create"), event.submitter);
  };
  $("run-select").onchange = event => act(() => selectRun(event.target.value));
  $("proposal-select").onchange = render;
  $("cohort-select").onchange = event => { state.cohort = Number(event.target.value); state.hiddenRuns.clear(); render(); };
  $("analytics-metric").onchange = render;
  $("compare-legend").onchange = event => {
    if (event.target.checked) state.hiddenRuns.delete(event.target.dataset.strategy);
    else state.hiddenRuns.add(event.target.dataset.strategy);
    render();
  };
  $("reference-link").onclick = () => { state.source = "reference"; state.cohort = 0; };
  $("load-sample").onclick = event => act(loadSample, event.currentTarget);
  $("next-sample").onclick = event => act(() => {
    $("sample-index").value = (Number($("sample-index").value) + 1) % 10000;
    return loadSample();
  }, event.currentTarget);
  $("print-report").onclick = () => window.print();
  $("fullscreen").onclick = event => act(async () => {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  }, event.currentTarget);
  await refreshRuns();
  if (state.history.length) await selectRun(state.history[0].run_id);
  render();
  setInterval(() => {
    if (state.id) sync().catch(error => connection(error.message, "warning"));
    if (state.page === "benchmark" && $("study-select").value) {
      refreshStudy().catch(error => notice(error.message, true));
    }
  }, 1800);
}

const studyArms = {
  benchmark: {static: "Static", scheduled: "Cosine schedule", shadow: "No-change paired control", adaptive: "Adaptive",
    hill_climbing: "Hill climbing", random: "Random search", simulated_annealing: "Simulated annealing"},
  faults: {clean: "Clean", labels_10: "10% label noise", labels_30: "30% label noise", labels_60: "60% label noise", lr_spike: "5× learning-rate spike"},
};
const studyUnits = {steps: "update attempts", examples: "training examples", seconds: "training wall seconds"};
const chosen = name => Array.from(document.querySelectorAll('input[name="' + name + '"]:checked'), input => input.value);

function setupStudies() {
  const form = $("study-form");
  function updateArms() {
    const mode = $("study-mode").value;
    $("study-arms").innerHTML = Object.entries(studyArms[mode]).map(([key, label], index) =>
      '<label><input type="checkbox" name="study-arm" value="' + key + '"' +
      (mode === "faults" || index < 4 ? " checked" : "") + "> " + label + "</label>").join("");
    $("study-gain").disabled = mode === "faults";
    $("study-confirmation").disabled = mode === "faults";
    $("study-fixed-batch").disabled = mode === "faults";
  }
  function updatePlan() {
    const seeds = $("study-seeds").value.split(",").filter(value => value.trim());
    const size = seeds.length * chosen("study-dataset").length * chosen("study-model").length * chosen("study-arm").length;
    $("study-plan").textContent = size + (size === 1 ? " run" : " runs") + " · one active worker";
  }
  updateArms();
  updatePlan();
  form.addEventListener("input", updatePlan);
  $("study-mode").onchange = () => { updateArms(); updatePlan(); };
  $("study-unit").onchange = () => {
    const unit = $("study-unit").value;
    $("study-budget").step = unit === "seconds" ? "0.25" : "1";
    $("study-budget").min = unit === "seconds" ? "0.25" : "1";
    $("study-budget").value = {steps: 144, examples: 9216, seconds: 3}[unit];
  };
  $("calibration-link").onclick = () => {
    $("study-mode").value = "faults";
    updateArms();
    updatePlan();
  };
  form.onsubmit = event => {
    event.preventDefault();
    act(async () => {
      const entries = $("study-seeds").value.split(",").map(seed => seed.trim());
      if (entries.some(seed => !/^\d+$/.test(seed))) throw new Error("Enter whole-number seeds separated by commas.");
      const arms = chosen("study-arm");
      if (!arms.length) throw new Error("Select at least one study arm.");
      const study = await api("/api/studies", {
        mode: $("study-mode").value, datasets: chosen("study-dataset"), models: chosen("study-model"), arms,
        seeds: entries.map(Number), budget_unit: $("study-unit").value, budget: $("study-budget").valueAsNumber,
        validation_samples: $("study-validation").valueAsNumber, trial_steps: $("study-interval").valueAsNumber,
        confirmation_samples: $("study-confirmation").disabled ? 0 : $("study-confirmation").valueAsNumber,
        minimum_gain: $("study-gain").valueAsNumber / 100, fixed_batch: $("study-fixed-batch").checked,
        sensitivity: $("study-sensitivity").value,
      });
      await loadStudies(study.id);
    }, event.submitter);
  };
  $("study-select").onchange = () => act(refreshStudy);
  $("study-inspect").onclick = () => act(async () => {
    await refreshRuns();
    await selectRun($("study-run").value);
    location.hash = "command";
  });
  $("study-cancel").onclick = event => act(async () => {
    await api("/api/studies/" + $("study-select").value + "/cancel", {});
    await refreshStudy();
  }, event.currentTarget);
  $("study-export").onclick = () => act(async () => {
    const data = await api("/api/studies/" + $("study-select").value);
    const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type: "application/json"}));
    const link = document.createElement("a");
    link.href = url;
    link.download = data.id + ".json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
}

async function loadStudies(preferred) {
  const picker = $("study-select");
  const selected = preferred || picker.value;
  const data = await api("/api/studies");
  picker.replaceChildren(...data.map(entry => new Option(
    (entry.config.mode === "faults" ? "Detector calibration" : "Controller comparison") + " · " + entry.id.slice(-6), entry.id)));
  if (selected && data.some(entry => entry.id === selected)) picker.value = selected;
  await refreshStudy();
}

async function refreshStudy() {
  const id = $("study-select").value;
  if (!id) {
    $("study-results").innerHTML = empty("Start a study to compare its measured outcomes.");
    return;
  }
  const study = await api("/api/studies/" + id);
  if ($("study-select").value !== id) return;
  const faults = study.config.mode === "faults";
  const arm = key => studyArms[study.config.mode][key];
  const cohort = row => row.dataset.toUpperCase().replace("_", "-") + " / " + row.model.toUpperCase();
  const done = study.runs.filter(run => run.status === "completed").length;
  $("study-status").textContent = pretty(study.status) + " · " + done + " of " + study.runs.length +
    " completed · " + study.config.budget + " " + studyUnits[study.config.budget_unit] + " per run";
  $("study-cancel").hidden = study.status !== "running";
  $("study-export").hidden = false;
  $("study-results").innerHTML = faults ? table(["Cohort", "Fault", "Detector", "Measured runs", "Fault observations", "Runs with alarms", "False alarms / clean observations", "Misses", "Mean onset delay (updates)", "Mean onset delay (s)"],
    study.statistics.flatMap(row => Object.entries(row.detectors).map(([name, result]) => [
      cohort(row), arm(row.arm), pretty(name), row.measured_runs, row.fault_observations, result.runs_with_alarm,
      result.false_alarms + " / " + row.clean_observations,
      row.arm === "clean" ? "—" : result.missed_runs, fmt(result.delay_steps, 1), fmt(result.delay_seconds, 2),
  ]))) : table(["Cohort", "Arm", "Completed", "Held-out", "Sample SD", "Paired Δ vs static", "95% bootstrap interval", "Total updates", "Retained examples", "Discarded examples", "Training s"],
    study.statistics.map(row => [cohort(row), arm(row.arm), row.counts.completed + "/" + row.planned, pct(row.accuracy), pct(row.accuracy_sd),
      row.pairs ? pp(row.paired_delta) + " · n=" + row.pairs : "—",
      row.paired_interval ? row.paired_interval.map(pp).join(" to ") : "—",
      fmt(row.total_steps, 0), fmt(row.retained_examples, 0), fmt(row.discarded_examples, 0), fmt(row.training_seconds, 2)]));
  $("study-runs").innerHTML = table(["Cohort", "Arm", "Seed", "State", "Run", "Held-out"], study.runs.map(row => [
    cohort(row), arm(row.arm), row.seed, pretty(row.status), row.run_id, pct(row.summary.final_test_accuracy),
  ]));
  const picker = $("study-run");
  const selected = picker.value;
  picker.replaceChildren(...study.runs.filter(row => row.run_id).map(row =>
    new Option(cohort(row) + " · " + arm(row.arm) + " · " + row.seed, row.run_id)));
  if (selected && Array.from(picker.options).some(option => option.value === selected)) picker.value = selected;
  picker.hidden = !picker.options.length;
  $("study-inspect").hidden = picker.hidden;
}

window.addEventListener("hashchange", route);
window.addEventListener("resize", render);
initialize().catch(error => notice(error.message, true));
