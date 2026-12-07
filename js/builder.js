// Builder UI: palette, stack, live energy. Engine: arch.js + models.js.
// Also drives the breakdown charts, the activation swap and the Pareto chart.
import { BRICKS, PALETTE, analyse, canAdd, countActivation, defaults, shapeText, swapActivation, tips } from "./arch.js";
import { estimate, loadModels, trainingDistance } from "./models.js";
import { BATCH_SIZES, DEFAULT_BATCH, DEFAULT_INPUT, DEFAULT_PRESET, INPUT_CHANNELS, INPUT_SIZES, PRESETS } from "./presets.js";
import { $, CATEGORY, CATEGORY_LABEL, el, formatCount, formatEnergy, sig } from "./ui.js";
import { renderBreakdown } from "./charts.js";
import { loadBenchmarks, renderPareto } from "./pareto.js";
import { renderEasy } from "./easy.js";

const STORAGE_KEY = "wattlayer-explorer:builder";
const MODE_KEY = "wattlayer-explorer:mode"; // "easy" (default) or "advanced"
const categoryOf = (type) => (BRICKS[type]?.block ? "block" : CATEGORY[type]);
const FAR = 2; // σ from the training mean before a feature gets a marker

let models = null;
let benchmarks = null;
let mode = "easy";
let state = null; // {input, batch, preset: key|null, stack: [{id, type, params}], selected: id|null}
const openDetails = new Set();
let nextId = 1;
let dragFrom = null;

// ---------- State ----------
function withIds(stack) {
  return stack.map((b) => ({ id: nextId++, type: b.type, params: { ...b.params } }));
}

function loadState() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY));
    if (saved && Array.isArray(saved.stack) && saved.stack.every((b) => BRICKS[b.type])) {
      return {
        input: { ...DEFAULT_INPUT, ...saved.input, kind: "image" },
        batch: BATCH_SIZES.includes(saved.batch) ? saved.batch : DEFAULT_BATCH,
        preset: PRESETS[saved.preset] ? saved.preset : null,
        stack: withIds(saved.stack),
        selected: null,
      };
    }
  } catch (e) { /* no saved state */ }
  return presetState(DEFAULT_PRESET, { ...DEFAULT_INPUT }, DEFAULT_BATCH);
}

function presetState(key, input, batch) {
  return { input, batch, preset: key, stack: withIds(PRESETS[key].build()), selected: null };
}

function saveState() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({
      input: state.input, batch: state.batch, preset: state.preset,
      stack: state.stack.map(({ type, params }) => ({ type, params })),
    }));
  } catch (e) { /* storage unavailable */ }
}

function update() {
  saveState();
  render();
}

// Any change to the layers: the network is no longer the loaded architecture.
function updateStack() {
  state.preset = null;
  update();
}

// ---------- Formatting ----------
function trainingText(stats) {
  if (stats.space === "log") {
    return `≈ ${formatCount(Math.exp(stats.mean))} ×/÷ ${sig(Math.exp(stats.std))}`;
  }
  return `${formatCount(stats.mean)} ± ${formatCount(stats.std)}`;
}

// ---------- Rendering ----------
function render() {
  const analysis = analyse(state.stack, state.input);
  const rows = analysis.items.flatMap((it) => it.rows ?? []);
  const result = analysis.valid && rows.length ? estimate(models, rows, state.batch) : null;

  // Map row energies back to their brick.
  let k = 0;
  const perItem = analysis.items.map((it) => (it.rows ?? []).map(() => (result ? result.energies[k++] : null)));

  renderMode();
  if (mode === "easy") {
    renderEasy($("#builder-easy"), {
      analysis, result, perItem, state,
      onPreset: (key) => { openDetails.clear(); Object.assign(state, presetState(key, { ...DEFAULT_INPUT }, state.batch)); update(); },
      onBatch: (b) => { state.batch = b; update(); },
    });
  } else {
    renderControls(analysis, result);
    renderPalette(analysis);
    renderStack(analysis, perItem);
    renderTotal(analysis, result);
  }

  const ok = state.stack.length > 0 && analysis.valid;
  renderBreakdown($("#breakdown-charts"), ok ? { rows, result, label: networkLabel(), batch: state.batch } : null);
  renderSwap(ok);
  if (benchmarks) {
    renderPareto($("#pareto-chart"), benchmarks, {
      batch: state.batch,
      onBatch: (b) => { state.batch = b; update(); },
      built: ok ? { energy: result.total, label: networkLabel(), preset: state.preset, input: state.input } : null,
    });
  }
}

function renderMode() {
  $("#builder-easy").hidden = mode !== "easy";
  $("#builder-advanced").hidden = mode !== "advanced";
  for (const [id, m] of [["mode-easy", "easy"], ["mode-advanced", "advanced"]]) {
    const b = $(`#${id}`);
    b.classList.toggle("active", mode === m);
    b.setAttribute("aria-checked", String(mode === m));
  }
}

function setMode(m) {
  mode = m;
  try { localStorage.setItem(MODE_KEY, m); } catch (e) { /* storage unavailable */ }
  render();
}

function networkLabel() {
  return state.preset ? PRESETS[state.preset].label : "Custom network";
}

// ---------- ReLU <-> GELU ----------
function renderSwap(ok) {
  const root = $("#swap");
  if (!ok) {
    root.replaceChildren(el("p", { class: "total-empty" }, "Build a valid network in the builder to compare activations."));
    return;
  }
  const relu = countActivation(state.stack, "ReLU");
  const gelu = countActivation(state.stack, "GELU");
  if (!relu && !gelu) {
    root.replaceChildren(el("p", { class: "total-empty" }, "This network has no ReLU or GELU activation to swap."));
    return;
  }
  const [from, to] = relu ? ["ReLU", "GELU"] : ["GELU", "ReLU"];
  const swapped = swapActivation(state.stack, from, to);
  const before = totalOf(state.stack);
  const after = totalOf(swapped);
  const delta = (100 * (after - before)) / before;
  root.replaceChildren(
    el("div", { class: "swap-row" },
      el("div", { class: "swap-cell" },
        el("span", { class: "energy-badge-label" }, `With ${from}`),
        el("span", { class: "swap-value" }, formatEnergy(before))),
      el("span", { class: "swap-arrow", "aria-hidden": "true" }, "→"),
      el("div", { class: "swap-cell" },
        el("span", { class: "energy-badge-label" }, `With ${to}`),
        el("span", { class: "swap-value" }, formatEnergy(after))),
      el("div", { class: "swap-cell" },
        el("span", { class: "energy-badge-label" }, "Difference"),
        el("span", { class: "swap-value" }, `${delta >= 0 ? "+" : "−"}${sig(Math.abs(delta))}%`)),
      el("button", {
        type: "button", class: "btn-clear",
        onclick: () => { state.stack = swapped.map((b) => ({ ...b })); updateStack(); },
      }, `Use ${to} in the builder`),
    ),
    el("p", { class: "total-meta" }, `${relu ? relu : gelu} ${from} activation${(relu || gelu) > 1 ? "s" : ""} (bricks and blocks) replaced by ${to} · batch ${state.batch} · energy per image`),
  );
}

function totalOf(stack) {
  const a = analyse(stack, state.input);
  if (!a.valid) return NaN;
  return estimate(models, a.items.flatMap((it) => it.rows), state.batch).total;
}

// Short status of the estimate, shared by the top summary and the total card.
function energyStatus(analysis, result) {
  if (!state.stack.length) return { value: "—", hint: "Add bricks" };
  if (!analysis.valid) return { value: "—", hint: "Fix the highlighted brick" };
  return { value: formatEnergy(result.total), hint: `per image · batch ${state.batch}` };
}

function energyBadge(analysis, result, extraClass) {
  const status = energyStatus(analysis, result);
  return el("div", { class: `energy-badge ${extraClass}` },
    el("span", { class: "energy-badge-label" }, "⚡ Estimated energy"),
    el("span", { class: "energy-badge-value" }, status.value),
    el("span", { class: "energy-badge-hint" }, status.hint),
  );
}

function renderControls(analysis, result) {
  const root = $("#builder-controls");
  root.replaceChildren(
    el("div", { class: "control" },
      el("label", { class: "control-label", for: "preset" }, "Classic architecture"),
      el("select", {
        id: "preset",
        onchange: (e) => {
          const key = e.target.value;
          openDetails.clear();
          Object.assign(state, presetState(key, state.input, state.batch));
          update();
        },
      },
        el("option", { value: "", disabled: true, selected: !state.preset }, state.stack.length ? "Custom network" : "Choose…"),
        ...Object.entries(PRESETS).map(([key, p]) => el("option", { value: key, selected: key === state.preset }, p.label)),
      ),
    ),
    el("div", { class: "control" },
      el("span", { class: "control-label" }, "Layers"),
      el("button", {
        type: "button", class: "btn-clear", disabled: !state.stack.length,
        onclick: () => { state.stack = []; state.selected = null; openDetails.clear(); updateStack(); },
      }, "Clear all layers"),
    ),
    el("div", { class: "control" },
      el("label", { class: "control-label", for: "input-channels" }, "Input image"),
      el("div", { class: "inline" },
        select("input-channels", INPUT_CHANNELS, state.input.c, (v) => { state.input.c = v; update(); }, (v) => `${v} ch.`),
        el("span", {}, "×"),
        select("input-size", INPUT_SIZES, state.input.h, (v) => { state.input.h = v; state.input.w = v; update(); }, (v) => `${v} × ${v}`),
      ),
    ),
    el("div", { class: "control" },
      el("span", { class: "control-label", id: "batch-label" }, "Batch size"),
      el("div", { class: "segmented", role: "radiogroup", "aria-labelledby": "batch-label" },
        ...BATCH_SIZES.map((b) => el("button", {
          type: "button", role: "radio", "aria-checked": String(b === state.batch),
          class: b === state.batch ? "active" : null,
          onclick: () => { state.batch = b; update(); },
        }, String(b))),
      ),
    ),
    energyBadge(analysis, result, "energy-badge-top"),
  );
}

function select(id, options, value, onChange, label = String) {
  return el("select", { id, onchange: (e) => onChange(Number(e.target.value)) },
    ...options.map((o) => el("option", { value: o, selected: o === value }, label(o))));
}

// Shape the next brick would receive (after the selected brick, or at the end).
function insertionPoint(analysis) {
  const index = state.selected === null ? state.stack.length : state.stack.findIndex((b) => b.id === state.selected) + 1;
  let shape = state.input;
  for (let i = 0; i < index; i++) {
    const it = analysis.items[i];
    if (!it.output) return { index, shape: null };
    shape = it.output;
  }
  return { index, shape };
}

function renderPalette(analysis) {
  const { index, shape } = insertionPoint(analysis);
  const root = $("#builder-palette");
  const where = state.selected === null ? "at the end" : `after brick ${index}`;
  root.replaceChildren(
    el("p", { class: "palette-hint" }, `Click to add ${where}.`),
    ...PALETTE.map(({ group, items }) => el("div", { class: "palette-group" },
      el("h3", { class: `cat-${categoryOf(items[0])}` }, el("span", { class: "cat-dot", "aria-hidden": "true" }), group),
      el("div", { class: "chips" }, ...items.map((type) => {
        const check = shape ? canAdd(type, shape) : { ok: false, reason: "Fix the highlighted brick first." };
        return el("button", {
          type: "button",
          class: `chip cat-${categoryOf(type)}${check.ok ? "" : " unavailable"}`,
          "aria-disabled": check.ok ? null : "true",
          title: check.ok ? null : check.reason,
          onclick: () => {
            if (!check.ok) return toast(check.reason);
            const brick = { id: nextId++, type, params: defaults(BRICKS[type]) };
            state.stack.splice(index, 0, brick);
            state.selected = brick.id;
            updateStack();
          },
        }, BRICKS[type].label);
      })),
    )),
  );
}

function renderStack(analysis, perItem) {
  const root = $("#builder-stack");
  const tipMap = tips(analysis.items);
  if (!state.stack.length) {
    root.replaceChildren(el("li", { class: "stack-empty" }, "Empty network. Add bricks from the palette."));
    return;
  }
  root.replaceChildren(
    el("li", { class: "stack-input" }, `Input image: ${shapeText(state.input)}`),
    ...analysis.items.map((it, i) => renderBrick(it, i, perItem[i], tipMap.get(i))),
  );
}

function renderBrick(item, i, energies, tipList) {
  const brick = state.stack[i];
  const def = BRICKS[brick.type];
  const params = { ...def.hidden, ...defaults(def), ...brick.params };
  const energy = energies?.length && energies.every((e) => e !== null) ? energies.reduce((a, b) => a + b, 0) : null;
  const category = categoryOf(brick.type);

  const li = el("li", {
    class: ["brick", `cat-${category}`, item.error ? "invalid" : null, state.selected === brick.id ? "selected" : null].filter(Boolean).join(" "),
    draggable: "true",
    ondragstart: (e) => { dragFrom = i; e.dataTransfer.effectAllowed = "move"; },
    ondragover: (e) => { e.preventDefault(); li.classList.add("drop-target"); },
    ondragleave: () => li.classList.remove("drop-target"),
    ondrop: (e) => { e.preventDefault(); move(dragFrom, i); },
  });

  const head = el("div", { class: "brick-head" },
    el("button", {
      type: "button", class: "brick-select", "aria-pressed": String(state.selected === brick.id),
      title: "Select: new bricks are inserted after this one",
      onclick: () => { state.selected = state.selected === brick.id ? null : brick.id; render(); },
    },
      el("span", { class: "brick-index" }, String(i + 1)),
      el("span", { class: "brick-name" }, def.label),
      el("span", { class: "cat-tag" }, CATEGORY_LABEL[category]),
    ),
    el("span", { class: "brick-energy" }, energy === null ? "" : formatEnergy(energy)),
    el("div", { class: "brick-actions" },
      el("button", { type: "button", "aria-label": "Move up", disabled: i === 0, onclick: () => move(i, i - 1) }, "↑"),
      el("button", { type: "button", "aria-label": "Move down", disabled: i === state.stack.length - 1, onclick: () => move(i, i + 1) }, "↓"),
      el("button", { type: "button", "aria-label": "Remove", onclick: () => remove(i) }, "✕"),
    ),
  );

  const paramEntries = Object.entries(def.params);
  const paramRow = paramEntries.length
    ? el("div", { class: "brick-params" }, ...paramEntries.map(([key, spec]) => el("label", {},
        el("span", {}, spec.label),
        el("select", { onchange: (e) => { brick.params[key] = Number(e.target.value); updateStack(); } },
          ...spec.options.map((o) => el("option", { value: o, selected: o === params[key] }, String(o)))),
      )))
    : null;

  const shapeRow = item.output
    ? el("div", { class: "brick-shape" }, `${shapeText(item.input)} → ${shapeText(item.output)}`)
    : null;

  li.append(head);
  if (def.block && item.rows) {
    li.append(el("div", { class: "block-strip", "aria-hidden": "true" },
      ...item.rows.map((r) => el("span", { class: `cat-${CATEGORY[r.type]}`, title: r.type }))));
  }
  if (paramRow) li.append(paramRow);
  if (shapeRow) li.append(shapeRow);
  if (item.error) li.append(el("p", { class: "brick-error" }, item.error));
  if (tipList) li.append(el("ul", { class: "brick-tips" }, ...tipList.map((t) => el("li", {}, t))));
  if (item.rows) li.append(renderDetails(brick, item, energies));
  return li;
}

function renderDetails(brick, item, energies) {
  const details = el("details", { class: "brick-details", ontoggle: (e) => {
    if (e.target.open) openDetails.add(brick.id); else openDetails.delete(brick.id);
  } });
  if (openDetails.has(brick.id)) details.open = true;
  let far = false;
  const layers = item.rows.map((r, j) => {
    const model = models.layers[r.type];
    const features = { ...r.features, macs: r.features.macs * state.batch, batch_size: state.batch };
    const lines = model.inputs.filter((name) => !(model.tied_inputs?.[name])).map((name) => {
      const d = trainingDistance(model, name, features[name]);
      const isFar = d !== null && Math.abs(d) > FAR;
      far ||= isFar;
      return el("tr", { class: isFar ? "far" : null },
        el("th", { scope: "row" }, models.features[name].label),
        el("td", {}, formatCount(features[name])),
        el("td", {}, trainingText(model.training_stats[name]), isFar ? el("span", { class: "far-mark", title: "Far from the training data" }, " ●") : null),
      );
    });
    return el("div", { class: `layer cat-${CATEGORY[r.type]}` },
      el("div", { class: "layer-head" },
        el("span", {}, `${r.type}${r.branch === "shortcut" ? " (shortcut)" : ""}`),
        el("span", { class: "layer-shape" }, shapeText(r.output)),
        el("span", { class: "layer-energy" }, energies[j] === null ? "" : formatEnergy(energies[j])),
      ),
      el("table", { class: "features" },
        el("thead", {}, el("tr", {}, el("th", {}, "Model input"), el("th", {}, "Value"), el("th", {}, "Training data"))),
        el("tbody", {}, ...lines),
      ),
    );
  });
  details.append(el("summary", {}, "Details", far ? el("span", { class: "far-mark", title: "Some values are far from the training data" }, " ●") : null), ...layers);
  return details;
}

function renderTotal(analysis, result) {
  const root = $("#builder-total");
  const ok = state.stack.length && analysis.valid;
  root.replaceChildren(...[
    energyBadge(analysis, result, "energy-badge-total"),
    el("div", { class: "total-body" }, ...[
      ok ? el("p", { class: "total-formula" }, `Sum of layers ${formatEnergy(result.sum)} × ${models.bias_correction} (WattLayer correction factor)`) : null,
      ok && result.clampedTypes.length
        ? el("p", { class: "total-formula" }, `Negative totals set to 0, as in WattLayer: ${result.clampedTypes.join(", ")}`)
        : null,
      el("p", { class: "total-meta" }, `Reference GPU: ${models.gpu} · Batch size: ${state.batch} · Energy per image`),
      el("p", { class: "total-note" }, "Adding up layers ignores some system effects, such as data transfers between layers."),
    ].filter(Boolean)),
  ].filter(Boolean));
}

// ---------- Actions ----------
function move(from, to) {
  if (from === null || to < 0 || to >= state.stack.length || from === to) return;
  const [brick] = state.stack.splice(from, 1);
  state.stack.splice(to, 0, brick);
  dragFrom = null;
  updateStack();
}

function remove(i) {
  const [brick] = state.stack.splice(i, 1);
  if (state.selected === brick.id) state.selected = null;
  openDetails.delete(brick.id);
  updateStack();
}

let toastTimer = null;
// Inline message above the palette (no floating window).
function toast(message) {
  const node = $("#builder-toast");
  node.textContent = message;
  node.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { node.hidden = true; }, 5000);
}

// ---------- Start ----------
async function start() {
  try {
    models = await loadModels("data/models.json");
  } catch (e) {
    $("#builder-total").textContent = `Could not load the WattLayer models: ${e.message}`;
    return;
  }
  state = loadState();
  try { if (localStorage.getItem(MODE_KEY) === "advanced") mode = "advanced"; } catch (e) { /* default: easy */ }
  $("#mode-easy").addEventListener("click", () => setMode("easy"));
  $("#mode-advanced").addEventListener("click", () => setMode("advanced"));
  render();
  try {
    benchmarks = await loadBenchmarks("data/benchmarks.json");
    render();
  } catch (e) {
    $("#pareto-chart").textContent = `Could not load the benchmark data: ${e.message}`;
  }
}

start();
