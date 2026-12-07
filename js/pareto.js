// Accuracy (torchvision ImageNet-1K top-1) vs WattLayer energy, with the
// Pareto front and the network built in the builder.
import { el, formatEnergy, sig, svg } from "./ui.js";
import { BATCH_SIZES } from "./presets.js";

export async function loadBenchmarks(url = "data/benchmarks.json") {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load ${url} (${response.status})`);
  return response.json();
}

// Readable names for torchvision identifiers (resnet50 -> ResNet-50, …).
export function prettyName(name) {
  const rules = [
    [/^resnet(\d+)$/, (m) => `ResNet-${m[1]}`],
    [/^resnext(\d+)_(\w+)$/, (m) => `ResNeXt-${m[1]} ${m[2]}`],
    [/^wide_resnet(\d+)_(\d+)$/, (m) => `Wide ResNet-${m[1]}-${m[2]}`],
    [/^vgg(\d+)(_bn)?$/, (m) => `VGG-${m[1]}${m[2] ? " (BN)" : ""}`],
    [/^regnet_([xy])_(\d+)_?(\d*)(gf|mf)$/, (m) => `RegNet${m[1].toUpperCase()}-${m[2]}${m[3] ? "." + m[3] : ""}${m[4].toUpperCase()}`],
    [/^mobilenet_v(\d)(?:_(\w+))?$/, (m) => `MobileNet V${m[1]}${m[2] ? " " + m[2][0].toUpperCase() + m[2].slice(1) : ""}`],
    [/^mnasnet(\d)_(\d+)$/, (m) => `MNASNet ${m[1]}.${m[2]}`],
    [/^shufflenet_v2_x(\d)_(\d)$/, (m) => `ShuffleNet V2 ×${m[1]}.${m[2]}`],
    [/^squeezenet(\d)_(\d)$/, (m) => `SqueezeNet ${m[1]}.${m[2]}`],
    [/^densenet(\d+)$/, (m) => `DenseNet-${m[1]}`],
    [/^googlenet$/, () => "GoogLeNet"],
    [/^inception_v3$/, () => "Inception V3"],
    [/^alexnet$/, () => "AlexNet"],
  ];
  for (const [re, f] of rules) {
    const m = name.match(re);
    if (m) return f(m);
  }
  return name;
}

const W = 720, H = 430;
const M = { top: 20, right: 24, bottom: 48, left: 52 };

// Models that no other model beats on both energy (lower) and accuracy (higher).
function paretoFront(points) {
  const sorted = [...points].sort((a, b) => a.energy - b.energy || b.top1 - a.top1);
  const front = [];
  let best = -Infinity;
  for (const p of sorted) {
    if (p.top1 > best) {
      front.push(p);
      best = p.top1;
    }
  }
  return front;
}

// Chart scales. xLog/yLog: log axes; step: draw the front as a staircase and
// shade the region it dominates.
export const DEFAULT_SCALE = { xLog: true, yLog: false, step: true };

export function renderPareto(root, data, { batch, onBatch, built, scale = DEFAULT_SCALE }) {
  const points = data.models.map((m) => ({
    name: m.name, label: prettyName(m.name), top1: m.top1, size: m.input_size,
    energy: m.energy_mwh_per_image[String(batch)],
  }));
  const front = paretoFront(points);
  const onFront = new Set(front.map((p) => p.name));
  // The loaded classic architecture, unchanged and at 224 × 224, is one of the points.
  const builtPoint = built?.preset && built.input.h === 224 && built.input.c === 3
    ? points.find((p) => p.name === built.preset) : null;

  const energies = points.map((p) => p.energy).concat(built ? [built.energy] : []);
  const tx = scale.xLog ? Math.log10 : (v) => v;
  const ty = scale.yLog ? Math.log10 : (v) => v;
  const xMin = scale.xLog ? niceLog(Math.min(...energies), "floor") : 0;
  const xMax = scale.xLog ? niceLog(Math.max(...energies), "ceil") : niceCeil(Math.max(...energies));
  const yMin = 5 * Math.floor(Math.min(...points.map((p) => p.top1)) / 5);
  const yMax = 5 * Math.ceil(Math.max(...points.map((p) => p.top1)) / 5);
  const x = (e) => M.left + ((tx(e) - tx(xMin)) / (tx(xMax) - tx(xMin))) * (W - M.left - M.right);
  const y = (a) => H - M.bottom - ((ty(a) - ty(yMin)) / (ty(yMax) - ty(yMin))) * (H - M.top - M.bottom);

  const readout = el("p", { class: "pareto-readout", "aria-live": "polite" }, "Hover or focus a point to read its values.");
  const show = (p) => {
    readout.textContent = `${p.label} · ${sig(p.top1)}% top-1 · ${formatEnergy(p.energy)} per image (batch ${batch})${p.size !== 224 ? ` · input ${p.size} × ${p.size}` : ""}${onFront.has(p.name) ? " · on the Pareto front" : ""}`;
  };

  // Axes: log ticks 1-2-5 per decade on x, every 5 % on y.
  const xTicks = [];
  if (scale.xLog) {
    for (let d = 10 ** Math.floor(Math.log10(xMin)); d <= xMax * 1.0001; d *= 10) {
      for (const m of [1, 2, 5]) if (d * m >= xMin * 0.9999 && d * m <= xMax * 1.0001) xTicks.push(d * m);
    }
  } else {
    const step = niceCeil(xMax / 6);
    for (let v = 0; v <= xMax * 1.0001; v += step) xTicks.push(Number(v.toPrecision(6)));
  }
  const yTicks = [];
  for (let a = yMin; a <= yMax; a += 5) yTicks.push(a);

  const grid = [
    ...yTicks.map((a) => svg("line", { x1: M.left, x2: W - M.right, y1: y(a), y2: y(a), class: "grid" })),
    ...xTicks.map((e) => svg("line", { x1: x(e), x2: x(e), y1: M.top, y2: H - M.bottom, class: "grid" })),
  ];
  const axes = [
    ...yTicks.map((a) => svg("text", { x: M.left - 8, y: y(a) + 4, "text-anchor": "end", class: "tick" }, `${a}%`)),
    ...xTicks.map((e) => svg("text", { x: x(e), y: H - M.bottom + 18, "text-anchor": "middle", class: "tick" }, tickLabel(e))),
    svg("text", { x: (M.left + W - M.right) / 2, y: H - 8, "text-anchor": "middle", class: "axis-title" }, `Estimated energy per image (mWh${scale.xLog ? ", log scale" : ""}) →`),
    svg("text", { x: 14, y: M.top + (H - M.top - M.bottom) / 2, "text-anchor": "middle", class: "axis-title", transform: `rotate(-90 14 ${M.top + (H - M.top - M.bottom) / 2})` }, `ImageNet top-1 accuracy (%${scale.yLog ? ", log scale" : ""}) →`),
  ];

  // Front: a staircase (a model stays the best until a more accurate one
  // appears further right), and the region it dominates shaded.
  const right = W - M.right, bottom = H - M.bottom;
  let frontPath;
  if (scale.step) {
    frontPath = front.map((p, i) => (i === 0 ? `M${x(p.energy)},${y(p.top1)}` : `H${x(p.energy)} V${y(p.top1)}`)).join(" ") + ` H${right}`;
  } else {
    frontPath = front.map((p, i) => `${i ? "L" : "M"}${x(p.energy)},${y(p.top1)}`).join(" ");
  }
  const frontShade = scale.step
    ? svg("path", { class: "front-shade", d: `${frontPath} V${bottom} H${x(front[0].energy)} Z` })
    : null;
  const frontLine = svg("path", { class: "front-line", d: frontPath });

  const dots = [...points].sort((a, b) => onFront.has(a.name) - onFront.has(b.name)).map((p) => svg("circle", {
    cx: x(p.energy), cy: y(p.top1), r: onFront.has(p.name) ? 5.5 : 4.5,
    class: `dot${onFront.has(p.name) ? " dot-front" : ""}${builtPoint === p ? " dot-built" : ""}`,
    tabindex: 0,
    onmouseenter: () => show(p), onfocus: () => show(p),
  }, svg("title", {}, `${p.label}: ${sig(p.top1)}% top-1, ${formatEnergy(p.energy)}`)));

  // Direct labels on the front only (selective labelling). The region above and
  // to the left of the front is empty by definition, so a label goes to the left
  // of its point first, then to the right; a label that would overlap another
  // label, a point or the plot edge is skipped (the readout and table carry it).
  const dotBoxes = points.map((p) => ({ p, x: x(p.energy) - 6, y: y(p.top1) - 6, w: 12, h: 12 }));
  // The builder's label, as a box, so labels avoid it. Labels may cross the
  // staircase or the builder's line: a halo (see CSS) keeps them readable.
  const lineBoxes = [];
  if (built) {
    const bx = x(built.energy);
    lineBoxes.push({ x: bx, y: bottom - 22, w: 7.5 * (built.label.length + 12), h: 18 });
  }
  const hits = (a, b) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
  const placed = [];
  const labels = [];
  const priority = [builtPoint, front[0], front[front.length - 1], ...front].filter(Boolean);
  for (const p of new Set(priority)) {
    const w = 7.2 * p.label.length, h = 14;
    const px = x(p.energy), py = y(p.top1);
    const candidates = [
      { x: px - 12 - w, y: py - h / 2 },   // left
      { x: px - w, y: py - 10 - h },       // above, ending at the point
      { x: px - w / 2, y: py - 10 - h },   // above, centred
      { x: px + 12, y: py - h / 2 },       // right
    ];
    const box = candidates.map((c) => ({ ...c, w, h })).find((b) =>
      b.x >= M.left + 2 && b.x + b.w <= W - M.right && b.y >= M.top &&
      !placed.some((o) => hits(b, o)) &&
      !lineBoxes.some((o) => hits(b, o)) &&
      !dotBoxes.some((d) => d.p !== p && hits(b, d)));
    if (!box) continue;
    placed.push(box);
    labels.push(svg("text", { x: box.x, y: box.y + h - 3, class: "dot-label" }, p.label));
  }

  const builtMarks = [];
  if (built) {
    const bx = x(built.energy);
    builtMarks.push(
      svg("line", { x1: bx, x2: bx, y1: M.top, y2: H - M.bottom, class: "built-line" }),
      svg("text", { x: bx + 6, y: H - M.bottom - 8, class: "built-label" }, `${built.label}: ${formatEnergy(built.energy)}`),
    );
  }

  const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "pareto-svg", role: "img", "aria-label": "Accuracy against estimated energy for torchvision models" },
    ...grid, ...axes, frontShade, frontLine, ...builtMarks, ...dots, ...labels);

  const rows = [...points].sort((a, b) => a.energy - b.energy);
  root.replaceChildren(
    el("div", { class: "pareto-controls" },
      el("span", { class: "control-label", id: "pareto-batch" }, "Batch size"),
      el("div", { class: "segmented", role: "radiogroup", "aria-labelledby": "pareto-batch" },
        ...BATCH_SIZES.map((b) => el("button", {
          type: "button", role: "radio", "aria-checked": String(b === batch), class: b === batch ? "active" : null,
          onclick: () => onBatch(b),
        }, String(b)))),
      el("span", { class: "pareto-key" },
        el("i", { class: "key-dot key-front" }), "Pareto front",
        el("i", { class: "key-dot" }), "Other models",
        built ? [el("i", { class: "key-line" }), builtPoint ? `${built.label} (builder)` : "Network from the builder"] : null),
    ),
    el("div", { class: "pareto-scroll" }, chart),
    readout,
    el("details", { class: "pareto-table" },
      el("summary", {}, `All ${points.length} models (table)`),
      el("div", { class: "table-scroll" },
        el("table", {},
          el("thead", {}, el("tr", {}, el("th", {}, "Model"), el("th", {}, "Top-1"), el("th", {}, `Energy (batch ${batch})`), el("th", {}, "Input"), el("th", {}, "Pareto front"))),
          el("tbody", {}, ...rows.map((p) => el("tr", {},
            el("td", {}, p.label), el("td", {}, `${sig(p.top1)}%`), el("td", {}, formatEnergy(p.energy)),
            el("td", {}, `${p.size} × ${p.size}`), el("td", {}, onFront.has(p.name) ? "yes" : "")))),
        )),
      el("p", { class: "total-meta" },
        `Accuracy: ${data.accuracy.source}, torchvision ${data.accuracy.torchvision_version}. `,
        `Energy: ${data.energy.source}; reference GPU ${data.energy.gpu}. `,
        `${data.excluded.length} torchvision models are not shown: ${summariseExcluded(data.excluded)}.`),
    ),
  );
}

function niceCeil(v) {
  const d = 10 ** Math.floor(Math.log10(v));
  return [1, 2, 2.5, 5, 10].map((m) => m * d).find((s) => s >= v);
}

// Nearest 1-2-5 value below (floor) or above (ceil) v.
function niceLog(v, mode) {
  const d = 10 ** Math.floor(Math.log10(v));
  const steps = [1, 2, 5, 10].map((m) => m * d);
  return mode === "floor" ? steps.filter((s) => s <= v).pop() : steps.find((s) => s >= v);
}

function tickLabel(e) {
  return e >= 1 ? String(e) : String(Number(e.toPrecision(1)));
}

function summariseExcluded(excluded) {
  const noModel = excluded.filter((e) => e.reason.startsWith("no WattLayer model")).length;
  const implausible = excluded.filter((e) => e.reason.startsWith("implausible")).map((e) => e.name);
  const parts = [];
  if (noModel) parts.push(`${noModel} use layers WattLayer does not model (attention, stochastic depth…)`);
  if (implausible.length) parts.push(`${implausible.join(", ")} get implausible estimates`);
  const other = excluded.length - noModel - implausible.length;
  if (other) parts.push(`${other} for other reasons`);
  return parts.join("; ");
}
