// Energy breakdown of the network built in the builder: A (bars) then B (donut).
// Values are the per-layer-type sums WattLayer adds up (a negative type total is
// set to 0, as estimate_energy does), before the × 1.25 correction.
import { CATEGORY, CATEGORY_LABEL, CATEGORY_ORDER, TEXTURE, el, formatEnergy, percent, svg } from "./ui.js";

// Classes for a type's color + texture (HTML elements: see .tex-* in style.css).
const look = (t) => `cat-${t.cat} tex-${TEXTURE[t.type] ?? "solid"}`;

// SVG pattern for a type's texture, drawn in its category color over the surface.
function texturePattern(t) {
  const tex = TEXTURE[t.type] ?? "solid";
  const id = `tex-${t.type}`;
  const base = svg("rect", { width: 8, height: 8, class: `cat-${t.cat} pattern-fill` });
  const gap = (x) => svg("rect", { x, width: 2.5, height: 8, class: "pattern-gap" });
  const parts = {
    solid: [base],
    h45: [base, gap(0)], h135: [base, gap(0)], h45w: [base, gap(0), gap(4)],
    cross: [base, gap(0), svg("rect", { y: 0, width: 8, height: 2.5, class: "pattern-gap" })],
    dots: [base, svg("circle", { cx: 4, cy: 4, r: 1.6, class: "pattern-gap" })],
  }[tex];
  const rotate = { h45: 45, h135: -45, h45w: 45, cross: 45, dots: 0, solid: 0 }[tex];
  return { id, node: svg("pattern", { id, width: tex === "h45w" ? 8 : 6, height: 8, patternUnits: "userSpaceOnUse", patternTransform: `rotate(${rotate})` }, ...parts) };
}

export function renderBreakdown(root, data) {
  if (!data) {
    root.replaceChildren(el("p", { class: "total-empty" }, "Build a valid network in the builder to see where its energy goes."));
    return;
  }
  const { rows, result, label, batch } = data;
  const byType = new Map();
  rows.forEach((r, i) => byType.set(r.type, (byType.get(r.type) ?? 0) + result.energies[i]));
  const types = [...byType]
    .map(([type, e]) => ({ type, energy: Math.max(e, 0), cat: CATEGORY[type] }))
    .filter((t) => t.energy > 0);
  const total = types.reduce((a, t) => a + t.energy, 0);
  const cats = CATEGORY_ORDER
    .map((cat) => ({ cat, energy: types.filter((t) => t.cat === cat).reduce((a, t) => a + t.energy, 0) }))
    .filter((c) => c.energy > 0);
  const subtitle = `${label} · batch ${batch} · energy per image · sum of layers ${formatEnergy(total)} (before × 1.25)`;

  root.replaceChildren(
    chartBars(types, cats, total, subtitle),
    // Chart B (donut) is kept in the code but not shown; uncomment to bring it back.
    // chartDonut(types, total, subtitle),
  );
}

// A: one whole split by category (tall segmented bar), then one bar per layer type.
function chartBars(types, cats, total, subtitle) {
  const ranked = [...types].sort((a, b) => b.energy - a.energy);
  const max = ranked[0].energy;
  return el("figure", { class: "chart" },
    el("figcaption", { class: "caption caption-chart" },
      el("span", { class: "chart-title" }, "Energy share of each layer"),
      el("span", { class: "chart-sub" }, subtitle)),
    el("div", { class: "seg", role: "img", "aria-label": `Energy by category: ${cats.map((c) => `${CATEGORY_LABEL[c.cat]} ${percent(c.energy, total)}`).join(", ")}` },
      ...cats.map((c) => {
        const share = c.energy / total;
        return el("div", {
          class: `seg-part cat-${c.cat}${c.cat === "activation" ? " ink-dark" : ""}`,
          style: `flex: ${share} 1 0`,
          title: `${CATEGORY_LABEL[c.cat]}: ${formatEnergy(c.energy)} (${percent(c.energy, total)})`,
        }, share >= 0.08 ? percent(c.energy, total) : "");
      })),
    el("div", { class: "chart-legend" },
      ...cats.map((c) => el("span", { class: `cat-${c.cat}` }, el("i", { class: "swatch" }), CATEGORY_LABEL[c.cat]))),
    el("div", { class: "ranked" },
      ...ranked.map((t) => el("div", { class: "ranked-row" },
        el("span", { class: "ranked-name" }, el("i", { class: `swatch ${look(t)}` }), t.type),
        el("div", { class: "ranked-track" },
          el("div", { class: `ranked-bar ${look(t)}`, style: `width: ${Math.max((100 * t.energy) / max, 0.5)}%`, title: `${t.type}: ${formatEnergy(t.energy)}` })),
        el("span", { class: "ranked-value" }, `${formatEnergy(t.energy)} · ${percent(t.energy, total)}`),
      ))),
  );
}

// B: donut by layer type (grouped by category), total in the centre.
function chartDonut(types, total, subtitle) {
  const ordered = [...types].sort((a, b) =>
    CATEGORY_ORDER.indexOf(a.cat) - CATEGORY_ORDER.indexOf(b.cat) || b.energy - a.energy);
  const R = 90, W = 26, C = 2 * Math.PI * R, GAP = types.length > 1 ? 2 : 0;
  let offset = 0;
  const patterns = ordered.map(texturePattern);
  const arcs = ordered.map((t, i) => {
    const len = (C * t.energy) / total;
    const arc = svg("circle", {
      r: R, cx: 120, cy: 120, fill: "none", class: "donut-arc", stroke: `url(#${patterns[i].id})`,
      "stroke-width": W, "stroke-dasharray": `${Math.max(len - GAP, 0.5)} ${C}`,
      "stroke-dashoffset": -offset, transform: "rotate(-90 120 120)",
    }, svg("title", {}, `${t.type}: ${formatEnergy(t.energy)} (${percent(t.energy, total)})`));
    offset += len;
    return arc;
  });
  return el("figure", { class: "chart" },
    el("figcaption", { class: "caption caption-chart" },
      el("span", { class: "chart-title" }, "B · Energy share of each layer"),
      el("span", { class: "chart-sub" }, subtitle)),
    el("div", { class: "donut-wrap" },
      svg("svg", { width: 240, height: 240, viewBox: "0 0 240 240", role: "img", "aria-label": "Energy by layer type" },
        svg("defs", {}, ...patterns.map((p) => p.node)),
        ...arcs,
        svg("text", { x: 120, y: 112, "text-anchor": "middle", class: "donut-label" }, "Sum of layers"),
        svg("text", { x: 120, y: 140, "text-anchor": "middle", class: "donut-value" }, formatEnergy(total))),
      el("div", { class: "donut-legend" },
        ...ordered.flatMap((t) => [
          el("i", { class: `swatch ${look(t)}` }),
          el("span", {}, t.type),
          el("span", { class: "donut-pct" }, percent(t.energy, total)),
        ])),
    ),
  );
}
