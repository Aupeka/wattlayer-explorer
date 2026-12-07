// Easy mode: pick a classic architecture and see it drawn horizontally, one
// column per layer (or block), colored by layer category, its height
// proportional to the layer's estimated energy.
import { BRICKS } from "./arch.js";
import { PRESETS, BATCH_SIZES } from "./presets.js";
import { CATEGORY, CATEGORY_LABEL, CATEGORY_ORDER, el, formatEnergy, percent, svg } from "./ui.js";

// Small pixel image (the handwritten 7 of the introduction).
function imageIcon() {
  const rows = ["0111110", "0000110", "0001100", "0011000", "0011000", "0110000"];
  return svg("svg", { viewBox: "0 0 28 24", width: 34, height: 29, class: "easy-icon", "aria-hidden": "true" },
    ...rows.flatMap((r, y) => [...r].map((b, x) => svg("rect", { x: x * 4, y: y * 4, width: 3.4, height: 3.4, class: b === "1" ? "px-on" : "px-off" }))));
}

// Architectures offered in easy mode: few enough layers to fit in one row.
export const EASY_PRESETS = ["vgg11", "resnet18", "resnet34", "resnet50"];

const SHORT = {
  Conv2d: "Conv", Linear: "Dense", BatchNorm2d: "Norm", MaxPool2d: "Pool", AvgPool2d: "Pool",
  AdaptiveAvgPool2d: "Pool", ReLU: "ReLU", GELU: "GELU", SiLU: "SiLU", Sigmoid: "Sigm.", Tanh: "Tanh",
  Softmax: "Softm.", Dropout: "Drop", convbnrelu: "C-B-R", vgg: "VGG", basic: "Res", bottleneck: "Res",
  mlp: "MLP", head: "Head",
};

export function renderEasy(root, { analysis, result, perItem, state, onPreset, onBatch }) {
  const ok = state.stack.length > 0 && analysis.valid && result;
  const picker = el("div", { class: "easy-picker", role: "radiogroup", "aria-label": "Network" },
    ...EASY_PRESETS.map((key) => el("button", {
      type: "button", role: "radio", class: `easy-card${state.preset === key ? " active" : ""}`,
      "aria-checked": String(state.preset === key),
      onclick: () => onPreset(key),
    },
      el("span", { class: "easy-card-name" }, PRESETS[key].label),
      el("span", { class: "easy-card-sub" }, `${PRESETS[key].build().length} layers & blocks`),
    )));

  const controls = el("div", { class: "easy-controls" },
    el("div", { class: "control" },
      el("span", { class: "control-label", id: "easy-batch" }, "Images processed together (batch size)"),
      el("div", { class: "segmented", role: "radiogroup", "aria-labelledby": "easy-batch" },
        ...BATCH_SIZES.map((b) => el("button", {
          type: "button", role: "radio", "aria-checked": String(b === state.batch), class: b === state.batch ? "active" : null,
          onclick: () => onBatch(b),
        }, String(b))))),
    el("div", { class: "energy-badge energy-badge-top" },
      el("span", { class: "energy-badge-label" }, "⚡ Estimated energy"),
      el("span", { class: "energy-badge-value" }, ok ? formatEnergy(result.total) : "—"),
      el("span", { class: "energy-badge-hint" }, ok ? `per image · batch ${state.batch}` : "Choose a network")),
  );

  if (!ok) {
    root.replaceChildren(picker, controls,
      el("p", { class: "total-empty" }, state.stack.length
        ? "This network has an error: open the advanced mode to fix it."
        : "Choose a network above to see its layers."));
    return;
  }

  // One column per top-level brick, split by the categories of its layers.
  const columns = analysis.items.map((it, i) => {
    const parts = new Map();
    it.rows.forEach((r, j) => {
      const cat = CATEGORY[r.type];
      parts.set(cat, (parts.get(cat) ?? 0) + Math.max(perItem[i][j], 0));
    });
    const energy = [...parts.values()].reduce((a, b) => a + b, 0);
    return { brick: it.brick, energy, parts, output: it.output };
  });
  const max = Math.max(...columns.map((c) => c.energy));

  const readout = el("p", { class: "pareto-readout", "aria-live": "polite" }, "Hover or focus a column to read its layer and energy.");
  const show = (c, i) => {
    const def = BRICKS[c.brick.type];
    const inside = c.parts.size > 1 || def.block
      ? ` (${CATEGORY_ORDER.filter((k) => c.parts.has(k)).map((k) => CATEGORY_LABEL[k].toLowerCase()).join(", ")})`
      : "";
    readout.textContent = `${i + 1}. ${def.label}${inside} · ${formatEnergy(c.energy)} · ${percent(c.energy, result.sum)} of the layers' energy`;
  };

  const strip = el("div", { class: "easy-strip", role: "list", "aria-label": "Layers of the network, from input to output" },
    el("div", { class: "easy-end" }, imageIcon(), el("span", {}, "Image")),
    ...columns.map((c, i) => {
      const height = Math.max((100 * c.energy) / max, 3);
      return el("div", {
        class: "easy-col", role: "listitem", tabindex: 0,
        onmouseenter: () => show(c, i), onfocus: () => show(c, i),
        title: `${BRICKS[c.brick.type].label}: ${formatEnergy(c.energy)}`,
      },
        el("div", { class: "easy-bar-area" },
          el("div", { class: "easy-bar", style: `height: ${height}%` },
            ...CATEGORY_ORDER.filter((k) => c.parts.has(k) && c.parts.get(k) > 0).map((k) => el("div", {
              class: `easy-part cat-${k}`, style: `flex: ${c.parts.get(k) / c.energy} 1 0`,
            })))),
        el("span", { class: `easy-label${BRICKS[c.brick.type].block ? " easy-label-block" : ""}` }, SHORT[c.brick.type] ?? c.brick.type),
      );
    }),
    el("div", { class: "easy-end" }, el("span", { class: "easy-end-arrow", "aria-hidden": "true" }, "→"), el("span", {}, columns.at(-1).output.kind === "vector" ? `${columns.at(-1).output.n} scores` : "Output")),
  );

  const used = CATEGORY_ORDER.filter((k) => columns.some((c) => c.parts.has(k)));
  root.replaceChildren(
    picker,
    controls,
    el("figure", { class: "easy-diagram" },
      el("figcaption", { class: "easy-caption caption" }, "Input → output. Each column is a layer or a block of layers; its height shows its estimated energy."),
      strip,
      readout,
      el("div", { class: "chart-legend" },
        ...used.map((k) => el("span", { class: `cat-${k}` }, el("i", { class: "swatch" }), CATEGORY_LABEL[k])),
        el("span", {}, el("i", { class: "swatch swatch-block" }), "Res = residual block (several layers)")),
    ),
  );
}
