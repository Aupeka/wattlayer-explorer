// Shared UI helpers: DOM creation, number formatting, layer categories.

export const CATEGORY = {
  Conv2d: "compute", Linear: "compute", BatchNorm2d: "normalization",
  MaxPool2d: "pooling", AvgPool2d: "pooling", AdaptiveAvgPool2d: "pooling",
  ReLU: "activation", Sigmoid: "activation", Tanh: "activation", GELU: "activation", SiLU: "activation", Softmax: "activation",
  Dropout: "regularization",
};
export const CATEGORY_LABEL = {
  compute: "Compute", normalization: "Normalization", pooling: "Pooling", activation: "Activation",
  regularization: "Regularization", block: "Block",
};
// Fixed order (colors follow the category, never the rank).
export const CATEGORY_ORDER = ["compute", "normalization", "pooling", "activation", "regularization"];

export const $ = (sel, root = document) => root.querySelector(sel);

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === false || v === null || v === undefined) continue;
    if (k === "class") node.className = v;
    else if (k === "style") node.setAttribute("style", v);
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined && c !== false) node.append(c);
  return node;
}

const SVG_NS = "http://www.w3.org/2000/svg";
export function svg(tag, attrs = {}, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === false || v === null || v === undefined) continue;
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined && c !== false) node.append(c);
  return node;
}

export function sig(x) {
  return Number(x.toPrecision(3)).toLocaleString("en-US", { maximumSignificantDigits: 3 });
}

export function formatEnergy(mwh) {
  if (!Number.isFinite(mwh)) return "—";
  if (mwh === 0) return "0 mWh";
  const abs = Math.abs(mwh);
  if (abs >= 0.1) return `${sig(mwh)} mWh`;
  if (abs >= 1e-4) return `${sig(mwh * 1e3)} µWh`;
  return `${sig(mwh * 1e6)} nWh`;
}

export function formatCount(x) {
  if (x >= 1e9) return `${sig(x / 1e9)} G`;
  if (x >= 1e6) return `${sig(x / 1e6)} M`;
  if (x >= 1e3) return `${sig(x / 1e3)} k`;
  return `${x}`;
}

export function percent(part, whole) {
  const p = (100 * part) / whole;
  return p > 0 && p < 1 ? "<1%" : `${Math.round(p)}%`;
}

// Texture per layer type, so two types of the same category (same color) stay
// distinct: fixed per type (it follows the type, never its rank).
export const TEXTURE = {
  Conv2d: "solid", Linear: "h45",
  BatchNorm2d: "solid",
  MaxPool2d: "solid", AvgPool2d: "h45", AdaptiveAvgPool2d: "h135",
  ReLU: "solid", GELU: "h45", SiLU: "h135", Sigmoid: "cross", Tanh: "dots", Softmax: "h45w",
  Dropout: "solid",
};
export const TEXTURE_LABEL = {
  solid: "plain", h45: "hatched /", h135: "hatched \\", cross: "cross-hatched", dots: "dotted", h45w: "wide hatched /",
};
