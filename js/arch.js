// Network description -> the per-layer rows WattLayer would extract.
//
// Pure module (no DOM): used by the builder in the browser and by the tests
// under Node. Feature formulas reproduce wattlayer.architecture
// (extract_architecture + count_module_macs, ptflops 0.7.5) exactly; they are
// checked against the real library in tests/test_builder.py.
//
// Shapes: {kind: "image", c, h, w} or {kind: "vector", n} (batch excluded).

export const PALETTE = [
  { group: "Blocks", items: ["convbnrelu", "vgg", "basic", "bottleneck", "mlp", "head"] },
  { group: "Compute", items: ["Conv2d", "Linear"] },
  { group: "Normalization", items: ["BatchNorm2d"] },
  { group: "Pooling", items: ["MaxPool2d", "AvgPool2d", "AdaptiveAvgPool2d"] },
  { group: "Activation", items: ["ReLU", "Sigmoid", "Tanh", "GELU", "SiLU", "Softmax"] },
];

const CHANNELS = [16, 32, 64, 128, 256, 512, 1024, 2048];
const ACTIVATIONS = ["ReLU", "Sigmoid", "Tanh", "GELU", "SiLU", "Softmax"];

// Brick definitions. `params` are exposed in the UI (3 at most); `hidden`
// holds fixed defaults that presets may override (e.g. bias off in ResNets).
export const BRICKS = {
  Conv2d: {
    label: "Conv2d", needs: "image",
    params: {
      out_channels: { label: "Out channels", options: CHANNELS, default: 64 },
      kernel: { label: "Kernel", options: [1, 3, 5, 7], default: 3 },
      stride: { label: "Stride", options: [1, 2], default: 1 },
    },
    hidden: { bias: true },
    layers: (p) => [conv(p.out_channels, p.kernel, p.stride, Math.floor(p.kernel / 2), p.bias)],
  },
  Linear: {
    label: "Linear", needs: "any",
    params: { out_features: { label: "Outputs", options: [10, 100, 256, 512, 1000, 1024, 2048, 4096], default: 1000 } },
    hidden: { bias: true },
    layers: (p) => [linear(p.out_features, p.bias)],
  },
  BatchNorm2d: { label: "BatchNorm", needs: "image", params: {}, hidden: {}, layers: () => [{ type: "BatchNorm2d" }] },
  MaxPool2d: {
    label: "MaxPool", needs: "image",
    params: {
      kernel: { label: "Kernel", options: [2, 3], default: 2 },
      stride: { label: "Stride", options: [1, 2], default: 2 },
    },
    hidden: { padding: 0 },
    layers: (p) => [{ type: "MaxPool2d", k: p.kernel, s: p.stride, p: p.padding }],
  },
  AvgPool2d: {
    label: "AvgPool", needs: "image",
    params: {
      kernel: { label: "Kernel", options: [2, 3], default: 2 },
      stride: { label: "Stride", options: [1, 2], default: 2 },
    },
    hidden: {},
    layers: (p) => [{ type: "AvgPool2d", k: p.kernel, s: p.stride, p: 0 }],
  },
  AdaptiveAvgPool2d: {
    label: "AdaptiveAvgPool", needs: "image",
    params: { size: { label: "Output size", options: [1, 2, 4, 7], default: 1 } },
    hidden: {},
    layers: (p) => [{ type: "AdaptiveAvgPool2d", o: p.size }],
  },
  ReLU: actBrick("ReLU"),
  Sigmoid: actBrick("Sigmoid"),
  Tanh: actBrick("Tanh"),
  GELU: actBrick("GELU"),
  SiLU: actBrick("SiLU"),
  Softmax: { ...actBrick("Softmax"), needs: "vector" },
  // Not in the palette: only used by ready-made architectures (VGG classifier).
  Dropout: { label: "Dropout", needs: "any", params: {}, hidden: {}, layers: () => [{ type: "Dropout" }] },

  convbnrelu: {
    label: "Conv-BN-ReLU", block: true, needs: "image",
    params: {
      channels: { label: "Channels", options: CHANNELS, default: 64 },
      kernel: { label: "Kernel", options: [1, 3, 5, 7], default: 3 },
      stride: { label: "Stride", options: [1, 2], default: 1 },
    },
    hidden: { act: "ReLU" },
    layers: (p) => [conv(p.channels, p.kernel, p.stride, Math.floor(p.kernel / 2), false), { type: "BatchNorm2d" }, { type: p.act }],
  },
  vgg: {
    label: "VGG block", block: true, needs: "image",
    params: { channels: { label: "Channels", options: CHANNELS, default: 64 } },
    hidden: { act: "ReLU" },
    layers: (p) => [
      conv(p.channels, 3, 1, 1, true), { type: p.act },
      conv(p.channels, 3, 1, 1, true), { type: p.act },
      { type: "MaxPool2d", k: 2, s: 2, p: 0 },
    ],
  },
  basic: {
    label: "ResNet basic block", block: true, needs: "image",
    params: {
      channels: { label: "Channels", options: [64, 128, 256, 512], default: 64 },
      stride: { label: "Stride", options: [1, 2], default: 1 },
    },
    hidden: { act: "ReLU" },
    // torchvision BasicBlock; the shortcut (1x1 conv + BN) is added when needed.
    layers: (p, input) => {
      const main = [
        conv(p.channels, 3, p.stride, 1, false), { type: "BatchNorm2d" }, { type: p.act },
        conv(p.channels, 3, 1, 1, false), { type: "BatchNorm2d" },
      ];
      return withShortcut(main, input, p.channels, p.stride, p.act);
    },
  },
  bottleneck: {
    label: "Bottleneck block", block: true, needs: "image",
    params: {
      width: { label: "Width", options: [64, 128, 256, 512], default: 64 },
      stride: { label: "Stride", options: [1, 2], default: 1 },
    },
    hidden: { act: "ReLU" },
    // torchvision Bottleneck (stride on the 3x3 conv); output = 4 x width.
    layers: (p, input) => {
      const out = 4 * p.width;
      const main = [
        conv(p.width, 1, 1, 0, false), { type: "BatchNorm2d" }, { type: p.act },
        conv(p.width, 3, p.stride, 1, false), { type: "BatchNorm2d" }, { type: p.act },
        conv(out, 1, 1, 0, false), { type: "BatchNorm2d" },
      ];
      return withShortcut(main, input, out, p.stride, p.act);
    },
  },
  mlp: {
    label: "MLP block", block: true, needs: "any",
    params: { hidden: { label: "Hidden size", options: [256, 512, 1024, 2048, 3072, 4096], default: 1024 } },
    hidden: { act: "GELU" },
    layers: (p, input) => [linear(p.hidden, true), { type: p.act }, linear(numel(input), true)],
  },
  head: {
    label: "Classification head", block: true, needs: "image",
    params: { classes: { label: "Classes", options: [10, 100, 1000], default: 1000 } },
    hidden: {},
    layers: (p) => [{ type: "AdaptiveAvgPool2d", o: 1 }, linear(p.classes, true)],
  },
};

function actBrick(type) {
  return { label: type, needs: "any", params: {}, hidden: {}, layers: () => [{ type }] };
}
function conv(out, k, s, p, bias) {
  return { type: "Conv2d", out, k, s, p, bias };
}
function linear(out, bias) {
  return { type: "Linear", out, bias };
}
// Residual block, in torchvision's execution order: main path, then the
// shortcut (1x1 conv + BN, only when the shape changes) applied to the block
// input, then the addition (not a module: not counted) and a final ReLU.
function withShortcut(main, input, out, stride, act) {
  const shortcut = stride !== 1 || input.c !== out
    ? [{ ...conv(out, 1, stride, 0, false), branch: "shortcut" }, { type: "BatchNorm2d", branch: "shortcut" }]
    : [];
  return [...main, ...shortcut, { type: act, afterAdd: true }];
}

export function numel(shape) {
  return shape.kind === "image" ? shape.c * shape.h * shape.w : shape.n;
}

export function shapeText(shape) {
  return shape.kind === "image" ? `${shape.c} × ${shape.h} × ${shape.w}` : `${shape.n}`;
}

function sameShape(a, b) {
  return a.kind === b.kind && numel(a) === numel(b) && (a.kind !== "image" || (a.c === b.c && a.h === b.h));
}

function outSize(size, k, s, p) {
  return Math.floor((size + 2 * p - k) / s) + 1;
}

// One primitive layer applied to `input`. Returns the WattLayer row
// (features at batch size 1, as extract_architecture produces them) or an error.
export function applyLayer(layer, input) {
  const n = numel(input);
  // ptflops' input_res is the input shape without batch; WattLayer multiplies
  // its MAC count by input_res[0] (channels for images, features for vectors).
  const res0 = input.kind === "image" ? input.c : input.n;
  switch (layer.type) {
    case "Conv2d": {
      if (input.kind !== "image") return err("Conv2d needs an image (C×H×W); here the data is a vector.");
      const h = outSize(input.h, layer.k, layer.s, layer.p);
      const w = outSize(input.w, layer.k, layer.s, layer.p);
      if (h < 1 || w < 1) return err(`A ${layer.k}×${layer.k} kernel does not fit a ${input.h}×${input.w} input.`);
      const out = { kind: "image", c: layer.out, h, w };
      const act = numel(out);
      const bias = layer.bias ? 1 : 0;
      return row(input, out, act * (input.c * layer.k * layer.k + bias) * res0,
        input.c * layer.out * layer.k * layer.k + bias * layer.out, layer.k);
    }
    case "Linear": {
      const out = { kind: "vector", n: layer.out };
      const bias = layer.bias ? layer.out : 0;
      // The input is flattened first (torch.flatten: not a module, not counted).
      const flat = { kind: "vector", n };
      return row(flat, out, (n * layer.out + bias) * n, n * layer.out + bias);
    }
    case "BatchNorm2d":
      if (input.kind !== "image") return err("BatchNorm2d needs an image (C×H×W).");
      return row(input, input, 2 * n * res0, 2 * input.c);
    case "ReLU":
    case "GELU":
      return row(input, input, 2 * n * res0, 0);
    case "SiLU":
      return row(input, input, n * res0, 0);
    case "Sigmoid":
    case "Tanh":
    case "Dropout":
      return row(input, input, 0, 0);
    case "Softmax":
      if (input.kind !== "vector") return err("Softmax turns class scores into probabilities: place it after a Linear layer.");
      return row(input, input, n * res0, 0);
    case "MaxPool2d":
    case "AvgPool2d": {
      if (input.kind !== "image") return err(`${layer.type} needs an image (C×H×W).`);
      const h = outSize(input.h, layer.k, layer.s, layer.p);
      const w = outSize(input.w, layer.k, layer.s, layer.p);
      if (h < 1 || w < 1) return err(`A ${layer.k}×${layer.k} window does not fit a ${input.h}×${input.w} input.`);
      const out = { kind: "image", c: input.c, h, w };
      // WattLayer counts MaxPool2d itself (count_module_macs), ptflops the rest.
      const macs = layer.type === "MaxPool2d"
        ? Math.trunc((layer.k * layer.k * w * w * input.h * res0) / 2)
        : 2 * n * res0;
      return row(input, out, macs, 0);
    }
    case "AdaptiveAvgPool2d": {
      if (input.kind !== "image") return err("AdaptiveAvgPool2d needs an image (C×H×W).");
      if (layer.o > input.h || layer.o > input.w) return err(`Output size ${layer.o} is larger than the ${input.h}×${input.w} input.`);
      const out = { kind: "image", c: input.c, h: layer.o, w: layer.o };
      return row(input, out, 2 * n * res0, 0);
    }
    default:
      return err(`Unknown layer ${layer.type}.`);
  }
}

function row(input, output, macs, parameters, kernel) {
  const features = { input_shape: numel(input), activations: numel(output), macs, parameters };
  if (kernel !== undefined) features.kernel_size = kernel;
  return { output, features };
}
function err(message) {
  return { error: message };
}

// Expand a brick into primitive layers and propagate shapes through them.
export function expandBrick(brick, input) {
  const def = BRICKS[brick.type];
  const params = { ...def.hidden, ...defaults(def), ...brick.params };
  if (def.needs === "image" && input.kind !== "image") {
    return { error: `${def.label} needs an image (C×H×W); here the data is a vector.` };
  }
  if (def.needs === "vector" && input.kind !== "vector") {
    return { error: "Softmax turns class scores into probabilities: place it after a Linear layer." };
  }
  const layers = def.layers(params, input);
  const rows = [];
  let current = input; // main path
  let shortcut = input; // shortcut branch starts from the block input
  for (const layer of layers) {
    const source = layer.branch === "shortcut" ? shortcut : current;
    if (layer.afterAdd && !sameShape(current, shortcut)) {
      return { error: `The shortcut (${shapeText(shortcut)}) and the main path (${shapeText(current)}) cannot be added.` };
    }
    const result = applyLayer(layer, source);
    if (result.error) return { error: def.block ? `${def.label}: ${result.error}` : result.error };
    rows.push({ type: layer.type, input: source, output: result.output, features: result.features, branch: layer.branch });
    if (layer.branch === "shortcut") shortcut = result.output;
    else current = result.output;
  }
  return { rows, output: current };
}

export function defaults(def) {
  const out = {};
  for (const [k, spec] of Object.entries(def.params)) out[k] = spec.default;
  return out;
}

// Whole stack: per-brick results, the flat list of rows, and validity.
export function analyse(stack, input) {
  const items = [];
  let current = input;
  let valid = true;
  for (const brick of stack) {
    if (!valid) {
      items.push({ brick, error: "Fix the brick above first." });
      continue;
    }
    const result = expandBrick(brick, current);
    if (result.error) {
      valid = false;
      items.push({ brick, input: current, error: result.error });
      continue;
    }
    items.push({ brick, input: current, output: result.output, rows: result.rows });
    current = result.output;
  }
  return { items, valid, output: current };
}

// Can `type` be appended after a brick whose output is `shape`?
export function canAdd(type, shape) {
  const result = expandBrick({ type, params: {} }, shape);
  return result.error ? { ok: false, reason: result.error } : { ok: true };
}

// Non-blocking design tips for top-level bricks.
export function tips(items) {
  const out = new Map();
  const first = (it) => it.rows?.[0]?.type;
  const last = (it) => it.rows?.[it.rows.length - 1]?.type;
  items.forEach((it, i) => {
    if (!it.rows) return;
    const prev = items[i - 1];
    const next = items[i + 1];
    const list = [];
    const t = it.brick.type;
    if (ACTIVATIONS.includes(t) && prev && ACTIVATIONS.includes(last(prev))) list.push("Two activations in a row rarely help.");
    if (t === "Conv2d" && next && !["BatchNorm2d", ...ACTIVATIONS].includes(first(next))) list.push("A convolution is usually followed by BatchNorm or an activation.");
    if (t === "BatchNorm2d" && (!prev || last(prev) !== "Conv2d")) list.push("BatchNorm usually comes right after a convolution.");
    if (t === "Softmax" && next) list.push("Softmax usually comes last.");
    if (list.length) out.set(i, list);
  });
  return out;
}

// ReLU <-> GELU swap over a whole stack (primitive bricks and block activations).
export function countActivation(stack, type) {
  return stack.filter((b) => b.type === type || effectiveParams(b).act === type).length;
}

export function swapActivation(stack, from, to) {
  return stack.map((b) => {
    if (b.type === from) return { ...b, type: to, params: {} };
    if (effectiveParams(b).act === from) return { ...b, params: { ...b.params, act: to } };
    return b;
  });
}

function effectiveParams(brick) {
  const def = BRICKS[brick.type];
  return { ...def.hidden, ...brick.params };
}
