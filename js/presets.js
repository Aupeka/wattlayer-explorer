// Ready-made architectures, built only from the builder's bricks and identical
// (layer for layer) to torchvision.models; checked in tests/test_builder.py.

export const DEFAULT_INPUT = { kind: "image", c: 3, h: 224, w: 224 };
export const INPUT_CHANNELS = [1, 3];
export const INPUT_SIZES = [32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 384, 448, 512];

// Only the batch sizes measured to train WattLayer's models: the Conv2d model
// (degree-3 polynomial) gives meaningless values in between.
export const BATCH_SIZES = [1, 32, 64];
export const DEFAULT_BATCH = 1;

const stem = () => [
  { type: "Conv2d", params: { out_channels: 64, kernel: 7, stride: 2, bias: false } },
  { type: "BatchNorm2d", params: {} },
  { type: "ReLU", params: {} },
  { type: "MaxPool2d", params: { kernel: 3, stride: 2, padding: 1 } },
];

// torchvision ResNet: stem, 4 stages (stride 2 from stage 2 on), head.
function resnet(blockType, depths) {
  const key = blockType === "basic" ? "channels" : "width";
  const stages = depths.flatMap((n, s) => Array.from({ length: n }, (_, i) => ({
    type: blockType,
    params: { [key]: 64 * 2 ** s, stride: s > 0 && i === 0 ? 2 : 1 },
  })));
  return [...stem(), ...stages, { type: "head", params: { classes: 1000 } }];
}

// torchvision VGG: conv 3x3 (+ BN) + ReLU stages with max-pooling, then the
// classifier (AdaptiveAvgPool 7x7, Linear-ReLU-Dropout x2, Linear).
const VGG_CFG = {
  11: [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
  13: [64, 64, "M", 128, 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
  16: [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"],
  19: [64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M", 512, 512, 512, 512, "M", 512, 512, 512, 512, "M"],
};
function vgg(depth, bn) {
  const features = VGG_CFG[depth].flatMap((v) => v === "M"
    ? [{ type: "MaxPool2d", params: { kernel: 2, stride: 2 } }]
    : [
      { type: "Conv2d", params: { out_channels: v, kernel: 3, stride: 1 } },
      ...(bn ? [{ type: "BatchNorm2d", params: {} }] : []),
      { type: "ReLU", params: {} },
    ]);
  return [
    ...features,
    { type: "AdaptiveAvgPool2d", params: { size: 7 } },
    { type: "Linear", params: { out_features: 4096 } }, { type: "ReLU", params: {} }, { type: "Dropout", params: {} },
    { type: "Linear", params: { out_features: 4096 } }, { type: "ReLU", params: {} }, { type: "Dropout", params: {} },
    { type: "Linear", params: { out_features: 1000 } },
  ];
}

export function resnet18() {
  return resnet("basic", [2, 2, 2, 2]);
}

// key = torchvision model name (used by the Pareto chart to match its points).
export const PRESETS = {
  resnet18: { label: "ResNet-18", build: resnet18 },
  resnet34: { label: "ResNet-34", build: () => resnet("basic", [3, 4, 6, 3]) },
  resnet50: { label: "ResNet-50", build: () => resnet("bottleneck", [3, 4, 6, 3]) },
  resnet101: { label: "ResNet-101", build: () => resnet("bottleneck", [3, 4, 23, 3]) },
  resnet152: { label: "ResNet-152", build: () => resnet("bottleneck", [3, 8, 36, 3]) },
  vgg11: { label: "VGG-11", build: () => vgg(11, false) },
  vgg13: { label: "VGG-13", build: () => vgg(13, false) },
  vgg16: { label: "VGG-16", build: () => vgg(16, false) },
  vgg19: { label: "VGG-19", build: () => vgg(19, false) },
  vgg11_bn: { label: "VGG-11 (BN)", build: () => vgg(11, true) },
  vgg13_bn: { label: "VGG-13 (BN)", build: () => vgg(13, true) },
  vgg16_bn: { label: "VGG-16 (BN)", build: () => vgg(16, true) },
  vgg19_bn: { label: "VGG-19 (BN)", build: () => vgg(19, true) },
};
export const DEFAULT_PRESET = "resnet18";
