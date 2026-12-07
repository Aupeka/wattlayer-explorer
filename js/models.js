// WattLayer per-layer energy models, exported by scripts/export_models.py.
// Pure module: works in the browser and under Node (tests).

// y = constant + sum_j weights[j] * prod_i x_i^terms[j][i]
// (on ln x, then exponentiated, for log-linear models). Mirrors
// predict_from_json in tests/test_export.py.
export function predictLayer(model, features) {
  let values = model.inputs.map((name) => features[name]);
  if (model.form === "log_linear") values = values.map(Math.log);
  let total = model.constant;
  for (let j = 0; j < model.terms.length; j++) {
    const powers = model.terms[j];
    let phi = 1.0;
    for (let i = 0; i < values.length; i++) {
      for (let p = 0; p < powers[i]; p++) phi *= values[i];
    }
    total += model.weights[j] * phi;
  }
  return model.form === "log_linear" ? Math.exp(total) : total;
}

// Features as WattLayer's training saw them: MACs scaled by the batch size
// (wattlayer/training/dataset.py), batch size added as its own feature.
export function modelFeatures(rowFeatures, batchSize) {
  return { ...rowFeatures, macs: rowFeatures.macs * batchSize, batch_size: batchSize };
}

// Energy of every row plus the network total, as estimate_energy computes it:
// per layer type, sum the predictions and clamp a negative sum to 0
// (threshold_correction); then add the types and apply the bias correction.
export function estimate(models, rows, batchSize) {
  const perType = new Map();
  const energies = rows.map((r) => {
    const model = models.layers[r.type];
    const e = model ? predictLayer(model, modelFeatures(r.features, batchSize)) : 0;
    perType.set(r.type, (perType.get(r.type) ?? 0) + e);
    return e;
  });
  let sum = 0;
  const clampedTypes = [];
  for (const [type, e] of perType) {
    if (!(e >= 0) || !Number.isFinite(e)) clampedTypes.push(type);
    else sum += e;
  }
  return { energies, sum, total: sum * models.bias_correction, clampedTypes };
}

// How far a feature value is from the training data (in σ), in the space the
// model was fitted in. Positive = above the training mean.
export function trainingDistance(model, name, value) {
  const stats = model.training_stats[name];
  if (!stats || !(value > 0)) return null;
  const x = stats.space === "log" ? Math.log(value) : value;
  return (x - stats.mean) / stats.std;
}

export async function loadModels(url = "data/models.json") {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load ${url} (${response.status})`);
  return response.json();
}
