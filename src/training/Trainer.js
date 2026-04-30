export class Trainer {
  constructor(model, state) {
    this.model = model;
    this.state = state;
  }

  trainEpoch(dataset) {
    if (!Array.isArray(dataset) || dataset.length === 0) {
      return { loss: 0, accuracy: 0 };
    }

    // Collect predictions and targets to compute R² after all backward passes.
    const allTargets = [];
    const allPredictions = [];
    let totalLoss = 0;
    let totalPredictions = 0;

    for (const sample of dataset) {
      const forwardCache = this.model.forward(sample.input);
      const predictions = forwardCache.output;

      for (let outputIndex = 0; outputIndex < predictions.length; outputIndex += 1) {
        const targetValue = sample.target[outputIndex];
        const predictedValue = predictions[outputIndex];
        const error = predictedValue - targetValue;
        totalLoss += error * error;
        totalPredictions += 1;
        allTargets.push(targetValue);
        allPredictions.push(predictedValue);
      }

      this.model.backward(sample, forwardCache, this.state.learningRate);
    }

    // R² = 1 - SS_res / SS_tot
    const meanTarget = allTargets.reduce((sum, v) => sum + v, 0) / allTargets.length;
    const ssTot = allTargets.reduce((sum, v) => sum + (v - meanTarget) ** 2, 0);
    const ssRes = allTargets.reduce((sum, v, i) => sum + (allPredictions[i] - v) ** 2, 0);
    const r2 = ssTot < 1e-10 ? 1 : Math.max(-1, 1 - ssRes / ssTot);

    // Relative accuracy: fraction of predictions within TOLERANCE% of the target.
    // Falls back to absolute ±0.5 when target is near zero to avoid division by ~0.
    const TOLERANCE = 0.05; // 5%
    const ABS_FALLBACK = 0.5;
    let relCorrect = 0;
    for (let i = 0; i < allTargets.length; i++) {
      const t = allTargets[i];
      const threshold = Math.abs(t) > 1e-6 ? Math.abs(t) * TOLERANCE : ABS_FALLBACK;
      if (Math.abs(allPredictions[i] - t) <= threshold) relCorrect++;
    }
    const relAccuracy = allTargets.length > 0 ? relCorrect / allTargets.length : 0;

    return {
      loss: totalPredictions > 0 ? totalLoss / totalPredictions : 0,
      accuracy: relAccuracy,
      r2,
    };
  }

  runTraining(dataset, epochs) {
    const safeEpochs = Number.isFinite(epochs) ? Math.max(1, Math.floor(epochs)) : 1;

    this.state.metrics.lossHistory = [];
    this.state.metrics.accuracyHistory = [];
    this.state.metrics.r2History = [];

    let latest = { loss: null, accuracy: null, r2: null };
    for (let epochIndex = 0; epochIndex < safeEpochs; epochIndex += 1) {
      latest = this.trainEpoch(dataset);
      this.state.metrics.lossHistory.push(latest.loss);
      this.state.metrics.accuracyHistory.push(latest.accuracy);
      this.state.metrics.r2History.push(latest.r2);
    }

    this.state.metrics.latestLoss = latest.loss;
    this.state.metrics.latestAccuracy = latest.accuracy;
    this.state.metrics.latestR2 = latest.r2;

    return latest;
  }
}
