export class MetricsRenderer {
  constructor(canvas, readoutElement) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.readoutElement = readoutElement;
  }

  drawHistory(lossHistory, accuracyHistory) {
    // TODO (You): Draw training history lines.
    // Prioritize loss curve; accuracy can be optional for regression-oriented examples.
    throw new Error("TODO: implement drawHistory(lossHistory, accuracyHistory)");
  }

  updateReadout(loss, accuracy) {
    const lossText = Number.isFinite(loss) ? loss.toFixed(4) : "--";
    const accText = Number.isFinite(accuracy) ? (accuracy * 100).toFixed(2) + "%" : "--";
    this.readoutElement.textContent = `Accuracy: ${accText} | Loss: ${lossText}`;
  }
}
