export class AppState {
  constructor() {
    this.topology = [1, 1];
    this.activation = "sigmoid";
    this.learningRate = 0.1;
    this.dataset = [];
    this.metrics = {
      lossHistory: [],
      accuracyHistory: [],
      latestLoss: null,
      latestAccuracy: null,
    };
  }
}
