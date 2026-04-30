import { ActivationFunctionType } from "../model/ActivationFunctionType.js";

export class AppState {
  constructor() {
    this.topology = [1, 1];
    this.activation = ActivationFunctionType.RELU;
    this.learningRate = 0.1;
    this.dataset = [];
    this.metrics = {
      lossHistory: [],
      accuracyHistory: [],
      r2History: [],
      latestLoss: null,
      latestAccuracy: null,
      latestR2: null,
    };
  }
}
