export class Trainer {
  constructor(model, state) {
    this.model = model;
    this.state = state;
  }

  trainEpoch(dataset) {
    // TODO (You): Loop through row-based samples, run forward/backward, aggregate loss.
    // For regression tasks (e.g., Celsius->Fahrenheit), accuracy can be optional/derived.
    // Return: { loss: number, accuracy: number }
    throw new Error("TODO: implement trainEpoch(dataset)");
  }

  runTraining(dataset, epochs) {
    // TODO (You): Call trainEpoch in a loop, append to state.metrics histories.
    // Return latest metrics object.
    throw new Error("TODO: implement runTraining(dataset, epochs)");
  }
}
