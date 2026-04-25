export class DataManager {
  static parseTrainingJson(rawText) {
    throw new Error("parseTrainingJson is deprecated. Use createSampleFromInputs instead.");
  }

  static parseNumberList(rawText, label) {
    const trimmed = rawText.trim();

    if (!trimmed) {
      throw new Error(`${label} is required.`);
    }

    const values = trimmed.split(",").map((token) => Number(token.trim()));

    if (!values.length || values.some((value) => Number.isNaN(value))) {
      throw new Error(`${label} must contain only numbers separated by commas.`);
    }

    return values;
  }

  static createSampleFromInputs(inputText, targetText) {
    return {
      input: DataManager.parseNumberList(inputText, "Input"),
      target: DataManager.parseNumberList(targetText, "Target"),
    };
  }

  static validateSampleShape(dataset, topology) {
    const inputSize = topology[0];
    const outputSize = topology[topology.length - 1];

    dataset.forEach((sample, index) => {
      if (sample.input.length !== inputSize) {
        throw new Error(`Sample ${index + 1}: input must contain ${inputSize} value(s).`);
      }

      if (sample.target.length !== outputSize) {
        throw new Error(`Sample ${index + 1}: target must contain ${outputSize} value(s).`);
      }
    });
  }
}
