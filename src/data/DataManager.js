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

  static parseBulkSamples(text, inputSize, outputSize) {
    const segments = text
      .split(/[\n\t;]+/)
      .map((s) => s.trim())
      .filter((s) => s.length > 0);

    if (!segments.length) {
      throw new Error("No samples found. Enter at least one input,output pair.");
    }

    return segments.map((segment, i) => {
      const values = segment.split(",").map((token) => Number(token.trim()));

      if (values.some((v) => Number.isNaN(v))) {
        throw new Error(`Sample ${i + 1}: contains non-numeric values.`);
      }

      const expectedLength = inputSize + outputSize;
      if (values.length !== expectedLength) {
        throw new Error(
          `Sample ${i + 1}: expected ${expectedLength} value(s) (${inputSize} input + ${outputSize} output), got ${values.length}.`,
        );
      }

      return {
        input: values.slice(0, inputSize),
        target: values.slice(inputSize),
      };
    });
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
