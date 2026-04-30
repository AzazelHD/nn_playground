import { ActivationFunctionType } from "./ActivationFunctionType.js";

export class NetworkModel {
  constructor(layerSizes, activationConfig) {
    // Layer sizes by index, e.g. [1, 3, 1] => input, hidden, output.
    this.topology = layerSizes;
    // activation can be:
    // - string: "relu" (global)
    // - array: per-layer names (fallback to first entry)
    // - object: { default: "relu", layers: { 2: "tanh" } }
    this.activation = activationConfig;
    // Weight matrices between layers: weights[L][toNeuron][fromNeuron].
    this.weights = [];
    // Bias vectors per non-input layer: biases[L][toNeuron].
    this.biases = [];
  }

  initializeParameters() {
    this.weights = [];
    this.biases = [];

    for (let layerIndex = 1; layerIndex < this.topology.length; layerIndex += 1) {
      // Current layer size determines how many neurons we have in this layer.
      const currentLayerSize = this.topology[layerIndex];
      // Previous layer size determines how many connections we have from the previous layer.
      const previousLayerSize = this.topology[layerIndex - 1];

      // Matrix of weights for connections from the previous layer to the current layer.
      const layerWeights = Array.from({ length: currentLayerSize }, () => {
        return Array.from({ length: previousLayerSize }, () => {
          return Math.random() * 2 - 1;
        });
      });

      const layerBiases = Array.from({ length: currentLayerSize }, () => {
        return Math.random() * 2 - 1;
      });

      this.weights.push(layerWeights);
      this.biases.push(layerBiases);
    }
  }

  forward(inputValues) {
    // Forward pass:
    // 1) Start with the input values as the activations of layer 0.
    // 2) Move layer by layer from left to right until the output layer.
    // 3) For each neuron in the next layer, compute a weighted sum:
    //    take each value from the previous layer, multiply by its connection weight, and add them.
    // 4) Add that neuron's bias to the weighted sum.
    // 5) Apply the selected activation function (sigmoid, tanh, or relu).
    // 6) Store both the raw sums (before activation) and the activated values (after activation),
    //    because backpropagation will need both later.
    // 7) After the last layer, return a cache object containing at least:
    //    input, zs (raw sums per layer), activations (activated values per layer), and output.

    // Stores each layer's activated outputs. Index 0 is the input vector.
    const layerActivations = [inputValues];
    // Stores pre-activation sums z for each non-input layer.
    const layerWeightedSums = [];

    for (let layerIndex = 0; layerIndex < this.weights.length; layerIndex += 1) {
      // Output values from the previous layer feeding into this layer.
      const previousLayerActivations = layerActivations[layerIndex];
      // Weight matrix for current layer: [currentNeuron][previousNeuron].
      const currentLayerWeights = this.weights[layerIndex];
      // Bias vector for current layer: [currentNeuron].
      const currentLayerBiases = this.biases[layerIndex];
      // z values for all neurons in current layer.
      const currentLayerWeightedSums = [];
      // Activated outputs a for all neurons in current layer.
      const currentLayerActivations = [];

      for (let neuronIndex = 0; neuronIndex < currentLayerWeights.length; neuronIndex += 1) {
        // Single neuron's weighted sum before activation.
        let neuronInputSum = 0;
        for (
          let previousNeuronIndex = 0;
          previousNeuronIndex < previousLayerActivations.length;
          previousNeuronIndex += 1
        ) {
          neuronInputSum +=
            previousLayerActivations[previousNeuronIndex] *
            currentLayerWeights[neuronIndex][previousNeuronIndex];
        }
        neuronInputSum += currentLayerBiases[neuronIndex];
        currentLayerWeightedSums.push(neuronInputSum);
        currentLayerActivations.push(this.applyActivation(neuronInputSum, layerIndex));
      }

      layerWeightedSums.push(currentLayerWeightedSums);
      layerActivations.push(currentLayerActivations);
    }

    return {
      input: inputValues,
      zs: layerWeightedSums,
      activations: layerActivations,
      output: layerActivations[layerActivations.length - 1],
    };

    // throw new Error("TODO: implement forward(inputVector)");
  }

  backward(sample, cache, learningRate) {
    // Backward pass:
    // 1) Pull out zs and activations from the forwardCache.
    //    Also grab the target value from trainingSample.target[0].
    //
    // 2) Compute the output error (dLoss/dOutput) using MSE derivative:
    //    dLoss = prediction - target
    //    where prediction is the last value in forwardCache.output (or activations).
    //
    // 3) Compute the output layer delta:
    //    delta = dLoss * activationDerivative(outputActivation, outputZ, outputLayerIndex)
    //    Store deltas in an array, one entry per non-input layer (same shape as this.weights).
    //
    // 4) If there are hidden layers, propagate the delta backward layer by layer (right to left):
    //    For each neuron j in the hidden layer:
    //      delta_hidden[j] = activationDerivative(a_j, z_j, layerIndex)
    //                        * sum over k of (this.weights[nextLayer][k][j] * delta_next[k])
    //    In plain terms: how much does each next-layer neuron blame this one? (weighted sum),
    //    scaled by the slope of this neuron's activation.
    //
    // 5) Update weights and biases with gradient descent for each layer:
    //    this.weights[L][toNeuron][fromNeuron] -= learningRate * delta[toNeuron] * activations[L][fromNeuron]
    //    this.biases[L][toNeuron]              -= learningRate * delta[toNeuron]
    //    Note: activations[L] is the *previous layer's* output (the inputs feeding into layer L+1).

    // Cached forward-pass tensors.
    const { zs: layerWeightedSums, activations: layerActivations } = cache;
    const targetValues = sample.target;

    // One delta vector per non-input layer. Index L aligns with weights[L] and biases[L].
    const layerDeltas = new Array(this.weights.length);

    // Output layer corresponds to the last weight layer.
    const outputWeightLayerIndex = this.weights.length - 1;
    const outputActivations = layerActivations[outputWeightLayerIndex + 1];
    const outputWeightedSums = layerWeightedSums[outputWeightLayerIndex];
    const outputLayerDeltas = [];

    // 1) Output delta: (prediction - target) * activation'(z).
    for (
      let outputNeuronIndex = 0;
      outputNeuronIndex < outputActivations.length;
      outputNeuronIndex += 1
    ) {
      const lossGradientAtOutput =
        outputActivations[outputNeuronIndex] - targetValues[outputNeuronIndex];
      outputLayerDeltas[outputNeuronIndex] =
        lossGradientAtOutput *
        this.activationDerivative(
          outputActivations[outputNeuronIndex],
          outputWeightedSums[outputNeuronIndex],
          outputWeightLayerIndex,
        );
    }
    layerDeltas[outputWeightLayerIndex] = outputLayerDeltas;

    // 2) Hidden deltas: move right-to-left and collect weighted blame from next layer.
    for (
      let weightLayerIndex = this.weights.length - 2;
      weightLayerIndex >= 0;
      weightLayerIndex -= 1
    ) {
      const currentLayerDeltas = [];
      const nextLayerDeltas = layerDeltas[weightLayerIndex + 1];
      const currentLayerActivations = layerActivations[weightLayerIndex + 1];
      const currentLayerWeightedSums = layerWeightedSums[weightLayerIndex];

      for (
        let currentNeuronIndex = 0;
        currentNeuronIndex < currentLayerActivations.length;
        currentNeuronIndex += 1
      ) {
        let weightedBlameFromNextLayer = 0;

        for (
          let nextNeuronIndex = 0;
          nextNeuronIndex < nextLayerDeltas.length;
          nextNeuronIndex += 1
        ) {
          weightedBlameFromNextLayer +=
            this.weights[weightLayerIndex + 1][nextNeuronIndex][currentNeuronIndex] *
            nextLayerDeltas[nextNeuronIndex];
        }

        currentLayerDeltas[currentNeuronIndex] =
          weightedBlameFromNextLayer *
          this.activationDerivative(
            currentLayerActivations[currentNeuronIndex],
            currentLayerWeightedSums[currentNeuronIndex],
            weightLayerIndex,
          );
      }

      layerDeltas[weightLayerIndex] = currentLayerDeltas;
    }

    // 3) Gradient descent update for each parameter.
    // Clip each gradient component individually (delta * prev_activation for weights,
    // delta alone for biases). This prevents large inputs from causing overshoot —
    // clipping delta alone is insufficient when input values are large.
    const MAX_GRAD = 5.0;
    for (let weightLayerIndex = 0; weightLayerIndex < this.weights.length; weightLayerIndex += 1) {
      const previousLayerActivations = layerActivations[weightLayerIndex];
      const currentLayerDeltas = layerDeltas[weightLayerIndex];

      for (
        let currentNeuronIndex = 0;
        currentNeuronIndex < this.weights[weightLayerIndex].length;
        currentNeuronIndex += 1
      ) {
        const rawDelta = currentLayerDeltas[currentNeuronIndex];
        // Skip this neuron entirely if the delta is not finite (NaN / Infinity).
        if (!Number.isFinite(rawDelta)) continue;

        for (
          let previousNeuronIndex = 0;
          previousNeuronIndex < this.weights[weightLayerIndex][currentNeuronIndex].length;
          previousNeuronIndex += 1
        ) {
          const rawWeightGrad = rawDelta * previousLayerActivations[previousNeuronIndex];
          const weightGrad = Math.max(-MAX_GRAD, Math.min(MAX_GRAD, rawWeightGrad));
          this.weights[weightLayerIndex][currentNeuronIndex][previousNeuronIndex] -=
            learningRate * weightGrad;
        }

        const biasGrad = Math.max(-MAX_GRAD, Math.min(MAX_GRAD, rawDelta));
        this.biases[weightLayerIndex][currentNeuronIndex] -= learningRate * biasGrad;
      }
    }

    // throw new Error("TODO: implement backward(trainingSample, forwardCache, learningRate)");
  }

  predict(inputVector) {
    // Predict in plain words:
    // run one forward pass and return only the final output values.
    // Do not update weights or biases here.

    return this.forward(inputVector).output;

    // throw new Error("TODO: implement predict(inputVector)");
  }

  getActivationForLayer(weightLayerIndex) {
    // Activation config is keyed by activation layer index (input layer is index 0).
    const activationLayerIndex = weightLayerIndex + 1;

    if (typeof this.activation === "string") {
      return this.activation;
    }

    if (Array.isArray(this.activation)) {
      const specific =
        this.activation[activationLayerIndex] ??
        this.activation[weightLayerIndex] ??
        (this.activation.length === 1 ? this.activation[0] : undefined);

      if (typeof specific === "string") {
        return specific;
      }
    }

    if (this.activation && typeof this.activation === "object") {
      const activationByLayer = this.activation.layers;

      if (activationByLayer && typeof activationByLayer === "object") {
        const specific =
          activationByLayer[activationLayerIndex] ??
          activationByLayer[String(activationLayerIndex)];
        if (typeof specific === "string") {
          return specific;
        }
      }

      const directSpecific =
        this.activation[activationLayerIndex] ?? this.activation[String(activationLayerIndex)];
      if (typeof directSpecific === "string") {
        return directSpecific;
      }

      if (typeof this.activation.default === "string") {
        return this.activation.default;
      }

      if (typeof this.activation.global === "string") {
        return this.activation.global;
      }
    }

    return ActivationFunctionType.SIGMOID;
  }

  applyActivation(inputValue, weightLayerIndex = 0) {
    const activationName = this.getActivationForLayer(weightLayerIndex);

    if (activationName === ActivationFunctionType.SIGMOID) {
      return 1 / (1 + Math.exp(-inputValue));
    } else if (activationName === ActivationFunctionType.TANH) {
      return Math.tanh(inputValue);
    } else if (activationName === ActivationFunctionType.RELU) {
      return inputValue > 0 ? inputValue : 0;
    } else if (activationName === ActivationFunctionType.LINEAR) {
      return inputValue;
    } else {
      throw new Error(`Unsupported activation function: ${activationName}`);
    }
  }

  activationDerivative(activatedValue, weightedSumValue, weightLayerIndex = 0) {
    const activationName = this.getActivationForLayer(weightLayerIndex);

    if (activationName === ActivationFunctionType.SIGMOID) {
      return activatedValue * (1 - activatedValue);
    } else if (activationName === ActivationFunctionType.TANH) {
      return 1 - activatedValue * activatedValue;
    } else if (activationName === ActivationFunctionType.RELU) {
      return weightedSumValue > 0 ? 1 : 0;
    } else if (activationName === ActivationFunctionType.LINEAR) {
      return 1;
    } else {
      throw new Error(`Unsupported activation function: ${activationName}`);
    }
  }
}
