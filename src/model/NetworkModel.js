export class NetworkModel {
  constructor(topology, activation) {
    // Layer sizes by index, e.g. [1, 3, 1] => input, hidden, output.
    this.topology = topology;
    // activation can be:
    // - string: "relu" (global)
    // - array: per-layer names (fallback to first entry)
    // - object: { default: "relu", layers: { 2: "tanh" } }
    this.activation = activation;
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

  forward(inputVector) {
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

    const activations = [inputVector];
    const zs = [];

    for (let layerIndex = 0; layerIndex < this.weights.length; layerIndex += 1) {
      const previousActivations = activations[layerIndex];
      const layerWeights = this.weights[layerIndex];
      const layerBiases = this.biases[layerIndex];
      const currentZs = [];
      const currentActivations = [];

      for (let neuronIndex = 0; neuronIndex < layerWeights.length; neuronIndex += 1) {
        let weightedSum = 0;
        for (
          let prevNeuronIndex = 0;
          prevNeuronIndex < previousActivations.length;
          prevNeuronIndex += 1
        ) {
          weightedSum +=
            previousActivations[prevNeuronIndex] * layerWeights[neuronIndex][prevNeuronIndex];
        }
        weightedSum += layerBiases[neuronIndex];
        currentZs.push(weightedSum);
        currentActivations.push(this.applyActivation(weightedSum, layerIndex));
      }

      zs.push(currentZs);
      activations.push(currentActivations);
    }

    return {
      input: inputVector,
      zs,
      activations,
      output: activations[activations.length - 1],
    };

    // throw new Error("TODO: implement forward(inputVector)");
  }

  backward(trainingSample, forwardCache, learningRate) {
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

    const { zs, activations } = forwardCache;
    const target = trainingSample.target;
    const delta = [];

    const lastLayerIndex = activations.length - 1;

    const outputA = activations[lastLayerIndex];
    const outputZ = zs[zs.length - 1];

    // throw new Error("TODO: implement backward(trainingSample, forwardCache, learningRate)");
  }

  predict(inputVector) {
    // Predict in plain words:
    // run one forward pass and return only the final output values.
    // Do not update weights or biases here.

    return this.forward(inputVector).output;

    // throw new Error("TODO: implement predict(inputVector)");
  }

  getActivationForLayer(layerIndex) {
    const targetLayerIndex = layerIndex + 1;

    if (typeof this.activation === "string") {
      return this.activation;
    }

    if (Array.isArray(this.activation)) {
      const specific =
        this.activation[targetLayerIndex] ??
        this.activation[layerIndex] ??
        (this.activation.length === 1 ? this.activation[0] : undefined);

      if (typeof specific === "string") {
        return specific;
      }
    }

    if (this.activation && typeof this.activation === "object") {
      const layers = this.activation.layers;

      if (layers && typeof layers === "object") {
        const specific = layers[targetLayerIndex] ?? layers[String(targetLayerIndex)];
        if (typeof specific === "string") {
          return specific;
        }
      }

      const directSpecific =
        this.activation[targetLayerIndex] ?? this.activation[String(targetLayerIndex)];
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

    return "sigmoid";
  }

  applyActivation(x, layerIndex = 0) {
    const activationName = this.getActivationForLayer(layerIndex);

    if (activationName === "sigmoid") {
      return 1 / (1 + Math.exp(-x));
    } else if (activationName === "tanh") {
      return Math.tanh(x);
    } else if (activationName === "relu") {
      return x > 0 ? x : 0;
    } else if (activationName === "linear") {
      return x;
    } else {
      throw new Error(`Unsupported activation function: ${activationName}`);
    }
  }

  activationDerivative(activatedX, rawZ, layerIndex = 0) {
    const activationName = this.getActivationForLayer(layerIndex);

    if (activationName === "sigmoid") {
      return activatedX * (1 - activatedX);
    } else if (activationName === "tanh") {
      return 1 - activatedX * activatedX;
    } else if (activationName === "relu") {
      return rawZ > 0 ? 1 : 0;
    } else if (activationName === "linear") {
      return 1;
    } else {
      throw new Error(`Unsupported activation function: ${activationName}`);
    }
  }
}
