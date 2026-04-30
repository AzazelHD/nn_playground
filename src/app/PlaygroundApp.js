import { AppState } from "../state/AppState.js";
import { NetworkModel } from "../model/NetworkModel.js";
import { ActivationFunctionType } from "../model/ActivationFunctionType.js";
import { DataManager } from "../data/DataManager.js";
import { Trainer } from "../training/Trainer.js";
import { NetworkRenderer } from "../rendering/NetworkRenderer.js";
import { MetricsRenderer } from "../rendering/MetricsRenderer.js";

export class PlaygroundApp {
  constructor() {
    this.maxHiddenLayers = 3;
    this.maxHiddenNeurons = 3;

    this.state = new AppState();

    this.elements = {
      themeToggle: document.getElementById("theme-toggle"),
      addHiddenLayerBtn: document.getElementById("add-hidden-layer-btn"),
      hiddenLayerControls: document.getElementById("hidden-layer-controls"),
      activation: document.getElementById("activation-select"),
      sampleTextarea: document.getElementById("sample-textarea"),
      addSampleBtn: document.getElementById("add-sample-btn"),
      clearSamplesBtn: document.getElementById("clear-samples-btn"),
      sampleCount: document.getElementById("sample-count"),
      sampleList: document.getElementById("sample-list"),
      learningRate: document.getElementById("learning-rate"),
      epochCount: document.getElementById("epoch-count"),
      trainOnceBtn: document.getElementById("train-once-btn"),
      resetBtn: document.getElementById("reset-btn"),
      predictInput: document.getElementById("predict-input"),
      predictBtn: document.getElementById("predict-btn"),
      predictReadout: document.getElementById("predict-readout"),
      networkCanvas: document.getElementById("network-canvas"),
      metricsCanvas: document.getElementById("metrics-canvas"),
      metricsReadout: document.getElementById("metrics-readout"),
      totalEpochsLabel: document.getElementById("total-epochs-label"),
      metricsModeBtn: document.getElementById("metrics-mode-btn"),
    };

    this.model = new NetworkModel(this.state.topology, this.state.activation);
    this.model.initializeParameters();
    this.trainer = new Trainer(this.model, this.state);
    this.networkRenderer = new NetworkRenderer(this.elements.networkCanvas);
    this.metricsRenderer = new MetricsRenderer(
      this.elements.metricsCanvas,
      this.elements.metricsReadout,
    );
  }

  start() {
    this.elements.activation.value = this.state.activation;
    this.applyTheme("dark");
    this.renderTopologyControls();
    this.bindUiEvents();
    this.renderSampleList();
    this.safeDrawTopology();
    this.metricsRenderer.updateReadout(null, null, null);
  }

  bindUiEvents() {
    this.elements.themeToggle.addEventListener("click", () => {
      const currentTheme = document.body.dataset.theme === "dark" ? "dark" : "light";
      const nextTheme = currentTheme === "dark" ? "light" : "dark";
      this.applyTheme(nextTheme);
    });

    this.elements.addHiddenLayerBtn.addEventListener("click", () => {
      this.handleAddHiddenLayerClick();
    });

    this.elements.hiddenLayerControls.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-action][data-hidden-index]");
      if (!button) {
        return;
      }

      const action = button.dataset.action;
      const hiddenLayerIndex = Number(button.dataset.hiddenIndex);
      this.handleNeuronControlClick(action, hiddenLayerIndex);
    });

    this.elements.activation.addEventListener("change", () => {
      this.state.activation = ActivationFunctionType.fromValue(this.elements.activation.value);
      this.rebuildModel(true);
    });

    this.elements.addSampleBtn.addEventListener("click", () => {
      this.handleAddSampleClick();
    });

    this.elements.clearSamplesBtn.addEventListener("click", () => {
      this.handleClearSamplesClick();
    });

    this.elements.trainOnceBtn.addEventListener("click", () => {
      this.handleTrainClick();
    });

    this.elements.resetBtn.addEventListener("click", () => {
      this.handleResetClick();
    });

    this.elements.predictBtn.addEventListener("click", () => {
      this.handlePredictClick();
    });

    this.elements.metricsModeBtn.addEventListener("click", () => {
      const isR2 = this.metricsRenderer.mode === "r2";
      this.metricsRenderer.mode = isR2 ? "relative" : "r2";
      this.elements.metricsModeBtn.textContent = isR2 ? "R²" : "±5%";
      this.metricsRenderer.updateReadout(
        this.state.metrics.latestLoss,
        this.state.metrics.latestAccuracy,
        this.state.metrics.latestR2,
      );
      this.metricsRenderer.drawHistory(
        this.state.metrics.lossHistory,
        this.state.metrics.accuracyHistory,
        this.state.metrics.r2History,
      );
    });

    window.addEventListener("resize", () => {
      this.safeDrawTopology();
      this.safeDrawMetrics();
    });
  }

  getHiddenLayerSizes() {
    return this.state.topology.slice(1, -1);
  }

  applyHiddenLayerSizes(hiddenLayerSizes) {
    this.state.topology = [1, ...hiddenLayerSizes, 1];
    this.renderTopologyControls();
    this.rebuildModel(true);
  }

  handleAddHiddenLayerClick() {
    const hiddenLayerSizes = this.getHiddenLayerSizes();
    if (hiddenLayerSizes.length >= this.maxHiddenLayers) {
      return;
    }

    hiddenLayerSizes.push(1);
    this.applyHiddenLayerSizes(hiddenLayerSizes);
  }

  handleNeuronControlClick(action, hiddenLayerIndex) {
    const hiddenLayerSizes = this.getHiddenLayerSizes();
    const layerSize = hiddenLayerSizes[hiddenLayerIndex];

    if (!Number.isInteger(layerSize)) {
      return;
    }

    if (action === "remove-layer") {
      hiddenLayerSizes.splice(hiddenLayerIndex, 1);
    } else if (action === "increase") {
      hiddenLayerSizes[hiddenLayerIndex] = Math.min(this.maxHiddenNeurons, layerSize + 1);
    } else if (action === "decrease") {
      hiddenLayerSizes[hiddenLayerIndex] = Math.max(1, layerSize - 1);
    }

    this.applyHiddenLayerSizes(hiddenLayerSizes);
  }

  renderTopologyControls() {
    const hiddenLayerSizes = this.getHiddenLayerSizes();
    const addBtn = this.elements.addHiddenLayerBtn;
    this.elements.hiddenLayerControls.innerHTML = "";

    hiddenLayerSizes.forEach((size, index) => {
      const layerCard = document.createElement("div");
      layerCard.className = "layer-card";

      // × remove button — absolutely positioned to top-right corner
      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "remove-layer-btn";
      removeBtn.dataset.action = "remove-layer";
      removeBtn.dataset.hiddenIndex = String(index);
      removeBtn.setAttribute("aria-label", `Remove hidden layer ${index + 1}`);
      removeBtn.textContent = "✕";

      const title = document.createElement("p");
      title.className = "layer-title";
      title.textContent = `Hidden ${index + 1}`;

      const sizeReadout = document.createElement("p");
      sizeReadout.className = "layer-size";
      sizeReadout.textContent = `${size} ${size === 1 ? "neuron" : "neurons"}`;

      const meta = document.createElement("div");
      meta.className = "layer-meta";
      meta.appendChild(title);
      meta.appendChild(sizeReadout);

      const increaseBtn = document.createElement("button");
      increaseBtn.type = "button";
      increaseBtn.className = "layer-step-btn";
      increaseBtn.dataset.action = "increase";
      increaseBtn.dataset.hiddenIndex = String(index);
      increaseBtn.disabled = size >= this.maxHiddenNeurons;
      increaseBtn.textContent = "+";

      const decreaseBtn = document.createElement("button");
      decreaseBtn.type = "button";
      decreaseBtn.className = "layer-step-btn";
      decreaseBtn.dataset.action = "decrease";
      decreaseBtn.dataset.hiddenIndex = String(index);
      decreaseBtn.disabled = size <= 1;
      decreaseBtn.textContent = "−";

      const controls = document.createElement("div");
      controls.className = "layer-action-group";
      controls.appendChild(increaseBtn);
      controls.appendChild(decreaseBtn);

      layerCard.appendChild(removeBtn);
      layerCard.appendChild(meta);
      layerCard.appendChild(controls);
      this.elements.hiddenLayerControls.appendChild(layerCard);
    });

    const reachedMaxHiddenLayers = hiddenLayerSizes.length >= this.maxHiddenLayers;
    if (!reachedMaxHiddenLayers) {
      addBtn.disabled = false;
      this.elements.hiddenLayerControls.appendChild(addBtn);
    }
  }

  rebuildModel(clearMetrics = false) {
    this.model = new NetworkModel(this.state.topology, this.state.activation);
    this.model.initializeParameters();
    this.trainer = new Trainer(this.model, this.state);
    this.totalEpochs = 0;
    if (this.elements.totalEpochsLabel) {
      this.elements.totalEpochsLabel.textContent = `Total epochs: 0`;
    }

    if (clearMetrics) {
      this.state.metrics.r2History = [];
      this.state.metrics.lossHistory = [];
      this.state.metrics.accuracyHistory = [];
      this.state.metrics.latestLoss = null;
      this.state.metrics.latestAccuracy = null;
      this.state.metrics.latestR2 = null;
      this.metricsRenderer.updateReadout(null, null, null);
      this.safeDrawMetrics();
    }

    this.validateDataset();
    this.safeDrawTopology();
  }

  applyTheme(theme) {
    const normalizedTheme = theme === "dark" ? "dark" : "light";
    document.body.dataset.theme = normalizedTheme;
    const isDark = normalizedTheme === "dark";
    this.elements.themeToggle.setAttribute("aria-pressed", String(isDark));
    this.elements.themeToggle.dataset.theme = normalizedTheme;
    this.safeDrawTopology();
    this.safeDrawMetrics();
  }

  handleAddSampleClick() {
    try {
      const inputSize = this.state.topology[0];
      const outputSize = this.state.topology[this.state.topology.length - 1];
      const newSamples = DataManager.parseBulkSamples(
        this.elements.sampleTextarea.value,
        inputSize,
        outputSize,
      );
      const nextDataset = [...this.state.dataset, ...newSamples];
      DataManager.validateSampleShape(nextDataset, this.state.topology);
      this.state.dataset = nextDataset;
      this.elements.sampleTextarea.value = "";
      this.renderSampleList();
    } catch (error) {
      alert(error.message);
    }
  }

  handleClearSamplesClick() {
    this.state.dataset = [];
    this.renderSampleList();
  }

  validateDataset() {
    if (!this.state.dataset.length) {
      this.renderSampleList();
      return;
    }

    try {
      DataManager.validateSampleShape(this.state.dataset, this.state.topology);
      this.renderSampleList();
    } catch (error) {
      alert(error.message);
    }
  }

  renderSampleList() {
    this.elements.sampleCount.textContent = `Samples: ${this.state.dataset.length}`;
    this.elements.sampleList.innerHTML = "";

    this.state.dataset.forEach((sample, index) => {
      const item = document.createElement("li");
      item.textContent = `${index + 1}) (${sample.input.join(", ")}) -> (${sample.target.join(", ")})`;
      this.elements.sampleList.appendChild(item);
    });
  }

  handleTrainClick() {
    if (!this.state.dataset.length) {
      alert("Load dataset first.");
      return;
    }

    this.state.learningRate = Number(this.elements.learningRate.value);
    const epochs = Number(this.elements.epochCount.value);

    try {
      const latest = this.trainer.runTraining(this.state.dataset, epochs);
      this.totalEpochs += epochs;
      if (this.elements.totalEpochsLabel) {
        this.elements.totalEpochsLabel.textContent = `Total epochs: ${this.totalEpochs.toLocaleString()}`;
      }
      this.metricsRenderer.updateReadout(latest.loss, latest.accuracy, latest.r2);
      this.metricsRenderer.drawHistory(
        this.state.metrics.lossHistory,
        this.state.metrics.accuracyHistory,
        this.state.metrics.r2History,
      );
      this.safeDrawTopology();
    } catch (error) {
      alert(error.message);
    }
  }

  handleResetClick() {
    this.rebuildModel(true);
    this.elements.predictReadout.textContent = "Output: --";
    this.metricsRenderer.updateReadout(null, null, null);
    this.metricsRenderer.drawHistory([], [], []);
  }

  handlePredictClick() {
    try {
      const inputValues = DataManager.parseNumberList(this.elements.predictInput.value, "Input");
      const expectedInputs = this.state.topology[0];
      if (inputValues.length !== expectedInputs) {
        throw new Error(`Expected ${expectedInputs} input value(s), got ${inputValues.length}.`);
      }
      const cache = this.model.forward(inputValues);
      const output = cache.output.map((v) => v.toFixed(4)).join(", ");
      this.elements.predictReadout.textContent = `Output: ${output}`;
    } catch (error) {
      alert(error.message);
    }
  }

  safeDrawTopology() {
    try {
      this.networkRenderer.drawTopology(this.state.topology, this.model);
    } catch (error) {
      this.drawPlaceholder(
        this.elements.networkCanvas,
        "Implement drawTopology() to render nodes and edges.",
      );
    }
  }

  safeDrawMetrics() {
    try {
      this.metricsRenderer.drawHistory(
        this.state.metrics.lossHistory,
        this.state.metrics.accuracyHistory,
        this.state.metrics.r2History,
      );
    } catch (error) {
      this.drawPlaceholder(
        this.elements.metricsCanvas,
        "Implement drawHistory() to render loss/accuracy lines.",
      );
    }
  }

  drawPlaceholder(canvas, message) {
    const ctx = canvas.getContext("2d");
    const styles = getComputedStyle(document.body);
    const canvasBg = styles.getPropertyValue("--canvas-bg").trim() || "#f8fafc";
    const textColor = styles.getPropertyValue("--ink-1").trim() || "#475569";
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = canvasBg;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = textColor;
    ctx.font = "16px IBM Plex Mono";
    ctx.fillText(message, 24, 40);
  }
}
