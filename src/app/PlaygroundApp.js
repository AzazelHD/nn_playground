import { AppState } from "../state/AppState.js";
import { NetworkModel } from "../model/NetworkModel.js";
import { DataManager } from "../data/DataManager.js";
import { Trainer } from "../training/Trainer.js";
import { NetworkRenderer } from "../rendering/NetworkRenderer.js";
import { MetricsRenderer } from "../rendering/MetricsRenderer.js";

export class PlaygroundApp {
  constructor() {
    this.state = new AppState();

    this.elements = {
      topologyForm: document.getElementById("topology-form"),
      layerList: document.getElementById("layer-list"),
      activation: document.getElementById("activation-select"),
      sampleInput: document.getElementById("sample-input"),
      sampleTarget: document.getElementById("sample-target"),
      addSampleBtn: document.getElementById("add-sample-btn"),
      clearSamplesBtn: document.getElementById("clear-samples-btn"),
      sampleCount: document.getElementById("sample-count"),
      sampleList: document.getElementById("sample-list"),
      learningRate: document.getElementById("learning-rate"),
      epochCount: document.getElementById("epoch-count"),
      trainOnceBtn: document.getElementById("train-once-btn"),
      resetBtn: document.getElementById("reset-btn"),
      networkCanvas: document.getElementById("network-canvas"),
      metricsCanvas: document.getElementById("metrics-canvas"),
      metricsReadout: document.getElementById("metrics-readout"),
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
    this.bindUiEvents();
    this.renderSampleList();
    this.safeDrawTopology();
    this.metricsRenderer.updateReadout(null, null);
  }

  bindUiEvents() {
    this.elements.topologyForm.addEventListener("submit", (event) => {
      event.preventDefault();
      this.handleTopologySubmit();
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

    window.addEventListener("resize", () => {
      this.safeDrawTopology();
      this.safeDrawMetrics();
    });
  }

  handleTopologySubmit() {
    // TODO (You): Enforce learning-scope limits: total layers 2-3 and each layer size 1-3.
    const parsedTopology = this.elements.layerList.value
      .split(",")
      .map((n) => Number(n.trim()))
      .filter((n) => Number.isInteger(n) && n > 0);

    if (parsedTopology.length < 2 || parsedTopology.length > 3) {
      alert("Topology must have 2 or 3 layers.");
      return;
    }

    if (parsedTopology[0] !== 1 || parsedTopology[parsedTopology.length - 1] !== 1) {
      alert("For now, input and output layers must each have exactly 1 neuron.");
      return;
    }

    if (parsedTopology.some((size) => size < 1 || size > 3)) {
      alert("Each layer must contain between 1 and 3 neurons.");
      return;
    }

    this.state.topology = parsedTopology;
    this.state.activation = this.elements.activation.value;
    this.model = new NetworkModel(this.state.topology, this.state.activation);
    this.model.initializeParameters();
    this.trainer = new Trainer(this.model, this.state);
    this.validateDataset();
    this.safeDrawTopology();
  }

  handleAddSampleClick() {
    try {
      const sample = DataManager.createSampleFromInputs(
        this.elements.sampleInput.value,
        this.elements.sampleTarget.value,
      );
      const nextDataset = [...this.state.dataset, sample];
      DataManager.validateSampleShape(nextDataset, this.state.topology);
      this.state.dataset = nextDataset;
      this.elements.sampleInput.value = "";
      this.elements.sampleTarget.value = "";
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
      this.metricsRenderer.updateReadout(latest.loss, latest.accuracy);
      this.safeDrawMetrics();
      this.safeDrawTopology();
    } catch (error) {
      alert(error.message);
    }
  }

  handleResetClick() {
    this.state.metrics.lossHistory = [];
    this.state.metrics.accuracyHistory = [];
    this.state.metrics.latestLoss = null;
    this.state.metrics.latestAccuracy = null;
    this.state.dataset = [];
    this.model = new NetworkModel(this.state.topology, this.state.activation);
    this.model.initializeParameters();
    this.trainer = new Trainer(this.model, this.state);
    this.renderSampleList();
    this.metricsRenderer.updateReadout(null, null);
    this.safeDrawMetrics();
    this.safeDrawTopology();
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
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#f8fafc";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#475569";
    ctx.font = "16px IBM Plex Mono";
    ctx.fillText(message, 24, 40);
  }
}
