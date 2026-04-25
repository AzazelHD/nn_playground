export class NetworkRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
  }

  drawTopology(topology, model) {
    this.resizeCanvas();

    const ctx = this.ctx;
    const width = this.canvas.width;
    const height = this.canvas.height;
    const neuronRadius = width < 720 ? 24 : 30;
    const leftPadding = 90;
    const usableWidth = width - leftPadding * 2;
    const layerGap = topology.length > 1 ? usableWidth / (topology.length - 1) : 0;
    const layers = topology.map((layerSize, layerIndex) => {
      const x = leftPadding + layerIndex * layerGap;
      const verticalGap = layerSize > 1 ? (height - 160) / (layerSize - 1) : 0;

      return Array.from({ length: layerSize }, (_, neuronIndex) => {
        const y = layerSize === 1 ? height / 2 : 80 + neuronIndex * verticalGap;
        return { x, y, layerIndex, neuronIndex };
      });
    });

    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#fffdf7";
    ctx.fillRect(0, 0, width, height);

    this.drawLayerLabels(topology, width);
    this.drawConnections(layers, neuronRadius, model);
    this.drawNeurons(layers, topology, neuronRadius, model);
  }

  resizeCanvas() {
    const rect = this.canvas.getBoundingClientRect();
    const nextWidth = Math.max(320, Math.floor(rect.width));
    const nextHeight = Math.max(240, Math.floor(rect.height));

    if (this.canvas.width !== nextWidth || this.canvas.height !== nextHeight) {
      this.canvas.width = nextWidth;
      this.canvas.height = nextHeight;
    }
  }

  drawLayerLabels(topology, width) {
    const ctx = this.ctx;

    ctx.fillStyle = "#4d5b6a";
    ctx.font = "14px IBM Plex Mono";
    ctx.fillText("Input", 36, 28);
    ctx.fillText("Output", width - 88, 28);

    if (topology.length === 3) {
      ctx.fillText("Hidden", width / 2 - 24, 28);
    }
  }

  drawConnections(layers, neuronRadius, model) {
    const ctx = this.ctx;

    for (let layerIndex = 1; layerIndex < layers.length; layerIndex += 1) {
      const previousLayer = layers[layerIndex - 1];
      const currentLayer = layers[layerIndex];

      previousLayer.forEach((fromNode) => {
        currentLayer.forEach((toNode) => {
          const weight =
            model?.weights?.[layerIndex - 1]?.[toNode.neuronIndex]?.[fromNode.neuronIndex];
          const bias = model?.biases?.[layerIndex - 1]?.[toNode.neuronIndex];
          const midX = (fromNode.x + toNode.x) / 2;
          const midY = (fromNode.y + toNode.y) / 2;

          ctx.strokeStyle = "#94a3b8";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(fromNode.x + neuronRadius, fromNode.y);
          ctx.lineTo(toNode.x - neuronRadius, toNode.y);
          ctx.stroke();

          ctx.font = "12px IBM Plex Mono";
          ctx.fillStyle = "#0f766e";
          ctx.fillText(
            Number.isFinite(weight) ? `w ${weight.toFixed(2)}` : "w ?",
            midX - 18,
            midY - 6,
          );

          ctx.fillStyle = "#a16207";
          ctx.fillText(
            Number.isFinite(bias) ? `b ${bias.toFixed(2)}` : "b ?",
            midX - 18,
            midY + 10,
          );
        });
      });
    }
  }

  drawNeurons(layers, topology, neuronRadius, model) {
    const ctx = this.ctx;

    layers.forEach((layer, layerIndex) => {
      layer.forEach((node) => {
        const displayValue = this.getNeuronDisplayValue(
          layerIndex,
          topology.length,
          node.neuronIndex,
          model,
        );

        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = "#0f766e";
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.arc(node.x, node.y, neuronRadius, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = "#1f2a37";
        ctx.font = this.canvas.width < 720 ? "11px IBM Plex Mono" : "12px IBM Plex Mono";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(displayValue, node.x, node.y);
      });
    });

    ctx.textAlign = "start";
    ctx.textBaseline = "alphabetic";
  }

  getNeuronDisplayValue(layerIndex, totalLayers, neuronIndex, model) {
    if (layerIndex === 0 || layerIndex === totalLayers - 1) {
      return "0.00";
    }

    const bias = model?.biases?.[layerIndex - 1]?.[neuronIndex] ?? 0;
    return bias.toFixed(2);
  }
}
