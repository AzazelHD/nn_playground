export class NetworkRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
  }

  drawTopology(topology, model) {
    this.resizeCanvas();

    const ctx = this.ctx;
    const styles = getComputedStyle(document.body);
    const canvasBg = styles.getPropertyValue("--canvas-bg").trim() || "#fffdf7";
    const axisInk = styles.getPropertyValue("--ink-1").trim() || "#4d5b6a";
    const edgeColor = styles.getPropertyValue("--line").trim() || "#94a3b8";
    const weightColor = styles.getPropertyValue("--accent-0").trim() || "#0f766e";
    const biasColor = styles.getPropertyValue("--accent-1").trim() || "#a16207";
    const nodeStroke = styles.getPropertyValue("--accent-0").trim() || "#0f766e";
    const nodeInk = styles.getPropertyValue("--ink-0").trim() || "#1f2a37";
    const nodeFill = styles.getPropertyValue("--bg-1").trim() || "#ffffff";
    const width = this.displayWidth;
    const height = this.displayHeight;
    const neuronRadius = width < 560 ? 24 : width < 900 ? 30 : 36;
    // Keep input/output anchored near 5% margins while ensuring circles stay inside bounds.
    const horizontalMargin = Math.max(Math.floor(width * 0.05), neuronRadius + 2);
    const topBottomPadding = Math.max(44, Math.min(80, Math.floor(height * 0.16)));
    const usableWidth = Math.max(0, width - horizontalMargin * 2);
    const layerGap = topology.length > 1 ? usableWidth / (topology.length - 1) : 0;
    const layers = topology.map((layerSize, layerIndex) => {
      const x = horizontalMargin + layerIndex * layerGap;
      const verticalGap = layerSize > 1 ? (height - topBottomPadding * 2) / (layerSize - 1) : 0;

      return Array.from({ length: layerSize }, (_, neuronIndex) => {
        const y = layerSize === 1 ? height / 2 : topBottomPadding + neuronIndex * verticalGap;
        return { x, y, layerIndex, neuronIndex };
      });
    });

    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = canvasBg;
    ctx.fillRect(0, 0, width, height);

    this.drawLayerLabels(topology, width, axisInk);
    this.drawConnections(layers, neuronRadius, model, edgeColor, weightColor);
    this.drawNeurons(
      layers,
      topology,
      neuronRadius,
      model,
      nodeStroke,
      nodeInk,
      nodeFill,
      biasColor,
    );
  }

  resizeCanvas() {
    const rect = this.canvas.getBoundingClientRect();
    const cssWidth = Math.max(320, Math.floor(rect.width));
    const cssHeight = Math.max(240, Math.floor(rect.height));
    const dpr = window.devicePixelRatio || 1;
    const nextWidth = Math.floor(cssWidth * dpr);
    const nextHeight = Math.floor(cssHeight * dpr);

    if (this.canvas.width !== nextWidth || this.canvas.height !== nextHeight) {
      this.canvas.width = nextWidth;
      this.canvas.height = nextHeight;
    }

    this.displayWidth = cssWidth;
    this.displayHeight = cssHeight;
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  drawLayerLabels(topology, width, axisInk) {
    const ctx = this.ctx;
    const displayWidth = this.displayWidth ?? width;

    ctx.fillStyle = axisInk;
    ctx.font = displayWidth < 620 ? "12px IBM Plex Mono" : "14px IBM Plex Mono";
    ctx.fillText("Input", 36, 28);
    ctx.fillText("Output", width - 88, 28);

    if (topology.length === 3) {
      ctx.fillText("Hidden", width / 2 - 24, 28);
    }
  }

  drawConnections(layers, neuronRadius, model, edgeColor, weightColor) {
    const ctx = this.ctx;
    const displayWidth = this.displayWidth ?? this.canvas.width;

    for (let layerIndex = 1; layerIndex < layers.length; layerIndex += 1) {
      const previousLayer = layers[layerIndex - 1];
      const currentLayer = layers[layerIndex];

      previousLayer.forEach((fromNode) => {
        currentLayer.forEach((toNode) => {
          const weight =
            model?.weights?.[layerIndex - 1]?.[toNode.neuronIndex]?.[fromNode.neuronIndex];
          const edgeStartX = fromNode.x + neuronRadius;
          const edgeStartY = fromNode.y;
          const edgeEndX = toNode.x - neuronRadius;
          const edgeEndY = toNode.y;

          ctx.strokeStyle = edgeColor;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(edgeStartX, edgeStartY);
          ctx.lineTo(edgeEndX, edgeEndY);
          ctx.stroke();

          // Place label at 30% from source so crossing connections don't stack at the midpoint
          const t = 0.3;
          const labelX = edgeStartX + t * (edgeEndX - edgeStartX);
          const labelY = edgeStartY + t * (edgeEndY - edgeStartY);

          ctx.font = displayWidth < 620 ? "16px IBM Plex Mono" : "19px IBM Plex Mono";
          ctx.textAlign = "center";
          ctx.fillStyle = weightColor;
          ctx.fillText(
            Number.isFinite(weight) ? `weight: ${weight.toFixed(2)}` : "weight: ?",
            labelX,
            labelY - 6,
          );
          ctx.textAlign = "left";
        });
      });
    }
  }

  drawNeurons(layers, topology, neuronRadius, model, nodeStroke, nodeInk, nodeFill, biasColor) {
    const ctx = this.ctx;
    const displayWidth = this.displayWidth ?? this.canvas.width;

    layers.forEach((layer, layerIndex) => {
      const isInput = layerIndex === 0;
      const isHidden = layerIndex > 0 && layerIndex < topology.length - 1;
      const isOutput = layerIndex === topology.length - 1;

      layer.forEach((node) => {
        ctx.fillStyle = nodeFill;
        ctx.strokeStyle = nodeStroke;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.arc(node.x, node.y, neuronRadius, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        if (isHidden || isOutput) {
          const bias = model?.biases?.[layerIndex - 1]?.[node.neuronIndex];
          const biasLabel = Number.isFinite(bias) ? bias.toFixed(2) : "?";
          ctx.fillStyle = biasColor;
          ctx.font = displayWidth < 720 ? "bold 12px IBM Plex Mono" : "bold 13px IBM Plex Mono";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(biasLabel, node.x, node.y);

          ctx.font = displayWidth < 720 ? "10px IBM Plex Mono" : "11px IBM Plex Mono";
          ctx.fillText("bias", node.x, node.y + neuronRadius + 12);
        } else {
          const displayValue = this.getNeuronDisplayValue(
            layerIndex,
            topology.length,
            node.neuronIndex,
            model,
          );
          ctx.fillStyle = nodeInk;
          ctx.font = displayWidth < 720 ? "13px IBM Plex Mono" : "14px IBM Plex Mono";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(displayValue, node.x, node.y);
        }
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
