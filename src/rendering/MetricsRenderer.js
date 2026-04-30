export class MetricsRenderer {
  constructor(canvas, readoutElement) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.readoutElement = readoutElement;
    this._animFrameId = null;
    // "relative" | "r2"
    this.mode = "relative";
  }

  resizeCanvas() {
    const rect = this.canvas.getBoundingClientRect();
    const cssWidth = Math.max(320, Math.floor(rect.width));
    const cssHeight = Math.max(120, Math.floor(rect.height));
    const dpr = window.devicePixelRatio || 1;
    const nextWidth = Math.floor(cssWidth * dpr);
    const nextHeight = Math.floor(cssHeight * dpr);

    if (this.canvas.width !== nextWidth || this.canvas.height !== nextHeight) {
      this.canvas.width = nextWidth;
      this.canvas.height = nextHeight;
    }

    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  drawHistory(lossHistory, accuracyHistory, r2History, visibleCount = Infinity) {
    this.resizeCanvas();
    const ctx = this.ctx;
    const styles = getComputedStyle(document.body);
    const canvasBg = styles.getPropertyValue("--canvas-bg").trim() || "#fffdf7";
    const lineColor = styles.getPropertyValue("--line").trim() || "#cbd5e1";
    const textColor = styles.getPropertyValue("--ink-1").trim() || "#64748b";
    const lossColor = styles.getPropertyValue("--accent-0").trim() || "#0f766e";
    const accuracyColor = styles.getPropertyValue("--accent-1").trim() || "#a16207";
    const width = this.canvas.width;
    const height = this.canvas.height;
    const compact = width < 520 || height < 150;

    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = canvasBg;
    ctx.fillRect(0, 0, width, height);

    const paddingLeft = compact ? 42 : 56;
    const paddingRight = compact ? 12 : 20;
    const paddingTop = compact ? 12 : 20;
    const paddingBottom = compact ? 24 : 36;
    const plotWidth = width - paddingLeft - paddingRight;
    const plotHeight = height - paddingTop - paddingBottom;

    ctx.strokeStyle = lineColor;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(paddingLeft, paddingTop);
    ctx.lineTo(paddingLeft, paddingTop + plotHeight);
    ctx.lineTo(paddingLeft + plotWidth, paddingTop + plotHeight);
    ctx.stroke();

    if (!Array.isArray(lossHistory) || lossHistory.length === 0) {
      ctx.fillStyle = textColor;
      ctx.font = compact ? "11px IBM Plex Mono" : "13px IBM Plex Mono";
      ctx.fillText("Train to see loss history", paddingLeft + 8, paddingTop + 24);
      return;
    }

    const safeLossValues = lossHistory.map((value) =>
      Number.isFinite(value) && value >= 0 ? value : 0,
    );
    // Scale is always computed from the full history so axes don't jump during animation.
    const maxLoss = Math.max(...safeLossValues, 1e-6);
    const minLoss = Math.min(...safeLossValues, 0);
    const lossRange = Math.max(maxLoss - minLoss, 1e-6);

    const visibleLoss = safeLossValues.slice(0, visibleCount);

    const toX = (index, total) => {
      if (total <= 1) {
        return paddingLeft;
      }
      return paddingLeft + (index / (total - 1)) * plotWidth;
    };

    const toLossY = (lossValue) => {
      return paddingTop + plotHeight - ((lossValue - minLoss) / lossRange) * plotHeight;
    };

    // Loss curve (primary signal for this regression playground).
    ctx.strokeStyle = lossColor;
    ctx.lineWidth = 2;
    ctx.beginPath();
    visibleLoss.forEach((lossValue, index) => {
      const x = toX(index, safeLossValues.length);
      const y = toLossY(lossValue);
      if (index === 0) {
        ctx.moveTo(x, y);
      } else {
        ctx.lineTo(x, y);
      }
    });
    ctx.stroke();

    // Second metric overlay — relative accuracy (%) or R², toggled by mode.
    const useR2 = this.mode === "r2";
    const secondHistory = useR2 ? r2History : accuracyHistory;
    const secondLabel = useR2 ? "R²" : "acc±5%";

    if (Array.isArray(secondHistory) && secondHistory.length > 0) {
      const safeValues = secondHistory.map((value) => {
        if (!Number.isFinite(value)) return useR2 ? 0.5 : 0;
        if (useR2) return (Math.max(-1, Math.min(1, value)) + 1) / 2;
        return Math.min(1, Math.max(0, value));
      });
      const visibleSecond = safeValues.slice(0, visibleCount);

      ctx.strokeStyle = accuracyColor;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      visibleSecond.forEach((v, index) => {
        const x = toX(index, safeValues.length);
        const y = paddingTop + plotHeight - v * plotHeight;
        if (index === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    ctx.fillStyle = textColor;
    ctx.font = compact ? "10px IBM Plex Mono" : "12px IBM Plex Mono";
    ctx.fillText("Loss", paddingLeft + 4, paddingTop + 14);
    ctx.fillText("Epoch", paddingLeft + plotWidth - 44, paddingTop + plotHeight + 24);

    ctx.fillStyle = lossColor;
    ctx.fillText(`max loss ${maxLoss.toFixed(3)}`, paddingLeft + 52, paddingTop + 14);
    ctx.fillStyle = accuracyColor;
    ctx.fillText(secondLabel, compact ? paddingLeft + 132 : paddingLeft + 200, paddingTop + 14);
  }

  updateReadout(loss, accuracy, r2) {
    const lossText = Number.isFinite(loss) ? loss.toFixed(4) : "--";
    if (this.mode === "r2") {
      const r2Text = Number.isFinite(r2) ? r2.toFixed(4) : "--";
      this.readoutElement.textContent = `R²: ${r2Text} | Loss: ${lossText}`;
    } else {
      const accText = Number.isFinite(accuracy) ? (accuracy * 100).toFixed(1) + "%" : "--";
      this.readoutElement.textContent = `Acc (±5%): ${accText} | Loss: ${lossText}`;
    }
  }

  animateHistory(lossHistory, accuracyHistory, pointsPerFrame = 15) {
    if (this._animFrameId !== null) {
      cancelAnimationFrame(this._animFrameId);
      this._animFrameId = null;
    }

    const total = Array.isArray(lossHistory) ? lossHistory.length : 0;
    if (total === 0) {
      this.drawHistory(lossHistory, accuracyHistory);
      return;
    }

    let visible = pointsPerFrame;

    const step = () => {
      this.drawHistory(lossHistory, accuracyHistory, visible);
      if (visible < total) {
        visible = Math.min(visible + pointsPerFrame, total);
        this._animFrameId = requestAnimationFrame(step);
      } else {
        this._animFrameId = null;
      }
    };

    this._animFrameId = requestAnimationFrame(step);
  }
}
