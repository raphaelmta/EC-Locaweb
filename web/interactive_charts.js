/**
 * ═══════════════════════════════════════════════════════════════════════════
 * AIOps Locaweb — Motor Gráfico Interativo Nativo em Canvas (HiDPI)
 * ═══════════════════════════════════════════════════════════════════════════
 * Calibração milimétrica de enquadramento responsivo para telas pequenas e grandes,
 * com proteção contra escala cumulativa, miras verticais (crosshair), tooltips e
 * renderização anti-sobreposição de eixos.
 */

window.InteractiveCharts = (function () {
  "use strict";

  function getTheme() {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    if (isDark) {
      return {
        bg: "#141423",
        surface: "#1a1b2e",
        grid: "rgba(255, 255, 255, 0.08)",
        text: "#94a3b8",
        textBright: "#f8fafc",
        primary: "#8b5cf6",
        primaryLight: "#a855f7",
        primaryGlow: "rgba(139, 92, 246, 0.35)",
        cyan: "#0ea5e9",
        cyanGlow: "rgba(14, 165, 233, 0.25)",
        green: "#10b981",
        amber: "#f59e0b",
        red: "#ef4444",
        redGlow: "rgba(239, 68, 68, 0.45)",
        band: "rgba(139, 92, 246, 0.18)",
        normalBand: "rgba(14, 165, 233, 0.12)",
      };
    }
    // High-contrast Light Theme (Clean slate, crisp typography, optimal WCAG AAA readability)
    return {
      bg: "#ffffff",
      surface: "#ffffff",
      grid: "rgba(15, 23, 42, 0.10)",
      text: "#334155",
      textBright: "#0f172a",
      primary: "#6d28d9",
      primaryLight: "#7c3aed",
      primaryGlow: "rgba(109, 40, 217, 0.25)",
      cyan: "#0284c7",
      cyanGlow: "rgba(2, 132, 199, 0.20)",
      green: "#16a34a",
      amber: "#d97706",
      red: "#dc2626",
      redGlow: "rgba(220, 38, 38, 0.35)",
      band: "rgba(109, 40, 217, 0.14)",
      normalBand: "rgba(2, 132, 199, 0.10)",
    };
  }

  const THEME = new Proxy({}, {
    get(target, prop) {
      return getTheme()[prop];
    }
  });

  // Tooltip DOM singleton
  let tooltipEl = null;

  function getTooltip() {
    if (!tooltipEl) {
      tooltipEl = document.createElement("div");
      tooltipEl.className = "chart-interactive-tooltip";
      tooltipEl.style.display = "none";
      document.body.appendChild(tooltipEl);
    }
    return tooltipEl;
  }

  function showTooltip(x, y, htmlContent) {
    const tip = getTooltip();
    tip.innerHTML = htmlContent;
    tip.style.display = "block";

    const tipRect = tip.getBoundingClientRect();
    const pad = 12;
    let left = x + pad;
    let top = y - tipRect.height - pad;

    if (left + tipRect.width > window.innerWidth - 16) {
      left = x - tipRect.width - pad;
    }
    if (top < 10) {
      top = y + pad + 10;
    }

    tip.style.left = `${Math.max(10, left)}px`;
    tip.style.top = `${Math.max(10, top)}px`;
  }

  function hideTooltip() {
    const tip = getTooltip();
    tip.style.display = "none";
  }

  // Cache para redesenho automático em caso de redimensionamento da janela ou container
  let cachedForecast = { canvas: null, data: null };
  let cachedAnomaly = { canvas: null, data: null };
  let resizeDebounceTimer = null;

  /**
   * Calibração robusta de Canvas HiDPI:
   * 1. Detecta dimensões reais do elemento pai (clientWidth/clientHeight) para evitar race-conditions.
   * 2. Usa ctx.setTransform(dpr, 0, 0, dpr, 0, 0) para NUNCA acumular matriz de escala em sucessivos redesenhos.
   */
  function setupCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const parent = canvas.parentElement;

    const parentW = parent ? parent.clientWidth : 0;
    const parentH = parent ? parent.clientHeight : 0;
    const rect = canvas.getBoundingClientRect();

    // Prioriza o clientWidth do container pai para garantir enquadramento perfeito
    const width = Math.max(220, Math.floor(parentW || rect.width || 320));
    const height = Math.max(160, Math.floor(parentH || rect.height || 260));

    const targetW = Math.round(width * dpr);
    const targetH = Math.round(height * dpr);

    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const ctx = canvas.getContext("2d");
    // Reseta SEMPRE a matriz de transformação para o DPR exato, impedindo distorção
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    return { ctx, width, height, dpr };
  }

  function handleResize() {
    clearTimeout(resizeDebounceTimer);
    resizeDebounceTimer = setTimeout(() => {
      if (cachedForecast.canvas && cachedForecast.data && cachedForecast.canvas.offsetParent !== null) {
        drawForecast(cachedForecast.canvas, cachedForecast.data);
      }
      if (cachedAnomaly.canvas && cachedAnomaly.data && cachedAnomaly.canvas.offsetParent !== null) {
        drawAnomalies(cachedAnomaly.canvas, cachedAnomaly.data);
      }
    }, 40);
  }

  window.addEventListener("resize", handleResize);

  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => {
      handleResize();
    });
    const attachObserver = () => {
      document.querySelectorAll(".chart-container-framed").forEach((el) => ro.observe(el));
      const main = document.querySelector(".main-content");
      if (main) ro.observe(main);
    };
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", attachObserver);
    } else {
      setTimeout(attachObserver, 80);
    }
  }

  /**
   * Helper que registra ouvintes de interação (mouse e touch) apenas UMA VEZ por canvas,
   * eliminando listeners duplicados e laços de redesenho recursivos.
   */
  function bindCanvasHover(canvas, callback) {
    canvas._hoverCallback = callback;
    if (!canvas._hoverBound) {
      canvas._hoverBound = true;

      canvas.addEventListener("mousemove", (e) => {
        if (!canvas._hoverCallback) return;
        const rect = canvas.getBoundingClientRect();
        const mouseX = e.clientX - rect.left;
        const mouseY = e.clientY - rect.top;
        canvas._hoverCallback(mouseX, mouseY, true);
      });

      canvas.addEventListener("mouseleave", () => {
        if (!canvas._hoverCallback) return;
        canvas._hoverCallback(0, 0, false);
      });

      // Suporte responsivo a dispositivos touch / mobile
      canvas.addEventListener(
        "touchmove",
        (e) => {
          if (!canvas._hoverCallback || !e.touches[0]) return;
          const rect = canvas.getBoundingClientRect();
          const mouseX = e.touches[0].clientX - rect.left;
          const mouseY = e.touches[0].clientY - rect.top;
          canvas._hoverCallback(mouseX, mouseY, true);
        },
        { passive: true }
      );

      canvas.addEventListener("touchend", () => {
        if (!canvas._hoverCallback) return;
        canvas._hoverCallback(0, 0, false);
      });
    }
  }

  // ── 1. Gráfico Interativo de Previsão (D+1 a D+30) ─────────────────────────
  function drawForecast(canvas, dataObj, activeHoverIdx = -1) {
    if (!canvas || !dataObj) return;
    cachedForecast = { canvas, data: dataObj };
    const { ctx, width, height } = setupCanvas(canvas);

    // Padding de enquadramento calibrado dinamicamente para evitar estouro em telas pequenas
    const isSmall = width < 520;
    const pad = {
      top: 26,
      right: isSmall ? 22 : 28,
      bottom: 36,
      left: isSmall ? 44 : 52,
    };
    const chartW = Math.max(80, width - pad.left - pad.right);
    const chartH = Math.max(60, height - pad.top - pad.bottom);

    const historical = dataObj.historical || [];
    const predictions = dataObj.predictions || [];

    // Combinar pontos com validação numérica
    const allPoints = [];
    historical.forEach((h) => {
      allPoints.push({
        date: h.data,
        actual: Number(h.volume),
        isForecast: false,
      });
    });

    if (allPoints.length > 0 && predictions.length > 0) {
      const lastHist = allPoints[allPoints.length - 1];
      predictions.forEach((p, idx) => {
        allPoints.push({
          date: p.data,
          weekday: p.dia_semana,
          forecast: Number(p.previsao_volume),
          lower: p.intervalo_inferior !== undefined ? Number(p.intervalo_inferior) : undefined,
          upper: p.intervalo_superior !== undefined ? Number(p.intervalo_superior) : undefined,
          isForecast: true,
          prevActual: idx === 0 ? lastHist.actual : null,
        });
      });
    }

    if (allPoints.length === 0) {
      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = THEME.text;
      ctx.font = "12px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Sem dados para exibição interativa.", width / 2, height / 2);
      return;
    }

    // Min & Max Y protegidos contra NaN e divisão por zero
    let minY = Infinity;
    let maxY = -Infinity;
    allPoints.forEach((p) => {
      if (p.actual !== undefined && !isNaN(p.actual)) {
        minY = Math.min(minY, p.actual);
        maxY = Math.max(maxY, p.actual);
      }
      if (p.forecast !== undefined && !isNaN(p.forecast)) {
        const low = p.lower !== undefined ? p.lower : p.forecast * 0.85;
        const up = p.upper !== undefined ? p.upper : p.forecast * 1.15;
        minY = Math.min(minY, low);
        maxY = Math.max(maxY, up);
      }
    });

    if (!isFinite(minY) || !isFinite(maxY) || minY === maxY) {
      minY = 0;
      maxY = 100;
    }

    // Margens superior e inferior confortáveis
    minY = Math.max(0, Math.floor(minY * 0.85));
    maxY = Math.ceil(maxY * 1.12);
    if (maxY <= minY) maxY = minY + 10;

    const totalPoints = allPoints.length;
    const getX = (idx) => {
      if (totalPoints <= 1) return pad.left + chartW / 2;
      return pad.left + (idx / (totalPoints - 1)) * chartW;
    };
    const getY = (val) => {
      const v = Math.max(minY, Math.min(maxY, Number(val) || minY));
      return pad.top + chartH - ((v - minY) / (maxY - minY)) * chartH;
    };

    // Fundo limpo
    ctx.clearRect(0, 0, width, height);

    // Eixo Y e Linhas de Grade
    const ySteps = height < 230 ? 3 : 5;
    ctx.strokeStyle = THEME.grid;
    ctx.lineWidth = 1;
    ctx.fillStyle = THEME.text;
    ctx.font = `${isSmall ? 9 : 10}px Inter, monospace`;
    ctx.textAlign = "right";

    for (let i = 0; i <= ySteps; i++) {
      const val = Math.round(minY + (i / ySteps) * (maxY - minY));
      const y = getY(val);

      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(width - pad.right, y);
      ctx.stroke();

      ctx.fillText(`${val}`, pad.left - 6, y + 3);
    }

    // Eixo X — Amostragem Inteligente com garantia anti-sobreposição e anti-estouro
    ctx.font = `${isSmall ? 9 : 10}px Inter, sans-serif`;
    const maxDateLabels = Math.max(3, Math.min(8, Math.floor(chartW / (isSmall ? 52 : 62))));
    const stepX = Math.max(1, Math.ceil((totalPoints - 1) / (maxDateLabels - 1)));

    allPoints.forEach((p, idx) => {
      const isFirst = idx === 0;
      const isLast = idx === totalPoints - 1;

      if (isFirst || isLast || idx % stepX === 0) {
        const x = getX(idx);
        const parts = (p.date || "").split("-");
        const label = parts.length === 3 ? `${parts[2]}/${parts[1]}` : p.date;

        // Alinhamento inteligente:
        // Primeiro rótulo alinha à esquerda para nunca colidir com o eixo Y
        // Último rótulo alinha à direita para nunca estourar a borda direita
        if (isFirst) {
          ctx.textAlign = "left";
        } else if (isLast) {
          ctx.textAlign = "right";
        } else {
          ctx.textAlign = "center";
        }

        ctx.fillStyle = p.isForecast ? THEME.primaryLight : THEME.text;
        ctx.fillText(label, x, height - pad.bottom + 18);
      }
    });

    // Faixa de Confiança (90%)
    const forecastIndices = [];
    allPoints.forEach((p, idx) => {
      if (p.isForecast || (idx > 0 && allPoints[idx + 1] && allPoints[idx + 1].isForecast)) {
        forecastIndices.push(idx);
      }
    });

    if (forecastIndices.length > 1) {
      ctx.beginPath();
      forecastIndices.forEach((idx, i) => {
        const p = allPoints[idx];
        const val = p.upper !== undefined ? p.upper : (p.actual !== undefined ? p.actual : p.forecast);
        const x = getX(idx);
        const y = getY(val);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      for (let i = forecastIndices.length - 1; i >= 0; i--) {
        const idx = forecastIndices[i];
        const p = allPoints[idx];
        const val = p.lower !== undefined ? p.lower : (p.actual !== undefined ? p.actual : p.forecast);
        const x = getX(idx);
        const y = getY(val);
        ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.fillStyle = THEME.band;
      ctx.fill();
    }

    // Linha Histórica (Ciano)
    ctx.beginPath();
    let hasHist = false;
    allPoints.forEach((p, idx) => {
      if (p.actual !== undefined && !isNaN(p.actual)) {
        const x = getX(idx);
        const y = getY(p.actual);
        if (!hasHist) {
          ctx.moveTo(x, y);
          hasHist = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
    });
    if (hasHist) {
      ctx.strokeStyle = THEME.cyan;
      ctx.lineWidth = isSmall ? 1.8 : 2.2;
      ctx.stroke();
    }

    // Linha de Previsão (Roxo Neon com conexão suave)
    ctx.beginPath();
    let hasPred = false;
    allPoints.forEach((p, idx) => {
      if (p.isForecast || (idx > 0 && allPoints[idx + 1] && allPoints[idx + 1].isForecast)) {
        const val = p.forecast !== undefined ? p.forecast : p.actual;
        if (val !== undefined && !isNaN(val)) {
          const x = getX(idx);
          const y = getY(val);
          if (!hasPred) {
            ctx.moveTo(x, y);
            hasPred = true;
          } else {
            ctx.lineTo(x, y);
          }
        }
      }
    });
    if (hasPred) {
      ctx.strokeStyle = THEME.primary;
      ctx.lineWidth = isSmall ? 2.2 : 2.8;
      ctx.stroke();

      // Pontos com brilho
      allPoints.forEach((p, idx) => {
        if (p.isForecast) {
          const x = getX(idx);
          const y = getY(p.forecast);

          ctx.beginPath();
          ctx.arc(x, y, isSmall ? 3 : 4, 0, Math.PI * 2);
          ctx.fillStyle = "#ffffff";
          ctx.fill();
          ctx.strokeStyle = THEME.primary;
          ctx.lineWidth = 2;
          ctx.stroke();
        }
      });
    }

    // Legenda Integrada de Alta Fidelidade (Anti-estouro)
    const legX = width - pad.right;
    const legY = pad.top - 10;
    ctx.font = "9px Inter, sans-serif";
    ctx.textAlign = "right";

    if (!isSmall) {
      ctx.fillStyle = THEME.primaryLight;
      ctx.fillText("● Previsão ML", legX, legY);
      const wPrev = ctx.measureText("● Previsão ML").width;

      ctx.fillStyle = THEME.cyan;
      ctx.fillText("● Histórico Real", legX - wPrev - 14, legY);
      const wHist = ctx.measureText("● Histórico Real").width;

      ctx.fillStyle = "rgba(192, 132, 252, 0.75)";
      ctx.fillText("░ Intervalo 90%", legX - wPrev - wHist - 24, legY);
    } else {
      ctx.fillStyle = THEME.primaryLight;
      ctx.fillText("● Prev.", legX, legY);
      const wPrev = ctx.measureText("● Prev.").width;
      ctx.fillStyle = THEME.cyan;
      ctx.fillText("● Hist.", legX - wPrev - 10, legY);
    }

    // Overlay Interativo (Mira Vertical & Ponto Ativo sob Cursor)
    if (activeHoverIdx >= 0 && activeHoverIdx < allPoints.length) {
      const pt = allPoints[activeHoverIdx];
      const ptX = getX(activeHoverIdx);
      const activeVal = pt.isForecast ? pt.forecast : pt.actual;
      const ptY = getY(activeVal);

      // Mira vertical tracejada
      ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(ptX, pad.top);
      ctx.lineTo(ptX, height - pad.bottom);
      ctx.stroke();
      ctx.setLineDash([]);

      // Ponto ativo com anel de destaque
      ctx.beginPath();
      ctx.arc(ptX, ptY, isSmall ? 5 : 6, 0, Math.PI * 2);
      ctx.fillStyle = pt.isForecast ? THEME.primary : THEME.cyan;
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.stroke();

      // Tooltip flutuante calibrado
      const tipoLabel = pt.isForecast ? "🔮 Previsão (ML)" : "📊 Histórico Real";
      const badgeClass = pt.isForecast ? "badge-forecast" : "badge-actual";

      let html = `
        <div class="tip-header">
          <span class="tip-badge ${badgeClass}">${tipoLabel}</span>
          <span class="tip-date">${pt.date}</span>
        </div>
        <div class="tip-row">
          <span class="tip-label">Volume de Chamados:</span>
          <strong class="tip-val" style="color:${pt.isForecast ? '#c084fc' : '#38bdf8'};">${activeVal}</strong>
        </div>
      `;

      if (pt.isForecast && pt.lower !== undefined && pt.upper !== undefined) {
        html += `
          <div class="tip-sub">Intervalo 90%: <strong>${pt.lower} → ${pt.upper}</strong></div>
        `;
      }

      const canvasRect = canvas.getBoundingClientRect();
      showTooltip(canvasRect.left + ptX, canvasRect.top + ptY, html);
    }

    // Registra listener sem recriação redundante
    bindCanvasHover(canvas, (mouseX, mouseY, isInside) => {
      if (!isInside) {
        hideTooltip();
        drawForecast(canvas, dataObj, -1);
        return;
      }

      let closestIdx = 0;
      let minDist = Infinity;
      allPoints.forEach((_, idx) => {
        const dist = Math.abs(getX(idx) - mouseX);
        if (dist < minDist) {
          minDist = dist;
          closestIdx = idx;
        }
      });

      drawForecast(canvas, dataObj, closestIdx);
    });
  }

  // ── 2. Gráfico Interativo de Anomalias (Isolation Forest) ──────────────────
  function drawAnomalies(canvas, dataObj, activeHoverIdx = -1) {
    if (!canvas || !dataObj) return;
    cachedAnomaly = { canvas, data: dataObj };
    const { ctx, width, height } = setupCanvas(canvas);

    const isSmall = width < 520;
    const pad = {
      top: 26,
      right: isSmall ? 22 : 28,
      bottom: 36,
      left: isSmall ? 44 : 52,
    };
    const chartW = Math.max(80, width - pad.left - pad.right);
    const chartH = Math.max(60, height - pad.top - pad.bottom);

    const timeline = dataObj.timeline || [];
    const anomalies = dataObj.anomalias || [];
    const mean = Number(dataObj.media_normal || 0);
    const std = Number(dataObj.desvio_normal || 0);

    if (timeline.length === 0) {
      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = THEME.text;
      ctx.font = "12px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Sem dados de timeline para o período.", width / 2, height / 2);
      return;
    }

    const anomalyMap = new Map();
    anomalies.forEach((a) => anomalyMap.set(a.data, a));

    let minV = Math.min(...timeline.map((t) => Number(t.volume) || 0));
    let maxV = Math.max(...timeline.map((t) => Number(t.volume) || 0));
    if (mean > 0) {
      minV = Math.min(minV, mean - 2.5 * std);
      maxV = Math.max(maxV, mean + 2.5 * std);
    }
    minV = Math.max(0, Math.floor(minV * 0.9));
    maxV = Math.ceil(maxV * 1.1);
    if (maxV <= minV) maxV = minV + 10;

    const totalPoints = timeline.length;
    const getX = (i) => {
      if (totalPoints <= 1) return pad.left + chartW / 2;
      return pad.left + (i / (totalPoints - 1)) * chartW;
    };
    const getY = (v) => {
      const val = Math.max(minV, Math.min(maxV, Number(v) || minV));
      return pad.top + chartH - ((val - minV) / (maxV - minV)) * chartH;
    };

    ctx.clearRect(0, 0, width, height);

    // Eixo Y e Linhas de Grade
    ctx.strokeStyle = THEME.grid;
    ctx.lineWidth = 1;
    ctx.fillStyle = THEME.text;
    ctx.font = `${isSmall ? 9 : 10}px Inter, monospace`;
    ctx.textAlign = "right";

    const ySteps = height < 230 ? 3 : 5;
    for (let i = 0; i <= ySteps; i++) {
      const val = Math.round(minV + (i / ySteps) * (maxV - minV));
      const y = getY(val);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(width - pad.right, y);
      ctx.stroke();
      ctx.fillText(`${val}`, pad.left - 6, y + 3);
    }

    // Banda Normal (±2 Desvios Padrão)
    if (mean > 0 && std > 0) {
      const topBand = getY(mean + 2 * std);
      const botBand = getY(Math.max(0, mean - 2 * std));
      ctx.fillStyle = THEME.normalBand;
      ctx.fillRect(pad.left, topBand, chartW, Math.max(2, botBand - topBand));

      // Linha da Média (Tracejada)
      ctx.strokeStyle = "rgba(255, 255, 255, 0.25)";
      ctx.setLineDash([5, 5]);
      ctx.beginPath();
      const meanY = getY(mean);
      ctx.moveTo(pad.left, meanY);
      ctx.lineTo(width - pad.right, meanY);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Linha Contínua de Volume
    ctx.beginPath();
    timeline.forEach((item, idx) => {
      const x = getX(idx);
      const y = getY(item.volume);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = THEME.cyan;
    ctx.lineWidth = isSmall ? 1.8 : 2;
    ctx.stroke();

    // Área sob a curva
    ctx.lineTo(getX(timeline.length - 1), getY(minV));
    ctx.lineTo(getX(0), getY(minV));
    ctx.closePath();
    ctx.fillStyle = THEME.cyanGlow;
    ctx.fill();

    // Rótulos do Eixo X anti-sobreposição
    ctx.font = `${isSmall ? 9 : 10}px Inter, sans-serif`;
    const maxLabels = Math.max(3, Math.min(8, Math.floor(chartW / (isSmall ? 52 : 62))));
    const stepX = Math.max(1, Math.ceil((totalPoints - 1) / (maxLabels - 1)));

    timeline.forEach((item, idx) => {
      const isFirst = idx === 0;
      const isLast = idx === totalPoints - 1;

      if (isFirst || isLast || idx % stepX === 0) {
        const parts = (item.data || "").split("-");
        const label = parts.length === 3 ? `${parts[2]}/${parts[1]}` : item.data;

        if (isFirst) {
          ctx.textAlign = "left";
        } else if (isLast) {
          ctx.textAlign = "right";
        } else {
          ctx.textAlign = "center";
        }

        ctx.fillStyle = THEME.text;
        ctx.fillText(label, getX(idx), height - pad.bottom + 18);
      }
    });

    // Pontos de Anomalia Destacados
    timeline.forEach((item, idx) => {
      const anom = anomalyMap.get(item.data);
      if (anom) {
        const x = getX(idx);
        const y = getY(item.volume);

        // Pulso halo
        ctx.beginPath();
        ctx.arc(x, y, isSmall ? 7 : 9, 0, Math.PI * 2);
        ctx.fillStyle = THEME.redGlow;
        ctx.fill();

        // Ponto central
        ctx.beginPath();
        ctx.arc(x, y, isSmall ? 4 : 5, 0, Math.PI * 2);
        ctx.fillStyle = THEME.red;
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.8;
        ctx.stroke();
      }
    });

    // Legenda integrada de anomalias
    const legX = width - pad.right;
    const legY = pad.top - 10;
    ctx.font = "9px Inter, sans-serif";
    ctx.textAlign = "right";

    if (!isSmall) {
      ctx.fillStyle = THEME.red;
      ctx.fillText("● Anomalia", legX, legY);
      const wAnom = ctx.measureText("● Anomalia").width;

      ctx.fillStyle = THEME.cyan;
      ctx.fillText("● Volume Real", legX - wAnom - 12, legY);
      const wVol = ctx.measureText("● Volume Real").width;

      ctx.fillStyle = "rgba(6, 182, 212, 0.75)";
      ctx.fillText("░ Faixa ±2σ", legX - wAnom - wVol - 22, legY);
    } else {
      ctx.fillStyle = THEME.red;
      ctx.fillText("● Anomalia", legX, legY);
      const wAnom = ctx.measureText("● Anomalia").width;
      ctx.fillStyle = THEME.cyan;
      ctx.fillText("● Vol.", legX - wAnom - 8, legY);
    }

    // Interatividade ativa sob hover
    if (activeHoverIdx >= 0 && activeHoverIdx < timeline.length) {
      const item = timeline[activeHoverIdx];
      const ptX = getX(activeHoverIdx);
      const ptY = getY(item.volume);
      const anom = anomalyMap.get(item.data);

      // Mira vertical
      ctx.strokeStyle = "rgba(255, 255, 255, 0.4)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(ptX, pad.top);
      ctx.lineTo(ptX, height - pad.bottom);
      ctx.stroke();
      ctx.setLineDash([]);

      // Ponto ativo
      ctx.beginPath();
      ctx.arc(ptX, ptY, isSmall ? 5 : 6, 0, Math.PI * 2);
      ctx.fillStyle = anom ? THEME.red : THEME.cyan;
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.stroke();

      let html = `
        <div class="tip-header">
          <span class="tip-badge ${anom ? 'badge-anomaly' : 'badge-normal'}">
            ${anom ? '🚨 ANOMALIA' : '✓ ESTÁVEL'}
          </span>
          <span class="tip-date">${item.data}</span>
        </div>
        <div class="tip-row">
          <span class="tip-label">Volume:</span>
          <strong class="tip-val" style="color:${anom ? '#f87171' : '#38bdf8'};">${item.volume} tickets</strong>
        </div>
      `;

      if (anom) {
        const tipoText = {
          pico_volume: "Pico de Volume",
          vale_volume: "Queda Atípica",
          duracao_atipica: "Duração Excessiva",
          concentracao_criticos: "Surto P1/P2",
        }[anom.tipo] || anom.tipo;

        html += `
          <div class="tip-anomaly-info">
            <div>Motivo: <strong>${tipoText}</strong></div>
            <div>Severidade: <span class="sev-tag">${anom.severidade || 'ALTA'}</span></div>
          </div>
          <div class="tip-hint">👉 Clique para investigar no chat</div>
        `;
      }

      const rect = canvas.getBoundingClientRect();
      showTooltip(rect.left + ptX, rect.top + ptY, html);
    }

    bindCanvasHover(canvas, (mouseX, mouseY, isInside) => {
      if (!isInside) {
        hideTooltip();
        drawAnomalies(canvas, dataObj, -1);
        return;
      }

      let closestIdx = 0;
      let minDist = Infinity;
      timeline.forEach((_, idx) => {
        const dist = Math.abs(getX(idx) - mouseX);
        if (dist < minDist) {
          minDist = dist;
          closestIdx = idx;
        }
      });

      drawAnomalies(canvas, dataObj, closestIdx);
    });

    // Clique para investigar anomalia diretamente no chat
    canvas.onclick = (e) => {
      const rect = canvas.getBoundingClientRect();
      const mouseX = e.clientX - rect.left;
      let closestIdx = 0;
      let minDist = Infinity;
      timeline.forEach((_, idx) => {
        const dist = Math.abs(getX(idx) - mouseX);
        if (dist < minDist) {
          minDist = dist;
          closestIdx = idx;
        }
      });
      const item = timeline[closestIdx];
      const anom = anomalyMap.get(item.data);
      if (anom && window.sendMessage) {
        window.sendMessage(
          `Investigue a anomalia do dia ${item.data} (${anom.tipo}): qual foi a causa provável e o plano de mitigação?`
        );
        const sidebar = document.getElementById("sidebar");
        if (sidebar && window.innerWidth < 900) sidebar.classList.add("open");
      }
    };
  }

  function redrawActive() {
    handleResize();
  }

  return {
    drawForecast,
    drawAnomalies,
    redrawActive,
    hideTooltip,
  };
})();
