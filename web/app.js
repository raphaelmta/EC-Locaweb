/* ═══════════════════════════════════════════════════════════════════════
   AIOps Locaweb Dashboard — Frontend Logic
   ═══════════════════════════════════════════════════════════════════════ */

(function () {
  "use strict";

  // ── State ────────────────────────────────────────────────────────────
  const state = {
    sessionId: "session_" + Date.now(),
    isLoading: false,
    dataLoaded: false,
    currentHorizon: 7,
    currentAnomalyPeriod: "30d",
    forecastMode: "interactive", // 'interactive' | 'png'
    anomalyMode: "interactive",  // 'interactive' | 'png'
    cachedForecastData: null,
    cachedAnomalyData: null,
    currentUser: null,
  };

  // ── DOM Elements ─────────────────────────────────────────────────────
  const $ = (sel) => document.querySelector(sel);
  const chatMessages = $("#chatMessages");
  const chatInput = $("#chatInput");
  const sendBtn = $("#sendBtn");
  const sidebar = $("#sidebar");
  const mobileToggle = $("#mobileToggle");
  const welcomeScreen = $("#welcomeScreen");
  const dashboard = $("#dashboard");
  const statusDot = $("#statusDot");
  const statusText = $("#statusText");
  const loginScreen = $("#loginScreen");

  // ── 1. Autenticação & Sessão (Vídeo Pitch) ────────────────────────────

  const DEMO_USERS = {
    sre: {
      name: "Arthur Thomazini",
      role: "Engenheiro SRE · NOC Tier 3",
      team: "RHEAL",
      avatar: "AT",
      email: "arthur.sre@locaweb.com.br",
    },
    noc: {
      name: "Luiz Phelipe Araujo",
      role: "Coordenador de NOC (Representante)",
      team: "RHEAL",
      avatar: "LP",
      email: "luiz.noc@locaweb.com.br",
    },
    gestao: {
      name: "Equipe RHEAL",
      role: "Governança & Sustentação de TI",
      team: "RHEAL",
      avatar: "RH",
      email: "gestao.rheal@locaweb.com.br",
    },
  };

  function setupAuth() {
    const loginForm = $("#loginForm");
    const quickSRE = $("#quickLoginSRE");
    const quickNOC = $("#quickLoginNOC");
    const logoutBtn = $("#logoutBtn");

    function loginAs(userObj) {
      state.currentUser = userObj;
      sessionStorage.setItem("aiops_user", JSON.stringify(userObj));

      // Atualiza badge no header
      const nameEl = $("#userName");
      const roleEl = $("#userRole");
      const avatarEl = $("#userAvatar");
      if (nameEl) nameEl.textContent = userObj.name;
      if (roleEl) roleEl.textContent = `${userObj.role} · Grupo ${userObj.team}`;
      if (avatarEl) avatarEl.textContent = userObj.avatar;

      // Animação de transição suave
      if (loginScreen) {
        loginScreen.classList.add("hidden");
      }
    }

    if (quickSRE) {
      quickSRE.addEventListener("click", () => loginAs(DEMO_USERS.sre));
    }

    if (quickNOC) {
      quickNOC.addEventListener("click", () => loginAs(DEMO_USERS.noc));
    }

    if (loginForm) {
      loginForm.addEventListener("submit", (e) => {
        e.preventDefault();
        const role = $("#loginRole")?.value || "SRE";
        const email = $("#loginEmail")?.value || "operador@locaweb.com.br";
        const user = {
          name: email.split("@")[0].replace(".", " ").toUpperCase(),
          role: role === "NOC" ? "Incident Commander" : "Engenheiro SRE",
          team: "RHEAL",
          avatar: role.substring(0, 2).toUpperCase(),
          email: email,
        };
        loginAs(user);
      });
    }

    if (logoutBtn) {
      logoutBtn.addEventListener("click", () => {
        sessionStorage.removeItem("aiops_user");
        state.currentUser = null;
        if (loginScreen) {
          loginScreen.classList.remove("hidden");
        }
      });
    }

    // Checa sessão existente
    const saved = sessionStorage.getItem("aiops_user");
    if (saved) {
      try {
        loginAs(JSON.parse(saved));
      } catch {
        // se houver erro, mantém tela de login visível
      }
    }
  }

  // ── 2. Chat Expansível & Split Resizer ─────────────────────────────────

  function setupChatExpander() {
    const expandBtn = $("#expandChatBtn");
    const fullscreenBtn = $("#fullscreenChatBtn");
    const resizer = $("#sidebarResizer");

    if (expandBtn) {
      expandBtn.addEventListener("click", () => {
        sidebar.classList.remove("fullscreen");
        sidebar.classList.toggle("expanded");
        if (sidebar.classList.contains("expanded")) {
          expandBtn.textContent = "⤡";
          expandBtn.title = "Recolher Chat para tamanho padrão";
        } else {
          expandBtn.textContent = "⤢";
          expandBtn.title = "Expandir Chat (50% da tela)";
          sidebar.style.width = ""; // reseta override manual de arraste
        }
        redrawActiveCharts();
      });
    }

    if (fullscreenBtn) {
      fullscreenBtn.addEventListener("click", () => {
        sidebar.classList.remove("expanded");
        sidebar.classList.toggle("fullscreen");
        if (sidebar.classList.contains("fullscreen")) {
          fullscreenBtn.textContent = "🗕";
          fullscreenBtn.title = "Sair do modo Tela Cheia";
        } else {
          fullscreenBtn.textContent = "🗖";
          fullscreenBtn.title = "Chat em Tela Cheia (Foco)";
        }
      });
    }

    // Arraste contínuo do divisor (Split Resizer)
    if (resizer) {
      let isDragging = false;

      resizer.addEventListener("mousedown", (e) => {
        isDragging = true;
        resizer.classList.add("resizing");
        document.body.style.userSelect = "none";
        document.body.style.cursor = "col-resize";
      });

      document.addEventListener("mousemove", (e) => {
        if (!isDragging) return;
        const newWidth = Math.min(Math.max(e.clientX, 300), window.innerWidth - 380);
        sidebar.classList.remove("expanded", "fullscreen");
        sidebar.style.width = `${newWidth}px`;
      });

      document.addEventListener("mouseup", () => {
        if (isDragging) {
          isDragging = false;
          resizer.classList.remove("resizing");
          document.body.style.userSelect = "";
          document.body.style.cursor = "";
          redrawActiveCharts();
        }
      });
    }
  }

  // ── 3. Drag & Drop: Reorganização Dinâmica dos Painéis ─────────────────

  function setupDragAndDrop() {
    const container = $("#dashboardPanels");
    const resetBtn = $("#btnResetLayout");
    if (!container) return;

    const panels = container.querySelectorAll(".movable-panel");

    panels.forEach((panel) => {
      const handle = panel.querySelector(".drag-handle");
      if (!handle) return;

      // Habilita arrastar somente ao segurar a alça
      handle.addEventListener("mouseenter", () => (panel.draggable = true));
      handle.addEventListener("mouseleave", () => {
        if (!panel.classList.contains("dragging")) panel.draggable = false;
      });

      panel.addEventListener("dragstart", (e) => {
        panel.classList.add("dragging");
        e.dataTransfer.effectAllowed = "move";
        e.dataTransfer.setData("text/plain", panel.getAttribute("data-panel-id"));
      });

      panel.addEventListener("dragend", () => {
        panel.classList.remove("dragging");
        panel.draggable = false;
        panels.forEach((p) => p.classList.remove("drag-over"));
        savePanelOrder();
        redrawActiveCharts();
      });

      panel.addEventListener("dragover", (e) => {
        e.preventDefault();
        e.dataTransfer.dropEffect = "move";
        const draggingEl = container.querySelector(".dragging");
        if (draggingEl && draggingEl !== panel) {
          panel.classList.add("drag-over");
        }
      });

      panel.addEventListener("dragleave", () => {
        panel.classList.remove("drag-over");
      });

      panel.addEventListener("drop", (e) => {
        e.preventDefault();
        panel.classList.remove("drag-over");
        const draggingEl = container.querySelector(".dragging");
        if (draggingEl && draggingEl !== panel) {
          const rect = panel.getBoundingClientRect();
          const next = (e.clientY - rect.top) / (rect.bottom - rect.top) > 0.5;
          container.insertBefore(draggingEl, next ? panel.nextSibling : panel);
          savePanelOrder();
          redrawActiveCharts();
        }
      });
    });

    function savePanelOrder() {
      const currentPanels = container.querySelectorAll(".movable-panel");
      const order = Array.from(currentPanels).map((p) => p.getAttribute("data-panel-id"));
      localStorage.setItem("aiops_dashboard_order", JSON.stringify(order));
    }

    function restorePanelOrder() {
      const saved = localStorage.getItem("aiops_dashboard_order");
      if (!saved) return;
      try {
        const order = JSON.parse(saved);
        order.forEach((id) => {
          const el = container.querySelector(`[data-panel-id="${id}"]`);
          if (el) container.appendChild(el);
        });
      } catch {
        // fallback
      }
    }

    if (resetBtn) {
      resetBtn.addEventListener("click", () => {
        localStorage.removeItem("aiops_dashboard_order");
        const defaultOrder = ["forecastPanel", "kpiAnomalyRow", "simulatorPanel", "clusterPanel"];
        defaultOrder.forEach((id) => {
          const el = container.querySelector(`[data-panel-id="${id}"]`);
          if (el) container.appendChild(el);
        });
        redrawActiveCharts();
      });
    }

    restorePanelOrder();
  }

  // ── 4. Chat Functions ────────────────────────────────────────────────

  function addMessage(text, role = "agent") {
    const div = document.createElement("div");
    div.className = `chat-message ${role}`;

    if (role === "agent") {
      div.innerHTML = renderMarkdown(text);
      const copyBtn = document.createElement("button");
      copyBtn.className = "copy-msg-btn";
      copyBtn.textContent = "📋 Copiar";
      copyBtn.title = "Copiar resposta em Markdown";
      copyBtn.onclick = (e) => {
        e.stopPropagation();
        navigator.clipboard.writeText(text).then(() => {
          copyBtn.textContent = "✓ Copiado!";
          setTimeout(() => (copyBtn.textContent = "📋 Copiar"), 2000);
        });
      };
      div.appendChild(copyBtn);
    } else {
      div.textContent = text;
    }

    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return div;
  }

  function addTypingIndicator() {
    const div = document.createElement("div");
    div.className = "chat-message agent";
    div.id = "typing";
    div.innerHTML = `
      <div class="typing-indicator">
        <span></span><span></span><span></span>
      </div>
    `;
    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return div;
  }

  function removeTypingIndicator() {
    const el = document.getElementById("typing");
    if (el) el.remove();
  }

  async function sendMessage(text) {
    if (!text.trim() || state.isLoading) return;

    state.isLoading = true;
    sendBtn.disabled = true;
    chatInput.value = "";

    addMessage(text, "user");
    addTypingIndicator();

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: text,
          session_id: state.sessionId,
        }),
      });

      const data = await response.json();
      removeTypingIndicator();

      if (data.response) {
        addMessage(data.response);
        refreshStatus();
      }
    } catch (error) {
      removeTypingIndicator();
      addMessage(`⚠️ Erro de conexão: ${error.message}. Verifique se o servidor está rodando.`);
    } finally {
      state.isLoading = false;
      sendBtn.disabled = false;
      chatInput.focus();
    }
  }

  // Exporta globalmente para integração com cliques nos gráficos
  window.sendMessage = sendMessage;

  // ── 5. Status / Carregamento ──────────────────────────────────────────

  async function refreshStatus() {
    try {
      const res = await fetch("/api/status");
      const s = await res.json();

      const modelInfo = $("#modelInfo");
      if (modelInfo && s.modelo_llm) modelInfo.textContent = s.modelo_llm;

      statusDot.classList.toggle("offline", s.status === "error");
      statusText.textContent = {
        idle: "Dados prontos — modelos não treinados",
        loading: "Carregando dados...",
        training: "Treinando modelos...",
        ready: "Modelos treinados ✓",
        error: "Erro: " + (s.erro || "desconhecido"),
      }[s.status] || s.status;

      if (s.status === "ready" && !state.dataLoaded) {
        showDashboard();
      }
      if (s.status === "training") {
        setTimeout(refreshStatus, 2000);
      }
      return s;
    } catch (e) {
      statusDot.classList.add("offline");
      statusText.textContent = "Desconectado";
      return null;
    }
  }

  async function startTraining() {
    addMessage("⏳ Carregando o dataset e treinando os 4 modelos preditivos...");
    try {
      await fetch("/api/train", { method: "POST" });
      refreshStatus();
    } catch (e) {
      addMessage(`⚠️ Não foi possível iniciar o treino: ${e.message}`);
    }
  }

  function showDashboard() {
    state.dataLoaded = true;
    welcomeScreen.style.display = "none";
    dashboard.style.display = "block";
    fetchDashboardData();
  }

  // ── 6. Dashboard & Gráficos Interativos ────────────────────────────────

  async function fetchJSON(url) {
    const res = await fetch(url);
    const data = await res.json();
    if (data && data.status === "erro") throw new Error(data.mensagem);
    return data;
  }

  const warn = (nome) => (e) => console.warn(`Falha ao carregar ${nome}:`, e.message);

  async function fetchDashboardData() {
    fetchJSON("/api/data/summary").then(updateSummaryCards).catch(warn("summary"));
    fetchJSON("/api/kpi").then(updateKpiCard).catch(warn("kpi"));
    fetchJSON(`/api/anomalies/${state.currentAnomalyPeriod}`)
      .then((data) => {
        state.cachedAnomalyData = data;
        updateAnomalyCard(data);
        updateAnomalyFeed(data.anomalias || []);
        renderInteractiveAnomalyChart();
      })
      .catch(warn("anomalies"));

    loadForecast(state.currentHorizon);
    loadChart("kpi", "kpiChart");
    loadChart("clusters", "clusterChart");
  }

  // Carrega previsão: dados interativos + PNG em background
  async function loadForecast(horizon) {
    state.currentHorizon = horizon;
    const spinner = $("#forecastSpinner");
    if (spinner) spinner.style.display = "block";

    // 1. Carrega dados JSON para renderização no Canvas Interativo
    try {
      const data = await fetchJSON(`/api/forecast/${horizon}`);
      let historical = [];
      if (state.cachedAnomalyData && state.cachedAnomalyData.timeline) {
        historical = state.cachedAnomalyData.timeline.slice(-14).map((t) => ({
          data: t.data,
          volume: t.volume,
        }));
      }
      state.cachedForecastData = {
        historical: historical,
        predictions: data.previsoes || data.predictions || [],
      };
      renderInteractiveForecastChart();
    } catch (e) {
      console.warn("Falha no forecast interativo:", e.message);
    } finally {
      if (spinner) spinner.style.display = "none";
    }

    // 2. Carrega imagem PNG para alternância
    loadPngChart(`forecast?horizon=${horizon}`, "forecastImg");
  }

  function renderInteractiveForecastChart() {
    const canvas = document.getElementById("forecastCanvas");
    if (!canvas || !state.cachedForecastData || state.forecastMode !== "interactive") return;
    if (window.InteractiveCharts) {
      window.InteractiveCharts.drawForecast(canvas, state.cachedForecastData);
    }
  }

  function renderInteractiveAnomalyChart() {
    const canvas = document.getElementById("anomalyCanvas");
    if (!canvas || !state.cachedAnomalyData || state.anomalyMode !== "interactive") return;
    if (window.InteractiveCharts) {
      window.InteractiveCharts.drawAnomalies(canvas, state.cachedAnomalyData);
    }
  }

  function redrawActiveCharts() {
    setTimeout(() => {
      renderInteractiveForecastChart();
      renderInteractiveAnomalyChart();
    }, 100);
  }

  // Monitora redimensionamento da janela para manter gráficos nítidos
  window.addEventListener("resize", redrawActiveCharts);

  async function loadPngChart(endpoint, imgId) {
    const img = document.getElementById(imgId);
    if (!img) return;
    try {
      const res = await fetch(`/api/charts/${endpoint}`);
      const data = await res.json();
      if (data.imagem) {
        img.src = data.imagem;
        if (imgId === "forecastImg" && state.forecastMode === "interactive") {
          img.style.display = "none";
        } else if (imgId === "anomalyImg" && state.anomalyMode === "interactive") {
          img.style.display = "none";
        }
      }
    } catch (e) {
      console.warn(`Erro ao carregar PNG ${endpoint}:`, e.message);
    }
  }

  async function loadChart(nome, containerId) {
    const container = document.getElementById(containerId);
    if (!container) return;

    container.innerHTML = '<span class="loading-spinner"></span>';

    try {
      const res = await fetch(`/api/charts/${nome}`);
      const data = await res.json();

      if (!data.imagem) throw new Error(data.mensagem || "gráfico indisponível");

      const img = document.createElement("img");
      img.className = "static-chart-img";
      img.src = data.imagem;
      img.alt = `Gráfico: ${nome}`;
      img.style.cursor = "zoom-in";
      img.title = "Clique para ampliar este gráfico";
      img.addEventListener("click", () => {
        const panel = container.closest(".chart-panel");
        const titleEl = panel ? panel.querySelector(".chart-panel-title") : null;
        openModal(img.src, titleEl ? titleEl.textContent : "Gráfico AIOps");
      });

      container.replaceChildren(img);
    } catch (e) {
      container.replaceChildren(
        Object.assign(document.createElement("div"), {
          className: "chart-empty",
          textContent: `⚠️ ${e.message}`,
        })
      );
    }
  }

  function setChange(id, texto, classe = "neutral") {
    const el = $("#" + id);
    if (!el) return;
    el.textContent = texto;
    el.className = `metric-change ${classe}`;
  }

  function updateSummaryCards(data) {
    animateCounter("metricTotal", data.total_registros || 0);

    if (data.periodo) {
      const fmt = (d) => new Date(d).toLocaleDateString("pt-BR");
      setChange("metricTotalChange", `${fmt(data.periodo.inicio)} → ${fmt(data.periodo.fim)}`);
    }

    if (data.kpi) {
      const violados = data.kpi.violados || 0;
      const pct = data.kpi.pct_violacao || 0;
      animateCounter("metricOLA", violados);
      setChange("metricOLAChange", `${pct.toFixed(1)}% de violação`, pct > 10 ? "negative" : "positive");
    }
  }

  function updateKpiCard(data) {
    const kpis = data.kpis || {};
    const nomes = Object.keys(kpis);
    if (!nomes.length) return;

    const valores = nomes.map((n) => parseInt(kpis[n].kpi_volume.atingimento, 10) || 0);
    const media = Math.round(valores.reduce((a, b) => a + b, 0) / valores.length);

    const el = $("#metricKPI");
    if (el) el.textContent = `${media}%`;

    const classe = media >= 100 ? "positive" : media >= 75 ? "neutral" : "negative";
    setChange("metricKPIChange", `Volume — ${nomes.join(" e ")}`, classe);
  }

  function updateAnomalyCard(data) {
    animateCounter("metricAnomalies", data.anomalias_encontradas || 0);
    const dias = data.total_dias_analisados || 0;
    const media = data.media_normal || 0;
    setChange(
      "metricAnomaliesChange",
      `${dias} dias analisados · média ${Math.round(media)}/dia`,
      (data.anomalias_encontradas || 0) > 0 ? "negative" : "positive"
    );
  }

  function updateAnomalyFeed(anomalias) {
    const list = $("#anomalyFeedList");
    const count = $("#anomalyFeedCount");
    if (!list) return;

    if (count) count.textContent = `${anomalias.length} detectada${anomalias.length === 1 ? '' : 's'}`;

    if (!anomalias || anomalias.length === 0) {
      list.innerHTML = `<div class="feed-empty">✅ Nenhuma anomalia crítica no período. Operação 100% estável!</div>`;
      return;
    }

    list.innerHTML = "";
    const tipoLabels = {
      pico_volume: "Pico de Volume",
      vale_volume: "Queda Atípica",
      duracao_atipica: "Duração Atípica",
      concentracao_criticos: "Surto P1/P2",
      padrao_atipico: "Padrão Atípico",
    };

    anomalias.slice(0, 8).forEach((item) => {
      const div = document.createElement("div");
      div.className = "anomaly-feed-item";

      const sev = (item.severidade || "").includes("CRITICA")
        ? "critica"
        : (item.severidade || "").includes("ALTA")
        ? "alta"
        : "media";
      const tipoText = tipoLabels[item.tipo] || item.tipo || "Anomalia";

      div.innerHTML = `
        <div class="feed-item-left">
          <span class="feed-date">${item.data}</span>
          <span class="feed-badge ${sev}">${item.severidade || "ALTA"}</span>
          <span class="feed-desc">${tipoText} · <strong>${item.volume}</strong> chamados</span>
        </div>
        <button class="feed-investigate-btn" data-date="${item.data}">
          🤖 Investigar
        </button>
      `;

      const btn = div.querySelector(".feed-investigate-btn");
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        sendMessage(
          `Investigue a anomalia do dia ${item.data} (${tipoText}): qual foi a causa provável e qual o plano de ação recomendado para o NOC?`
        );
        if (window.innerWidth < 900) sidebar.classList.add("open");
      });

      list.appendChild(div);
    });
  }

  function animateCounter(elementId, target) {
    const el = document.getElementById(elementId);
    if (!el) return;

    const duration = 1000;
    const start = 0;
    const startTime = performance.now();

    function update(currentTime) {
      const elapsed = currentTime - startTime;
      const progress = Math.min(elapsed / duration, 1);
      const easedProgress = 1 - Math.pow(1 - progress, 3);
      const current = Math.round(start + (target - start) * easedProgress);
      el.textContent = current.toLocaleString("pt-BR");

      if (progress < 1) {
        requestAnimationFrame(update);
      }
    }

    requestAnimationFrame(update);
  }

  // ── 7. Modal de Zoom ──────────────────────────────────────────────────
  const chartModal = $("#chartModal");
  const modalImg = $("#modalImg");
  const modalTitle = $("#modalTitle");
  const modalCloseBtn = $("#modalCloseBtn");

  function openModal(imgSrc, title) {
    if (!chartModal || !modalImg) return;
    modalImg.src = imgSrc;
    if (modalTitle) modalTitle.textContent = title || "Visualização Detalhada do Gráfico";
    chartModal.style.display = "flex";
  }

  function closeModal() {
    if (chartModal) chartModal.style.display = "none";
  }

  // ── 7.1 Base de Conhecimento: Especificações Técnicas dos Modelos e Gráficos ────
  const CHART_TECH_SPECS = {
    forecast: {
      title: "Previsão de Demanda de Incidentes Operacionais (D+1 a D+30)",
      subtitle: "Ensemble Preditivo Híbrido Prophet + LightGBM com Intervalo de Confiança Bayesiano",
      icon: "📈",
      models: [
        { name: "Prophet (Meta AI)", type: "Séries Temporais Aditivas & Sazonalidade de Fourier" },
        { name: "LightGBM Regressor (Microsoft)", type: "Gradient Boosting Decision Trees" }
      ],
      howBuilt: "O pipeline consome a série temporal diária de chamados históricos agregados. A decomposição separa tendência estrutural de longo prazo, sazonalidade intra-semanal (ciclos de 7 dias) e sazonalidade anual. O LightGBM complementa a modelagem processando 8 atributos engenheirados: defasagens temporais (lags D-1, D-7, D-14), médias móveis de 7 e 30 dias (rolling mean), desvio padrão móvel e flags de dias úteis/feriados.",
      mathFormulas: [
        "y(t) = g(t) + s(t) + h(t) + ε_t   (Prophet: Tendência + Sazonalidade de Fourier + Feriados)",
        "s(t) = Σ [ a_n·cos(2πnt/P) + b_n·sin(2πnt/P) ]   (Ordem de Fourier: Semanal=3, Anual=5)",
        "ŷ_ensemble = 0.60 · ŷ_Prophet + 0.40 · ŷ_LightGBM   (Ponderação calibrada por menor RMSE)",
        "IC_90% = [ ŷ - 1.645·σ ,  ŷ + 1.645·σ ]   (Intervalo de Confiança estatístico de 90%)"
      ],
      params: [
        { name: "Peso Prophet (w₁)", value: "0.60 (60%)", desc: "Captura tendências estruturais e ciclos sazonais" },
        { name: "Peso LightGBM (w₂)", value: "0.40 (40%)", desc: "Captura variações não-lineares e impactos de lags" },
        { name: "LGBM n_estimators", value: "150 árvores", desc: "Número de estimadores sequenciais no boosting" },
        { name: "LGBM learning_rate", value: "0.05", desc: "Taxa de aprendizado com regularização L2 (0.01)" },
        { name: "LGBM max_depth", value: "6 níveis", desc: "Profundidade máxima para evitar sobreajuste (overfitting)" },
        { name: "Horizontes Preditivos", value: "D+1, D+3, D+7, D+14, D+30", desc: "Janelas operacionais selecionáveis nos chips do painel" }
      ],
      operationalInterpretation: "A linha sólida contínua representa o volume diário projetado de chamados. A área sombreada delimita a faixa estatisticamente segura (90% de certeza). Se a curva ultrapassar a linha de capacidade operacional da equipe (média histórica + 15%), o NOC deve antecipar o escalonamento de analistas de sobreaviso para mitigar filas antes do estouro.",
      operationalAlert: "Alerta Operacional: Picos previstos em segundas-feiras e pós-feriados decorrem do acúmulo de rotinas batch e reinicialização de instâncias corporativas.",
      queryPrompt: "Explique detalhadamente como o ensemble Prophet + LightGBM realizou a previsão de volume para os próximos dias e quais equipes devem entrar em sobreaviso."
    },

    kpi: {
      title: "Indicadores Chave de Performance (KPIs) & Acordos de Nível de Serviço (SLA)",
      subtitle: "Aferição Contratual dos Tempos de Resposta e Resolução por Faixa de Severidade",
      icon: "🎯",
      models: [
        { name: "Motor Heurístico de SLA/OLA", type: "Regras de Governança ITIL / Contratual Locaweb" },
        { name: "Agregador de Tempo de Ciclo", type: "Mean Time to Resolve (MTTR) Parametrizado" }
      ],
      howBuilt: "Para cada incidente registrado na base histórica, o sistema calcula o Tempo Total de Resolução (TTR = T_fechamento - T_abertura) em horas corridas. Os dados são cruzados com a matriz de prioridade (P1 a P4) e confrontados com os limites de tolerância contratuais acordados com os clientes da Locaweb.",
      mathFormulas: [
        "TTR = T_resolucao - T_abertura   (Horas decorridas desde a detecção até a baixa técnica)",
        "SLA_% = ( N_dentro_do_prazo / N_total_incidentes ) × 100   (Taxa de conformidade de SLA)",
        "Taxa_Violacao = ( N_violados / N_total_incidentes ) × 100   (Taxa de quebra contratual)",
        "MTTR = (1/N) · Σ [ TTR_i ]   (Tempo Médio até Resolução por faixa de prioridade)"
      ],
      params: [
        { name: "SLA P1 (Crítica)", value: "≤ 4 horas | Meta: 98.0%", desc: "Indisponibilidade total de datacenter, storage ou links centrais" },
        { name: "SLA P2 (Alta)", value: "≤ 4 horas | Meta: 95.0%", desc: "Degradação severa de clusters compartilhados e banco de dados" },
        { name: "SLA P3 (Média)", value: "≤ 12 horas | Meta: 92.0%", desc: "Falhas parciais em aplicações sem parada do serviço core" },
        { name: "SLA P4 (Baixa)", value: "≤ 24 horas | Meta: 90.0%", desc: "Dúvidas técnicas, solicitações administrativas e ajustes rotineiros" }
      ],
      operationalInterpretation: "Barras verdes representam prioridades operando dentro da meta contratual. Barras amarelas ou vermelhas apontam gargalos severos de atendimento. Incidentes P1 e P2 que excederem 4 horas geram créditos de SLA aos clientes e demandam relatório imediato de RCA (Root Cause Analysis).",
      operationalAlert: "Diretriz Locaweb: Qualquer prioridade com taxa de violação superior a 8% ativa automaticamente a revisão de processos de atendimento junto à coordenação do NOC.",
      queryPrompt: "Quais prioridades violaram o SLA recentemente e qual a causa dos atrasos no Tempo Médio de Resolução (MTTR)?"
    },

    anomalies: {
      title: "Detecção Multivariada de Anomalias Operacionais em Séries Temporais",
      subtitle: "Algoritmo Isolation Forest com Particionamento Hiperdimensional e Banda Normal μ ± 2σ",
      icon: "🔍",
      models: [
        { name: "Isolation Forest (Scikit-Learn)", type: "Árvores de Isolamento Baseadas em Cortes Aleatórios" },
        { name: "RobustScaler + Gaussian Envelope", type: "Normalização Robusta & Delimitação de Confiança μ ± 2σ" }
      ],
      howBuilt: "O algoritmo não se baseia apenas no volume bruto de chamados. Ele agrega diariamente 9 métricas de saúde operacional: volume diário, tempo médio de resolução (MTTR), desvio padrão de duração, percentual de prioridades críticas (% P1/P2), taxa de reabertura, concentração horária matutina/noturna e taxa de violação de OLA. As árvores isolam observações incomuns em partições curtas.",
      mathFormulas: [
        "s(x, n) = 2^( - E(h(x)) / c(n) )   (Score de Anomalia: s → 1 indica anomalia severa; s < 0.5 indica ponto normal)",
        "c(n) = 2·ln(n - 1) + 0.5772156649 - [ 2(n - 1) / n ]   (Comprimento médio de caminho da árvore binária BST)",
        "Banda_Normal = [ μ - 2σ , μ + 2σ ]   (Faixa de normalidade estatística compreendendo 95.4% da distribuição)",
        "Score_Z = | Volume - μ | / σ   (Desvio padronizado relativo da série temporal diária)"
      ],
      params: [
        { name: "contamination (ν)", value: "0.05 (5%)", desc: "Percentual esperado de anomalias mais severas no histórico" },
        { name: "n_estimators", value: "100 iTrees", desc: "Quantidade de árvores de isolamento geradas na floresta" },
        { name: "max_samples", value: "auto (256 subsamples)", desc: "Amostragem rápida que previne mascaramento e inchaço de memória" },
        { name: "Features Avaliadas", value: "9 variáveis contínuas", desc: "Volume, MTTR, severidade, horários atípicos e desvio padrão" },
        { name: "Janelas Visuais", value: "15 dias, 30 dias, 90 dias", desc: "Períodos de inspeção selecionáveis em tempo real" }
      ],
      operationalInterpretation: "A linha azul ciano mostra a oscilação diária real; a faixa sombreada indica o padrão de estabilidade (μ ± 2σ). Pontos circulares vermelhos pulsantes destacam dias identificados pelo Isolation Forest como anomalias. Passar o mouse exibe o diagnóstico ('Pico de Volume', 'Duração Atípica', etc.), e um clique no ponto envia a investigação completa para o chat.",
      operationalAlert: "Ação Imediata de SRE: Ao detectar uma anomalia em dia recente, correlacione o evento com deploys de versões, falhas de conectividade BGP ou manutenções programadas de banco de dados.",
      queryPrompt: "Analise a lista das últimas anomalias detectadas pelo Isolation Forest, identifique os fatores determinantes e recomende ações mitigatórias."
    },

    ola: {
      title: "Classificador Preditivo de Risco de OLA com Explicabilidade SHAP",
      subtitle: "Árvores de Gradiente Boosting (LightGBM) com Decomposição Aditiva Shapley",
      icon: "⚡",
      models: [
        { name: "LightGBM Binary Classifier", type: "Otimização Log-Loss com Árvores Histogram-Based" },
        { name: "SHAP TreeExplainer", type: "Shapley Additive exPlanations da Teoria dos Jogos Cooperativos" }
      ],
      howBuilt: "Treinado sobre a base histórica completa de 122.000+ tickets de incidentes. O modelo aprende padrões complexos multivariados que antecipam se um chamado recém-aberto corre risco de violar o Acordo de Nível Operacional (OLA). O interpretador SHAP quantifica matematicamente qual fração do risco percentual decorre da prioridade, da hora de abertura, do dia ou do canal de atendimento.",
      mathFormulas: [
        "p̂ = σ( F(x) ) = 1 / [ 1 + e^(-F(x)) ]   (Função Sigmóide que converte a saída aditiva das árvores em probabilidade)",
        "F(x) = f₀ + Σ [ f_m(x) ]   (Soma dos nós folhas das m árvores de decisão)",
        "F(x) = φ₀ + Σ [ φ_i(x) ]   (Decomposição Aditiva SHAP em contribuições marginais locais)",
        "Loss = - (1/N) · Σ [ y_i · ln(p_i) + (1 - y_i) · ln(1 - p_i) ]   (Função de perda Log-Loss com pesos de classe)"
      ],
      params: [
        { name: "objective", value: "binary (Log-Loss)", desc: "Classificação binária supervisionada (0: no prazo, 1: violado)" },
        { name: "is_unbalance", value: "True", desc: "Balanceamento dinâmico de pesos para compensar o desbalanceamento das violações" },
        { name: "num_leaves", value: "31 folhas", desc: "Capacidade de particionamento fino por árvore sem perda de generalização" },
        { name: "learning_rate", value: "0.05", desc: "Taxa de aprendizado controlada para convergência suave" },
        { name: "max_depth", value: "6 níveis", desc: "Profundidade máxima das árvores de decisão" },
        { name: "Faixas de Risco", value: "<25% Baixo | 25-49% Médio | ≥50% Crítico", desc: "Limiares operacionais calibrados para alertas de NOC" }
      ],
      operationalInterpretation: "O velocímetro interativo reflete a probabilidade calculada em milissegundos para os parâmetros simulados. A lista de fatores abaixo discrimina os atributos com maiores valores SHAP positivos (que puxam o risco para cima) e negativos (que reduzem o risco). Um chamado P2 aberto às 03:00 da madrugada recebe escore elevado devido à restrição de equipe técnica especializada no turno noturno.",
      operationalAlert: "Recomendação Operacional: Incidentes classificados com risco ≥ 50% devem ser roteados imediatamente para o plantão de engenharia L3, acionando notificação no canal de emergência do NOC.",
      queryPrompt: "Qual o risco preditivo de estouro de OLA para um incidente de Alta Prioridade aberto na madrugada e como evitar a violação?"
    },

    clusters: {
      title: "Segmentação Comportamental Não-Supervisionada de Incidentes (K-Means)",
      subtitle: "Clusterização K-Means com Otimização por Silhouette Score e Projeção Espacial PCA",
      icon: "📊",
      models: [
        { name: "K-Means Clustering (Lloyd's Algorithm)", type: "Particionamento Geométrico Euclidiano Não-Supervisionado" },
        { name: "Principal Component Analysis (PCA 2D)", type: "Redução Dimensional Linear Ortogonal Preservando Variância" },
        { name: "Silhouette Analysis", type: "Métrica de Validação de Coesão e Separação de Agrupamentos" }
      ],
      howBuilt: "Todos os incidentes têm seus atributos contínuos padronizados via StandardScaler (média 0, variância 1). O algoritmo K-Means agrupa os incidentes em K grupos homogêneos minimizando a variância intra-cluster. Para viabilizar a inspeção visual sem perda de informação essencial, o PCA projeta o espaço de 12 dimensões em dois Componentes Principais ortogonais (CP1 e CP2).",
      mathFormulas: [
        "J(C) = Σ [ Σ || x_i - μ_k ||² ]   (Função Objetivo de Inércia Euclidiana: minimizar distâncias quadráticas)",
        "s(i) = [ b(i) - a(i) ] / max( a(i), b(i) )   (Silhouette Score: a(i) coesão intra-cluster, b(i) separação inter-cluster)",
        "Z = X_std · W_pca   (Projeção ortogonal nos autovetores correspondentes aos 2 maiores autovalores)",
        "Variância_Retida = ( λ₁ + λ₂ ) / Σ [ λ_j ]   (Percentual de informação preservada na projeção 2D)"
      ],
      params: [
        { name: "Número de Clusters (K)", value: "3 grupos", desc: "Número ideal validado via Análise de Cotovelo (Elbow Method) e Silhouette" },
        { name: "Variância Explicada PCA", value: "> 75% retida", desc: "Percentual de variabilidade total representada nos eixos 2D" },
        { name: "init", value: "k-means++", desc: "Inicialização probabilística inteligente dos centroides para rápida convergência" },
        { name: "max_iter", value: "300 iterações", desc: "Limite de passos de convergência dos centroides geométricos" },
        { name: "Cluster 0: Alertas Automáticos", value: "~42% dos chamados", desc: "Baixo MTTR, alta frequência, resolução rápida por scripts e auto-healing" },
        { name: "Cluster 1: Incidentes Críticos", value: "~23% dos chamados", desc: "Alto MTTR, prioridades P1/P2, múltiplos grupos envolvidos e impacto em clientes" },
        { name: "Cluster 2: Fila Suporte Padrão", value: "~35% dos chamados", desc: "Tempo moderado, atendimento diurno via portal e solicitações funcionais" }
      ],
      operationalInterpretation: "A dispersão espacial em cores permite diagnosticar visualmente se a operação da Locaweb está sobrecarregada com incidentes do Cluster 1 (complexos) ou se o fluxo é dominado por tarefas automatizáveis do Cluster 0. A equipe de automação SRE pode direcionar esforços para converter itens do Cluster 2 em resoluções automáticas do Cluster 0.",
      operationalAlert: "Insight Estratégico: O Cluster 1 consome 68% do tempo útil dos engenheiros seniores apesar de representar apenas 23% do volume total. Automatizar diagnósticos deste grupo traz o maior ROI operacional.",
      queryPrompt: "Explique a distribuição dos clusters de incidentes identificados pelo K-Means e quais automações de SRE devem ser priorizadas para reduzir o tempo da equipe."
    }
  };

  // ── 7.2 Lógica do Modal de Explicação Técnica ──────────────────────────
  let currentTechChartKey = null;

  function openTechModal(chartKey) {
    const spec = CHART_TECH_SPECS[chartKey];
    if (!spec) return;
    currentTechChartKey = chartKey;

    const modal = $("#techInfoModal");
    const iconEl = $("#techModalIcon");
    const titleEl = $("#techModalTitle");
    const subEl = $("#techModalSubtitle");
    const bodyEl = $("#techModalBody");

    if (iconEl) iconEl.textContent = spec.icon || "📐";
    if (titleEl) titleEl.textContent = spec.title;
    if (subEl) subEl.textContent = spec.subtitle;

    if (bodyEl) {
      // Badges dos modelos
      const modelPills = spec.models.map(m => `
        <span class="tech-model-pill">
          <strong>${m.name}</strong> · <small>${m.type}</small>
        </span>
      `).join("");

      // Fórmulas formatadas
      const formulasHtml = spec.mathFormulas.map(f => `
        <div class="math-formula-box">${f}</div>
      `).join("");

      // Tabela de parâmetros
      const paramsRows = spec.params.map(p => `
        <tr>
          <td><strong>${p.name}</strong></td>
          <td><code>${p.value}</code></td>
          <td>${p.desc}</td>
        </tr>
      `).join("");

      bodyEl.innerHTML = `
        <!-- 1. Modelos & Pipeline -->
        <div class="tech-section-block">
          <div class="tech-section-label">
            <span>🤖</span> Modelos Empregados & Pipeline de Construção
          </div>
          <div class="tech-model-badge-row">
            ${modelPills}
          </div>
          <div class="tech-section-content" style="margin-top: 8px;">
            ${spec.howBuilt}
          </div>
        </div>

        <!-- 2. Fórmulas e Cálculos Matemáticos -->
        <div class="tech-section-block">
          <div class="tech-section-label">
            <span>📐</span> Formulações Matemáticas & Cálculos Executados
          </div>
          <div class="tech-section-content">
            ${formulasHtml}
          </div>
        </div>

        <!-- 3. Tabela de Hiperparâmetros e Pesos -->
        <div class="tech-section-block">
          <div class="tech-section-label">
            <span>⚙️</span> Pesos, Parâmetros e Limites de Tolerância
          </div>
          <table class="tech-params-table">
            <thead>
              <tr>
                <th style="width: 25%;">Parâmetro / Variável</th>
                <th style="width: 30%;">Valor Calibrado</th>
                <th style="width: 45%;">Significado e Impacto no Modelo</th>
              </tr>
            </thead>
            <tbody>
              ${paramsRows}
            </tbody>
          </table>
        </div>

        <!-- 4. Interpretação dos Resultados para o Operador -->
        <div class="tech-section-block">
          <div class="tech-section-label">
            <span>📊</span> Interpretação dos Resultados Apresentados no Gráfico
          </div>
          <div class="tech-section-content">
            ${spec.operationalInterpretation}
          </div>
          <div class="operational-alert-box" style="margin-top: 10px;">
            <span class="alert-icon">💡</span>
            <div class="alert-text">${spec.operationalAlert}</div>
          </div>
        </div>
      `;
    }

    if (modal) modal.style.display = "flex";
  }

  function closeTechModal() {
    const modal = $("#techInfoModal");
    if (modal) modal.style.display = "none";
    currentTechChartKey = null;
  }

  function setupTechInfoModal() {
    // Botões de abertura no header de cada painel
    document.querySelectorAll(".tech-info-btn").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const chartKey = btn.getAttribute("data-chart");
        if (chartKey) openTechModal(chartKey);
      });
    });

    const closeBtn = $("#techModalCloseBtn");
    const closeActionBtn = $("#techCloseActionBtn");
    const askAgentBtn = $("#techAskAgentBtn");
    const modal = $("#techInfoModal");

    if (closeBtn) closeBtn.addEventListener("click", closeTechModal);
    if (closeActionBtn) closeActionBtn.addEventListener("click", closeTechModal);

    if (modal) {
      modal.addEventListener("click", (e) => {
        if (e.target === modal) closeTechModal();
      });
    }

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && modal && modal.style.display !== "none") {
        closeTechModal();
      }
    });

    if (askAgentBtn) {
      askAgentBtn.addEventListener("click", () => {
        if (!currentTechChartKey) return;
        const spec = CHART_TECH_SPECS[currentTechChartKey];
        const prompt = spec ? spec.queryPrompt : "Explique detalhadamente as métricas e o modelo deste gráfico.";
        closeTechModal();

        // Abre o chat no mobile se estiver recolhido
        if (window.innerWidth < 900) {
          sidebar.classList.add("open");
        }
        sendMessage(prompt);
      });
    }
  }

  // ── 8. Controles Interativos e Event Listeners ─────────────────────────
  function setupInteractiveControls() {
    setupTechInfoModal();
    // 1. Chips de Horizonte da Previsão (D+1, D+3, D+7, D+14, D+30)
    const horizonGroup = $("#forecastHorizonGroup");
    if (horizonGroup) {
      horizonGroup.querySelectorAll(".chip-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          horizonGroup.querySelectorAll(".chip-btn").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          const h = parseInt(btn.getAttribute("data-horizon") || "7", 10);
          const titleEl = $("#forecastTitle");
          if (titleEl) titleEl.textContent = `📈 Previsão de Volume (D+${h})`;
          loadForecast(h);
        });
      });
    }

    // 2. Chips de Período de Anomalias (15d, 30d, 90d)
    const anomalyGroup = $("#anomalyPeriodGroup");
    if (anomalyGroup) {
      anomalyGroup.querySelectorAll(".chip-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          anomalyGroup.querySelectorAll(".chip-btn").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          const period = btn.getAttribute("data-period") || "30d";
          state.currentAnomalyPeriod = period;

          // Atualiza PNG e JSON simultaneamente
          loadPngChart(`anomalies?period=${period}`, "anomalyImg");
          try {
            const data = await fetchJSON(`/api/anomalies/${period}`);
            state.cachedAnomalyData = data;
            updateAnomalyCard(data);
            updateAnomalyFeed(data.anomalias || []);
            renderInteractiveAnomalyChart();
          } catch (e) {
            warn("anomalies_period")(e);
          }
        });
      });
    }

    // 3. Alternância de Modo: Interativo (Canvas) vs HD PNG
    document.querySelectorAll(".view-mode-toggle").forEach((toggleGroup) => {
      const target = toggleGroup.getAttribute("data-target"); // 'forecast' | 'anomaly'
      toggleGroup.querySelectorAll(".mode-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          toggleGroup.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          const mode = btn.getAttribute("data-mode");

          if (target === "forecast") {
            state.forecastMode = mode;
            const canvas = $("#forecastCanvas");
            const img = $("#forecastImg");
            if (canvas && img) {
              canvas.style.display = mode === "interactive" ? "block" : "none";
              img.style.display = mode === "png" ? "block" : "none";
            }
            if (mode === "interactive") renderInteractiveForecastChart();
          } else if (target === "anomaly") {
            state.anomalyMode = mode;
            const canvas = $("#anomalyCanvas");
            const img = $("#anomalyImg");
            if (canvas && img) {
              canvas.style.display = mode === "interactive" ? "block" : "none";
              img.style.display = mode === "png" ? "block" : "none";
            }
            if (mode === "interactive") renderInteractiveAnomalyChart();
          }
        });
      });
    });

    // 4. Botões de Zoom dos Gráficos
    document.querySelectorAll(".zoom-btn").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const targetId = btn.getAttribute("data-target");
        const container = document.getElementById(targetId);

        let imgSrc = "";
        if (targetId === "forecastChart") {
          const img = $("#forecastImg");
          imgSrc = img ? img.src : "";
        } else if (targetId === "anomalyChart") {
          const img = $("#anomalyImg");
          imgSrc = img ? img.src : "";
        } else {
          const img = container ? container.querySelector("img") : null;
          imgSrc = img ? img.src : "";
        }

        const panel = btn.closest(".chart-panel");
        const titleEl = panel ? panel.querySelector(".chart-panel-title") : null;
        const title = titleEl ? titleEl.textContent : "Gráfico AIOps";
        if (imgSrc) {
          openModal(imgSrc, title);
        }
      });
    });

    if (modalCloseBtn) modalCloseBtn.addEventListener("click", closeModal);
    if (chartModal) {
      chartModal.addEventListener("click", (e) => {
        if (e.target === chartModal) closeModal();
      });
    }
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && chartModal && chartModal.style.display !== "none") {
        closeModal();
      }
    });

    // 5. Navegação nos Metric Cards
    const cardMappings = [
      { id: "cardTotal", target: "forecastPanel" },
      { id: "cardKPI", target: "kpiPanel" },
      { id: "cardOLA", target: "simulatorPanel" },
      { id: "cardAnomalies", target: "anomalyPanel" },
    ];
    cardMappings.forEach(({ id, target }) => {
      const card = document.getElementById(id);
      const panel = document.getElementById(target);
      if (card && panel) {
        card.style.cursor = "pointer";
        card.title = "Clique para navegar até o painel correspondente";
        card.addEventListener("click", () => {
          panel.scrollIntoView({ behavior: "smooth", block: "center" });
          panel.classList.add("highlight-pulse");
          setTimeout(() => panel.classList.remove("highlight-pulse"), 2200);
        });
      }
    });

    // 6. Playground: Simulador de Risco de OLA (Machine Learning)
    const simBtn = $("#btnSimulateRisk");
    if (simBtn) {
      simBtn.addEventListener("click", async () => {
        const priority = $("#simPriority")?.value || "2 - Alta";
        const hour = parseInt($("#simHour")?.value || "10", 10);
        const category = $("#simCategory")?.value || "";

        simBtn.disabled = true;
        simBtn.textContent = "Calculando Risco... ⏳";

        try {
          const url = `/api/ola/risk?priority=${encodeURIComponent(priority)}&category=${encodeURIComponent(category)}&hour=${hour}`;
          const res = await fetch(url);
          const data = await res.json();

          const resultBox = $("#simulatorResult");
          if (resultBox) resultBox.style.display = "flex";

          const prob = Number(data.probabilidade_violacao ?? 0);
          const pct = Math.round(prob * 100);
          const pctEl = $("#simGaugePct");
          if (pctEl) pctEl.textContent = `${pct}%`;

          const circle = $("#simGaugeCircle");
          const verdict = $("#simVerdict");

          let color = "#10b981";
          let levelText = "BAIXO / SEGURO";
          if (pct >= 50) {
            color = "#ef4444";
            levelText = "CRÍTICO / ALTO";
          } else if (pct >= 25) {
            color = "#f59e0b";
            levelText = "MÉDIO / ATENÇÃO";
          }

          if (circle) {
            circle.style.background = `conic-gradient(${color} ${pct * 3.6}deg, rgba(255, 255, 255, 0.08) 0deg)`;
          }
          if (verdict) {
            verdict.style.color = color;
            verdict.textContent = `${data.emoji || "⚡"} Risco ${data.nivel_risco || levelText} (${pct}%)`;
          }

          const list = $("#simFactorsList");
          if (list) {
            list.innerHTML = "";
            const featureNames = {
              hora_abertura: "Janela de Horário da Abertura",
              dia_semana: "Dia da Semana da Incidência",
              prioridade_encoded: "Severidade e SLA Máximo (OLA)",
              categoria_encoded: "Tipo de Serviço / Categoria",
              grupo_designado_encoded: "Fila Técnica de Atendimento",
              rolling_7d_count: "Volume de Chamados Acumulado (7d)",
              lag_1d_count: "Pressão de Fila no Dia Anterior (D-1)",
              origem_encoded: "Origem (Alerta Automático vs Manual)",
            };

            if (data.fatores_principais && data.fatores_principais.length > 0) {
              data.fatores_principais.forEach((f) => {
                const li = document.createElement("li");
                const label = featureNames[f.feature] || f.feature;
                li.innerHTML = `<span>🔹</span> <span><strong>${label}</strong> (impacto: ${f.importancia})</span>`;
                list.appendChild(li);
              });
            } else {
              const li = document.createElement("li");
              li.textContent = "Impacto equilibrado entre os parâmetros do histórico operacional.";
              list.appendChild(li);
            }
          }
        } catch (err) {
          console.error("Erro na simulação:", err);
        } finally {
          simBtn.disabled = false;
          simBtn.textContent = "Calcular Risco ⚡";
        }
      });
    }

    // 7. Botão de Limpar Chat
    const clearBtn = $("#clearChatBtn");
    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        chatMessages.innerHTML = `
          <div class="chat-message system">
            Histórico reiniciado. O agente AIOps está pronto para novos comandos e análises!
          </div>
        `;
      });
    }
  }

  // ── 9. Markdown Renderer ──────────────────────────────────────────────

  function renderMarkdown(text) {
    if (!text) return "";

    let html = text
      .replace(/```(\w*)\n([\s\S]*?)```/g, '<pre><code class="lang-$1">$2</code></pre>')
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
      .replace(/\*(.+?)\*/g, '<em>$1</em>')
      .replace(/^### (.+)$/gm, '<h4>$1</h4>')
      .replace(/^## (.+)$/gm, '<h3>$1</h3>')
      .replace(/^# (.+)$/gm, '<h2>$1</h2>')
      .replace(/^[-•] (.+)$/gm, '<li>$1</li>')
      .replace(/^(\d+)\. (.+)$/gm, '<li>$2</li>')
      .replace(/\n\n/g, '</p><p>')
      .replace(/\n/g, '<br>');

    html = html.replace(/(<li>.*<\/li>[\s]*)+/g, '<ul>$&</ul>');

    const tableRegex = /\|(.+)\|\n\|[-|: ]+\|\n((?:\|.+\|\n?)+)/g;
    html = html.replace(tableRegex, (match, header, rows) => {
      const headerCells = header.split("|").filter(Boolean).map((c) => `<th>${c.trim()}</th>`).join("");
      const bodyRows = rows.trim().split("\n").map((row) => {
        const cells = row.split("|").filter(Boolean).map((c) => `<td>${c.trim()}</td>`).join("");
        return `<tr>${cells}</tr>`;
      }).join("");
      return `<table><thead><tr>${headerCells}</tr></thead><tbody>${bodyRows}</tbody></table>`;
    });

    return `<p>${html}</p>`;
  }

  // ── 10. Eventos de Interface e Inicialização ──────────────────────────

  sendBtn.addEventListener("click", () => sendMessage(chatInput.value));

  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage(chatInput.value);
    }
  });

  chatInput.addEventListener("input", () => {
    chatInput.style.height = "auto";
    chatInput.style.height = Math.min(chatInput.scrollHeight, 120) + "px";
  });

  document.querySelectorAll(".quick-action-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const msg = btn.getAttribute("data-msg");
      if (msg) sendMessage(msg);
    });
  });

  document.querySelectorAll(".feature-card").forEach((card) => {
    card.addEventListener("click", () => {
      const msg = card.getAttribute("data-msg");
      if (msg) sendMessage(msg);
    });
  });

  mobileToggle.addEventListener("click", () => {
    sidebar.classList.toggle("open");
  });

  document.addEventListener("click", (e) => {
    if (
      sidebar.classList.contains("open") &&
      !sidebar.contains(e.target) &&
      !mobileToggle.contains(e.target)
    ) {
      sidebar.classList.remove("open");
    }
  });

  const trainBtn = $("#trainBtn");
  if (trainBtn) trainBtn.addEventListener("click", startTraining);

  // ── Theme Toggle (Modo Claro de Alto Contraste / Modo Escuro) ────────
  function setupThemeToggle() {
    const btn = $("#btnToggleTheme");
    const icon = $("#themeIcon");
    const text = $("#themeText");
    if (!btn) return;

    function applyTheme(theme, save = true) {
      if (theme === "dark") {
        document.documentElement.setAttribute("data-theme", "dark");
        if (icon) icon.textContent = "🌙";
        if (text) text.textContent = "Modo Escuro";
      } else {
        document.documentElement.removeAttribute("data-theme");
        if (icon) icon.textContent = "☀️";
        if (text) text.textContent = "Modo Claro";
      }
      if (save) {
        localStorage.setItem("aiops_theme", theme);
      }
      redrawActiveCharts();
    }

    const savedTheme = localStorage.getItem("aiops_theme") || "light";
    applyTheme(savedTheme, false);

    btn.addEventListener("click", () => {
      const currentTheme = document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";
      const nextTheme = currentTheme === "dark" ? "light" : "dark";
      applyTheme(nextTheme, true);
    });
  }

  // ── Bootstrap ────────────────────────────────────────────────────────
  setupAuth();
  setupThemeToggle();
  setupChatExpander();
  setupDragAndDrop();
  setupInteractiveControls();

  refreshStatus();
  setInterval(refreshStatus, 30000);

  chatInput.focus();
})();
