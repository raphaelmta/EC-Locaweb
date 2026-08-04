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

  // ── Chat Functions ───────────────────────────────────────────────────

  function addMessage(text, role = "agent") {
    const div = document.createElement("div");
    div.className = `chat-message ${role}`;

    if (role === "agent") {
      div.innerHTML = renderMarkdown(text);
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

    // Add user message
    addMessage(text, "user");

    // Show typing indicator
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
        // O agente pode ter treinado os modelos durante a conversa; quem
        // decide se o dashboard aparece é o /api/status, não o texto digitado.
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

  // ── Status / carregamento ────────────────────────────────────────────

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
      // Enquanto treina, volta a consultar até concluir.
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

  // ── Dashboard ────────────────────────────────────────────────────────

  async function fetchJSON(url) {
    const res = await fetch(url);
    const data = await res.json();
    if (data && data.status === "erro") throw new Error(data.mensagem);
    return data;
  }

  async function fetchDashboardData() {
    // Cada bloco falha de forma isolada: um endpoint quebrado não pode
    // derrubar o dashboard inteiro.
    fetchJSON("/api/data/summary").then(updateSummaryCards).catch(warn("summary"));
    fetchJSON("/api/kpi").then(updateKpiCard).catch(warn("kpi"));
    fetchJSON("/api/anomalies/30d").then(updateAnomalyCard).catch(warn("anomalies"));

    loadChart("forecast", "forecastChart");
    loadChart("kpi", "kpiChart");
    loadChart("anomalies", "anomalyChart");
    loadChart("clusters", "clusterChart");
  }

  const warn = (nome) => (e) => console.warn(`Falha ao carregar ${nome}:`, e.message);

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

    // Média do atingimento de volume entre as prioridades acompanhadas.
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

  async function loadChart(nome, containerId) {
    const container = document.getElementById(containerId);
    if (!container) return;

    try {
      const res = await fetch(`/api/charts/${nome}`);
      const data = await res.json();

      if (!data.imagem) throw new Error(data.mensagem || "gráfico indisponível");

      const img = document.createElement("img");
      img.src = data.imagem;
      img.alt = `Gráfico: ${nome}`;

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

  function animateCounter(elementId, target) {
    const el = document.getElementById(elementId);
    if (!el) return;

    const duration = 1000;
    const start = 0;
    const startTime = performance.now();

    function update(currentTime) {
      const elapsed = currentTime - startTime;
      const progress = Math.min(elapsed / duration, 1);
      const easedProgress = 1 - Math.pow(1 - progress, 3); // easeOutCubic
      const current = Math.round(start + (target - start) * easedProgress);
      el.textContent = current.toLocaleString("pt-BR");

      if (progress < 1) {
        requestAnimationFrame(update);
      }
    }

    requestAnimationFrame(update);
  }

  // ── Markdown Renderer ────────────────────────────────────────────────

  function renderMarkdown(text) {
    if (!text) return "";

    let html = text
      // Code blocks
      .replace(/```(\w*)\n([\s\S]*?)```/g, '<pre><code class="lang-$1">$2</code></pre>')
      // Inline code
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      // Bold
      .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
      // Italic
      .replace(/\*(.+?)\*/g, '<em>$1</em>')
      // Headers
      .replace(/^### (.+)$/gm, '<h4>$1</h4>')
      .replace(/^## (.+)$/gm, '<h3>$1</h3>')
      .replace(/^# (.+)$/gm, '<h2>$1</h2>')
      // Lists
      .replace(/^[-•] (.+)$/gm, '<li>$1</li>')
      .replace(/^(\d+)\. (.+)$/gm, '<li>$2</li>')
      // Line breaks
      .replace(/\n\n/g, '</p><p>')
      .replace(/\n/g, '<br>');

    // Wrap lists
    html = html.replace(/(<li>.*<\/li>[\s]*)+/g, '<ul>$&</ul>');

    // Tables (basic)
    const tableRegex = /\|(.+)\|\n\|[-|: ]+\|\n((?:\|.+\|\n?)+)/g;
    html = html.replace(tableRegex, (match, header, rows) => {
      const headerCells = header.split("|").filter(Boolean).map(c => `<th>${c.trim()}</th>`).join("");
      const bodyRows = rows.trim().split("\n").map(row => {
        const cells = row.split("|").filter(Boolean).map(c => `<td>${c.trim()}</td>`).join("");
        return `<tr>${cells}</tr>`;
      }).join("");
      return `<table><thead><tr>${headerCells}</tr></thead><tbody>${bodyRows}</tbody></table>`;
    });

    return `<p>${html}</p>`;
  }

  // ── Event Listeners ──────────────────────────────────────────────────

  // Send button
  sendBtn.addEventListener("click", () => {
    sendMessage(chatInput.value);
  });

  // Enter to send (Shift+Enter for new line)
  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage(chatInput.value);
    }
  });

  // Auto-resize textarea
  chatInput.addEventListener("input", () => {
    chatInput.style.height = "auto";
    chatInput.style.height = Math.min(chatInput.scrollHeight, 120) + "px";
  });

  // Quick action buttons
  document.querySelectorAll(".quick-action-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const msg = btn.getAttribute("data-msg");
      if (msg) sendMessage(msg);
    });
  });

  // Feature cards
  document.querySelectorAll(".feature-card").forEach((card) => {
    card.addEventListener("click", () => {
      const msg = card.getAttribute("data-msg");
      if (msg) sendMessage(msg);
    });
  });

  // Mobile sidebar toggle
  mobileToggle.addEventListener("click", () => {
    sidebar.classList.toggle("open");
  });

  // Close sidebar on outside click (mobile)
  document.addEventListener("click", (e) => {
    if (
      sidebar.classList.contains("open") &&
      !sidebar.contains(e.target) &&
      !mobileToggle.contains(e.target)
    ) {
      sidebar.classList.remove("open");
    }
  });

  // Botão de treino (se presente no HTML)
  const trainBtn = $("#trainBtn");
  if (trainBtn) trainBtn.addEventListener("click", startTraining);

  // ── Bootstrap ────────────────────────────────────────────────────────
  // O /api/status já cobre o health check: responde se o servidor está de pé
  // e, de quebra, em que ponto está a carga dos dados e o treino.
  refreshStatus();
  setInterval(refreshStatus, 30000);

  // Focus chat input
  chatInput.focus();
})();
