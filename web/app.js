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

        // Check if data was loaded (update dashboard)
        if (
          text.toLowerCase().includes("carregue") ||
          text.toLowerCase().includes("carregar") ||
          text.toLowerCase().includes("load")
        ) {
          onDataLoaded();
        }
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

  function onDataLoaded() {
    state.dataLoaded = true;
    welcomeScreen.style.display = "none";
    dashboard.style.display = "block";
    statusDot.classList.remove("offline");
    statusText.textContent = "Modelos treinados ✓";

    // Fetch dashboard data
    fetchDashboardData();
  }

  async function fetchDashboardData() {
    try {
      // Fetch summary
      const summaryRes = await fetch("/api/data/summary");
      const summaryData = await summaryRes.json();

      if (summaryData && !summaryData.error) {
        updateMetrics(summaryData);
      }
    } catch (e) {
      console.warn("Dashboard data fetch failed:", e);
    }
  }

  function updateMetrics(data) {
    const total = data.total_registros || 0;
    animateCounter("metricTotal", total);

    if (data.kpi) {
      const violados = data.kpi.violados || 0;
      const pctViol = data.kpi.pct_violacao || 0;
      animateCounter("metricOLA", violados);
      $("#metricOLAChange").textContent = `${pctViol.toFixed(1)}% taxa de violação`;
      $("#metricOLAChange").className = `metric-change ${pctViol > 10 ? "negative" : "positive"}`;
    }

    if (data.periodo) {
      const inicio = new Date(data.periodo.inicio).toLocaleDateString("pt-BR");
      const fim = new Date(data.periodo.fim).toLocaleDateString("pt-BR");
      $("#metricTotalChange").textContent = `${inicio} → ${fim}`;
      $("#metricTotalChange").className = "metric-change neutral";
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

  // ── Health Check ─────────────────────────────────────────────────────
  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      if (data.status === "ok") {
        statusDot.classList.remove("offline");
        statusText.textContent = "Conectado";
      }
    } catch {
      statusDot.classList.add("offline");
      statusText.textContent = "Desconectado";
    }
  }

  // Check health on load and periodically
  checkHealth();
  setInterval(checkHealth, 30000);

  // Focus chat input
  chatInput.focus();
})();
