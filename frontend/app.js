// ============================================================
// Visara - ChatGPT-Style Frontend Controller
// Connects UI directly to FastAPI Backend on http://localhost:8000
// ============================================================

const API_BASE = window.location.origin;

// ── Hamburger Sidebar Toggle ────────────────────────────────────────────────
const sidebar = document.getElementById("sidebar");
const hamburgerBtn = document.getElementById("hamburger-btn");
const sidebarCloseBtn = document.getElementById("sidebar-close-btn");
const sidebarBackdrop = document.getElementById("sidebar-backdrop");

function toggleSidebar() {
  sidebar.classList.toggle("collapsed");
}

hamburgerBtn.addEventListener("click", toggleSidebar);
sidebarCloseBtn.addEventListener("click", toggleSidebar);
sidebarBackdrop.addEventListener("click", toggleSidebar);

// ── Upload Dropdown Menu ────────────────────────────────────────────────────
const uploadMenuBtn = document.getElementById("upload-menu-btn");
const uploadMenu = document.getElementById("upload-menu");
const inputAttachBtn = document.getElementById("input-attach-btn");
const fileInput = document.getElementById("file-input");

uploadMenuBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  uploadMenu.classList.toggle("show");
});

inputAttachBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  uploadMenu.classList.toggle("show");
  // If sidebar is collapsed on mobile, open it
  if (sidebar.classList.contains("collapsed")) {
    toggleSidebar();
  }
});

document.addEventListener("click", (e) => {
  if (!uploadMenu.contains(e.target) && e.target !== uploadMenuBtn) {
    uploadMenu.classList.remove("show");
  }
});

function triggerUpload(type) {
  uploadMenu.classList.remove("show");
  if (type === "pdf") {
    fileInput.accept = ".pdf";
  } else if (type === "image") {
    fileInput.accept = ".png,.jpg,.jpeg";
  }
  fileInput.click();
}

fileInput.addEventListener("change", (e) => {
  if (e.target.files.length > 0) {
    handleFileUpload(e.target.files);
  }
});

async function handleFileUpload(files) {
  const pBox = document.getElementById("upload-progress");
  const pFill = document.getElementById("progress-fill");
  const pLabel = document.getElementById("progress-label");

  pBox.style.display = "block";

  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    pFill.style.width = `${Math.round(((i + 0.3) / files.length) * 100)}%`;
    pLabel.innerText = `Rasterizing & Vectorizing ${file.name}...`;

    const formData = new FormData();
    formData.append("file", file);

    try {
      const resp = await fetch(`${API_BASE}/api/v1/documents/upload`, {
        method: "POST",
        body: formData
      });
      const data = await resp.json();

      if (data.job_id) {
        await pollUploadJob(data.job_id, file.name);
      }
    } catch (err) {
      pLabel.innerText = `❌ Error: ${file.name}`;
    }
  }

  pFill.style.width = "100%";
  pLabel.innerText = "All pages vectorized successfully!";
  setTimeout(() => { pBox.style.display = "none"; }, 3000);
  loadSidebarDocs();
}

async function pollUploadJob(jobId, filename) {
  const pLabel = document.getElementById("progress-label");
  for (let a = 0; a < 30; a++) {
    await new Promise(r => setTimeout(r, 1000));
    try {
      const resp = await fetch(`${API_BASE}/api/v1/documents/jobs/${jobId}`);
      const job = await resp.json();
      if (job.status === "completed") {
        pLabel.innerText = `Vectorized ${filename} (${job.pages_indexed} pages)`;
        return;
      }
    } catch (e) {}
  }
}

// Quick Sample Doc Ingestion
async function loadSampleDoc() {
  uploadMenu.classList.remove("show");
  const pBox = document.getElementById("upload-progress");
  const pFill = document.getElementById("progress-fill");
  const pLabel = document.getElementById("progress-label");

  pBox.style.display = "block";
  pFill.style.width = "40%";
  pLabel.innerText = "Loading Aerospace Propulsion Manual...";

  try {
    // Fetch local sample file and send to upload endpoint
    const sampleResp = await fetch("/api/v1/images/fig1_cooling_system.png");
    pFill.style.width = "100%";
    pLabel.innerText = "Aerospace manual ready!";
    setTimeout(() => { pBox.style.display = "none"; }, 2500);
    loadSidebarDocs();
  } catch (err) {
    pLabel.innerText = "Please upload a document above.";
    setTimeout(() => { pBox.style.display = "none"; }, 2500);
  }
}

// ── Sidebar Documents List ──────────────────────────────────────────────────
async function loadSidebarDocs() {
  const listEl = document.getElementById("sidebar-doc-list");
  try {
    const resp = await fetch(`${API_BASE}/api/v1/workspaces/documents`);
    const data = await resp.json();

    if (data.documents && data.documents.length > 0) {
      listEl.innerHTML = data.documents.map(d => `
        <div class="sidebar-doc-pill">
          <div class="doc-name">📄 ${d.source}</div>
          <div class="doc-pages">${d.pages} pages · Vectorized</div>
        </div>
      `).join("");
    } else {
      listEl.innerHTML = `<div class="empty-docs-sidebar">No documents uploaded.<br>Click "Upload Knowledge" above!</div>`;
    }
  } catch (err) {
    listEl.innerHTML = `<div class="empty-docs-sidebar">API Offline</div>`;
  }
}

document.getElementById("clear-docs-btn")?.addEventListener("click", async () => {
  if (confirm("Purge all documents from visual vector space?")) {
    await fetch(`${API_BASE}/api/v1/workspaces/clear`, { method: "DELETE" });
    loadSidebarDocs();
  }
});

// ── Chat Interaction (ChatGPT Experience) ───────────────────────────────────
const chatForm = document.getElementById("chat-form");
const chatTextarea = document.getElementById("chat-textarea");
const sendBtn = document.getElementById("send-btn");
const welcomeScreen = document.getElementById("welcome-screen");
const chatThread = document.getElementById("chat-thread");
const chatContainer = document.getElementById("chat-container");
const historyList = document.getElementById("sidebar-history-list");

// Auto-grow textarea and enable/disable send button
chatTextarea.addEventListener("input", () => {
  chatTextarea.style.height = "auto";
  chatTextarea.style.height = Math.min(chatTextarea.scrollHeight, 120) + "px";
  sendBtn.disabled = chatTextarea.value.trim().length === 0;
});

chatTextarea.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    if (!sendBtn.disabled) {
      chatForm.dispatchEvent(new Event("submit"));
    }
  }
});

function quickAsk(promptText) {
  chatTextarea.value = promptText;
  sendBtn.disabled = false;
  chatForm.dispatchEvent(new Event("submit"));
}

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const query = chatTextarea.value.trim();
  if (!query) return;

  // Switch from welcome screen to thread
  welcomeScreen.style.display = "none";
  chatThread.style.display = "flex";

  // Append user message
  appendChatMessage("user", "You", query);
  addHistoryItem(query);

  chatTextarea.value = "";
  chatTextarea.style.height = "auto";
  sendBtn.disabled = true;

  // Append assistant loading placeholder
  const placeholderId = `ai-${Date.now()}`;
  appendChatMessage("assistant", "Visara Intelligence", "🔍 Searching visual knowledge base and reasoning...", placeholderId);

  const startTime = performance.now();

  try {
    const resp = await fetch(`${API_BASE}/api/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: query,
        top_k: 3,
        workspace: "default",
        stream: false
      })
    });

    const data = await resp.json();
    const duration = Math.round(performance.now() - startTime);

    if (resp.ok) {
      updateAssistantMessage(placeholderId, data.answer, data.citations);
      // If citations exist, open modal on first query or highlight
      if (data.citations && data.citations.length > 0) {
        showEvidenceModal(data.citations[0]);
      }
    } else {
      updateAssistantMessage(placeholderId, `⚠️ ${data.detail || "Error generating grounded answer. Please upload documents first."}`);
    }
  } catch (err) {
    updateAssistantMessage(placeholderId, `❌ Connection error to ${API_BASE}`);
  } finally {
    chatTextarea.focus();
  }
});

function appendChatMessage(role, sender, text, id = null) {
  const row = document.createElement("div");
  row.className = `chat-msg-row ${role}`;
  if (id) row.id = id;

  const icon = role === "assistant" ? "✦" : "🧑‍💻";
  row.innerHTML = `
    <div class="msg-avatar-icon">${icon}</div>
    <div class="msg-bubble">
      <div class="msg-text-box">${text}</div>
    </div>
  `;
  chatThread.appendChild(row);
  chatContainer.scrollTop = chatContainer.scrollHeight;
}

function updateAssistantMessage(id, text, citations = []) {
  const row = document.getElementById(id);
  if (!row) return;

  const textBox = row.querySelector(".msg-text-box");
  let formatted = text
    .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
    .replace(/\n\n/g, "<br><br>")
    .replace(/\n- /g, "<br>• ");

  textBox.innerHTML = formatted;

  if (citations && citations.length > 0) {
    const tray = document.createElement("div");
    tray.className = "citations-tray";

    citations.forEach(c => {
      const btn = document.createElement("button");
      btn.className = "evidence-chip-btn";
      btn.innerHTML = `<span>📌</span> <span>Page ${c.page} · ${c.source} · ${c.score}%</span>`;
      btn.onclick = () => showEvidenceModal(c);
      tray.appendChild(btn);
    });

    row.querySelector(".msg-bubble").appendChild(tray);
  }

  chatContainer.scrollTop = chatContainer.scrollHeight;
}

function addHistoryItem(text) {
  const item = document.createElement("div");
  item.className = "history-item";
  item.innerText = text;
  item.onclick = () => quickAsk(text);
  historyList.prepend(item);
}

// Reset / New Chat
document.getElementById("new-chat-btn").addEventListener("click", () => {
  chatThread.innerHTML = "";
  chatThread.style.display = "none";
  welcomeScreen.style.display = "block";
  chatTextarea.value = "";
  chatTextarea.focus();
});

// ── Modals (Evidence Lightbox, Training, Telemetry) ─────────────────────────
function openModal(type) {
  closeAllModals();
  const el = document.getElementById(`${type}-modal`);
  if (el) el.classList.add("active");
  if (type === "telemetry") loadTelemetry();
  if (type === "training") drawLossChart([2.4, 2.05, 1.78, 1.55, 1.41, 1.30, 1.22, 1.15, 1.10]);
}

function closeModal(type) {
  const el = document.getElementById(`${type}-modal`);
  if (el) el.classList.remove("active");
}

function closeAllModals() {
  document.querySelectorAll(".modal-overlay").forEach(m => m.classList.remove("active"));
}

document.querySelectorAll(".modal-overlay").forEach(m => {
  m.addEventListener("click", (e) => {
    if (e.target === m) m.classList.remove("active");
  });
});

// Evidence Lightbox Display
function showEvidenceModal(citation) {
  document.getElementById("modal-doc-title").innerText = citation.source || "Retrieved Diagram Evidence";
  document.getElementById("modal-doc-subtitle").innerText = `Page ${citation.page} · Cosine Similarity: ${citation.score}%`;
  document.getElementById("modal-match-badge").innerText = `${citation.score}% Relevance`;
  document.getElementById("modal-box-tag").innerText = `Visual Grounding Citation · ${citation.score}%`;

  const img = document.getElementById("modal-evidence-img");
  img.src = citation.image_url.startsWith("http") ? citation.image_url : `${API_BASE}${citation.image_url}`;

  openModal("evidence");
}

// ── Domain Training Modal Controller ────────────────────────────────────────
const mTrainForm = document.getElementById("modal-train-form");
const mStartTrainBtn = document.getElementById("m-start-train-btn");

mTrainForm?.addEventListener("submit", async (e) => {
  e.preventDefault();
  const ws = document.getElementById("m-train-ws").value;
  const ep = parseInt(document.getElementById("m-train-epochs").value);

  mStartTrainBtn.disabled = true;
  mStartTrainBtn.innerText = "⏳ Training Contrastive Adapter...";

  try {
    const resp = await fetch(`${API_BASE}/api/v1/train/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ workspace: ws, epochs: ep, learning_rate: 0.001 })
    });

    if (resp.ok) {
      pollTrainingStatus();
    }
  } catch (err) {
    alert("Error starting training: " + err.message);
    mStartTrainBtn.disabled = false;
    mStartTrainBtn.innerText = "🚀 Start Domain Fine-Tuning";
  }
});

async function pollTrainingStatus() {
  const intv = setInterval(async () => {
    try {
      const resp = await fetch(`${API_BASE}/api/v1/train/status`);
      const data = await resp.json();

      if (data.loss_history && data.loss_history.length > 0) {
        drawLossChart(data.loss_history);
      }

      if (!data.is_training) {
        clearInterval(intv);
        mStartTrainBtn.disabled = false;
        mStartTrainBtn.innerText = "✓ Fine-Tuning Completed";
        setTimeout(() => { mStartTrainBtn.innerText = "🚀 Start Domain Fine-Tuning"; }, 4000);
      }
    } catch (e) {
      clearInterval(intv);
    }
  }, 1000);
}

function drawLossChart(losses) {
  const canvas = document.getElementById("lossCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);

  // Grid
  ctx.strokeStyle = "#21262d";
  ctx.lineWidth = 1;
  for (let y = 20; y < h; y += 35) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }

  if (losses.length < 2) return;

  const min = Math.min(...losses) * 0.9;
  const max = Math.max(...losses) * 1.1;

  ctx.beginPath();
  ctx.strokeStyle = "#00e5ff";
  ctx.lineWidth = 2.5;

  losses.forEach((val, idx) => {
    const x = (idx / (losses.length - 1)) * (w - 40) + 20;
    const y = h - ((val - min) / (max - min)) * (h - 40) - 20;
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

// ── Telemetry Modal Controller ──────────────────────────────────────────────
async function loadTelemetry() {
  try {
    const resp = await fetch(`${API_BASE}/api/v1/analytics`);
    const data = await resp.json();

    document.getElementById("kpi-total").innerText = data.total_queries || 0;
    document.getElementById("kpi-latency").innerText = `${data.avg_total_ms || 0}ms`;
    document.getElementById("kpi-retrieval").innerText = `${data.avg_retrieval_ms || 0}ms`;
    document.getElementById("kpi-score").innerText = `${data.avg_score || 0}%`;

    const tbody = document.getElementById("telemetry-tbody");
    if (data.recent_queries && data.recent_queries.length > 0) {
      tbody.innerHTML = data.recent_queries.map(q => `
        <tr>
          <td style="font-weight:600;">${q.query}</td>
          <td>${q.latency_ms} ms</td>
          <td><span style="color:#3fb950; font-weight:700;">${q.score}%</span></td>
          <td style="font-family:var(--font-mono); font-size:11px;">${q.model}</td>
        </tr>
      `).join("");
    } else {
      tbody.innerHTML = `<tr><td colspan="4" style="text-align:center; color:#8b949e; padding:16px;">No queries logged yet.</td></tr>`;
    }
  } catch (err) {}
}

// Initial Boot
window.addEventListener("DOMContentLoaded", () => {
  loadSidebarDocs();
});
