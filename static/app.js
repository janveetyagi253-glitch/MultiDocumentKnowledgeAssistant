
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

let currentDocs = [];

// Toast notification
function toast(message) {
  const el = $("#toast");
  if (!el) return;

  el.textContent = message;
  el.classList.add("show");

  setTimeout(() => el.classList.remove("show"), 3200);
}

// API helper with detailed error handling
async function api(url, options = {}) {
  let response;

  try {
    response = await fetch(url, options);
  } catch (error) {
    throw new Error(
      "Cannot connect to Flask server. Please restart the server."
    );
  }

  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    const details = Array.isArray(data.errors)
      ? data.errors.join("\n")
      : "";

    throw new Error(
      [
        data.error || data.message || `Request failed (${response.status})`,
        details
      ].filter(Boolean).join("\n")
    );
  }

  return data;
}

// Display tool results
function setResult(id, text, loading = false) {
  const el = $(id);
  if (!el) return;

  el.textContent = text;
  el.classList.toggle("loading", loading);
}

// Escape HTML
function esc(s) {
  return String(s).replace(/[&<>"']/g, c => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;"
  }[c]));
}

// Refresh dashboard statistics
async function refreshStats() {
  try {
    const data = await api("/api/stats");

    currentDocs = data.documents || [];

    $("#stat-docs").textContent = data.total_documents;
    $("#stat-pages").textContent = data.total_pages;
    $("#stat-chunks").textContent = data.total_chunks;

    $("#stat-ai").textContent = data.ai_enabled ? "ON" : "OFF";

    $("#ai-status").textContent = data.ai_enabled
      ? "Gemini connected by key"
      : "Search mode available";

    renderDocs();
    fillSelects();

  } catch (e) {
    toast(e.message);
  }
}

// Render uploaded documents
function renderDocs() {
  const list = $("#document-list");

  if (!list) return;

  if (!currentDocs.length) {
    list.innerHTML =
      '<div class="empty">Your library is waiting for its first PDF.</div>';
    return;
  }

  list.innerHTML = currentDocs.map(d => `
    <div class="doc-row">
      <div class="pdf-icon">PDF</div>

      <div class="doc-meta">
        <b title="${esc(d.filename)}">${esc(d.filename)}</b>
        <small>${d.pages} pages · indexed</small>
      </div>

      <div class="doc-actions">
        <button data-preview="${esc(d.id)}">View</button>
        <button data-delete="${esc(d.id)}">Delete</button>
      </div>
    </div>
  `).join("");

  $$("[data-preview]").forEach(b => {
    b.onclick = () => {
      window.open(
        `/api/pdf/${encodeURIComponent(b.dataset.preview)}`,
        "_blank"
      );
    };
  });

  $$("[data-delete]").forEach(b => {
    b.onclick = async () => {
      if (!confirm("Delete this PDF from the library?")) return;

      try {
        const r = await api(
          `/api/documents/${encodeURIComponent(b.dataset.delete)}`,
          { method: "DELETE" }
        );

        toast(r.message);
        await refreshStats();

      } catch (e) {
        toast(e.message);
      }
    };
  });
}

// Update document dropdowns
function fillSelects() {
  const options = currentDocs.map(d =>
    `<option value="${esc(d.filename)}">${esc(d.filename)}</option>`
  ).join("");

  $("#scope-select").innerHTML =
    '<option value="__all__">All uploaded documents</option>' + options;

  $$(".tool-file").forEach(s => {
    s.innerHTML =
      '<option value="__all__">All documents</option>' + options;
  });

  $("#compare-a").innerHTML =
    '<option value="">Select first PDF</option>' + options;

  $("#compare-b").innerHTML =
    '<option value="">Select second PDF</option>' + options;
}

// PDF upload controls
const input = $("#pdf-input");

input.addEventListener("change", () => {
  $("#selected-files").textContent = input.files.length
    ? `${input.files.length} file(s) selected`
    : "No files selected";
});

// Drag and drop
$("#dropzone").addEventListener("dragover", e => {
  e.preventDefault();
  $("#dropzone").classList.add("drag");
});

$("#dropzone").addEventListener("dragleave", () => {
  $("#dropzone").classList.remove("drag");
});

$("#dropzone").addEventListener("drop", e => {
  e.preventDefault();

  $("#dropzone").classList.remove("drag");

  const pdfFiles = [...e.dataTransfer.files].filter(file =>
    file.type === "application/pdf" ||
    file.name.toLowerCase().endsWith(".pdf")
  );

  const transfer = new DataTransfer();

  pdfFiles.forEach(file => transfer.items.add(file));

  input.files = transfer.files;

  $("#selected-files").textContent = input.files.length
    ? `${input.files.length} file(s) selected`
    : "No PDF files selected";
});

// Upload PDFs
$("#upload-btn").onclick = async () => {
  if (!input.files.length) {
    return toast("Choose at least one PDF first.");
  }

  const form = new FormData();

  [...input.files].forEach(file => {
    form.append("files", file);
  });

  const uploadButton = $("#upload-btn");
  const uploadMessage = $("#upload-message");

  uploadButton.disabled = true;

  uploadMessage.className = "message";
  uploadMessage.textContent = "Uploading and indexing PDFs...";

  try {
    const data = await api("/api/upload", {
      method: "POST",
      body: form
    });

    const errors = Array.isArray(data.errors)
      ? data.errors
      : [];

    uploadMessage.textContent =
      (data.message || "Upload completed.") +
      (errors.length ? "\n" + errors.join("\n") : "");

    if (errors.length) {
      uploadMessage.classList.add("error");
    }

    input.value = "";

    $("#selected-files").textContent = "No files selected";

    await refreshStats();

    toast(data.message || "Upload completed.");

  } catch (e) {
    uploadMessage.textContent = e.message;
    uploadMessage.classList.add("error");

    console.error("PDF Upload Error:", e);

  } finally {
    uploadButton.disabled = false;
  }
};

// Refresh button
$("#refresh-btn").onclick = refreshStats;

// Ask questions from documents
async function askQuestion(q) {
  if (!q.trim()) {
    return toast("Type a question first.");
  }

  $("#answer-box").textContent = "Searching your documents...";
  $("#sources").innerHTML = "";

  $("#ask-btn").disabled = true;

  try {
    const data = await api("/api/ask", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        question: q,
        file: $("#scope-select").value
      })
    });

    $("#answer-box").textContent = data.answer;

    $("#sources").innerHTML = (data.sources || []).map(s => `
      <span class="source-chip">
        ${esc(s.file)} · page ${s.page} · ${esc(s.relevance)}
      </span>
    `).join("");

  } catch (e) {
    $("#answer-box").textContent = e.message;

  } finally {
    $("#ask-btn").disabled = false;
  }
}

// Ask button
$("#ask-btn").onclick = () => {
  askQuestion($("#question-input").value);
};

// Enter key for questions
$("#question-input").addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    askQuestion(e.target.value);
  }
});

// Suggested questions
$$(".suggestion").forEach(b => {
  b.onclick = () => {
    $("#question-input").value = b.textContent;
    askQuestion(b.textContent);
  };
});

// AI tools: summary, quiz, agents
$$("[data-action]").forEach(button => {
  button.onclick = async () => {
    const action = button.dataset.action;

    const select = button.parentElement.querySelector(".tool-file");

    const resultId = `#${action}-result`;

    setResult(
      resultId,
      "Working on it... this can take a little while.",
      true
    );

    button.disabled = true;

    try {
      const data = await api(`/api/${action}`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          file: select.value
        })
      });

      const output = action === "agents"
        ? data.agents.map(a =>
            `${a.name} — ${a.status}\n${a.result}`
          ).join("\n\n────────────────\n\n")
        : data.result;

      setResult(resultId, output);

    } catch (e) {
      setResult(resultId, e.message);

    } finally {
      button.disabled = false;
    }
  };
});

// Compare documents
$("#compare-btn").onclick = async () => {
  setResult("#compare-result", "Comparing documents...", true);

  $("#compare-btn").disabled = true;

  try {
    const data = await api("/api/compare", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        file1: $("#compare-a").value,
        file2: $("#compare-b").value
      })
    });

    setResult("#compare-result", data.result);

  } catch (e) {
    setResult("#compare-result", e.message);

  } finally {
    $("#compare-btn").disabled = false;
  }
};

// Smooth scrolling
$$("[data-scroll]").forEach(b => {
  b.onclick = () => {
    document.getElementById(b.dataset.scroll)
      ?.scrollIntoView({ behavior: "smooth" });
  };
});

// Initialize dashboard
refreshStats();
