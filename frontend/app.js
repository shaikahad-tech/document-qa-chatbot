/**
 * DocuChat — single-page chat UI for a document question-answering backend.
 *
 * No dependencies, no build step. Loaded as a native ES module so nothing
 * leaks into the global scope. Talks to the FastAPI backend on the same
 * origin: static files under /static/, API under /api/.
 *
 * Sections
 *   1. Constants and tiny helpers
 *   2. Application state
 *   3. HTTP layer (timeouts, error mapping, SSE)
 *   4. Theme
 *   5. Toasts
 *   6. Health and degraded banner
 *   7. Documents (list, delete, upload)
 *   8. Conversations (history list, replay)
 *   9. Samples
 *  10. Message rendering (answers, citation chips, sources, actions)
 *  11. Chat: streaming, fallback, cancellation
 *  12. Composer, keyboard and scrolling
 *  13. Sidebar drawer
 *  14. Boot
 */

/* ==========================================================================
   1. Constants and tiny helpers
   ========================================================================== */

const API = "/api";
const CHAT_TIMEOUT_MS = 90_000; // streaming answers may be slow; per spec
const DEFAULT_TIMEOUT_MS = 20_000;
const MAX_QUESTION_CHARS = 4000;
const MAX_PINNED_DISTANCE_PX = 96; // how close to the bottom counts as "at bottom"
const DEMO_SAMPLE = "relativity"; // the bundled document the CTA always loads
const REFUSAL_RE = /could not find that in the provided document/i;
const THEME_KEY = "docuchat.theme";
const BANNER_KEY = "docuchat.bannerDismissed";

const REDUCED_MOTION =
  typeof window.matchMedia === "function" &&
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/** @type {Record<string, HTMLElement>} */
const dom = {};

/**
 * Look up a required element, failing loudly during development rather than
 * silently returning null.
 * @param {string} id
 * @returns {HTMLElement}
 */
function $(id) {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing element #${id}`);
  return node;
}

/**
 * Create an element with class names and optional text content.
 * Text is always set with textContent, never parsed as HTML.
 * @param {string} tag
 * @param {string} [className]
 * @param {string} [text]
 * @returns {HTMLElement}
 */
function el(tag, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

const SVG_NS = "http://www.w3.org/2000/svg";

/**
 * Build an <svg><use href="#i-name"> icon that references the inline sprite.
 * @param {string} name sprite symbol suffix, e.g. "trash" for #i-trash
 * @param {string} [className]
 * @returns {SVGSVGElement}
 */
function iconEl(name, className = "") {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", className ? `icon ${className}` : "icon");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("focusable", "false");
  const use = document.createElementNS(SVG_NS, "use");
  use.setAttribute("href", `#i-${name}`);
  svg.appendChild(use);
  return svg;
}

/** @param {number} value @param {number} lo @param {number} hi */
function clamp(value, lo, hi) {
  return Math.min(hi, Math.max(lo, value));
}

/** Human readable byte size. */
function formatBytes(bytes) {
  const n = Number(bytes) || 0;
  if (n < 1024) return `${n} B`;
  const units = ["KB", "MB", "GB"];
  let value = n / 1024;
  let i = 0;
  while (value >= 1024 && i < units.length - 1) {
    value /= 1024;
    i += 1;
  }
  return `${value < 10 ? value.toFixed(1) : Math.round(value)} ${units[i]}`;
}

/** "12 Mar 2026" from an ISO string; falls back to the raw value. */
function formatDate(iso) {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return String(iso);
  return date.toLocaleDateString(undefined, { day: "2-digit", month: "short", year: "numeric" });
}

/** Plural helper: pluralise(3, "chunk") -> "3 chunks". */
function pluralise(count, singular, plural = `${singular}s`) {
  return `${count} ${count === 1 ? singular : plural}`;
}

/* ==========================================================================
   2. Application state
   ========================================================================== */

const state = {
  /** @type {Array<object>} */ documents: [],
  /** @type {Array<object>} */ conversations: [],
  /** @type {Array<object>} */ samples: [],
  /** @type {object|null} */ health: null,
  /** @type {string|null} */ conversationId: null,
  /** @type {string|null} */ sampleName: null,
  /** @type {boolean} */ streaming: false,
  /** @type {boolean} */ pinned: true,
  /** @type {null|{controller: AbortController, timedOut: boolean, cancelled: boolean, finish: () => void}} */
  activeRequest: null,
  /** @type {boolean} */ busyUpload: false,
  /** @type {number} */ messageCount: 0,
};

/* ==========================================================================
   3. HTTP layer
   ========================================================================== */

class ApiError extends Error {
  /**
   * @param {string} message user-facing message
   * @param {number} [status] HTTP status, 0 for network/timeout failures
   * @param {string} [detail] raw server detail for logs
   */
  constructor(message, status = 0, detail = "") {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

/**
 * Pull a readable message out of a FastAPI error body. FastAPI puts a string
 * in `detail` for HTTPException and an array of objects for validation errors.
 * @param {any} payload
 * @param {string} fallback
 * @returns {string}
 */
function messageFromPayload(payload, fallback) {
  if (!payload) return fallback;
  const detail = payload.detail ?? payload.error ?? payload.message;
  if (typeof detail === "string" && detail.trim()) return detail.trim();
  if (Array.isArray(detail)) {
    const parts = detail
      .map((item) => (item && (item.msg || item.message)) || "")
      .filter(Boolean);
    if (parts.length) return parts.join("; ");
  }
  return fallback;
}

/**
 * Turn a failed Response into an ApiError, consuming the body once.
 * @param {Response} res
 * @returns {Promise<ApiError>}
 */
async function toApiError(res) {
  let payload = null;
  try {
    payload = await res.json();
  } catch {
    /* body was empty or not JSON */
  }
  const fallback = `Request failed (${res.status} ${res.statusText || "error"})`;
  return new ApiError(messageFromPayload(payload, fallback), res.status, JSON.stringify(payload ?? {}));
}

/**
 * fetch wrapper with a hard timeout, external abort support and error mapping.
 * @param {string} path
 * @param {object} [options]
 * @param {string} [options.method]
 * @param {BodyInit|null} [options.body]
 * @param {Record<string,string>} [options.headers]
 * @param {number} [options.timeout]
 * @param {AbortSignal} [options.signal]
 * @returns {Promise<Response>}
 */
async function apiFetch(path, options = {}) {
  const { method = "GET", body = null, headers = {}, timeout = DEFAULT_TIMEOUT_MS, signal } = options;
  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeout);
  const forwardAbort = () => controller.abort();
  if (signal) {
    if (signal.aborted) controller.abort();
    else signal.addEventListener("abort", forwardAbort, { once: true });
  }

  try {
    const res = await fetch(path, {
      method,
      body,
      headers,
      signal: controller.signal,
      credentials: "same-origin",
      cache: "no-store",
    });
    if (!res.ok) throw await toApiError(res);
    return res;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (timedOut) {
      throw new ApiError(`The server took longer than ${Math.round(timeout / 1000)}s to respond.`, 0);
    }
    if (err && err.name === "AbortError") throw err; // caller cancelled on purpose
    throw new ApiError(
      "Could not reach the server. Check that the API is running and try again.",
      0,
      String(err),
    );
  } finally {
    clearTimeout(timer);
    if (signal) signal.removeEventListener("abort", forwardAbort);
  }
}

/**
 * apiFetch + JSON parsing.
 * @param {string} path
 * @param {object} [options]
 * @returns {Promise<any>}
 */
async function apiJson(path, options = {}) {
  const res = await apiFetch(path, options);
  try {
    return await res.json();
  } catch {
    throw new ApiError("The server returned a malformed response.", res.status);
  }
}

/** POST a JSON body and parse the JSON reply. */
function postJson(path, payload, options = {}) {
  return apiJson(path, {
    method: "POST",
    body: JSON.stringify(payload),
    headers: { "Content-Type": "application/json" },
    ...options,
  });
}

/**
 * Create a cancellable request handle with a wall-clock timeout that also
 * covers long-lived streams (a plain fetch timeout would not).
 * @param {number} ms
 * @returns {{controller: AbortController, signal: AbortSignal, timedOut: boolean,
 *            cancelled: boolean, finish: () => void}}
 */
function createRequest(ms) {
  const controller = new AbortController();
  const request = {
    controller,
    signal: controller.signal,
    timedOut: false,
    cancelled: false,
    finish() {
      clearTimeout(timer);
    },
  };
  const timer = setTimeout(() => {
    request.timedOut = true;
    controller.abort();
  }, ms);
  return request;
}

/**
 * Parse one SSE frame (the text between two blank lines) and dispatch it.
 * @param {string} raw frame text
 * @param {{onCitations: Function, onToken: Function, onDone: Function, onError: Function}} handlers
 * @returns {boolean} true when the [DONE] sentinel was seen
 */
function handleSseFrame(raw, handlers) {
  const dataLines = [];
  for (const line of raw.split(/\r?\n/)) {
    if (!line || line.startsWith(":")) continue; // comment / keep-alive
    if (line.startsWith("data:")) dataLines.push(line.slice(5).replace(/^ /, ""));
  }
  if (!dataLines.length) return false;

  const data = dataLines.join("\n").trim();
  if (!data) return false;
  if (data === "[DONE]") return true;

  let event;
  try {
    event = JSON.parse(data);
  } catch {
    return false; // ignore malformed frames instead of killing the stream
  }
  if (!event || typeof event !== "object") return false;

  switch (event.type) {
    case "citations":
      handlers.onCitations(Array.isArray(event.citations) ? event.citations : []);
      break;
    case "token":
      if (typeof event.text === "string") handlers.onToken(event.text);
      break;
    case "done":
      handlers.onDone(event);
      break;
    case "error":
      handlers.onError(event);
      break;
    default:
      // Tolerate servers that send the final payload without a type field.
      if (typeof event.answer === "string") handlers.onDone(event);
      break;
  }
  return false;
}

/**
 * Wait briefly for the server to close the stream on its own, then cancel it.
 * Aborting a stream that already ended is unnecessary and shows up as a
 * failed request in devtools.
 * @param {ReadableStreamDefaultReader<Uint8Array>} reader
 * @param {number} ms
 * @returns {Promise<boolean>} true when the stream closed cleanly
 */
async function closeStream(reader, ms) {
  try {
    const closed = await Promise.race([
      reader.read().then((result) => Boolean(result.done)),
      new Promise((resolve) => setTimeout(() => resolve(false), ms)),
    ]);
    if (!closed) await reader.cancel();
    return closed;
  } catch {
    return true; // already closed
  }
}

/**
 * POST to /api/chat/stream and read the SSE body with a ReadableStream reader.
 * EventSource cannot POST, so the parsing is done by hand here.
 * @param {object} payload ChatRequest body
 * @param {{onCitations: Function, onToken: Function, onDone: Function, onError: Function}} handlers
 * @param {{signal: AbortSignal}} request
 * @returns {Promise<void>}
 */
async function streamChat(payload, handlers, request) {
  const res = await fetch(`${API}/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(payload),
    signal: request.signal,
    credentials: "same-origin",
    cache: "no-store",
  });

  if (!res.ok) throw await toApiError(res);
  if (!res.body || typeof res.body.getReader !== "function") {
    throw new ApiError("This browser cannot read streaming responses.", 0);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let done = false;
  let streamClosed = false;

  try {
    while (!done) {
      const chunk = await reader.read();
      if (chunk.done) {
        streamClosed = true;
        break;
      }
      buffer += decoder.decode(chunk.value, { stream: true });

      let split = buffer.search(/\r?\n\r?\n/);
      while (split !== -1) {
        const frame = buffer.slice(0, split);
        buffer = buffer.slice(split).replace(/^(\r?\n){2}/, "");
        if (handleSseFrame(frame, handlers)) {
          done = true;
          break;
        }
        split = buffer.search(/\r?\n\r?\n/);
      }
    }
    buffer += decoder.decode();
    if (!done && buffer.trim()) handleSseFrame(buffer, handlers);
  } finally {
    if (done && !streamClosed) streamClosed = await closeStream(reader, 400);
  }
}

/* ==========================================================================
   4. Theme
   ========================================================================== */

function readStoredTheme() {
  try {
    const stored = localStorage.getItem(THEME_KEY);
    return stored === "light" || stored === "dark" ? stored : null;
  } catch {
    return null; // private mode / storage disabled
  }
}

/** @param {"dark"|"light"} theme */
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  const btn = dom.themeBtn;
  if (!btn) return;
  const goingTo = theme === "dark" ? "light" : "dark";
  btn.setAttribute("aria-label", `Switch to ${goingTo} mode`);
  btn.setAttribute("aria-pressed", String(theme === "light"));
  btn.title = `Switch to ${goingTo} mode`;
}

function initTheme() {
  const stored = readStoredTheme();
  const prefersLight =
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-color-scheme: light)").matches;
  applyTheme(stored ?? (prefersLight ? "light" : "dark"));
}

function toggleTheme() {
  const next = document.documentElement.getAttribute("data-theme") === "light" ? "dark" : "light";
  applyTheme(next);
  try {
    localStorage.setItem(THEME_KEY, next);
  } catch {
    /* non-fatal: the theme just will not persist */
  }
}

/* ==========================================================================
   5. Toasts
   ========================================================================== */

/**
 * Show a transient notification.
 * @param {string} message
 * @param {"info"|"ok"|"warn"|"error"} [kind]
 * @param {number} [duration]
 */
function toast(message, kind = "info", duration = 5000) {
  const node = el("div", "toast");
  node.dataset.kind = kind;
  node.setAttribute("role", kind === "error" ? "alert" : "status");
  node.appendChild(iconEl(kind === "error" ? "alert" : kind === "ok" ? "check" : "alert"));
  node.appendChild(el("span", "toast-text", message));

  const close = el("button", "toast-close");
  close.type = "button";
  close.setAttribute("aria-label", "Dismiss notification");
  close.appendChild(iconEl("close"));
  node.appendChild(close);

  let removed = false;
  const remove = () => {
    if (removed) return;
    removed = true;
    node.classList.add("is-out");
    setTimeout(() => node.remove(), 200);
  };
  close.addEventListener("click", remove);

  dom.toasts.appendChild(node);
  if (duration > 0) setTimeout(remove, duration);
  return remove;
}

/* ==========================================================================
   6. Health and degraded banner
   ========================================================================== */

function setHealthLoading() {
  dom.health.dataset.state = "loading";
  dom.healthModel.textContent = "Connecting…";
  dom.healthMeta.textContent = "Checking models";
}

/**
 * Render the sidebar health chip from GET /api/health.
 * @param {object} health
 */
function renderHealth(health) {
  state.health = health;
  const offline = !health.gemini_enabled;
  const bad = health.status && health.status !== "ok";

  dom.health.dataset.state = bad ? "error" : offline ? "fallback" : "ok";
  dom.healthModel.textContent = health.llm_model || health.embedder || "unknown model";

  const bits = [];
  bits.push(offline ? "Offline fallback" : "Gemini live");
  if (health.embed_model) bits.push(`embed: ${health.embed_model}`);
  dom.healthMeta.textContent = bits.join(" · ");

  const docs = Number(health.documents) || 0;
  const chunks = Number(health.chunks) || 0;
  dom.health.title =
    `${health.llm_model || "model"}\n` +
    `Embedder: ${health.embedder || "n/a"}${health.embed_model ? ` (${health.embed_model})` : ""}\n` +
    `Gemini: ${offline ? "not configured — extractive fallback" : "live"}\n` +
    `${pluralise(docs, "document")} · ${pluralise(chunks, "chunk")}`;

  updateDegradedBanner(health);
}

/**
 * Show or hide the "offline / degraded" banner.
 * @param {object|null} health
 * @param {string} [extra] reason text from a degraded chat response
 */
function updateDegradedBanner(health, extra = "") {
  const dismissed = readSession(BANNER_KEY) === "1";
  const offline = health ? !health.gemini_enabled : false;
  const degraded = health ? health.status === "degraded" : false;
  const show = Boolean(extra) || ((offline || degraded) && !dismissed);

  if (!show) {
    dom.banner.hidden = true;
    return;
  }

  dom.degradedText.textContent =
    extra ||
    (offline
      ? "Gemini is not configured — answers come from the offline extractive fallback and are limited to quoted sentences."
      : "The API reports a degraded state. Some features may fall back to offline behaviour.");
  dom.banner.hidden = false;
}

async function refreshHealth() {
  try {
    const health = await apiJson(`${API}/health`);
    renderHealth(health);
    return health;
  } catch (err) {
    dom.health.dataset.state = "error";
    dom.healthModel.textContent = "API offline";
    dom.healthMeta.textContent = err instanceof ApiError ? err.message : "Unreachable";
    toast("Could not reach the API health endpoint.", "error");
    return null;
  }
}

/* ==========================================================================
   7. Documents
   ========================================================================== */

function renderDocumentList() {
  const list = dom.docList;
  list.replaceChildren();

  dom.docCount.textContent = String(state.documents.length);

  if (!state.documents.length) {
    const empty = el("li", "doc-empty", "No documents yet. Upload a file or load the sample document.");
    list.appendChild(empty);
    return;
  }

  const frag = document.createDocumentFragment();
  for (const doc of state.documents) {
    const item = el("li", "doc-item");
    item.dataset.id = doc.id;

    const iconWrap = el("span", "doc-icon");
    iconWrap.appendChild(iconEl("file"));

    const body = el("div", "doc-body");
    const name = el("span", "doc-name", doc.title || doc.filename || "Untitled");
    name.title = doc.filename || doc.title || "";

    const meta = el("div", "doc-meta");
    const chunkText = `${pluralise(Number(doc.chunk_count) || 0, "chunk")}`;
    const pageText = doc.pages ? `${pluralise(Number(doc.pages), "page")} · ` : "";
    meta.appendChild(document.createTextNode(pageText + chunkText));
    if (doc.status && doc.status !== "ready") {
      meta.appendChild(el("span", "doc-badge", doc.status));
    }
    meta.title = [doc.filename, formatDate(doc.created_at), formatBytes(doc.size_bytes)]
      .filter(Boolean)
      .join(" · ");

    body.append(name, meta);

    const del = el("button", "doc-del");
    del.type = "button";
    del.setAttribute("aria-label", `Delete ${doc.title || doc.filename}`);
    del.title = "Delete document";
    del.appendChild(iconEl("trash"));
    wireDelete(del, doc);

    item.append(iconWrap, body, del);
    frag.appendChild(item);
  }
  list.appendChild(frag);
}

/**
 * Two-step delete: the first click arms the button, the second removes the
 * document. Avoids a native confirm() dialog while staying undo-free but safe.
 * @param {HTMLButtonElement} button
 * @param {object} doc
 */
function wireDelete(button, doc) {
  let armed = false;
  let timer = 0;

  const disarm = () => {
    armed = false;
    clearTimeout(timer);
    button.classList.remove("is-armed");
    button.title = "Delete document";
    button.setAttribute("aria-label", `Delete ${doc.title || doc.filename}`);
  };

  button.addEventListener("click", async (event) => {
    event.stopPropagation();
    if (!armed) {
      armed = true;
      button.classList.add("is-armed");
      button.title = "Click again to delete";
      button.setAttribute("aria-label", `Confirm delete ${doc.title || doc.filename}`);
      timer = setTimeout(disarm, 3000);
      return;
    }

    disarm();
    button.disabled = true;
    try {
      await apiFetch(`${API}/documents/${encodeURIComponent(doc.id)}`, { method: "DELETE" });
      state.documents = state.documents.filter((item) => item.id !== doc.id);
      renderDocumentList();
      refreshEmptyState();
      refreshHealth();
      toast(`Deleted “${doc.title || doc.filename}”.`, "ok", 3500);
    } catch (err) {
      button.disabled = false;
      toast(err instanceof ApiError ? err.message : "Delete failed.", "error");
    }
  });

  button.addEventListener("blur", () => {
    if (armed) disarm();
  });
}

async function refreshDocuments() {
  try {
    const data = await apiJson(`${API}/documents`);
    state.documents = Array.isArray(data.documents) ? data.documents : [];
    renderDocumentList();
    refreshEmptyState();
    updateSendState();
    return state.documents;
  } catch (err) {
    state.documents = [];
    renderDocumentList();
    refreshEmptyState();
    toast(err instanceof ApiError ? err.message : "Could not load documents.", "error");
    return [];
  }
}

/* ---------- upload ------------------------------------------------------ */

function setUploadProgress(ratio, label) {
  dom.uploadProgress.hidden = false;
  const pct = Math.round(clamp(ratio, 0, 1) * 100);
  dom.uploadBarFill.style.width = `${pct}%`;
  dom.uploadLabel.textContent = label ?? `Uploading… ${pct}%`;
}

function clearUploadProgress() {
  dom.uploadProgress.hidden = true;
  dom.uploadBarFill.style.width = "0%";
  dom.dropzone.classList.remove("is-busy");
  state.busyUpload = false;
}

/**
 * Upload one file with real progress reporting. XMLHttpRequest is used because
 * fetch() still cannot report upload progress.
 * @param {File} file
 * @returns {Promise<object>} created document
 */
function uploadFile(file) {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append("file", file, file.name);

    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API}/documents`, true);
    xhr.responseType = "json";
    xhr.timeout = 180_000;

    xhr.upload.addEventListener("progress", (event) => {
      if (event.lengthComputable) {
        setUploadProgress(event.loaded / event.total, `Uploading ${file.name} — ${Math.round((event.loaded / event.total) * 100)}%`);
      }
    });
    xhr.upload.addEventListener("load", () => {
      setUploadProgress(1, "Processing document…");
    });

    xhr.addEventListener("load", () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(xhr.response || {});
      } else {
        const message = messageFromPayload(xhr.response, `Upload failed (${xhr.status}).`);
        reject(new ApiError(message, xhr.status));
      }
    });
    xhr.addEventListener("error", () => reject(new ApiError("Network error while uploading.", 0)));
    xhr.addEventListener("timeout", () => reject(new ApiError("Upload timed out.", 0)));
    xhr.addEventListener("abort", () => reject(new ApiError("Upload cancelled.", 0)));

    xhr.send(form);
  });
}

/**
 * Upload files one at a time so progress stays legible.
 * @param {FileList|File[]} files
 */
async function handleFiles(files) {
  const list = Array.from(files || []).filter(Boolean);
  if (!list.length || state.busyUpload) return;

  state.busyUpload = true;
  dom.dropzone.classList.add("is-busy");
  const added = [];

  try {
    for (let i = 0; i < list.length; i += 1) {
      const file = list[i];
      const prefix = list.length > 1 ? `(${i + 1}/${list.length}) ` : "";
      setUploadProgress(0, `${prefix}Uploading ${file.name}…`);
      const doc = await uploadFile(file);
      if (doc && doc.id) added.push(doc);
      setUploadProgress(1, `${prefix}${file.name} ingested`);
    }
  } catch (err) {
    toast(err instanceof ApiError ? err.message : "Upload failed.", "error");
  } finally {
    clearUploadProgress();
    await refreshDocuments();
    refreshHealth();
    if (added.length) {
      toast(`${pluralise(added.length, "document")} added.`, "ok", 3500);
      closeDrawer();
    }
  }
}

function initDropzone() {
  const zone = dom.dropzone;
  const input = dom.fileInput;

  zone.addEventListener("click", () => {
    if (!state.busyUpload) input.click();
  });
  zone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      if (!state.busyUpload) input.click();
    }
  });

  input.addEventListener("change", () => {
    if (input.files && input.files.length) handleFiles(input.files);
    input.value = "";
  });

  let depth = 0;
  zone.addEventListener("dragenter", (event) => {
    event.preventDefault();
    depth += 1;
    zone.classList.add("is-dragging");
  });
  zone.addEventListener("dragover", (event) => {
    event.preventDefault();
    if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
  });
  zone.addEventListener("dragleave", () => {
    depth = Math.max(0, depth - 1);
    if (depth === 0) zone.classList.remove("is-dragging");
  });
  zone.addEventListener("drop", (event) => {
    event.preventDefault();
    depth = 0;
    zone.classList.remove("is-dragging");
    const files = event.dataTransfer && event.dataTransfer.files;
    if (files && files.length) handleFiles(files);
  });

  // Dropping anywhere in the window should not navigate away from the app.
  window.addEventListener("dragover", (event) => event.preventDefault());
  window.addEventListener("drop", (event) => event.preventDefault());
}

/* ==========================================================================
   8. Conversations
   ========================================================================== */

/** Fetch the conversation list that backs the sidebar. */
async function refreshConversations() {
  try {
    const data = await apiJson(`${API}/conversations`);
    state.conversations = Array.isArray(data.conversations) ? data.conversations : [];
  } catch {
    state.conversations = []; // history is a convenience, never block the UI on it
  }
  renderConversations();
}

/** Compact sidebar list: one row per conversation, title + message count. */
function renderConversations() {
  const list = dom.chatList;
  list.replaceChildren();
  dom.chatCount.textContent = String(state.conversations.length);

  if (!state.conversations.length) {
    list.appendChild(el("li", "chat-empty", "No saved chats yet."));
    return;
  }

  const frag = document.createDocumentFragment();
  for (const conversation of state.conversations) {
    const title = conversation.title || "Untitled chat";
    const count = Number(conversation.message_count) || 0;

    const button = el("button", "chat-item");
    button.type = "button";
    button.title = title;
    button.setAttribute("aria-label", `${title}, ${pluralise(count, "message")}`);
    if (conversation.id === state.conversationId) button.setAttribute("aria-current", "true");
    button.append(el("span", "chat-item-title", title), el("span", "chat-item-count", String(count)));
    button.addEventListener("click", () => loadConversation(conversation.id));

    const item = el("li");
    item.appendChild(button);
    frag.appendChild(item);
  }
  list.appendChild(frag);
}

/**
 * Reopen a stored conversation: replay its messages and citations.
 * @param {string} conversationId
 */
async function loadConversation(conversationId) {
  if (state.streaming) stopStreaming();

  let conversation;
  try {
    conversation = await apiJson(`${API}/conversations/${encodeURIComponent(conversationId)}`);
  } catch (err) {
    toast(err instanceof ApiError ? err.message : "Could not open that chat.", "error");
    refreshConversations();
    return;
  }

  state.conversationId = conversation.id || conversationId;
  clearMessages();

  const messages = Array.isArray(conversation.messages) ? conversation.messages : [];
  for (const message of messages) {
    if (message.role === "user") appendUserMessage(message.content || "");
    else if (message.role === "assistant") appendStoredAnswer(message);
  }

  dom.chatTitle.textContent = conversation.title || "Chat";
  dom.chatSub.textContent = pluralise(messages.length, "message");
  refreshEmptyState();
  renderConversations();
  closeDrawer();
  scrollToBottom(true);
  dom.input.focus();
}

/**
 * Render one assistant message read back from storage.
 * @param {object} message stored message with `content` and `citations`
 */
function appendStoredAnswer(message) {
  const citations = Array.isArray(message.citations) ? message.citations : [];
  const shell = createAssistantShell();
  threadEl().appendChild(shell.root);
  shell.setAnswer(message.content || "");
  shell.setCitations(citations);
  shell.finish({ citations, message_id: message.id });
}

/* ==========================================================================
   9. Samples
   ========================================================================== */

async function refreshSamples() {
  try {
    const data = await apiJson(`${API}/samples`);
    state.samples = Array.isArray(data.samples) ? data.samples : [];
  } catch {
    state.samples = [];
  }

  const pending = state.samples.find((sample) => sample.name === DEMO_SAMPLE) || state.samples[0] || null;
  state.sampleName = pending ? pending.name : null;

  dom.sampleBtnLabel.textContent =
    pending && pending.ingested ? "Reload sample document" : "Load sample document";
  dom.sampleBtn.hidden = state.samples.length === 0;
  refreshEmptyState();
}

async function loadSample() {
  if (!state.sampleName) {
    toast("No sample documents are available on this server.", "warn");
    return;
  }
  dom.sampleBtn.disabled = true;
  const restore = toast("Loading sample document…", "info", 0);
  try {
    await postJson(`${API}/documents/sample`, { name: state.sampleName });
    await refreshDocuments();
    await refreshSamples();
    refreshHealth();
    restore();
    toast("Sample document ready — ask a question about it.", "ok", 4000);
    closeDrawer();
    dom.input.focus();
  } catch (err) {
    restore();
    toast(err instanceof ApiError ? err.message : "Could not load the sample.", "error");
  } finally {
    dom.sampleBtn.disabled = false;
  }
}

/* ==========================================================================
   10. Message rendering
   ========================================================================== */

/**
 * Build the inner markup for an answer: paragraphs, line breaks and inline
 * [n] citation chips.
 *
 * The text is turned into DOM text nodes (never innerHTML), and only the
 * `\[(\d{1,3})\]` pattern is converted into a chip — so no model output can
 * ever inject markup.
 *
 * @param {string} text answer text
 * @param {Array<{index:number}>} citations
 * @returns {DocumentFragment}
 */
function indexCitations(citations) {
  const byIndex = new Map();
  for (const citation of citations || []) {
    if (citation && Number.isFinite(Number(citation.index))) {
      byIndex.set(Number(citation.index), citation);
    }
  }
  return byIndex;
}

function buildAnswerBody(text, citations) {
  const frag = document.createDocumentFragment();
  const byIndex = indexCitations(citations);

  const paragraphs = String(text ?? "").split(/\n{2,}/);
  for (const raw of paragraphs) {
    const paragraph = document.createElement("p");
    const lines = raw.split("\n");
    lines.forEach((line, lineIndex) => {
      if (lineIndex > 0) paragraph.appendChild(document.createElement("br"));
      appendInline(paragraph, line, byIndex);
    });
    frag.appendChild(paragraph);
  }
  return frag;
}

/**
 * Append one line of text to a parent, splitting out [n] markers.
 * @param {HTMLElement} parent
 * @param {string} line
 * @param {Map<number, object>} byIndex
 * @param {Node|null} [before] insert before this node (keeps the caret last)
 */
function appendInline(parent, line, byIndex, before = null) {
  // The backend deliberately keeps grouped markers ("[1, 2]"), so each index in
  // a group becomes its own chip; a single-index pattern left them as dead text.
  const pattern = /\[\s*(-?\d+(?:\s*,\s*-?\d+)*)\s*\]/g;
  const add = (node) => (before ? parent.insertBefore(node, before) : parent.appendChild(node));
  let cursor = 0;
  let match;
  while ((match = pattern.exec(line)) !== null) {
    if (match.index > cursor) {
      add(document.createTextNode(line.slice(cursor, match.index)));
    }
    for (const part of match[1].split(",")) {
      const index = Number(part.trim());
      add(buildCitationChip(index, byIndex.get(index)));
    }
    cursor = match.index + match[0].length;
  }
  if (cursor < line.length) {
    add(document.createTextNode(line.slice(cursor)));
  }
}

/**
 * A clickable superscript chip for citation `index`.
 * @param {number} index
 * @param {object|undefined} citation
 * @returns {HTMLButtonElement}
 */
function buildCitationChip(index, citation) {
  const chip = el("button", "cite", String(index));
  chip.type = "button";
  chip.dataset.citeIndex = String(index);
  if (!citation) {
    // The answer cites an index the retrieval step never returned. Say so on the
    // chip itself: clicking it cannot reveal anything, so silence reads as broken.
    chip.classList.add("cite--orphan");
    chip.dataset.citeOrphan = "1";
    const orphan = `Source ${index} was not retrieved for this answer`;
    chip.setAttribute("aria-label", `${orphan}. No source to show.`);
    chip.title = orphan; // a property, not markup — no escaping needed
    return chip;
  }
  const label = `Source ${index}: ${citation.document_title || "document"}${
    citation.page ? `, page ${citation.page}` : ""
  }`;
  chip.setAttribute("aria-label", `${label}. Jump to source.`);
  chip.title = label; // a property, not markup — no escaping needed
  return chip;
}

/**
 * Map a cosine similarity onto a bar width.
 *
 * `score` is the raw dense cosine, and relevant passages cluster around
 * 0.3-0.8 rather than spanning 0-1, so the bar is scaled over that band: a
 * mid-range cosine fills the bar half way instead of looking like a failure.
 * @param {number} score 0..1
 * @returns {number} 0..100
 */
function relevanceBar(score) {
  return Math.round(clamp((score - 0.25) / 0.6, 0, 1) * 100);
}

/**
 * The collapsible "Sources" panel for one answer.
 * @param {Array<object>} citations
 * @param {string} idPrefix
 * @returns {HTMLElement}
 */
function buildSourcesPanel(citations, idPrefix) {
  const details = el("details", "sources");
  details.open = false;

  const summary = el("summary");
  summary.appendChild(iconEl("chevron"));
  summary.appendChild(el("span", "", citations.length === 1 ? "Source" : "Sources"));
  const count = el("span", "sources-count", String(citations.length));
  summary.appendChild(count);
  details.appendChild(summary);

  const list = el("div", "source-list");
  citations.forEach((citation) => list.appendChild(buildSourceCard(citation, idPrefix)));
  details.appendChild(list);
  return details;
}

/**
 * One source card: title, location, relevance bar, snippet.
 * @param {object} citation
 * @param {string} idPrefix
 * @returns {HTMLElement}
 */
function buildSourceCard(citation, idPrefix) {
  const card = el("article", "source-card");
  card.dataset.citeIndex = String(citation.index);
  card.id = `${idPrefix}-src-${citation.index}`;
  card.setAttribute("aria-label", `Source ${citation.index}`);

  const index = el("span", "source-index", String(citation.index));
  const main = el("div", "source-main");

  const head = el("div", "source-head");
  head.appendChild(el("span", "source-title", citation.document_title || "Document"));
  const locBits = [];
  if (citation.page) locBits.push(`Page ${citation.page}`);
  if (citation.heading) locBits.push(citation.heading);
  if (locBits.length) head.appendChild(el("span", "source-loc", locBits.join(" · ")));
  main.appendChild(head);

  const score = clamp(Number(citation.score) || 0, 0, 1);
  const scoreRow = el("div", "score");
  scoreRow.appendChild(el("span", "", "relevance"));
  const track = el("span", "score-track");
  const fill = el("span", "score-fill");
  fill.style.width = `${relevanceBar(score)}%`;
  track.appendChild(fill);
  scoreRow.appendChild(track);
  // A raw cosine, not a percentage: cosine similarity for a genuinely relevant
  // passage usually lands between 0.3 and 0.8, so 0.45 must not read as a fail.
  const value = el("span", "", score.toFixed(2));
  value.title = `cosine similarity ${score.toFixed(4)}`;
  scoreRow.appendChild(value);
  main.appendChild(scoreRow);

  const snippetText = String(citation.snippet || "").trim();
  const snippet = el("p", "source-snippet", snippetText || "No preview available.");
  main.appendChild(snippet);

  if (snippetText.length > 220) {
    const more = el("button", "source-more", "Show more");
    more.type = "button";
    more.addEventListener("click", () => {
      const open = card.classList.toggle("is-open");
      more.textContent = open ? "Show less" : "Show more";
    });
    main.appendChild(more);
  }

  card.append(index, main);
  return card;
}

/**
 * Scroll to a source card, expand its panel and flash it.
 * @param {HTMLElement} messageRoot
 * @param {number} index
 */
function revealSource(messageRoot, index) {
  const card = messageRoot.querySelector(`.source-card[data-cite-index="${index}"]`);
  if (!card) {
    // Nothing to reveal: do not open an empty panel, tell the reader instead.
    toast(`Source ${index} was not retrieved for this answer.`, "warn", 3200);
    return;
  }

  const panel = messageRoot.querySelector(".sources");
  if (panel) panel.open = true;

  card.scrollIntoView({ behavior: REDUCED_MOTION ? "auto" : "smooth", block: "center" });
  card.classList.add("is-target");
  card.setAttribute("tabindex", "-1");
  card.focus({ preventScroll: true });
  clearTimeout(card._flash);
  card._flash = setTimeout(() => card.classList.remove("is-target"), 2200);
}

/**
 * Create the assistant message shell and return its handle.
 * @returns {object} handle with setThinking/setCitations/appendToken/finish/fail/cancel
 */
function createAssistantShell() {
  const idPrefix = `m${(state.messageCount += 1)}`;
  const root = el("article", "msg msg-assistant");
  root.dataset.msgId = idPrefix;

  const who = el("div", "who");
  const mark = el("span", "who-mark");
  mark.appendChild(iconEl("robot"));
  who.append(mark, document.createTextNode("Assistant"));

  const statusHost = el("div");
  const body = el("div", "answer");
  body.setAttribute("aria-busy", "true");
  const sourcesHost = el("div");
  const actions = el("div", "msg-actions");

  root.append(who, statusHost, body, sourcesHost, actions);

  let text = "";
  let citations = [];
  let byIndex = new Map();
  let thinking = true;
  let streaming = true;
  let rafId = 0;
  let messageId = null;

  // Incremental painting state. A streaming answer used to be re-rendered from
  // scratch on every frame (replaceChildren of the whole subtree), which made
  // `#messages` — role="log" aria-live="polite" — announce the entire answer
  // again for each token. Text is now appended to the paragraph being written
  // and the subtree is rebuilt only when the answer is replaced outright.
  let painted = 0; // characters of `text` already in the DOM
  let openP = null; // paragraph the stream is currently writing into
  let pendingBreak = false; // a blank line was consumed; next text is a new <p>
  let caretNode = null; // the blinking caret, always the last child of openP
  let fullPaint = true; // the body must be rebuilt from scratch
  let thinkingPainted = false;

  function caretEl() {
    const node = el("span", "caret");
    node.setAttribute("aria-hidden", "true");
    return node;
  }

  function startParagraph() {
    openP = document.createElement("p");
    body.appendChild(openP);
    pendingBreak = false;
  }

  /** Insert a node into the open paragraph, before the caret when it is there. */
  function place(node) {
    if (caretNode && caretNode.parentNode === openP) openP.insertBefore(node, caretNode);
    else openP.appendChild(node);
  }

  /** Append a chunk of raw answer text, honouring newlines and blank lines. */
  function commit(chunk) {
    const lines = chunk.split("\n");
    lines.forEach((line, i) => {
      if (i > 0) {
        if (line === "") {
          pendingBreak = true;
          return;
        }
        if (pendingBreak) startParagraph();
        else if (openP) place(document.createElement("br"));
        pendingBreak = false;
      }
      if (!line) return;
      if (!openP) startParagraph();
      appendInline(openP, line, byIndex, caretNode && caretNode.parentNode === openP ? caretNode : null);
    });
  }

  /**
   * How much of `text` is safe to commit: never split a "[1, 2]" marker or a
   * "\n\n" paragraph break across two frames.
   * @param {string} value
   * @returns {number}
   */
  function safeBoundary(value) {
    let end = value.length;
    const open = value.lastIndexOf("[");
    if (open !== -1 && value.indexOf("]", open) === -1) end = open;
    while (end > 0 && value[end - 1] === "\n") end -= 1;
    return end;
  }

  function ensureCaret() {
    if (!streaming) return;
    if (!openP) startParagraph();
    if (!caretNode) caretNode = caretEl();
    if (caretNode.parentNode !== openP) openP.appendChild(caretNode);
  }

  function paint() {
    rafId = 0;
    if (thinking) {
      if (!thinkingPainted) {
        const dots = el("span", "thinking");
        dots.appendChild(el("span"));
        dots.appendChild(el("span"));
        dots.appendChild(el("span"));
        const label = el("span", "sr-only", "Searching the documents…");
        body.replaceChildren(dots, label);
        thinkingPainted = true;
      }
      return;
    }
    if (fullPaint) {
      // While streaming, render only up to the safe boundary: a full paint that
      // lands mid-marker ("[1, 2" ) would freeze a literal marker into a text node
      // that later appends can never turn back into chips.
      const head = streaming ? text.slice(0, safeBoundary(text)) : text;
      body.replaceChildren(buildAnswerBody(head, citations));
      painted = head.length;
      openP = body.lastElementChild;
      pendingBreak = false;
      caretNode = null;
      fullPaint = false;
    } else {
      const limit = safeBoundary(text);
      if (limit > painted) {
        commit(text.slice(painted, limit));
        painted = limit;
      }
    }
    ensureCaret();
    if (state.pinned) scrollToBottom();
  }

  function schedule() {
    if (rafId) return;
    rafId = requestAnimationFrame(paint);
  }

  function renderActions() {
    actions.replaceChildren();

    const copy = el("button", "action-btn");
    copy.type = "button";
    copy.setAttribute("aria-label", "Copy answer");
    copy.title = "Copy answer";
    copy.append(iconEl("copy"), el("span", "", "Copy"));
    copy.addEventListener("click", async () => {
      const ok = await copyText(text);
      copy.replaceChildren(iconEl(ok ? "check" : "copy"), el("span", "", ok ? "Copied" : "Copy failed"));
      copy.classList.toggle("is-on", ok);
      setTimeout(() => {
        copy.replaceChildren(iconEl("copy"), el("span", "", "Copy"));
        copy.classList.remove("is-on");
      }, 1800);
    });
    actions.appendChild(copy);

    const up = el("button", "action-btn");
    up.type = "button";
    up.setAttribute("aria-label", "Good answer");
    up.title = "Good answer";
    up.append(iconEl("thumb-up"), el("span", "", "Helpful"));

    const down = el("button", "action-btn is-down");
    down.type = "button";
    down.setAttribute("aria-label", "Bad answer");
    down.title = "Bad answer";
    down.append(iconEl("thumb-down"), el("span", "", "Not helpful"));

    const pair = [up, down];
    const send = async (rating, chosen) => {
      if (!messageId) return;
      pair.forEach((btn) => {
        btn.disabled = true;
      });
      chosen.classList.add("is-on");
      try {
        await postJson(`${API}/feedback`, { message_id: messageId, rating, comment: null });
        toast("Thanks — feedback recorded.", "ok", 2600);
      } catch (err) {
        chosen.classList.remove("is-on");
        pair.forEach((btn) => {
          btn.disabled = false;
        });
        toast(err instanceof ApiError ? err.message : "Could not send feedback.", "error");
      }
    };
    up.addEventListener("click", () => send("up", up));
    down.addEventListener("click", () => send("down", down));

    actions.append(up, down);
    if (!messageId) pair.forEach((btn) => (btn.disabled = true));

    const meta = el("span", "msg-meta");
    actions.appendChild(meta);
    return meta;
  }

  const handle = {
    root,
    idPrefix,

    setThinking() {
      thinking = true;
      schedule();
    },

    setCitations(list) {
      citations = Array.isArray(list) ? list : [];
      byIndex = indexCitations(citations);
      // Chips already on screen pick up the real titles from the new frame.
      fullPaint = true;
      schedule();
    },

    appendToken(chunk) {
      if (!chunk) return;
      thinking = false;
      text += chunk;
      schedule();
    },

    /** Replace the whole answer (used by the non-streaming fallback). */
    setAnswer(value) {
      thinking = false;
      text = String(value ?? "");
      fullPaint = true; // the text was replaced, not appended
      schedule();
    },

    /**
     * Finish the message from a final payload.
     * @param {object} payload done-event or ChatResponse
     */
    finish(payload = {}) {
      thinking = false;
      streaming = false;
      if (rafId) cancelAnimationFrame(rafId);
      rafId = 0;
      fullPaint = true; // one clean render of the final answer
      paint();
      body.setAttribute("aria-busy", "false");

      if (typeof payload.message_id === "string") messageId = payload.message_id;
      if (payload.conversation_id) state.conversationId = payload.conversation_id;
      if (Array.isArray(payload.citations)) citations = payload.citations;

      const refused = Boolean(payload.refused) || REFUSAL_RE.test(text.trim());
      if (refused) {
        body.classList.add("is-refused");
        const badge = el("div", "answer-status");
        badge.append(iconEl("alert"), el("span", "", "Not found in the document"));
        statusHost.replaceChildren(badge);
      }

      sourcesHost.replaceChildren();
      // A refusal used no passage, so listing the retrieved ones under "Sources"
      // would claim grounding the answer explicitly does not have.
      const shownCitations = refused ? [] : citations;
      if (shownCitations.length) {
        sourcesHost.appendChild(buildSourcesPanel(shownCitations, idPrefix));
      }

      const meta = renderActions();
      const parts = [];
      if (shownCitations.length) parts.push(pluralise(shownCitations.length, "source"));
      if (payload.grounded === false) parts.push("not grounded");
      const latency = Number(payload.latency_ms);
      if (Number.isFinite(latency) && latency > 0) {
        parts.push(latency < 1000 ? `${Math.round(latency)} ms` : `${(latency / 1000).toFixed(1)}s`);
      }
      meta.textContent = parts.join(" · ");

      if (payload.degraded) {
        updateDegradedBanner(state.health, "This answer came from the offline extractive fallback, so it quotes source sentences instead of composing a reply.");
      }
      if (state.pinned) scrollToBottom();
    },

    /**
     * Render an error inside the message, with a retry action.
     * @param {string} message
     * @param {() => void} [onRetry]
     */
    fail(message, onRetry) {
      thinking = false;
      streaming = false;
      if (rafId) cancelAnimationFrame(rafId);
      rafId = 0;
      body.setAttribute("aria-busy", "false");
      body.replaceChildren();

      const badge = el("div", "answer-status");
      badge.append(iconEl("alert"), el("span", "", "Answer failed"));
      statusHost.replaceChildren(badge);
      body.appendChild(el("p", "", message));
      body.classList.add("is-refused");

      const meta = renderActions();
      meta.textContent = "";
      if (onRetry) {
        const retry = el("button", "action-btn is-on", "Retry");
        retry.type = "button";
        retry.addEventListener("click", () => {
          root.remove();
          onRetry();
        });
        actions.appendChild(retry);
      }
    },

    /** Stop the message quietly (a new question superseded it). */
    cancel() {
      thinking = false;
      streaming = false;
      if (rafId) cancelAnimationFrame(rafId);
      rafId = 0;
      body.setAttribute("aria-busy", "false");
      if (!text) {
        root.remove();
        return;
      }
      fullPaint = true; // commit the last partial line before freezing the message
      paint();
      const meta = renderActions();
      meta.textContent = "stopped";
    },
  };

  schedule();
  return handle;
}

/**
 * Clipboard write with a fallback for insecure contexts.
 * @param {string} value
 * @returns {Promise<boolean>}
 */
async function copyText(value) {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(value);
      return true;
    }
  } catch {
    /* fall through to the legacy path */
  }
  try {
    const area = document.createElement("textarea");
    area.value = value;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand("copy");
    area.remove();
    return ok;
  } catch {
    return false;
  }
}

/* ---------- empty state ------------------------------------------------- */

function threadEl() {
  return dom.messages.querySelector(".thread");
}

function clearMessages() {
  const thread = threadEl();
  if (thread) thread.replaceChildren();
  state.messageCount = 0;
}

/**
 * Draw the empty state: a big CTA when there are no documents, suggestion
 * chips when there are.
 */
function refreshEmptyState() {
  const thread = threadEl();
  if (!thread) return;
  const existing = thread.querySelector(".empty");
  const hasMessages = thread.querySelector(".msg");
  if (hasMessages) {
    if (existing) existing.remove();
    return;
  }
  if (existing) existing.remove();

  const wrap = el("div", "empty");
  const art = el("div", "empty-art");
  art.appendChild(iconEl(state.documents.length ? "db" : "file"));

  const title = el("h2", "", state.documents.length ? "Ask your documents anything" : "No documents yet");
  const copy = el(
    "p",
    "",
    state.documents.length
      ? "Every answer is grounded in your uploaded sources and cites the passage it came from. Click a [n] chip to jump to that source."
      : "Load the bundled sample document to try the app instantly, or upload a PDF, DOCX, TXT, Markdown or HTML file. Answers stay grounded in what you upload.",
  );

  wrap.append(art, title, copy);

  const actions = el("div", "empty-actions");
  if (state.documents.length) {
    const first = state.documents[0];
    const suggest = el("button", "suggest", `Summarise “${first.title || first.filename}”`);
    suggest.type = "button";
    suggest.addEventListener("click", () => {
      dom.input.value = `Summarise ${first.title || first.filename}.`;
      autoGrowInput();
      updateSendState();
      dom.input.focus();
    });
    const second = el("button", "suggest", "What are the key points?");
    second.type = "button";
    second.addEventListener("click", () => {
      dom.input.value = "What are the key points?";
      autoGrowInput();
      updateSendState();
      dom.input.focus();
    });
    const chips = el("div", "empty-chips");
    chips.append(suggest, second);
    wrap.appendChild(chips);
  } else {
    const sample = el("button", "btn btn-primary", "Load sample document");
    sample.type = "button";
    sample.prepend(iconEl("sparkles"));
    sample.addEventListener("click", loadSample);

    const upload = el("button", "btn btn-ghost", "Upload a file");
    upload.type = "button";
    upload.prepend(iconEl("upload"));
    upload.addEventListener("click", () => dom.fileInput.click());

    actions.append(sample, upload);
    wrap.appendChild(actions);
  }

  thread.appendChild(wrap);
  updateSendState();
}

/* ==========================================================================
   11. Chat
   ========================================================================== */

function scrollToBottom(force = false) {
  if (!force && !state.pinned) return;
  dom.messages.scrollTop = dom.messages.scrollHeight;
  state.pinned = true;
  dom.jumpBtn.hidden = true;
}

function updatePinned() {
  const gap = dom.messages.scrollHeight - dom.messages.scrollTop - dom.messages.clientHeight;
  state.pinned = gap < MAX_PINNED_DISTANCE_PX;
  dom.jumpBtn.hidden = state.pinned;
}

/**
 * Append the user's message bubble.
 * @param {string} question
 */
function appendUserMessage(question) {
  const wrap = el("article", "msg msg-user");
  const bubble = el("div", "bubble");
  bubble.textContent = question;
  wrap.appendChild(bubble);
  threadEl().appendChild(wrap);

  if (dom.chatTitle.textContent === "New chat") {
    dom.chatTitle.textContent = question.length > 48 ? `${question.slice(0, 48)}…` : question;
    dom.chatSub.textContent = "Grounded in your documents";
  }
}

/**
 * Run a question through the API: stream first, fall back to plain POST.
 * @param {string} question
 */
async function runAnswer(question) {
  if (state.activeRequest) {
    state.activeRequest.cancelled = true;
    state.activeRequest.controller.abort();
    state.activeRequest.finish();
  }

  const thread = threadEl();
  const empty = thread.querySelector(".empty");
  if (empty) empty.remove();

  const shell = createAssistantShell();
  thread.appendChild(shell.root);
  shell.setThinking();
  scrollToBottom(true);

  const request = createRequest(CHAT_TIMEOUT_MS);
  state.activeRequest = request;
  state.streaming = true;
  updateSendState();
  setComposerBusy(true);
  setLiveRegion(true);

  const payload = { question, conversation_id: state.conversationId };
  let citations = [];
  let donePayload = null;
  let streamError = null;
  let sawToken = false;

  try {
    await streamChat(
      payload,
      {
        onCitations(list) {
          citations = list;
          shell.setCitations(list);
        },
        onToken(chunk) {
          sawToken = true;
          shell.appendToken(chunk);
        },
        onDone(event) {
          donePayload = event;
        },
        onError(event) {
          streamError = new ApiError(messageFromPayload(event, "The server reported an error."), 0);
        },
      },
      request,
    );
  } catch (err) {
    if (!request.cancelled) streamError = err;
  } finally {
    request.finish();
  }

  // Superseded by a newer question (or stopped with Esc): leave whatever was
  // rendered, but still run the turn epilogue — the server may already have
  // stored this turn, so "Recent chats" must not stay stale.
  if (request.cancelled) {
    shell.cancel();
    if (state.activeRequest === request) finishTurn();
    return;
  }

  // Text already reached the screen: the server persisted this turn, so
  // re-POSTing the same question would store a duplicate. Finish from what
  // arrived instead, and offer an explicit retry.
  // The `done` frame is authoritative: a backend (or proxy) that streams no
  // tokens still answered, so finishing from it beats re-POSTing /api/chat and
  // creating a second conversation.
  const doneHasAnswer = Boolean(donePayload && typeof donePayload.answer === "string");
  if (sawToken || doneHasAnswer) {
    finishStreamed(shell, donePayload, citations, streamError, question);
    finishTurn();
    return;
  }

  // Timeout: no point retrying with the same budget.
  if (request.timedOut) {
    shell.fail(`No answer within ${Math.round(CHAT_TIMEOUT_MS / 1000)}s. The model may be busy — try again.`, () =>
      runAnswer(question),
    );
    toast("The answer timed out.", "error");
    finishTurn();
    return;
  }

  // Nothing streamed at all: only now is the non-streaming endpoint safe.
  try {
    toast("Streaming unavailable — retrying without it.", "warn", 4000);
    const data = await postJson(`${API}/chat`, payload, {
      timeout: CHAT_TIMEOUT_MS,
      signal: request.signal,
    });
    if (request.cancelled) {
      shell.cancel();
      return;
    }
    shell.setAnswer(data.answer);
    shell.setCitations(Array.isArray(data.citations) ? data.citations : []);
    shell.finish(data);
  } catch (err) {
    const message =
      err instanceof ApiError ? err.message : "Something went wrong while answering. Please try again.";
    shell.fail(message, () => runAnswer(question));
    toast(message, "error");
  } finally {
    finishTurn();
  }
}

/**
 * Finish a message from a stream that produced text.
 *
 * The `done` frame carries the authoritative answer, so a guardrail override
 * (a refusal) or a stripped citation becomes visible instead of leaving the
 * raw streamed text on screen. Older backends omit `answer`; the streamed text
 * then stands.
 *
 * @param {object} shell assistant message handle
 * @param {object|null} donePayload the `done` frame, if it arrived
 * @param {Array<object>} citations citations frame payload
 * @param {Error|null} streamError error frame or transport failure, if any
 * @param {string} question the question, for the retry action
 */
function finishStreamed(shell, donePayload, citations, streamError, question) {
  // `answer` only exists on newer backends; without it the streamed text stands.
  const final = donePayload && typeof donePayload.answer === "string" ? donePayload : null;
  if (final) shell.setAnswer(final.answer);
  shell.finish(donePayload || { citations });

  // No `done` frame at all: the turn may be truncated, so say so and offer a retry.
  if (!donePayload) {
    toast(
      streamError
        ? `The stream ended early: ${streamError.message}`
        : "The stream ended before the final frame — the text above may be incomplete.",
      "warn",
      5000,
    );
    addRetryAction(shell.root, question);
  }
}

/**
 * Append a Retry button to a finished message.
 * @param {HTMLElement} root message element
 * @param {string} question
 */
function addRetryAction(root, question) {
  const actions = root.querySelector(".msg-actions");
  if (!actions) return;
  const retry = el("button", "action-btn is-on", "Retry");
  retry.type = "button";
  retry.addEventListener("click", () => {
    root.remove();
    runAnswer(question);
  });
  actions.appendChild(retry);
}

function finishTurn() {
  state.activeRequest = null;
  state.streaming = false;
  updateSendState();
  setComposerBusy(false);
  setLiveRegion(false);
  refreshConversations(); // the new turn (and its title) belongs in the sidebar
}

/**
 * Silence the log region while tokens arrive.
 *
 * `#messages` is role="log" aria-live="polite", so every appended token was
 * announced as a new addition. The stream is silent instead and the finished
 * answer is announced once, when the region is switched back on.
 * @param {boolean} busy
 */
function setLiveRegion(busy) {
  dom.messages.setAttribute("aria-live", busy ? "off" : "polite");
}

/**
 * Validate and send whatever is in the composer.
 * @param {string} [rawText] override text (used by retry)
 */
function sendQuestion(rawText) {
  const question = String(rawText ?? dom.input.value).trim();
  if (!question) return;
  if (state.streaming) {
    // Enter used to do nothing at all here; say why instead of swallowing it.
    toast("Still answering — press Esc to stop first.", "info", 2800);
    return;
  }

  if (question.length > MAX_QUESTION_CHARS) {
    toast(`Questions are limited to ${MAX_QUESTION_CHARS} characters.`, "warn");
    return;
  }

  dom.input.value = "";
  autoGrowInput();
  updateSendState();
  appendUserMessage(question);
  closeDrawer();
  runAnswer(question);
}

/* ==========================================================================
   12. Composer, keyboard and scrolling
   ========================================================================== */

function autoGrowInput() {
  const input = dom.input;
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 176)}px`;
}

function updateSendState() {
  const value = dom.input.value.trim();
  const tooLong = value.length > MAX_QUESTION_CHARS;
  dom.sendBtn.disabled = state.streaming || !value || tooLong;
  dom.charCount.textContent = value.length > 200 ? `${value.length}/${MAX_QUESTION_CHARS}` : "";
  dom.charCount.classList.toggle("is-warn", value.length > MAX_QUESTION_CHARS * 0.9);
}

function setComposerBusy(busy) {
  dom.sendBtn.classList.toggle("is-busy", busy);
  dom.sendBtn.setAttribute("aria-label", busy ? "Waiting for the answer" : "Send question");
  dom.composerStatus.textContent = busy
    ? "Answering… press Esc to stop"
    : "Enter to send · Shift+Enter for newline";
}

function stopStreaming() {
  const request = state.activeRequest;
  if (!request) return;
  request.cancelled = true;
  request.controller.abort();
}

function initComposer() {
  const input = dom.input;

  input.addEventListener("input", () => {
    autoGrowInput();
    updateSendState();
  });

  input.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" || event.shiftKey) return;
    if (event.isComposing) return; // IME candidate selection
    event.preventDefault();
    sendQuestion();
  });

  dom.composer.addEventListener("submit", (event) => {
    event.preventDefault();
    sendQuestion();
  });

  dom.messages.addEventListener("scroll", updatePinned, { passive: true });
  dom.jumpBtn.addEventListener("click", () => scrollToBottom(true));

  // Delegated citation clicks.
  dom.messages.addEventListener("click", (event) => {
    const chip = event.target instanceof Element ? event.target.closest(".cite") : null;
    if (!chip) return;
    const messageRoot = chip.closest(".msg");
    const index = Number(chip.dataset.citeIndex);
    if (!messageRoot || !Number.isFinite(index)) return;
    revealSource(messageRoot, index);
  });

  window.addEventListener("resize", () => {
    if (state.pinned) scrollToBottom(true);
  });
}

/* ==========================================================================
   13. Sidebar drawer (small screens)
   ========================================================================== */

/** True when the sidebar is an overlay drawer rather than a permanent column. */
function drawerIsModal() {
  return window.matchMedia("(max-width: 900px)").matches;
}

/**
 * Keep the drawer's exposure in sync with its state.
 *
 * Closed at <=900px the sidebar is only translated off-screen, so without this
 * its twelve controls stayed in the tab order and the accessibility tree; open
 * it is a modal dialog and the page behind it must not be reachable.
 */
function syncDrawerA11y() {
  const modal = drawerIsModal();
  const open = dom.app.classList.contains("drawer-open");
  dom.sidebar.inert = modal && !open;
  dom.main.inert = modal && open;
  if (modal && open) {
    dom.sidebar.setAttribute("role", "dialog");
    dom.sidebar.setAttribute("aria-modal", "true");
  } else {
    dom.sidebar.removeAttribute("role");
    dom.sidebar.removeAttribute("aria-modal");
  }
}

/** Focusable, visible descendants of the open drawer. */
function drawerFocusables() {
  const selector =
    'button:not([disabled]), a[href], input:not([disabled]):not([type="hidden"]), select, textarea, [tabindex]:not([tabindex="-1"])';
  return Array.from(dom.sidebar.querySelectorAll(selector)).filter(
    (node) => node.getClientRects().length > 0,
  );
}

function openDrawer() {
  dom.app.classList.add("drawer-open");
  dom.backdrop.hidden = false;
  dom.menuBtn.setAttribute("aria-expanded", "true");
  syncDrawerA11y();
  dom.sidebarClose.focus({ preventScroll: true });
}

function closeDrawer() {
  if (!dom.app.classList.contains("drawer-open")) return;
  const hadFocusInside = dom.sidebar.contains(document.activeElement);
  dom.app.classList.remove("drawer-open");
  dom.backdrop.hidden = true;
  dom.menuBtn.setAttribute("aria-expanded", "false");
  syncDrawerA11y();
  if (hadFocusInside) dom.menuBtn.focus({ preventScroll: true });
}

function initDrawer() {
  dom.menuBtn.addEventListener("click", () => {
    if (dom.app.classList.contains("drawer-open")) closeDrawer();
    else openDrawer();
  });
  dom.sidebarClose.addEventListener("click", () => {
    closeDrawer();
    dom.menuBtn.focus({ preventScroll: true });
  });
  dom.backdrop.addEventListener("click", () => {
    closeDrawer();
    dom.menuBtn.focus({ preventScroll: true });
  });

  // The open drawer is modal: Tab cycles inside it instead of escaping into the
  // obscured page behind the backdrop.
  dom.sidebar.addEventListener("keydown", (event) => {
    if (event.key !== "Tab") return;
    if (!drawerIsModal() || !dom.app.classList.contains("drawer-open")) return;
    const items = drawerFocusables();
    if (!items.length) return;
    const first = items[0];
    const last = items[items.length - 1];
    const active = document.activeElement;
    const outside = !dom.sidebar.contains(active);
    if (event.shiftKey && (outside || active === first)) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && (outside || active === last)) {
      event.preventDefault();
      first.focus();
    }
  });

  const breakpoint = window.matchMedia("(max-width: 900px)");
  breakpoint.addEventListener("change", () => {
    if (!drawerIsModal()) {
      // Back to the permanent column: drop the drawer without moving focus.
      dom.app.classList.remove("drawer-open");
      dom.backdrop.hidden = true;
      dom.menuBtn.setAttribute("aria-expanded", "false");
    }
    syncDrawerA11y();
  });

  syncDrawerA11y();

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      if (dom.app.classList.contains("drawer-open")) {
        closeDrawer();
        dom.menuBtn.focus({ preventScroll: true });
        return;
      }
      if (state.streaming) {
        stopStreaming();
        toast("Stopped generating.", "info", 2500);
      }
    }
  });
}

/* ==========================================================================
   14. Boot
   ========================================================================== */

function cacheDom() {
  dom.app = $("app");
  dom.sidebar = $("sidebar");
  dom.main = $("main");
  dom.sidebarClose = $("sidebar-close");
  dom.backdrop = $("backdrop");
  dom.menuBtn = $("menu-btn");
  dom.themeBtn = $("theme-btn");
  dom.health = $("health");
  dom.healthModel = $("health-model");
  dom.healthMeta = $("health-meta");
  dom.newChat = $("new-chat");
  dom.chatList = $("chat-list");
  dom.chatCount = $("chat-count");
  dom.docList = $("doc-list");
  dom.docCount = $("doc-count");
  dom.dropzone = $("dropzone");
  dom.fileInput = $("file-input");
  dom.uploadProgress = $("upload-progress");
  dom.uploadBarFill = $("upload-bar-fill");
  dom.uploadLabel = $("upload-label");
  dom.sampleBtn = $("sample-btn");
  dom.sampleBtnLabel = $("sample-btn-label");
  dom.messages = $("messages");
  dom.jumpBtn = $("jump-btn");
  dom.composer = $("composer");
  dom.input = $("input");
  dom.sendBtn = $("send-btn");
  dom.composerStatus = $("composer-status");
  dom.charCount = $("char-count");
  dom.toasts = $("toasts");
  dom.banner = $("degraded-banner");
  dom.degradedText = $("degraded-text");
  dom.bannerDismiss = $("banner-dismiss");
  dom.chatTitle = $("chat-title");
  dom.chatSub = $("chat-sub");
}

function newChat() {
  if (state.streaming) stopStreaming();
  state.conversationId = null;
  clearMessages();
  refreshEmptyState();
  renderConversations(); // drop the active-chat highlight
  dom.chatTitle.textContent = "New chat";
  dom.chatSub.textContent = "Ask anything about your documents";
  closeDrawer();
  dom.input.focus();
}

/**
 * Read a sessionStorage key without letting a blocked store throw.
 *
 * Every other storage access in this file is guarded; this one was not, and it
 * is reached from the end of an answer, so a browser that blocks storage threw
 * inside finish() and left the composer permanently busy.
 * @param {string} key
 * @returns {string|null}
 */
function readSession(key) {
  try {
    return sessionStorage.getItem(key);
  } catch {
    return null;
  }
}

function initStaticHandlers() {
  dom.themeBtn.addEventListener("click", toggleTheme);
  dom.newChat.addEventListener("click", newChat);
  dom.sampleBtn.addEventListener("click", loadSample);
  dom.bannerDismiss.addEventListener("click", () => {
    dom.banner.hidden = true;
    try {
      sessionStorage.setItem(BANNER_KEY, "1");
    } catch {
      /* ignore */
    }
  });
}

async function boot() {
  cacheDom();
  initTheme();
  initStaticHandlers();

  // The message list needs a persistent .thread container for the empty state.
  const thread = el("div", "thread");
  dom.messages.appendChild(thread);

  initComposer();
  initDrawer();
  initDropzone();
  autoGrowInput();
  updateSendState();

  setHealthLoading();
  refreshEmptyState();

  await Promise.all([refreshHealth(), refreshDocuments(), refreshSamples(), refreshConversations()]);
  refreshEmptyState();
}

boot().catch((err) => {
  console.error(err);
  toast("The interface failed to start. Reload the page.", "error", 0);
});
