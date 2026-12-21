/**
 * DocuChat — ask questions about your own documents.
 *
 * No dependencies, no build step. Loaded as a native ES module so nothing
 * leaks into the global scope. Talks to the FastAPI backend on the same
 * origin: static files under /static/, API under /api/.
 *
 * Document, model and user text only ever reaches the page as text nodes.
 *
 * Sections
 *   1. Constants and tiny helpers
 *   2. Application state
 *   3. HTTP layer (timeouts, error mapping, SSE)
 *   4. Theme, toasts, engine status
 *  4b. Settings: the Gemini key and which model answers
 *   5. Generated art (hero images, document covers)
 *   6. Documents: library, search, sidebar, adding, samples
 *   7. Scope: which documents a question is limited to
 *   8. Document reader
 *   9. Conversations: list, rename, delete, replay, export
 *  10. Answer rendering (markdown, citation chips, sources)
 *  11. Chat: streaming, fallback, cancellation
 *  12. Composer and suggestions
 *  13. Sidebar drawer
 *  14. Views, motion and boot
 */

/* ==========================================================================
   1. Constants and tiny helpers
   ========================================================================== */

const API = "/api";
const CHAT_TIMEOUT_MS = 90_000; // streaming answers may be slow
const DEFAULT_TIMEOUT_MS = 20_000;
const MAX_QUESTION_CHARS = 4000;
const MAX_SCOPE = 50; // ChatRequest.document_ids limit
const MAX_PINNED_DISTANCE_PX = 96; // how close to the bottom counts as "at bottom"
const CHAT_FILTER_OVER = 8; // more chats than this get a filter field
const SEARCH_DELAY_MS = 250;
const SEARCH_LIMIT = 20;
const DEMO_SAMPLE = "relativity"; // the bundled document "Load sample" prefers
const REFUSAL_RE = /could not find that in the provided document/i;
const DEFAULT_QUESTION = "What is this document about?";
const THEME_KEY = "docuchat.palette";
const SCOPE_KEY = "docuchat.scope";

const REDUCED_MOTION =
  typeof window.matchMedia === "function" &&
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/** @type {Record<string, HTMLElement>} every element with an id, camelCased */
const dom = {};
for (const node of document.querySelectorAll("[id]")) {
  dom[node.id.replace(/-(\w)/g, (_, c) => c.toUpperCase())] = node;
}

/**
 * Create an element with class names and optional text content.
 * Text is always set with textContent, never parsed as HTML.
 */
function el(tag, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

/** A <button type="button"> with an optional icon, text and click handler. */
function buttonEl(className, { icon = "", text = "", label = "", onClick = null } = {}) {
  const node = el("button", className);
  node.type = "button";
  if (icon) node.appendChild(iconEl(icon));
  if (text) node.appendChild(el("span", "", text));
  if (label) {
    node.setAttribute("aria-label", label);
    if (!text) node.title = label;
  }
  if (onClick) node.addEventListener("click", onClick);
  return node;
}

const SVG_NS = "http://www.w3.org/2000/svg";

/** Create an SVG element with attributes and children. */
function svgEl(tag, attrs = {}, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
  node.append(...children);
  return node;
}

/** An icon that references the inline sprite, e.g. "trash" for #i-trash. */
function iconEl(name) {
  return svgEl(
    "svg",
    { class: "icon", viewBox: "0 0 24 24", "aria-hidden": "true", focusable: "false" },
    svgEl("use", { href: `#i-${name}` }),
  );
}

function clamp(value, lo, hi) {
  return Math.min(hi, Math.max(lo, value));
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

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** The message to show for a caught error. */
function errorText(err, fallback) {
  return err instanceof ApiError ? err.message : fallback;
}

function readStore(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null; // private mode / storage disabled
  }
}

function writeStore(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {
    /* non-fatal: the choice just will not persist */
  }
}

/**
 * Two-step delete: the first click arms the button, the second runs the
 * action. Avoids a native confirm() dialog while staying safe.
 */
function wireDelete(button, name, onConfirm) {
  let armed = false;
  let timer = 0;
  const label = button.querySelector("span");

  const disarm = () => {
    armed = false;
    clearTimeout(timer);
    button.classList.remove("is-armed");
    button.setAttribute("aria-label", `Delete ${name}`);
    if (label) label.textContent = "Delete";
  };
  disarm();

  button.addEventListener("click", async (event) => {
    event.stopPropagation();
    if (!armed) {
      armed = true;
      button.classList.add("is-armed");
      button.setAttribute("aria-label", `Confirm: delete ${name}`);
      if (label) label.textContent = "Confirm";
      timer = setTimeout(disarm, 3500);
      return;
    }
    disarm();
    button.disabled = true;
    try {
      await onConfirm();
    } catch (err) {
      button.disabled = false;
      toast(errorText(err, "Delete failed."), "error");
    }
  });
  button.addEventListener("blur", () => {
    if (armed) disarm();
  });
}

/**
 * A text field that replaces a name in place. Enter or leaving the field
 * saves, Esc cancels. `onDone` gets the new name, or null for no change.
 */
function renameField(value, label, onDone) {
  const input = el("input", "rename-input");
  input.value = value;
  input.maxLength = 120;
  input.setAttribute("aria-label", label);
  let settled = false;
  const settle = (save, refocus) => {
    if (settled) return;
    settled = true;
    const next = input.value.trim();
    input.remove();
    onDone(save && next && next !== value ? next : null, refocus);
  };
  input.addEventListener("keydown", (event) => {
    if (event.isComposing) return;
    if (event.key === "Enter") {
      event.preventDefault();
      settle(true, true);
    } else if (event.key === "Escape") {
      event.preventDefault(); // or an open dialog would close too
      event.stopPropagation();
      settle(false, true);
    }
  });
  input.addEventListener("blur", () => settle(true, false));
  return input;
}

/**
 * PATCH a new title: shown at once, put back if the server refuses. The item
 * is looked up by id each time, because a refresh may replace the list.
 * @param {"documents"|"conversations"} list
 */
async function saveTitle(list, id, title, render, refresh) {
  const show = (value) => {
    const item = state[list].find((entry) => entry.id === id);
    if (item) item.title = value;
    render();
  };
  const before = state[list].find((entry) => entry.id === id)?.title;
  show(title);
  try {
    await apiJson(`${API}/${list}/${encodeURIComponent(id)}`, { method: "PATCH", body: JSON.stringify({ title }), headers: { "Content-Type": "application/json" } });
    show(title);
    refresh(); // supersedes any list requested before the change
  } catch (err) {
    show(before);
    toast(errorText(err, "Could not rename it."), "error");
  }
}

/** The words of a search, lower case. */
const queryWords = (query) => query.toLowerCase().match(/[\p{L}\p{N}\p{M}]+/gu) || [];

/** Append text to a node with the searched words inside <mark>. */
function appendMarked(node, text, words) {
  for (const part of String(text).split(/([\p{L}\p{N}\p{M}]+)/u)) {
    const low = part.toLowerCase();
    node.append(words.some((word) => low === word || (word.length > 2 && low.startsWith(word))) ? el("mark", "", part) : part);
  }
}

/* ==========================================================================
   2. Application state
   ========================================================================== */

const state = {
  /** @type {Array<object>} */ documents: [],
  /** @type {"loading"|"ready"|"error"} */ documentsStatus: "loading",
  documentsError: "",
  /** @type {Array<object>} */ conversations: [],
  /** @type {Array<object>} */ samples: [],
  /** @type {Set<string>} */ scope: new Set(),
  /** @type {string|null} */ conversationId: null,
  /** Bumped whenever the thread shows something else; stale async work checks it. */
  threadVersion: 0,
  /** What is on screen, for export: {role, content, citations}. */
  /** @type {Array<object>} */ turns: [],
  /** @type {null|{question: string, documentIds: string[]|null}} */ lastAsk: null,
  opening: false, // a stored chat is being fetched
  streaming: false,
  pinned: true,
  /** @type {null|{controller: AbortController, timedOut: boolean, cancelled: boolean, finish: () => void}} */
  activeRequest: null,
  /** Settles when a stopped new chat has its id, or the search is given up. */
  adopting: Promise.resolve(),
  /** Settles when the latest runAnswer() is over. */
  turn: Promise.resolve(),
  uploading: false,
  messageCount: 0,
};

const docName = (doc) => doc.title || doc.filename || "Untitled";
const findDoc = (id) => state.documents.find((doc) => doc.id === id);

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
   4. Theme, toasts, engine status
   ========================================================================== */

/** @param {"dark"|"light"} theme */
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const label = theme === "dark" ? "Light theme" : "Dark theme";
  for (const button of document.querySelectorAll('[data-action="theme"]')) {
    if (button.querySelector("svg")) {
      button.setAttribute("aria-label", label);
      button.title = label;
    } else {
      button.textContent = label;
    }
  }
}

function toggleTheme() {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  applyTheme(next);
  writeStore(THEME_KEY, next);
}

/**
 * Show a transient notification. Returns a function that dismisses it.
 * @param {string} message
 * @param {"info"|"ok"|"warn"|"error"} [kind]
 * @param {number} [duration] 0 keeps it until dismissed
 */
function toast(message, kind = "info", duration = 5000) {
  const node = el("div", "toast");
  node.setAttribute("role", kind === "error" ? "alert" : "status");
  node.append(iconEl(kind === "ok" ? "check" : "alert"), el("span", "toast-text", message));

  let removed = false;
  const remove = () => {
    if (removed) return;
    removed = true;
    node.classList.add("is-out");
    setTimeout(() => node.remove(), 300);
  };
  node.appendChild(buttonEl("toast-close", { icon: "close", label: "Dismiss", onClick: remove }));

  // A modal dialog covers the page, so notifications move into it while open.
  (document.querySelector("dialog[open]") || document.body).appendChild(dom.toasts);
  dom.toasts.appendChild(node);
  if (duration > 0) setTimeout(remove, duration);
  return remove;
}

/** One calm line in the sidebar saying what is answering. */
async function refreshHealth() {
  try {
    const health = await apiJson(`${API}/health`);
    const live = Boolean(health.gemini_enabled);
    dom.health.dataset.state = health.status === "ok" ? (live && !health.generator_degraded ? "ok" : "basic") : "error";
    dom.healthText.textContent =
      health.index_error
        ? "Search needs attention: point here for details"
        : health.status !== "ok"
        ? "Some features are unavailable"
        : !live
          ? "Basic mode: answers quote your documents"
          : health.generator_degraded
            ? "Gemini is unavailable for now, so answers quote your documents"
            : "Gemini writes the answers";
    dom.health.title = health.index_error || [health.llm_model, health.embed_model].filter(Boolean).join(", ");
    // Always built, so a small screen (where the nav has no room for Settings)
    // has a way in; CSS hides it on a wide screen when the engine is healthy.
    showEngineLink(true);
    dom.health.classList.toggle("is-live", live && !health.generator_degraded);
    showExtensions(Array.isArray(health.extensions) ? health.extensions : []);
    dom.version.textContent = health.version ? `Version ${health.version}` : "";
  } catch {
    dom.health.dataset.state = "error";
    dom.healthText.textContent = "The server is not responding";
    showEngineLink(false);
  }
}

/** Where the answer engine is changed, beside the line that reports it. */
function showEngineLink(show) {
  const link = dom.health.querySelector(".health-link");
  if (!show) {
    link?.remove();
    return;
  }
  if (link) return;
  dom.health.appendChild(buttonEl("text-btn health-link", { text: "Settings", label: "Open settings to choose the answer engine", onClick: openSettings }));
}

/** The server decides which files it reads; the picker and the labels follow. */
function showExtensions(extensions) {
  if (!extensions.length) return;
  dom.fileInput.accept = extensions.join(",");
  const names = extensions.filter((ext) => ![".htm", ".markdown"].includes(ext)).map((ext) => ext.slice(1).toUpperCase()).join(", ");
  dom.heroReads.textContent = names;
  dom.addReads.textContent = names;
}

/* ==========================================================================
   4b. Settings: the Gemini key and which model answers

   The key itself is never read back from the server: only whether one is
   saved and the last few characters, so the page can say which key it is.
   ========================================================================== */

const KEY_HELP = "Without a key the app still works: answers quote your documents instead of being written.";

/** @type {object|null} the last settings the server reported */
let serverSettings = null;

function showFieldError(node, message) {
  node.textContent = message;
  node.hidden = !message;
}

/** Draw the whole dialog from one /api/settings body. */
function renderSettings(data) {
  const writable = data.writable !== false;
  showFieldError(dom.settingsNote, writable ? "" : "This server cannot save settings: its .env file is read-only.");

  const hint = String(data.gemini_key_hint || "");
  dom.keyState.textContent = data.gemini_key_set
    ? `Saved, ending ${hint || "in characters the server did not share"}`
    : `No key saved. ${KEY_HELP}`;
  dom.keyRemove.disabled = !data.gemini_key_set || !writable;
  dom.keySave.disabled = !writable;
  dom.keyInput.disabled = !writable;

  const models = Array.isArray(data.models) ? data.models : [];
  const order = String(data.llm_model || "").split(",").map((name) => name.trim()).filter(Boolean);
  const chosen = models.find((model) => model && model.selected)?.name || order[0] || "";
  const names = models.map((model) => String(model?.name || "")).filter(Boolean);
  if (names.length) {
    dom.engineSelect.replaceChildren(...names.map((name) => {
      const option = el("option", "", name);
      option.value = name;
      return option;
    }));
    dom.engineSelect.value = names.includes(chosen) ? chosen : names[0];
    dom.engineSelect.disabled = !writable;
  } else {
    const option = el("option", "", data.gemini_key_set ? "No models to choose from" : "Save a key to choose a model");
    option.value = "";
    dom.engineSelect.replaceChildren(option);
    dom.engineSelect.disabled = true;
  }
  dom.engineOrder.textContent = data.offline_mode
    ? "Offline mode is on, so no model is called."
    : order.length > 1
      ? `Tries these in order: ${order.join(", then ")}.`
      : order.length
        ? `Tries ${order[0]}.`
        : "No model is set.";
  dom.offlineSwitch.checked = Boolean(data.offline_mode);
  dom.offlineSwitch.disabled = !writable;
}

/** Take a saved reply: redraw, then refresh the engine line and the library. */
function applySettings(data) {
  serverSettings = data;
  renderSettings(data);
  refreshHealth();
  refreshDocuments();
}

async function loadSettings() {
  dom.keyState.textContent = "Checking";
  try {
    applySettings(await apiJson(`${API}/settings`));
  } catch (err) {
    serverSettings = null;
    dom.keyState.textContent = "";
    showFieldError(
      dom.settingsNote,
      err.status === 404 ? "This server is older than the settings page and cannot store a key." : errorText(err, "Could not read the settings."),
    );
    for (const node of [dom.keyInput, dom.keySave, dom.keyRemove, dom.engineSelect, dom.offlineSwitch]) node.disabled = true;
    dom.engineOrder.textContent = "";
  }
}

/**
 * PUT one change and show the result.
 * @param {object} body the fields to change
 * @param {HTMLElement} errorNode where a refusal is shown
 * @param {string} fallback message when the server says nothing useful
 * @returns {Promise<boolean>} true when the server took it
 */
async function saveSettings(body, errorNode, fallback) {
  showFieldError(errorNode, "");
  try {
    applySettings(await apiJson(`${API}/settings`, {
      method: "PUT",
      body: JSON.stringify(body),
      headers: { "Content-Type": "application/json" },
      timeout: 30_000,
    }));
    return true;
  } catch (err) {
    showFieldError(errorNode, errorText(err, fallback));
    if (serverSettings) renderSettings(serverSettings); // put the switch back
    return false;
  }
}

/** Run `work` while the button says what is happening. */
async function whileBusy(button, label, work) {
  const before = button.textContent;
  button.disabled = true;
  button.textContent = label;
  try {
    await work();
  } finally {
    button.textContent = before;
    button.disabled = false;
  }
}

async function saveKey() {
  const value = dom.keyInput.value.trim();
  if (!value) {
    showFieldError(dom.keyError, "Paste the key first.");
    dom.keyInput.focus();
    return;
  }
  await whileBusy(dom.keySave, "Checking", async () => {
    if (await saveSettings({ gemini_api_key: value }, dom.keyError, "Could not save the key.")) {
      dom.keyInput.value = "";
      revealKey(false);
      toast("Key saved. Gemini writes the answers now.", "ok", 4000);
    }
  });
}

async function removeKey() {
  await whileBusy(dom.keyRemove, "Removing", async () => {
    if (await saveSettings({ gemini_api_key: "" }, dom.keyError, "Could not remove the key.")) {
      dom.keyInput.value = "";
      toast(`Key removed. ${KEY_HELP}`, "ok", 4000);
    }
  });
}

function revealKey(show) {
  dom.keyInput.type = show ? "text" : "password";
  dom.keyReveal.textContent = show ? "Hide" : "Show";
  dom.keyReveal.setAttribute("aria-pressed", String(show));
}

function openSettings() {
  showFieldError(dom.keyError, "");
  showFieldError(dom.engineError, "");
  dom.keyInput.value = "";
  revealKey(false);
  if (!dom.settings.open) dom.settings.showModal();
  loadSettings();
}

function initSettings() {
  dom.settingsClose.addEventListener("click", () => dom.settings.close());
  dom.settings.addEventListener("click", (event) => {
    if (event.target === dom.settings) dom.settings.close(); // the backdrop
  });
  dom.settingsForm.addEventListener("submit", (event) => {
    event.preventDefault();
    saveKey();
  });
  dom.keyRemove.addEventListener("click", removeKey);
  dom.keyReveal.addEventListener("click", () => revealKey(dom.keyInput.type === "password"));
  dom.engineSelect.addEventListener("change", () => {
    const chosen = dom.engineSelect.value;
    if (!chosen) return;
    const order = String(serverSettings?.llm_model || "").split(",").map((name) => name.trim()).filter(Boolean);
    const llm_model = [chosen, ...order.filter((name) => name !== chosen)].join(",");
    saveSettings({ llm_model }, dom.engineError, "Could not change the model.");
  });
  dom.offlineSwitch.addEventListener("change", () => {
    saveSettings({ offline_mode: dom.offlineSwitch.checked }, dom.engineError, "Could not change offline mode.");
  });

  dom.keysClose.addEventListener("click", () => dom.keys.close());
  dom.keys.addEventListener("click", (event) => {
    if (event.target === dom.keys) dom.keys.close();
  });
}

/* ==========================================================================
   5. Generated art

   Everything is drawn from the five palette colours. Gradients and shadow
   filters live in the sprite in index.html so they are defined once.
   ========================================================================== */

const INK = { forest: "#01472e", sage: "#ccd5ae", olive: "#e9edc9", cream: "#fefae0", moss: "#a3b18a" };

/** Deterministic random numbers in [0, 1) seeded from a string (FNV-1a + mulberry32). */
function seeded(text) {
  let seed = 2166136261;
  for (const ch of String(text)) seed = Math.imul(seed ^ ch.codePointAt(0), 16777619);
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const at = (x, y, rot = 0) => ({ transform: `translate(${x.toFixed(1)} ${y.toFixed(1)}) rotate(${rot.toFixed(1)})` });

/** A leaf growing up from (0, 0): two half blades lit from one side, midrib and veins. */
function leafArt(length, width, { lit = "url(#g-leaf-lit)", shade = "url(#g-leaf-shade)", vein = INK.cream, veins = 8 } = {}) {
  const half = (s) =>
    `M0 0C${s * width * 1.05} ${-length * 0.2} ${s * width * 0.85} ${-length * 0.72} 0 ${-length}` +
    `Q${width * 0.07} ${-length * 0.5} 0 0Z`;
  const g = svgEl("g", {}, svgEl("path", { d: half(-1), fill: lit }), svgEl("path", { d: half(1), fill: shade }));
  // Points on the blade edge, from the same cubic as the outline.
  const edge = (t) => [
    3 * (1 - t) ** 2 * t * width * 1.05 + 3 * (1 - t) * t * t * width * 0.85,
    -length * (3 * (1 - t) ** 2 * t * 0.2 + 3 * (1 - t) * t * t * 0.72 + t ** 3),
  ];
  let d = `M0 ${length * 0.16}Q${width * 0.07} ${-length * 0.5} 0 ${-length * 0.97}`;
  for (let i = 1; i <= veins; i += 1) {
    const t = i / (veins + 1.4);
    const [ex, ey] = edge(Math.min(0.97, t + 0.1));
    const y0 = -length * t * 0.86;
    for (const s of [-1, 1]) d += `M0 ${y0}Q${s * ex * 0.5} ${y0 - length * 0.015} ${s * ex * 0.9} ${ey}`;
  }
  g.appendChild(
    svgEl("path", { d, fill: "none", stroke: vein, "stroke-width": Math.max(0.8, length / 190), "stroke-opacity": 0.6, "stroke-linecap": "round" }),
  );
  return g;
}

/** A soft closed shape: a wobbling ellipse smoothed through its midpoints. */
function blobPath(cx, cy, rx, ry, rnd, wobble = 0.08, points = 9) {
  const ring = Array.from({ length: points }, (_, i) => {
    const angle = (i / points) * Math.PI * 2;
    const r = 1 + (rnd() - 0.5) * 2 * wobble;
    return [cx + Math.cos(angle) * rx * r, cy + Math.sin(angle) * ry * r];
  });
  const mid = (a, b) => `${((a[0] + b[0]) / 2).toFixed(1)} ${((a[1] + b[1]) / 2).toFixed(1)}`;
  return ring.reduce((d, p, i) => {
    const next = ring[(i + 1) % points];
    return `${d}Q${p[0].toFixed(1)} ${p[1].toFixed(1)} ${mid(p, next)}`;
  }, `M${mid(ring[points - 1], ring[0])}`) + "Z";
}

const shadowOf = (d, dx, dy, opacity = 0.45) =>
  svgEl("path", { d, fill: INK.forest, "fill-opacity": opacity, filter: "url(#f-shadow)", transform: `translate(${dx} ${dy})` });

/** A sprig: a curved stem with paired leaves and one at the tip. */
function sprigArt(rnd, height, leafLength, options) {
  const bend = (rnd() - 0.5) * height * 0.4;
  const g = svgEl("g", {});
  const point = (t) => [2 * (1 - t) * t * bend + t * t * bend * 0.6, -height * t];
  const pairs = 4 + Math.floor(rnd() * 2);
  g.appendChild(
    svgEl("path", { d: `M0 0Q${bend} ${-height / 2} ${bend * 0.6} ${-height}`, fill: "none", stroke: options.stem, "stroke-width": 5, "stroke-linecap": "round" }),
  );
  for (let i = 0; i < pairs; i += 1) {
    const t = 0.2 + (i / pairs) * 0.72;
    const [x, y] = point(t);
    const size = leafLength * (1 - i * 0.09);
    for (const side of i % 2 ? [-1, 1] : [1, -1]) {
      const leaf = leafArt(size, size * 0.34, options);
      const wrap = svgEl("g", at(x, y, side * (58 - i * 5 + rnd() * 12)), leaf);
      g.appendChild(wrap);
    }
  }
  const [tx, ty] = point(1);
  g.appendChild(svgEl("g", at(tx, ty, bend * 0.05), leafArt(leafLength * 0.8, leafLength * 0.26, options)));
  return g;
}

/** A sheet of paper with a turned corner and lines of text, centred on (0, 0). */
function sheetArt(w, h, { fill = "url(#g-paper)", lines = 0, rnd = () => 0.5, fold = 0 } = {}) {
  const [x, y, r] = [-w / 2, -h / 2, 10];
  const d =
    `M${x + r} ${y}H${-x - Math.max(fold, r)}L${-x} ${y + Math.max(fold, r)}V${-y - r}Q${-x} ${-y} ${-x - r} ${-y}` +
    `H${x + r}Q${x} ${-y} ${x} ${-y - r}V${y + r}Q${x} ${y} ${x + r} ${y}Z`;
  const g = svgEl("g", {}, shadowOf(d, 8, 16, 0.4), svgEl("path", { d, fill }));
  let marks = "";
  for (let i = 0; i < lines; i += 1) {
    const ly = y + h * 0.3 + (i * h * 0.6) / lines;
    marks += `M${x + w * 0.13} ${ly.toFixed(1)}h${(w * (i % 5 === 4 ? 0.36 : 0.62 + rnd() * 0.12)).toFixed(1)}`;
  }
  if (lines) {
    g.append(
      svgEl("path", { d: marks, stroke: INK.moss, "stroke-width": 3.4, "stroke-linecap": "round", fill: "none" }),
      svgEl("path", { d: `M${x + w * 0.13} ${y + h * 0.15}h${w * 0.4}`, stroke: INK.forest, "stroke-width": 10, "stroke-linecap": "round" }),
    );
  }
  if (fold) {
    const corner = `M${-x - fold} ${y}L${-x} ${y + fold}H${-x - fold + 9}Q${-x - fold} ${y + fold} ${-x - fold} ${y + fold - 9}Z`;
    g.append(
      svgEl("path", { d: corner, fill: INK.forest, "fill-opacity": 0.3, filter: "url(#f-soft)", transform: "translate(-3 6)" }),
      svgEl("path", { d: corner, fill: INK.sage }),
    );
  }
  return g;
}

/** A seed head: seeds laid out on the golden angle, small in the middle. */
function seedHeadArt(radius, seeds = 150, dark = INK.forest) {
  const base = `M${-radius} 0A${radius} ${radius} 0 1 0 ${radius} 0A${radius} ${radius} 0 1 0 ${-radius} 0Z`;
  const g = svgEl("g", {}, shadowOf(base, 10, 22, 0.5));
  for (let i = 0; i < 34; i += 1) {
    const petal = leafArt(radius * 0.52, radius * 0.13, { veins: 0, lit: i % 2 ? INK.sage : INK.olive, shade: i % 2 ? INK.moss : INK.sage, vein: INK.moss });
    g.appendChild(svgEl("g", { transform: `rotate(${i * 137.508}) translate(0 ${-radius * 0.86})` }, petal));
  }
  g.appendChild(svgEl("circle", { r: radius, fill: dark }));
  for (let i = 1; i <= seeds; i += 1) {
    const angle = i * 2.399963;
    const t = Math.sqrt(i / seeds);
    const size = radius * (0.02 + 0.052 * t);
    g.appendChild(
      svgEl("ellipse", {
        rx: size.toFixed(1),
        ry: (size * 1.45).toFixed(1),
        fill: t > 0.8 ? INK.olive : t > 0.42 ? INK.sage : INK.moss,
        transform: `rotate(${((angle * 180) / Math.PI + 90).toFixed(1)}) translate(0 ${(-t * radius * 0.92).toFixed(1)})`,
      }),
    );
  }
  g.appendChild(svgEl("circle", { r: radius, fill: "url(#g-volume)", "fill-opacity": 0.75 }));
  return g;
}

/** Wrap artwork in a full-bleed 4:5 picture with a lit background. */
function picture(background, ...art) {
  return svgEl(
    "svg",
    { viewBox: "0 0 400 500", preserveAspectRatio: "xMidYMid slice", "aria-hidden": "true", focusable: "false" },
    svgEl("rect", { width: 400, height: 500, fill: background }),
    svgEl("rect", { width: 400, height: 500, fill: "url(#g-light)" }),
    ...art,
  );
}

const DARK_LEAF = { lit: "url(#g-leaf-shade)", shade: INK.forest, vein: INK.sage, stem: INK.forest };
const PALE_LEAF = { lit: "url(#g-leaf-lit)", shade: "url(#g-leaf-shade)", vein: INK.cream, stem: INK.moss };

const MOTIFS = [
  function leaves(rnd) {
    const dark = rnd() < 0.5;
    const front = dark ? PALE_LEAF : DARK_LEAF;
    const lean = (rnd() - 0.5) * 30;
    const back = svgEl("g", { ...at(300 - lean * 2, 560, -lean), opacity: 0.35 }, sprigArt(rnd, 470, 170, dark ? PALE_LEAF : DARK_LEAF));
    const sprig = svgEl("g", at(190 + lean, 530, lean * 0.4), sprigArt(rnd, 390, 165, front));
    const shade = svgEl("g", { transform: "translate(16 22)", filter: "url(#f-shadow)", opacity: 0.35 }, sprig.cloneNode(true));
    return picture(dark ? INK.forest : [INK.sage, INK.moss][Math.floor(rnd() * 2)], back, shade, sprig);
  },
  function stones(rnd) {
    const art = [svgEl("rect", { y: 400, width: 400, height: 100, fill: "url(#g-ground)" })];
    const background = [INK.sage, INK.moss, INK.forest][Math.floor(rnd() * 3)];
    const tones = [INK.forest, INK.cream, INK.moss, INK.olive, INK.sage].filter((tone) => tone !== background);
    const count = 3 + Math.floor(rnd() * 2);
    const start = Math.floor(rnd() * tones.length);
    let y = 432;
    let rx = 142;
    for (let i = 0; i < count; i += 1) {
      const ry = rx * (0.36 + rnd() * 0.12);
      const d = blobPath(200 + (rnd() - 0.5) * 44, y - ry, rx, ry * 1.12, rnd, 0.055);
      art.push(
        shadowOf(d, 6, i ? 9 : 16, 0.42),
        svgEl("path", { d, fill: tones[(start + i) % tones.length] }),
        svgEl("path", { d, fill: "url(#g-volume)" }),
      );
      y -= ry * 1.9;
      rx *= 0.68 + rnd() * 0.1;
    }
    return picture(background, ...art);
  },
  function contours(rnd) {
    const dark = rnd() < 0.6;
    const [cx, cy] = [120 + rnd() * 160, 160 + rnd() * 180];
    const phases = [rnd() * 6, rnd() * 6, rnd() * 6];
    const art = [];
    for (let level = 13; level > 0; level -= 1) {
      const r = level * 34;
      const ring = [];
      for (let i = 0; i < 40; i += 1) {
        const a = (i / 40) * Math.PI * 2;
        const k = 1 + 0.17 * Math.sin(2 * a + phases[0] + level * 0.09) + 0.1 * Math.sin(3 * a + phases[1] - level * 0.13) + 0.04 * Math.sin(5 * a + phases[2]);
        ring.push(`${(cx + Math.cos(a) * r * k).toFixed(1)} ${(cy + Math.sin(a) * r * k * 1.15).toFixed(1)}`);
      }
      const accent = level % 4 === 0;
      art.push(
        svgEl("path", {
          d: `M${ring.join("L")}Z`,
          fill: dark ? INK.moss : INK.cream,
          "fill-opacity": dark ? 0.075 : 0.13,
          stroke: dark ? INK.sage : INK.forest,
          "stroke-width": accent ? 2.6 : 1.1,
          "stroke-opacity": accent ? 0.9 : 0.55,
          "stroke-linejoin": "round",
        }),
      );
    }
    return picture(dark ? INK.forest : INK.moss, ...art);
  },
  function paper(rnd) {
    const tilt = -14 + rnd() * 12;
    const art = [
      svgEl("g", at(214, 268, tilt + 17), sheetArt(236, 310, { fill: INK.moss })),
      svgEl("g", at(206, 262, tilt + 8), sheetArt(236, 310, { fill: "url(#g-paper-under)" })),
      svgEl("g", at(194, 256, tilt), sheetArt(236, 310, { lines: 11, rnd, fold: 52 })),
      svgEl("g", at(330, 470, -38 + rnd() * 16), leafArt(230, 66, DARK_LEAF)),
    ];
    return picture([INK.forest, INK.sage][Math.floor(rnd() * 2)], ...art);
  },
  function seeds(rnd) {
    const [x, y] = [150 + rnd() * 120, 210 + rnd() * 80];
    return picture(
      [INK.forest, INK.moss, INK.cream][Math.floor(rnd() * 3)],
      svgEl("path", { d: `M${x} ${y}Q${x + 30} 420 ${x - 20} 540`, stroke: INK.moss, "stroke-width": 11, fill: "none" }),
      svgEl("g", at(x, y, rnd() * 90), seedHeadArt(108, 130)),
    );
  },
];

/** The cover for a document: the same id always gives the same picture. */
function coverArt(id) {
  const rnd = seeded(id);
  return MOTIFS[Math.floor(rnd() * MOTIFS.length)](rnd);
}

function drawHero() {
  const name = "DOCUCHAT";
  [...name].forEach((letter, i) => {
    const span = el("span", "", letter);
    span.setAttribute("aria-hidden", "true");
    span.style.animationDelay = `${i * 0.05}s`;
    dom.wordmark.appendChild(span);
  });

  dom.heroLeaf.appendChild(
    picture(
      INK.cream,
      svgEl("g", { ...at(335, 520, 16), opacity: 0.45 }, leafArt(430, 118, PALE_LEAF)),
      svgEl("g", { ...at(50, 540, -24), opacity: 0.45 }, leafArt(380, 100, PALE_LEAF)),
      svgEl("g", at(172, 462, 9),
        svgEl("g", { transform: "translate(18 26)", filter: "url(#f-shadow)", opacity: 0.45 }, leafArt(400, 128, { lit: INK.forest, shade: INK.forest, veins: 0, vein: INK.forest })),
        leafArt(400, 128, { ...DARK_LEAF, veins: 12 })),
    ),
  );

  const rnd = seeded("folded");
  dom.heroPaper.appendChild(
    picture(
      INK.moss,
      svgEl("g", at(222, 270, 15), sheetArt(248, 330, { fill: INK.sage })),
      svgEl("g", at(212, 262, 6), sheetArt(248, 330, { fill: "url(#g-paper-under)" })),
      svgEl("g", at(196, 252, -5), sheetArt(248, 330, { lines: 12, rnd, fold: 62 })),
      svgEl("g", { transform: "translate(338 500) rotate(-30)" },
        svgEl("g", { transform: "translate(-10 18)", filter: "url(#f-soft)", opacity: 0.45 }, leafArt(270, 74, { lit: INK.forest, shade: INK.forest, vein: INK.forest, veins: 0 })),
        leafArt(270, 74, { ...DARK_LEAF, veins: 10 })),
    ),
  );

  dom.heroSeeds.appendChild(picture(INK.moss, svgEl("g", at(200, 250), seedHeadArt(128, 210))));
}

/* ==========================================================================
   6. Documents: library, search, sidebar, adding, samples
   ========================================================================== */

/** "PDF" from "report.pdf"; the MIME subtype when there is no extension. */
function docType(doc) {
  const match = /\.([a-z0-9]{1,8})$/i.exec(doc.filename || "");
  return (match ? match[1] : String(doc.mime || "text").split("/").pop()).toUpperCase();
}

function docMeta(doc) {
  const bits = [docType(doc)];
  if (doc.pages > 1) bits.push(pluralise(doc.pages, "page"));
  else bits.push(pluralise(Number(doc.chunk_count) || 0, "passage"));
  bits.push(formatDate(doc.created_at));
  if (doc.status && doc.status !== "ready") bits.push(doc.status);
  return bits.filter(Boolean).join(" / ");
}

let documentsVersion = 0;

/** Fetch the document list. The latest request wins. */
async function refreshDocuments() {
  const version = (documentsVersion += 1);
  try {
    const data = await apiJson(`${API}/documents`);
    if (version !== documentsVersion) return;
    state.documents = Array.isArray(data.documents) ? data.documents : [];
    state.documentsStatus = "ready";
    // Forget selected documents that no longer exist.
    for (const id of state.scope) if (!findDoc(id)) state.scope.delete(id);
  } catch (err) {
    if (version !== documentsVersion) return;
    state.documentsStatus = "error";
    state.documentsError = errorText(err, "Could not load your documents.");
  }
  renderDocuments();
}

/** Redraw everything that lists documents. */
function renderDocuments() {
  renderLibrary();
  renderDocumentList();
  renderScope();
  refreshEmptyState();
}

const revealedCards = new Set();

function renderLibrary() {
  const grid = dom.libraryGrid;
  const ready = state.documentsStatus === "ready";
  const count = state.documents.length;
  dom.heroCount.textContent = ready || count ? pluralise(count, "document") : state.documentsStatus === "error" ? "Unavailable" : "Opening";
  if (grid.querySelector(".rename-input")) return; // a rename is in progress
  dom.libraryTools.hidden = !count;
  if (!count) dom.librarySearch.value = "";
  const query = dom.librarySearch.value.trim().toLowerCase();
  grid.classList.toggle("is-compact", Boolean(query));
  if (!query) dom.libraryStatus.textContent = "";

  if (state.documentsStatus === "loading") {
    grid.replaceChildren(...[0, 1, 2].map(() => {
      const item = el("li", "card is-loading");
      item.appendChild(el("div", "cover"));
      return item;
    }));
    dom.libraryStatus.textContent = "Loading your documents";
    return;
  }
  if (state.documentsStatus === "error" && !count) {
    grid.hidden = false;
    const item = el("li", "grid-note");
    item.append(
      el("h3", "", "The library did not open"),
      el("p", "", state.documentsError),
      buttonEl("btn btn-solid", { text: "Try again", onClick: () => { refreshAll(); } }),
    );
    grid.replaceChildren(item);
    dom.libraryStatus.textContent = "";
    return;
  }

  const shown = query
    ? state.documents.filter((doc) => `${doc.title} ${doc.filename}`.toLowerCase().includes(query))
    : state.documents;
  const cards = shown.map(documentCard);
  if (!query) {
    for (const sample of state.samples) if (!sample.ingested) cards.push(sampleCard(sample));
    cards.push(uploadCard(count === 0));
  }
  grid.hidden = Boolean(query) && !shown.length;
  grid.replaceChildren(...cards);
  // Slide in once per card; a redraw after that must not replay the motion.
  cards.forEach((card, i) => {
    const key = card.dataset.key;
    if (!key || revealedCards.has(key)) return;
    revealedCards.add(key);
    card.style.transitionDelay = `${(i % 3) * 0.08}s`;
    reveal(card);
  });
}

function documentCard(doc) {
  const name = docName(doc);
  const card = el("li", "card");
  card.dataset.key = doc.id;
  card.dataset.doc = doc.id;

  const cover = el("div", "cover");
  const art = el("div", "cover-art");
  art.appendChild(coverArt(doc.id));
  const overlay = el("div", "cover-overlay");
  const add = buttonEl("btn quick-add", { text: "Select", onClick: (event) => {
    event.stopPropagation();
    toggleScope(doc.id);
  } });
  overlay.appendChild(add);
  cover.append(art, overlay, el("span", "cover-badge", "Selected"));
  cover.addEventListener("click", () => openReader(doc.id)); // the title below is the keyboard path

  const title = el("h3", "card-title");
  title.appendChild(buttonEl("", { text: name, onClick: () => openReader(doc.id) }));
  title.title = doc.filename || name;

  const actions = el("div", "card-actions");
  const del = buttonEl("text-btn", { text: "Delete" });
  wireDelete(del, name, () => deleteDocument(doc));
  actions.append(
    buttonEl("text-btn", { text: "Open", label: `Open ${name}`, onClick: () => openReader(doc.id) }),
    buttonEl("text-btn rename-btn", { text: "Rename", label: `Rename ${name}`, onClick: () => renameDocument(doc, title, () => {
      dom.libraryGrid.querySelector(`[data-doc="${CSS.escape(doc.id)}"] .rename-btn`)?.focus();
    }) }),
  );
  if (doc.has_file) actions.append(downloadLink("text-btn", doc));
  actions.append(del);
  card.append(cover, title, el("p", "card-meta", docMeta(doc)), actions);
  return card;
}

/** A link that saves the original file. */
function downloadLink(className, doc) {
  const link = el("a", className, "Download");
  link.href = `${API}/documents/${encodeURIComponent(doc.id)}/file`;
  link.download = "";
  link.setAttribute("aria-label", `Download ${docName(doc)}`);
  return link;
}

/** Swap a document's title, in `host`, for a text field. */
function renameDocument(doc, host, refocus) {
  const input = renameField(docName(doc), "Document name", async (title, focusBack) => {
    if (title) {
      suggestionCache.delete(doc.id); // suggested questions mention the title
      const saving = saveTitle("documents", doc.id, title, () => {
        renderDocuments();
        syncReaderHead();
      }, refreshDocuments);
      if (focusBack) refocus();
      await saving;
    } else {
      renderDocuments();
      syncReaderHead();
      if (focusBack) refocus();
    }
  });
  host.replaceChildren(input);
  input.focus();
  input.select();
}

function sampleCard(sample) {
  const card = el("li", "card card-sample");
  card.dataset.key = `sample:${sample.name}`;
  const cover = el("div", "cover");
  const art = el("div", "cover-art");
  art.appendChild(coverArt(`sample ${sample.name}`));
  const overlay = el("div", "cover-overlay");
  const load = buttonEl("btn quick-add", { text: "Load sample", label: `Load sample: ${sample.title}` });
  load.addEventListener("click", () => loadSample(sample.name, load));
  overlay.appendChild(load);
  cover.append(art, overlay, el("span", "cover-badge is-on", "Sample"));
  card.append(cover, el("h3", "card-title", sample.title || sample.name), el("p", "card-note", (sample.description || "Bundled with the app.").replace(/[*_`#]+/g, "")));
  return card;
}

function uploadCard(isFirst) {
  const card = el("li", "card card-upload");
  card.dataset.key = "upload";
  const tile = buttonEl("cover upload-tile", { icon: "plus" });
  tile.append(
    el("span", "upload-tile-title", isFirst ? "Add your first document" : "Add a document"),
    el("span", "upload-tile-hint", "A file, pasted text or a web link"),
  );
  tile.dataset.action = "add";
  card.appendChild(tile);
  return card;
}

/* ---------- searching inside documents ---------------------------------- */

/**
 * Wire a field to passage search. Typing waits a moment, and an answer that
 * arrives after the text has changed is dropped.
 * @param {HTMLInputElement} input
 * @param {{ids: () => string[], show: (results: object[]|null, words: string[], error?: string) => void}} options
 *   `show(null, ...)` means searching, or nothing to search for when `words` is empty
 * @returns {() => void} forget any search in progress
 */
function wireSearch(input, { ids, show }) {
  let version = 0;
  let timer = 0;
  const forget = () => {
    version += 1;
    clearTimeout(timer);
  };
  input.addEventListener("input", () => {
    forget();
    const query = input.value.trim();
    const words = queryWords(query);
    show(null, query.length > 1 ? words : []);
    if (query.length < 2 || !words.length) return;
    const mine = version;
    timer = setTimeout(async () => {
      const params = new URLSearchParams({ q: query, limit: String(SEARCH_LIMIT) });
      for (const id of ids()) params.append("document_ids", id);
      try {
        const data = await apiJson(`${API}/search?${params}`);
        if (mine === version) show(data.results || [], words);
      } catch (err) {
        if (mine === version) show([], words, errorText(err, "Could not search."));
      }
    }, SEARCH_DELAY_MS);
  });
  input.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || !input.value) return;
    event.preventDefault(); // clear the search first; Esc again closes the dialog
    event.stopPropagation();
    input.value = "";
    input.dispatchEvent(new Event("input"));
  });
  return forget;
}

/** One found passage; opens the reader there. */
function resultRow(result, words, showTitle, onOpen) {
  const row = el("li");
  const button = buttonEl("result", { onClick: () => onOpen(result) });
  const place = [showTitle ? result.document_title : "", result.page ? `Page ${result.page}` : "", result.heading || ""].filter(Boolean).join(" / ");
  const text = el("span", "result-text");
  appendMarked(text, String(result.snippet || "").replace(/\s+/g, " ").trim(), words);
  if (place) button.appendChild(el("span", "result-place", place));
  button.appendChild(text);
  row.appendChild(button);
  return row;
}

function showLibraryResults(results, words, error = "") {
  renderLibrary();
  dom.libraryFound.hidden = !words.length;
  if (!words.length) {
    dom.libraryFound.replaceChildren();
    dom.libraryStatus.textContent = "";
    return;
  }
  if (!results) {
    dom.libraryStatus.textContent = "Searching";
    return; // keep the last results until new ones arrive
  }
  const titles = dom.libraryGrid.hidden ? 0 : dom.libraryGrid.children.length;
  dom.libraryStatus.textContent =
    error || (titles || results.length ? `${pluralise(titles, "title")}, ${results.length === SEARCH_LIMIT ? "best " : ""}${pluralise(results.length, "passage")}` : "Nothing in your library matches that.");
  dom.libraryFound.replaceChildren(
    ...results.map((result) => resultRow(result, words, true, (hit) => openReader(hit.document_id, hit.chunk_id, dom.librarySearch.value.trim()))),
  );
}

/** Sidebar rows: a scope checkbox and a button that opens the reader. */
function renderDocumentList() {
  const rows = state.documents.map((doc) => {
    const row = el("li", "side-row");
    const label = el("label", "doc-check");
    const box = el("input");
    box.type = "checkbox";
    box.dataset.doc = doc.id;
    box.addEventListener("change", () => toggleScope(doc.id));
    const mark = el("span", "tick");
    mark.appendChild(iconEl("check"));
    label.append(box, mark, el("span", "side-title", docName(doc)));
    label.title = doc.filename || docName(doc);
    row.append(label, buttonEl("round-btn side-tool", { icon: "book", label: `Open ${docName(doc)}`, onClick: () => openReader(doc.id) }));
    return row;
  });
  if (!rows.length) {
    rows.push(el("li", "side-empty",
      state.documentsStatus === "loading" ? "Loading" : state.documentsStatus === "error" ? state.documentsError : "Nothing here yet. Add a document to begin."));
  }
  dom.docList.replaceChildren(...rows);
}

async function deleteDocument(doc) {
  await apiFetch(`${API}/documents/${encodeURIComponent(doc.id)}`, { method: "DELETE" });
  state.documents = state.documents.filter((item) => item.id !== doc.id);
  if (state.scope.delete(doc.id)) saveScope();
  renderDocuments();
  toast(`Deleted “${docName(doc)}”.`, "ok", 3500);
  dom.librarySearch.closest("section").querySelector(".cta").focus({ preventScroll: true });
  refreshSamples(); // a deleted sample can be loaded again
}

/* ---------- adding a document ------------------------------------------- */

function setUploadProgress(ratio, label) {
  dom.uploadStatus.hidden = false;
  dom.uploadBarFill.style.width = `${Math.round(clamp(ratio, 0, 1) * 100)}%`;
  if (dom.uploadLabel.textContent !== label) dom.uploadLabel.textContent = label;
}

/**
 * Upload one file with real progress reporting. XMLHttpRequest is used because
 * fetch() still cannot report upload progress.
 * @param {File} file
 * @param {string} label shown next to the bar
 * @returns {Promise<object>} created document
 */
function uploadFile(file, label) {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append("file", file, file.name);

    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API}/documents`, true);
    xhr.responseType = "json";
    xhr.timeout = 180_000;

    xhr.upload.addEventListener("progress", (event) => {
      if (event.lengthComputable) setUploadProgress(event.loaded / event.total, label);
    });
    xhr.upload.addEventListener("load", () => setUploadProgress(1, `Reading ${file.name}`));
    xhr.addEventListener("load", () => {
      if (xhr.status >= 200 && xhr.status < 300) resolve(xhr.response || {});
      else reject(new ApiError(messageFromPayload(xhr.response, `Upload failed (${xhr.status}).`), xhr.status));
    });
    xhr.addEventListener("error", () => reject(new ApiError("The connection was lost.", 0)));
    xhr.addEventListener("timeout", () => reject(new ApiError("The upload took too long.", 0)));
    xhr.addEventListener("abort", () => reject(new ApiError("The upload was cancelled.", 0)));

    xhr.send(form);
  });
}

const uploadQueue = [];

/**
 * Upload files one at a time so progress stays legible. One bad file does not
 * stop the rest; files added while an upload runs join the queue.
 * @param {FileList|File[]} files
 */
async function handleFiles(files) {
  uploadQueue.push(...files);
  if (state.uploading || !uploadQueue.length) return;
  state.uploading = true;

  const added = [];
  const failed = [];
  let known = 0;
  for (let n = 1; uploadQueue.length; n += 1) {
    const file = uploadQueue.shift();
    const total = n + uploadQueue.length;
    const label = total > 1 ? `${n} of ${total}: ${file.name}` : file.name;
    setUploadProgress(0, label);
    try {
      const doc = await uploadFile(file, label);
      if (doc.duplicate) known += 1;
      else added.push(doc);
    } catch (err) {
      failed.push(`${file.name}: ${errorText(err, "Upload failed.")}`);
    }
  }
  state.uploading = false;
  dom.uploadStatus.hidden = true;

  await refreshDocuments();
  if (added.length) toast(added.length === 1 ? `Added “${docName(added[0])}”.` : `${added.length} documents added.`, "ok", 4000);
  if (known) toast(known === 1 ? "That document is already in your library." : `${known} documents were already in your library.`, "info", 4000);
  if (failed.length) {
    toast(`${failed.length === 1 ? "One file was" : `${failed.length} files were`} not added.\n${failed.join("\n")}`, "error", 0);
  }
}

/** Show the dialog on the way of adding that is chosen in it. */
function openAdd() {
  dom.addError.hidden = true;
  if (!dom.add.open) dom.add.showModal();
  syncAdd();
}

const addWay = () => dom.add.querySelector("input[name=way]:checked").value;

function syncAdd() {
  const way = addWay();
  for (const pane of dom.add.querySelectorAll("[data-way]")) pane.hidden = pane.dataset.way !== way;
  dom.addSubmit.hidden = way === "file";
  dom.addError.hidden = true;
}

/** Send pasted text or a link. What was typed stays until the server takes it. */
async function submitAdd() {
  const way = addWay();
  if (way === "file") return;
  const field = way === "text" ? dom.addText : dom.addUrl;
  const value = field.value.trim();
  if (!value || dom.addSubmit.disabled) {
    field.focus();
    return;
  }
  const title = dom.addTitle.value.trim();
  const payload = way === "text" ? (title ? { text: value, title } : { text: value }) : { url: /^[a-z][a-z\d+.-]*:/i.test(value) ? value : `https://${value}` };
  const label = dom.addSubmit.textContent;
  dom.addSubmit.disabled = true;
  dom.addSubmit.textContent = way === "text" ? "Adding" : "Reading the page";
  dom.addError.hidden = true;
  try {
    const doc = await postJson(`${API}/documents/${way}`, payload, { timeout: 90_000 });
    field.value = "";
    if (way === "text") dom.addTitle.value = "";
    dom.add.close();
    toast(doc.duplicate ? "That document is already in your library." : `Added “${docName(doc)}”.`, "ok", 4000);
    await refreshDocuments();
  } catch (err) {
    const message = errorText(err, "Could not add that.");
    if (dom.add.open) {
      dom.addError.textContent = message;
      dom.addError.hidden = false;
      field.focus();
    } else {
      toast(`Not added: ${message}`, "error", 0); // the text is still in the dialog
    }
  } finally {
    dom.addSubmit.disabled = false;
    dom.addSubmit.textContent = label;
  }
}

function initAdd() {
  dom.addClose.addEventListener("click", () => dom.add.close());
  dom.add.addEventListener("click", (event) => {
    if (event.target === dom.add) dom.add.close(); // the backdrop
  });
  dom.addForm.addEventListener("change", syncAdd);
  dom.addForm.addEventListener("submit", (event) => {
    event.preventDefault();
    submitAdd();
  });
  dom.addChoose.addEventListener("click", () => dom.fileInput.click());

  dom.fileInput.addEventListener("change", () => {
    dom.add.close();
    handleFiles(Array.from(dom.fileInput.files || []));
    dom.fileInput.value = "";
  });

  // Dropping a file anywhere adds it. `depth` counts nested enter/leave pairs.
  let depth = 0;
  const hasFiles = (event) => Boolean(event.dataTransfer) && Array.from(event.dataTransfer.types).includes("Files");
  const veil = (on) => {
    dom.dropVeil.classList.toggle("is-on", on);
    dom.addChoose.classList.toggle("is-on", on); // the dialog covers the veil
  };
  window.addEventListener("dragenter", (event) => {
    if (!hasFiles(event)) return;
    depth += 1;
    veil(true);
  });
  window.addEventListener("dragover", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
  });
  window.addEventListener("dragleave", (event) => {
    if (!hasFiles(event)) return;
    depth = Math.max(0, depth - 1);
    if (!depth) veil(false);
  });
  window.addEventListener("drop", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    depth = 0;
    veil(false);
    dom.add.close();
    handleFiles(Array.from(event.dataTransfer.files));
  });
}

/* ---------- bundled samples --------------------------------------------- */

const nextSample = () => {
  const pending = state.samples.filter((sample) => !sample.ingested);
  return pending.find((sample) => sample.name === DEMO_SAMPLE) || pending[0] || null;
};

async function refreshSamples() {
  try {
    const data = await apiJson(`${API}/samples`);
    state.samples = Array.isArray(data.samples) ? data.samples : [];
  } catch {
    state.samples = []; // samples are optional
  }
  dom.footerSample.closest("li").hidden = !nextSample();
  renderLibrary();
  refreshEmptyState();
}

/** Ingest a bundled sample; the next one that is not loaded when unnamed. */
async function loadSample(name = nextSample()?.name, button = null) {
  if (!name) return;
  if (button) button.disabled = true;
  const dismiss = toast("Loading the sample", "info", 0);
  try {
    const doc = await postJson(`${API}/documents/sample`, { name }, { timeout: 60_000 });
    await Promise.all([refreshDocuments(), refreshSamples()]);
    toast(`Added “${docName(doc)}”.`, "ok", 4000);
  } catch (err) {
    if (button) button.disabled = false;
    toast(errorText(err, "Could not load the sample."), "error");
  } finally {
    dismiss();
  }
}

/* ==========================================================================
   7. Scope: which documents a question is limited to

   An empty scope means every document. The choice survives a reload.
   ========================================================================== */

function saveScope() {
  writeStore(SCOPE_KEY, JSON.stringify([...state.scope]));
}

function readScope() {
  try {
    const ids = JSON.parse(readStore(SCOPE_KEY) || "[]");
    if (Array.isArray(ids)) state.scope = new Set(ids.filter((id) => typeof id === "string" && id));
  } catch {
    /* unreadable: start with every document */
  }
}

function setScope(ids) {
  state.scope = new Set(ids);
  saveScope();
  renderScope();
  refreshEmptyState();
}

function toggleScope(id) {
  const next = new Set(state.scope);
  if (!next.delete(id)) {
    if (next.size >= MAX_SCOPE) {
      toast(`You can select up to ${MAX_SCOPE} documents.`, "warn");
      renderScope(); // put the checkbox back
      return;
    }
    next.add(id);
  }
  setScope(next);
}

/** Update every place that shows the selection, without redrawing the lists. */
function renderScope() {
  const chosen = state.documents.filter((doc) => state.scope.has(doc.id));
  const count = chosen.length;

  dom.scopeCount.textContent = String(count);
  dom.scopeBtn.setAttribute("aria-label", `Selected documents: ${count}`);

  for (const card of dom.libraryGrid.querySelectorAll("[data-doc]")) {
    const on = state.scope.has(card.dataset.doc);
    card.classList.toggle("is-selected", on);
    const add = card.querySelector(".quick-add");
    // "Remove" here would read as deleting the document; this only changes
    // which documents the questions search.
    add.querySelector("span").textContent = on ? "Deselect" : "Select";
    add.setAttribute("aria-label", `${on ? "Deselect" : "Select"} ${docName(findDoc(card.dataset.doc) || {})}`);
  }
  for (const box of dom.docList.querySelectorAll("input[data-doc]")) box.checked = state.scope.has(box.dataset.doc);

  const everything = state.documents.length === 1 ? "your one document" : `all ${state.documents.length} documents`;
  dom.docsNote.textContent = !state.documents.length ? "" : count ? `Asking ${count} of ${state.documents.length}` : `Asking ${everything}`;

  dom.scopeNote.textContent = count
    ? "Questions use only these documents."
    : state.documents.length
      ? `Nothing is selected, so questions search ${everything}.`
      : "Your library is empty. Add a document first.";
  dom.scopeList.replaceChildren(...chosen.map((doc) => {
    const row = el("li", "side-row");
    row.append(el("span", "side-title", docName(doc)), buttonEl("round-btn side-tool", {
      icon: "close",
      label: `Remove ${docName(doc)}`,
      onClick: () => {
        toggleScope(doc.id);
        dom.scopeClose.focus();
      },
    }));
    return row;
  }));
  dom.scopeClear.hidden = !count;
  dom.scopeAsk.querySelector("span")?.remove();
  dom.scopeAsk.textContent = count ? (count === 1 ? "Ask this" : "Ask these") : "Ask all";

  dom.scopeChips.hidden = !count;
  dom.scopeChips.replaceChildren(...chosen.map((doc) => {
    const chip = buttonEl("chip", { text: docName(doc), label: `Remove ${docName(doc)} from this question`, onClick: () => {
      toggleScope(doc.id);
      dom.input.focus();
    } });
    chip.appendChild(iconEl("close"));
    return chip;
  }));
  dom.input.placeholder = count === 1 ? "Ask this document" : count ? `Ask these ${count} documents` : "Ask a question";
}

function toggleScopePanel(open) {
  if (open === !dom.scopePanel.hidden) return;
  const hadFocus = dom.scopePanel.contains(document.activeElement);
  dom.scopePanel.hidden = !open;
  dom.scopeBtn.setAttribute("aria-expanded", String(open));
  if (open) dom.scopeClose.focus({ preventScroll: true });
  else if (hadFocus) dom.scopeBtn.focus({ preventScroll: true });
}

function initScope() {
  readScope();
  dom.scopeBtn.addEventListener("click", () => toggleScopePanel(dom.scopePanel.hidden));
  dom.scopeClose.addEventListener("click", () => toggleScopePanel(false));
  dom.scopeClear.addEventListener("click", () => {
    setScope([]);
    dom.scopeClose.focus();
  });
  dom.scopeAsk.addEventListener("click", () => {
    toggleScopePanel(false);
    goAsk();
  });
  document.addEventListener("pointerdown", (event) => {
    if (dom.scopePanel.hidden || dom.scopePanel.contains(event.target) || dom.scopeBtn.contains(event.target)) return;
    toggleScopePanel(false);
  });
}

/* ==========================================================================
   8. Document reader
   ========================================================================== */

const READER_PAGE = 20;
/** The open document and the window [from, to) of passages on screen. */
let reader = { version: 0, id: "", from: 0, to: 0, total: 0, busy: false, words: [] };

/**
 * Open a document, at one passage when `chunkId` is given.
 * @param {string} documentId
 * @param {string} [chunkId]
 * @param {string} [query] words to mark in the text
 */
async function openReader(documentId, chunkId = "", query = "") {
  const version = reader.version + 1;
  forgetFind();
  if (reader.id !== documentId || !dom.reader.open) {
    dom.readerFind.value = "";
    showReaderResults(null, []);
  }
  toggleReaderResults(false);
  reader = { version, id: documentId, from: 0, to: 0, total: 0, busy: false, words: queryWords(query) };
  const doc = findDoc(documentId);
  syncReaderHead();
  dom.readerPos.textContent = "";
  dom.readerAsk.disabled = !doc;
  dom.readerBody.replaceChildren(el("p", "reader-note", "Opening"));
  if (!dom.reader.open) dom.reader.showModal();

  let data;
  let missing = false;
  try {
    try {
      data = await fetchPassages(chunkId ? `around=${encodeURIComponent(chunkId)}` : "offset=0");
    } catch (err) {
      if (!chunkId || err.status !== 404) throw err;
      missing = true; // the passage is gone; the document may still be there
      data = await fetchPassages("offset=0");
    }
  } catch (err) {
    if (version !== reader.version) return;
    const gone = err.status === 404;
    const note = el("p", "reader-note", gone ? "This document is no longer in your library." : errorText(err, "Could not open this document."));
    dom.readerBody.replaceChildren(note);
    if (!gone) dom.readerBody.appendChild(buttonEl("btn btn-line", { text: "Try again", onClick: () => openReader(documentId, chunkId, query) }));
    return;
  }
  if (version !== reader.version) return;

  if (!doc) {
    dom.readerTitle.textContent = docName(data.document);
    dom.readerMeta.textContent = docMeta(data.document);
    dom.readerAsk.disabled = false;
  }
  const list = el("ol", "passages");
  list.append(...data.chunks.map(passageEl));
  reader.from = data.offset;
  reader.to = data.offset + data.chunks.length;
  reader.total = data.total;
  dom.readerBody.replaceChildren(list);
  if (missing) dom.readerBody.prepend(el("p", "reader-note", "That passage is no longer in this document. Here is the beginning."));
  if (!data.chunks.length) list.replaceWith(el("p", "reader-note", "This document has no readable text."));
  syncReaderPager();
  dom.readerBody.scrollTop = 0;

  const target = chunkId && Array.from(list.children).find((item) => item.dataset.chunk === chunkId);
  if (target) {
    target.classList.add("is-target");
    target.tabIndex = -1;
    target.focus({ preventScroll: true });
    target.scrollIntoView({ block: "center" });
  } else {
    dom.readerBody.focus({ preventScroll: true });
  }
}

/** Title, details and tools of the open document, from the library's copy. */
function syncReaderHead() {
  const doc = findDoc(reader.id);
  dom.readerTitle.textContent = doc ? docName(doc) : "Document";
  dom.readerMeta.textContent = doc ? docMeta(doc) : "";
  dom.readerRename.hidden = !doc;
  dom.readerDownload.replaceChildren(...(doc?.has_file ? [downloadLink("text-btn", doc)] : []));
}

function toggleReaderResults(on) {
  hidePassageAsk(); // the passages it pointed at may now be hidden
  dom.readerResults.hidden = !on;
  dom.readerBody.hidden = on;
  dom.readerPos.hidden = on;
  dom.readerFound.setAttribute("aria-expanded", String(on));
}

function showReaderResults(results, words, error = "") {
  dom.readerFound.hidden = !words.length;
  if (!words.length) {
    dom.readerResults.replaceChildren();
    toggleReaderResults(false);
    return;
  }
  if (!results) {
    dom.readerFound.textContent = "Searching";
    return;
  }
  dom.readerFound.textContent = error ? "Try again" : results.length ? (results.length === SEARCH_LIMIT ? `Best ${SEARCH_LIMIT}` : pluralise(results.length, "result")) : "No results";
  dom.readerResults.replaceChildren(
    ...(results.length
      ? results.map((result) => resultRow(result, words, false, (hit) => openReader(hit.document_id, hit.chunk_id, dom.readerFind.value)))
      : [el("li", "reader-note", error || "No passage in this document has those words.")]),
  );
  toggleReaderResults(true);
}

let forgetFind = () => {};

const fetchPassages = (query) =>
  apiJson(`${API}/documents/${encodeURIComponent(reader.id)}/chunks?limit=${READER_PAGE}&${query}`);

function passageEl(chunk) {
  const item = el("li", "passage");
  item.dataset.chunk = chunk.id;
  const where = [chunk.page ? `Page ${chunk.page}` : "", chunk.heading || ""].filter(Boolean).join(" / ");
  if (where) item.appendChild(el("p", "passage-where", where));
  const text = el("p", "passage-text");
  appendMarked(text, chunk.text, reader.words);
  item.appendChild(text);
  return item;
}

function syncReaderPager() {
  for (const old of dom.readerBody.querySelectorAll(".reader-more")) old.remove();
  if (reader.from > 0) dom.readerBody.prepend(buttonEl("btn btn-line reader-more", { text: "Load earlier", onClick: () => loadPassages(-1) }));
  if (reader.to < reader.total) dom.readerBody.append(buttonEl("btn btn-line reader-more", { text: "Load more", onClick: () => loadPassages(1) }));
  dom.readerPos.textContent = reader.total ? `${reader.from + 1} to ${reader.to} of ${reader.total}` : "";
}

/** @param {1|-1} direction */
async function loadPassages(direction) {
  if (reader.busy) return;
  const { version } = reader;
  reader.busy = true;
  const offset = direction > 0 ? reader.to : Math.max(0, reader.from - READER_PAGE);
  try {
    const data = await fetchPassages(`offset=${offset}`);
    if (version !== reader.version) return;
    const list = dom.readerBody.querySelector(".passages");
    const chunks = direction > 0 ? data.chunks : data.chunks.slice(0, reader.from - offset);
    const items = chunks.map(passageEl);
    const height = dom.readerBody.scrollHeight;
    const top = dom.readerBody.scrollTop;
    if (direction > 0) {
      list.append(...items);
      reader.to += items.length;
    } else {
      list.prepend(...items);
      reader.from = offset;
    }
    reader.total = data.total;
    syncReaderPager();
    // Keep the text being read where it was when passages arrive above it.
    dom.readerBody.scrollTop = direction > 0 ? top : top + dom.readerBody.scrollHeight - height;
    const next = direction > 0 ? items[0] : items[items.length - 1];
    if (next) {
      next.tabIndex = -1;
      next.focus({ preventScroll: true });
    }
  } catch (err) {
    if (version === reader.version) dom.readerPos.textContent = errorText(err, "Could not load more.");
  } finally {
    if (version === reader.version) reader.busy = false;
  }
}

/* ---------- asking about a selected passage ----------------------------- */

const MAX_QUOTE_CHARS = 400;
let quoted = ""; // the text the floating button would ask about

function hidePassageAsk() {
  dom.passageAsk.hidden = true;
  quoted = "";
}

/** The passage a point of a selection sits in, if any. */
function passageOf(node) {
  const host = node && (node.nodeType === 1 ? node : node.parentElement);
  return host?.closest?.(".passage") || null;
}

/**
 * Raise "Ask about this" over the selected words, or take it away. Either end
 * of the selection is enough: a paragraph selected by three clicks reaches
 * past the passage it started in.
 */
function syncPassageAsk() {
  const selection = window.getSelection();
  const text = selection ? selection.toString().replace(/\s+/g, " ").trim() : "";
  const inReader =
    text.length > 1 &&
    Boolean(passageOf(selection.anchorNode) || passageOf(selection.focusNode) || passageOf(selection.getRangeAt(0).commonAncestorContainer));
  if (!inReader) {
    hidePassageAsk();
    return;
  }
  const box = selection.getRangeAt(0).getBoundingClientRect();
  if (!box.width && !box.height) {
    hidePassageAsk();
    return;
  }
  quoted = text;
  dom.passageAsk.hidden = false;
  const { offsetWidth: width, offsetHeight: height } = dom.passageAsk;
  const above = box.top - height - 8;
  dom.passageAsk.style.left = `${Math.round(clamp(box.left + box.width / 2 - width / 2, 8, Math.max(8, window.innerWidth - width - 8)))}px`;
  dom.passageAsk.style.top = `${Math.round(clamp(above < 8 ? box.bottom + 8 : above, 8, Math.max(8, window.innerHeight - height - 8)))}px`;
}

/** Take the quote to the composer, with the question limited to this document. */
function askAboutQuote() {
  const quote = quoted.slice(0, MAX_QUOTE_CHARS);
  const documentId = reader.id;
  hidePassageAsk();
  if (!quote || !documentId) return;
  setScope([documentId]);
  dom.reader.close();
  goAsk();
  dom.input.value = `About this passage: “${quote}${quoted.length > MAX_QUOTE_CHARS ? "…" : ""}”\n\n`;
  autoGrowInput();
  updateSendState();
  dom.input.focus();
  dom.input.setSelectionRange(dom.input.value.length, dom.input.value.length);
}

function initPassageAsk() {
  for (const type of ["mouseup", "touchend", "keyup"]) {
    dom.readerBody.addEventListener(type, () => setTimeout(syncPassageAsk, 0));
  }
  dom.readerBody.addEventListener("pointerdown", hidePassageAsk);
  dom.readerBody.addEventListener("scroll", hidePassageAsk, { passive: true });
  dom.passageAsk.addEventListener("click", askAboutQuote);
}

function initReader() {
  initPassageAsk();
  forgetFind = wireSearch(dom.readerFind, { ids: () => [reader.id], show: showReaderResults });
  dom.readerFound.addEventListener("click", () => toggleReaderResults(dom.readerResults.hidden));
  dom.readerRename.addEventListener("click", () => {
    const doc = findDoc(reader.id);
    if (doc) renameDocument(doc, dom.readerTitle, () => dom.readerRename.focus());
  });
  dom.readerClose.addEventListener("click", () => dom.reader.close());
  dom.reader.addEventListener("click", (event) => {
    if (event.target === dom.reader) dom.reader.close(); // the backdrop
  });
  dom.reader.addEventListener("close", () => {
    reader.version += 1; // drop anything still loading
    forgetFind();
    hidePassageAsk();
  });
  dom.readerAsk.addEventListener("click", () => {
    setScope([reader.id]);
    dom.reader.close();
    goAsk();
  });
}

/* ==========================================================================
   9. Conversations: list, rename, delete, replay, export
   ========================================================================== */

let listVersion = 0;

/** Fetch the conversation list that backs the sidebar. The latest request wins. */
async function refreshConversations() {
  const version = (listVersion += 1);
  try {
    const data = await apiJson(`${API}/conversations`);
    if (version !== listVersion) return;
    state.conversations = Array.isArray(data.conversations) ? data.conversations : [];
  } catch {
    /* history is a convenience: keep the list we have */
  }
  renderConversations();
}

function renderConversations() {
  if (dom.chatList.querySelector(".rename-input")) return; // a rename is in progress
  dom.chatFilter.hidden = state.conversations.length <= CHAT_FILTER_OVER;
  if (dom.chatFilter.hidden) dom.chatFilter.value = "";
  const query = dom.chatFilter.value.trim().toLowerCase();
  const shown = state.conversations.filter((item) => (item.title || "").toLowerCase().includes(query));
  const rows = shown.map((conversation) => {
    const title = conversation.title || "Untitled chat";
    const row = el("li", "side-row");
    row.dataset.chat = conversation.id;
    const link = el("a", "side-link");
    link.href = `#/ask/${encodeURIComponent(conversation.id)}`;
    link.title = title;
    link.appendChild(el("span", "side-title", title));
    if (conversation.id === state.conversationId) link.setAttribute("aria-current", "true");
    link.addEventListener("click", () => closeDrawer());
    const del = buttonEl("round-btn side-tool", { icon: "trash" });
    wireDelete(del, title, () => deleteConversation(conversation));
    row.append(
      link,
      buttonEl("round-btn side-tool", { icon: "edit", label: `Rename ${title}`, onClick: () => renameConversation(row, conversation) }),
      del,
    );
    return row;
  });
  if (!rows.length) rows.push(el("li", "side-empty", query ? "No chat has that name." : "Your chats will be kept here."));
  dom.chatList.replaceChildren(...rows);

  const current = state.conversations.find((item) => item.id === state.conversationId);
  if (current) setChatTitle(current.title);
}

function setChatTitle(title) {
  dom.chatTitle.textContent = title || "New chat";
  dom.chatTitle.title = dom.chatTitle.textContent;
  document.title = document.documentElement.dataset.view === "ask" ? `${dom.chatTitle.textContent} - DocuChat` : "DocuChat";
}

/** Swap a sidebar row for a text field. */
function renameConversation(row, conversation) {
  const input = renameField(conversation.title || "", "Chat name", (title, refocus) => {
    if (title) saveTitle("conversations", conversation.id, title, renderConversations, refreshConversations);
    else renderConversations();
    if (refocus) dom.chatList.querySelector(`[data-chat="${CSS.escape(conversation.id)}"] button`)?.focus();
  });
  row.replaceChildren(input);
  input.focus();
  input.select();
}

async function deleteConversation(conversation) {
  if (conversation.id === state.conversationId && state.streaming) {
    stopStreaming(); // or the server would store the answer in a deleted chat
    await state.turn;
    await sleep(400); // the server saves the stopped answer; delete after that
  }
  await apiFetch(`${API}/conversations/${encodeURIComponent(conversation.id)}`, { method: "DELETE" });
  state.conversations = state.conversations.filter((item) => item.id !== conversation.id);
  if (conversation.id === state.conversationId) {
    resetThread();
    history.replaceState(null, "", "#/ask");
  }
  renderConversations();
  refreshConversations(); // supersedes any list requested before the delete
  dom.newChat.focus({ preventScroll: true });
  toast("Chat deleted.", "ok", 3000);
}

/** Point the app (and every Ask link) at a conversation; null for a new one. */
function setConversation(id) {
  state.conversationId = id;
  const hash = id ? `#/ask/${encodeURIComponent(id)}` : "#/ask";
  for (const link of document.querySelectorAll("[data-ask-link]")) link.setAttribute("href", hash);
  // The first answer of a new chat gives it an address, so a refresh returns here.
  if (id && document.documentElement.dataset.view === "ask" && location.hash !== hash) history.replaceState(null, "", hash);
}

/** Empty the thread and detach any answer still arriving. */
function resetThread() {
  abandonRequest();
  state.threadVersion += 1;
  state.turns = [];
  state.lastAsk = null;
  state.opening = false;
  state.messageCount = 0;
  state.pinned = true;
  dom.thread.replaceChildren();
  dom.jumpBtn.hidden = true;
  setConversation(null);
  setChatTitle("");
  refreshEmptyState();
  refreshTurnTools();
  updateSendState();
}

/**
 * Reopen a stored conversation: replay its messages and citations, every page.
 * @param {string} conversationId
 */
async function loadConversation(conversationId) {
  resetThread();
  const version = state.threadVersion;
  state.opening = true;
  setConversation(conversationId);
  renderConversations(); // highlight the choice at once
  dom.thread.replaceChildren(el("p", "thread-note", "Opening chat"));
  updateSendState();

  const messages = [];
  let conversation;
  try {
    do {
      conversation = await apiJson(`${API}/conversations/${encodeURIComponent(conversationId)}?limit=200&offset=${messages.length}`);
      if (version !== state.threadVersion) return; // another chat was opened meanwhile
      messages.push(...conversation.messages);
    } while (conversation.has_more && conversation.messages.length);
  } catch (err) {
    if (version !== state.threadVersion) return;
    const gone = err.status === 404;
    resetThread();
    if (gone) {
      history.replaceState(null, "", "#/ask");
      toast("That chat no longer exists.", "warn");
      refreshConversations();
    } else {
      // Keep the address so a reload can try again.
      const note = el("div", "thread-note");
      note.append(el("p", "", errorText(err, "Could not open that chat.")), buttonEl("btn btn-line btn-small", { text: "Try again", onClick: () => loadConversation(conversationId) }));
      dom.thread.replaceChildren(note);
    }
    return;
  }

  state.opening = false;
  setLiveRegion(true); // do not read out the whole history
  dom.thread.replaceChildren();
  for (const [index, message] of messages.entries()) {
    if (message.role === "user") {
      appendUserMessage(message.content || "");
      state.lastAsk = { question: message.content || "", documentIds: null };
    } else {
      const citations = Array.isArray(message.citations) ? message.citations : [];
      const shell = createAssistantShell();
      dom.thread.appendChild(shell.root);
      shell.setAnswer(message.content || "");
      shell.finish({ citations, message_id: message.id }, index === messages.length - 1);
    }
  }
  setChatTitle(conversation.title);
  refreshEmptyState();
  refreshTurnTools();
  updateSendState();
  scrollToBottom(true);
  requestAnimationFrame(() => setLiveRegion(false));
  if (!drawerIsModal()) dom.input.focus({ preventScroll: true });
}

/** Save what is on screen as a Markdown file, sources included. */
function exportChat() {
  const title = dom.chatTitle.textContent;
  const parts = [`# ${title}`];
  for (const turn of state.turns) {
    parts.push(turn.role === "user" ? `## Question\n\n${turn.content}` : `## Answer\n\n${turn.content}`);
    if (turn.citations?.length) {
      const lines = turn.citations.map((citation) => {
        const place = [citation.document_title, citation.page ? `page ${citation.page}` : "", citation.heading].filter(Boolean).join(", ");
        const quote = String(citation.snippet || "").replace(/\s+/g, " ").trim();
        return `- [${citation.index}] ${place}${quote ? `\n  > ${quote}` : ""}`;
      });
      parts.push(`### Sources\n\n${lines.join("\n")}`);
    }
  }
  const url = URL.createObjectURL(new Blob([`${parts.join("\n\n")}\n`], { type: "text/markdown;charset=utf-8" }));
  const link = el("a");
  link.href = url;
  link.download = `${title.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "-").replace(/^-|-$/g, "").slice(0, 60) || "chat"}.md`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/* ==========================================================================
   10. Answer rendering
   ========================================================================== */

function indexCitations(citations) {
  const byIndex = new Map();
  for (const citation of citations || []) {
    if (citation && Number.isFinite(Number(citation.index))) byIndex.set(Number(citation.index), citation);
  }
  return byIndex;
}

const LIST_ITEM = /^(\s*)(?:([-*+•])|(\d{1,3})[.)])\s+(.*)$/;
const HEADING = /^#{1,6}\s+(.*?)\s*#*$/;

/**
 * Split answer text into blocks: paragraphs, headings and lists.
 * `start` is the offset of the block, so a stream can resume at the last one.
 * @param {string} text
 * @returns {Array<{kind: "p"|"h"|"list", start: number, lines: string[]}>}
 */
function splitBlocks(text) {
  const blocks = [];
  let block = null; // the block that the next line may continue
  let gap = false; // a blank line came before this one
  let offset = 0;
  for (const line of text.split("\n")) {
    const start = offset;
    offset += line.length + 1;
    if (!line.trim()) {
      gap = true;
      continue;
    }
    const item = LIST_ITEM.exec(line);
    const heading = HEADING.exec(line);
    const continuesList =
      block?.kind === "list" && !heading && (item ? item[1].length > 0 || Boolean(item[3]) === block.ordered : !gap || /^\s{2,}/.test(line));
    if (continuesList || (block?.kind === "p" && !gap && !item && !heading)) {
      block.lines.push(line);
    } else {
      block = heading
        ? { kind: "h", start, lines: [heading[1]] }
        : { kind: item ? "list" : "p", start, lines: [line], ordered: Boolean(item?.[3]) };
      blocks.push(block);
    }
    gap = false;
  }
  return blocks;
}

/** @returns {HTMLElement} */
function renderBlock(block, byIndex) {
  if (block.kind === "list") return renderList(block.lines, byIndex);
  const node = el(block.kind === "h" ? "h3" : "p");
  block.lines.forEach((line, i) => {
    if (i) node.appendChild(el("br"));
    appendInline(node, line.trimEnd(), byIndex);
  });
  return node;
}

/** Build a list, nesting items by their indentation. */
function renderList(lines, byIndex) {
  const stack = []; // open lists, outermost first: {indent, list}
  for (const line of lines) {
    const match = LIST_ITEM.exec(line);
    if (!match) {
      const item = stack[stack.length - 1].list.lastElementChild;
      item.appendChild(el("br"));
      appendInline(item, line.trim(), byIndex);
      continue;
    }
    const indent = match[1].length;
    while (stack.length > 1 && indent < stack[stack.length - 1].indent) stack.pop();
    let top = stack[stack.length - 1];
    if (!top || indent > top.indent + 1) {
      const list = el(match[3] ? "ol" : "ul");
      if (match[3]) list.start = Number(match[3]);
      if (top) top.list.lastElementChild.appendChild(list);
      top = { indent, list };
      stack.push(top);
    }
    const item = el("li");
    appendInline(item, match[4], byIndex);
    top.list.appendChild(item);
  }
  return stack[0].list;
}

// `code`, **bold**, *italic*, _italic_ and [1, 2]. The backend keeps grouped
// markers, so each index in a group becomes its own chip.
const INLINE =
  /`([^`\n]+)`|\*\*([^\s*](?:.*?[^\s])??)\*\*|\*([^\s*](?:[^*\n]*[^\s*])?)\*|_([^\s_](?:[^_\n]*[^\s_])?)_(?!\w)|\[\s*(-?\d+(?:\s*,\s*-?\d+)*)\s*\]/g;

/** Append one line of text, turning inline marks into elements. Never parses HTML. */
function appendInline(parent, line, byIndex) {
  const pattern = new RegExp(INLINE); // own lastIndex: this function recurses
  let cursor = 0;
  let match;
  while ((match = pattern.exec(line)) !== null) {
    const [whole, code, bold, star, underscore, cites] = match;
    // "2*3*4" and "snake_case_name" are not emphasis.
    if ((star || underscore) && /\w/.test(line[match.index - 1] || "")) {
      pattern.lastIndex = match.index + 1;
      continue;
    }
    if (match.index > cursor) parent.append(line.slice(cursor, match.index));
    if (cites) {
      for (const part of cites.split(",")) {
        const index = Number(part.trim());
        parent.appendChild(buildCitationChip(index, byIndex.get(index)));
      }
    } else if (code) {
      parent.appendChild(el("code", "", code));
    } else {
      const node = el(bold ? "strong" : "em");
      appendInline(node, bold || star || underscore, byIndex);
      parent.appendChild(node);
    }
    cursor = match.index + whole.length;
  }
  if (cursor < line.length) parent.append(line.slice(cursor));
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
 * Map a cosine similarity onto a bar width. Relevant passages cluster around
 * 0.3-0.8, so the bar is scaled over that band: a mid-range score fills half
 * the bar instead of looking like a failure.
 */
function relevanceBar(score) {
  return Math.round(clamp((score - 0.25) / 0.6, 0, 1) * 100);
}

/** The collapsible "Sources" panel for one answer. */
function buildSourcesPanel(citations) {
  const details = el("details", "sources");
  const summary = el("summary");
  summary.append(iconEl("chevron"), el("span", "", pluralise(citations.length, "source")));
  const list = el("div", "source-list");
  list.append(...citations.map(buildSourceCard));
  details.append(summary, list);
  return details;
}

/** One source: title, location, relevance bar, snippet, link to the passage. */
function buildSourceCard(citation) {
  const card = el("article", "source-card");
  card.dataset.citeIndex = String(citation.index);
  card.setAttribute("aria-label", `Source ${citation.index}`);

  const main = el("div", "source-main");
  main.appendChild(el("p", "source-title", citation.document_title || "Document"));
  const place = [citation.page ? `Page ${citation.page}` : "", citation.heading || ""].filter(Boolean).join(" / ");
  if (place) main.appendChild(el("p", "source-loc", place));

  const snippetText = String(citation.snippet || "").trim();
  main.appendChild(el("p", "source-snippet", snippetText || "No preview available."));

  const score = clamp(Number(citation.score) || 0, 0, 1);
  const foot = el("div", "source-foot");
  foot.appendChild(buttonEl("text-btn", { text: "Open in document", onClick: () => openReader(citation.document_id, citation.chunk_id) }));
  if (snippetText.length > 220) {
    const more = buttonEl("text-btn", { text: "Show more" });
    more.addEventListener("click", () => {
      more.firstChild.textContent = card.classList.toggle("is-open") ? "Show less" : "Show more";
    });
    foot.appendChild(more);
  }
  const relevance = el("span", "score");
  const fill = el("span");
  fill.style.width = `${relevanceBar(score)}%`;
  const track = el("span", "score-track");
  track.appendChild(fill);
  relevance.append("Match", track);
  relevance.title = `Similarity ${score.toFixed(2)}`; // a raw cosine, so not shown as a percentage
  foot.appendChild(relevance);
  main.appendChild(foot);

  card.append(el("span", "source-index", String(citation.index)), main);
  return card;
}

/** Scroll to a source card, expand its panel and flash it. */
function revealSource(messageRoot, index) {
  const card = messageRoot.querySelector(`.source-card[data-cite-index="${index}"]`);
  if (!card) {
    toast(`Source ${index} was not retrieved for this answer.`, "warn", 3200);
    return;
  }
  messageRoot.querySelector(".sources").open = true;
  const [view, box] = [dom.messages.getBoundingClientRect(), card.getBoundingClientRect()];
  glideTo(dom.messages.scrollTop + box.top - view.top - Math.max(16, (view.height - box.height) / 2), dom.messages);
  card.classList.add("is-target");
  card.tabIndex = -1;
  card.focus({ preventScroll: true });
  clearTimeout(card._flash);
  card._flash = setTimeout(() => card.classList.remove("is-target"), 2200);
}

/**
 * How much of a streaming answer can be drawn now: never a half-written
 * "[1, 2" marker, a list bullet without its text, or a dangling "*".
 */
function streamable(text) {
  return text
    .replace(/\[[\d\s,-]*$/, "")
    .replace(/(^|\n)\s*(?:[-*+•]|\d{1,3}[.)]?|#{1,6})\s*$/, "$1")
    .replace(/[*_`]+$/, "")
    .trimEnd();
}

/** Close bold or code that the stream has opened but not finished. */
function closeMarks(text) {
  const line = text.slice(text.lastIndexOf("\n") + 1);
  const odd = (mark) => line.split(mark).length % 2 === 0;
  return text + (odd("`") ? "`" : "") + (odd("**") ? "**" : "");
}

/** What is being read while the answer has not started: "Reading X, pages 2, 15". */
function readingLine(citations) {
  const pages = new Map(); // title -> its pages, in the order found
  for (const { document_title: title, page } of citations) {
    const seen = pages.get(title) || new Set();
    if (page) seen.add(page);
    pages.set(title, seen);
  }
  const [title, found] = [...pages][0];
  const numbers = [...found].sort((a, b) => a - b);
  const where = numbers.length ? `, ${numbers.length > 1 ? "pages" : "page"} ${numbers.join(", ")}` : "";
  const more = pages.size > 1 ? ` and ${pluralise(pages.size - 1, "other document")}` : "";
  return `Reading ${title}${where}${more}`;
}

/**
 * Create the assistant message shell and return its handle.
 * @returns {object} setCitations/appendToken/setAnswer/finish/fail/cancel
 */
function createAssistantShell() {
  const root = el("article", "msg msg-assistant");
  root.dataset.msgId = `m${(state.messageCount += 1)}`;
  root.setAttribute("aria-label", "Answer");

  const statusHost = el("div");
  const body = el("div", "answer");
  body.setAttribute("aria-busy", "true");
  const dots = el("span", "thinking");
  dots.append(el("span"), el("span"), el("span"));
  const reading = el("span", "reading", "Looking through your documents");
  body.append(dots, reading);
  const sourcesHost = el("div");
  const actions = el("div", "msg-actions");
  root.append(statusHost, body, sourcesHost, actions);

  let text = "";
  let citations = [];
  let byIndex = new Map();
  let streaming = true;
  let rafId = 0;
  let messageId = null;

  // Incremental painting: blocks before the last one are final and never
  // touched again; only the block being written is redrawn on each frame.
  let tailStart = 0; // offset of the last block in `text`
  let tailNode = null;
  let fullPaint = true;
  const caret = el("span", "caret");
  caret.setAttribute("aria-hidden", "true");

  function paint() {
    rafId = 0;
    if (!text) return;
    if (fullPaint) {
      body.replaceChildren();
      tailStart = 0;
      tailNode = null;
      fullPaint = false;
    }
    const tail = text.slice(tailStart);
    const blocks = splitBlocks(streaming ? closeMarks(streamable(tail)) : tail);
    if (blocks.length) {
      const nodes = blocks.map((block) => renderBlock(block, byIndex));
      if (tailNode) tailNode.replaceWith(...nodes);
      else body.append(...nodes);
      tailNode = nodes[nodes.length - 1];
      tailStart += blocks[blocks.length - 1].start;
    }
    if (streaming) {
      const spots = tailNode ? [tailNode, ...tailNode.querySelectorAll("li")] : [body];
      spots[spots.length - 1].appendChild(caret);
    } else {
      caret.remove();
    }
    if (state.pinned) scrollToBottom();
  }

  function schedule() {
    if (!rafId) rafId = requestAnimationFrame(paint);
  }

  /** Stop streaming and draw whatever text there is, once, from scratch. */
  function settle() {
    streaming = false;
    if (rafId) cancelAnimationFrame(rafId);
    fullPaint = true;
    paint();
    body.setAttribute("aria-busy", "false");
  }

  function setStatus(message) {
    const badge = el("p", "answer-status");
    badge.append(iconEl("alert"), el("span", "", message));
    statusHost.replaceChildren(badge);
  }

  function renderActions(note = "") {
    actions.replaceChildren();
    const copy = buttonEl("round-btn", { icon: "copy", label: "Copy answer" });
    copy.addEventListener("click", async () => {
      const ok = await copyText(text);
      if (!ok) {
        toast("Could not copy. Select the answer and copy it by hand.", "error");
        return;
      }
      copy.replaceChildren(iconEl("check"));
      copy.setAttribute("aria-label", "Copied");
      setTimeout(() => {
        copy.replaceChildren(iconEl("copy"));
        copy.setAttribute("aria-label", "Copy answer");
      }, 1800);
    });
    actions.appendChild(copy);

    if (messageId) {
      const up = buttonEl("round-btn", { icon: "thumb-up", label: "Good answer" });
      const down = buttonEl("round-btn", { icon: "thumb-down", label: "Bad answer" });
      const send = async (rating, chosen) => {
        up.disabled = true;
        down.disabled = true;
        chosen.classList.add("is-on");
        try {
          await postJson(`${API}/feedback`, { message_id: messageId, rating, comment: null });
          toast("Thanks, feedback saved.", "ok", 2600);
        } catch (err) {
          chosen.classList.remove("is-on");
          up.disabled = false;
          down.disabled = false;
          toast(errorText(err, "Could not send feedback."), "error");
        }
      };
      up.addEventListener("click", () => send("up", up));
      down.addEventListener("click", () => send("down", down));
      actions.append(up, down);
    }
    actions.appendChild(el("span", "msg-meta", note));
  }

  /** Replaces this message with a new try, unless the retry is refused. */
  function retryButton(onRetry) {
    return buttonEl("btn btn-line btn-small", { text: "Try again", onClick: () => {
      if (onRetry()) root.remove();
    } });
  }

  return {
    root,

    setCitations(list) {
      citations = Array.isArray(list) ? list : [];
      byIndex = indexCitations(citations);
      fullPaint = true; // chips already on screen pick up their titles
      if (!text && citations.length) reading.textContent = readingLine(citations);
      schedule();
    },

    appendToken(chunk) {
      text += chunk;
      schedule();
    },

    /** Replace the whole answer. */
    setAnswer(value) {
      text = String(value ?? "");
      fullPaint = true;
      schedule();
    },

    /**
     * Finish the message from a final payload.
     * @param {object} payload done-event, ChatResponse or stored message
     * @param {boolean} [followUps] offer suggested next questions
     */
    finish(payload = {}, followUps = true) {
      if (Array.isArray(payload.citations)) {
        citations = payload.citations;
        byIndex = indexCitations(citations);
      }
      if (typeof payload.message_id === "string") messageId = payload.message_id;
      if (payload.conversation_id) setConversation(payload.conversation_id);
      if (!text) text = "No answer came back.";
      settle();

      const refused = Boolean(payload.refused) || REFUSAL_RE.test(text.trim());
      if (refused) {
        body.classList.add("is-refused");
        setStatus("Not in your documents");
      }
      // A refusal used no passage, so listing the retrieved ones would claim
      // grounding the answer does not have.
      const shown = refused ? [] : citations;
      sourcesHost.replaceChildren(...(shown.length ? [buildSourcesPanel(shown)] : []));

      const notes = [];
      // A greeting has no sources and nothing to warn about; an answer that
      // cites passages but failed the grounding check does.
      if (payload.grounded === false && !refused && shown.length) notes.push("Check the sources");
      if (payload.degraded && shown.length) notes.push("Basic mode");
      const latency = Number(payload.latency_ms);
      if (latency >= 1000) notes.push(`${(latency / 1000).toFixed(1)} s`);
      renderActions(notes.join(" / "));
      state.turns.push({ role: "assistant", content: text, citations: shown });
      if (followUps) offerFollowUps(root, shown);
      if (state.pinned) scrollToBottom();
    },

    /** Render an error inside the message, with a retry action. */
    fail(message, onRetry) {
      text = "";
      settle();
      setStatus("No answer");
      body.replaceChildren(el("p", "", message));
      actions.replaceChildren(retryButton(onRetry));
    },

    /** Mark a finished message as only part of the answer. */
    cutShort(onRetry) {
      renderActions("Cut short");
      const turn = state.turns[state.turns.length - 1];
      actions.appendChild(retryButton(() => {
        const sent = onRetry();
        if (sent) state.turns = state.turns.filter((item) => item !== turn);
        return sent;
      }));
    },

    /** Keep the partial text of an answer the user stopped. */
    cancel(record) {
      if (!text) {
        if (rafId) cancelAnimationFrame(rafId);
        root.remove();
        return;
      }
      settle();
      renderActions("Stopped");
      if (record) state.turns.push({ role: "assistant", content: text, citations: [] });
    },
  };
}

/**
 * Copy text. Always settles, so the button can always say what happened.
 *
 * The old command goes first: it answers at once while the click still counts
 * as a user gesture. writeText() can stay pending for good when the page is
 * not focused or a permission prompt waits, so it gets one second.
 * @param {string} value
 * @returns {Promise<boolean>}
 */
async function copyText(value) {
  const focused = document.activeElement;
  const area = el("textarea", "sr-only");
  area.value = value;
  document.body.appendChild(area);
  area.select();
  let copied = false;
  try {
    copied = document.execCommand("copy");
  } catch {
    /* not supported: use the clipboard API */
  }
  area.remove();
  focused?.focus({ preventScroll: true });
  if (copied || !navigator.clipboard) return copied;
  return Promise.race([
    navigator.clipboard.writeText(value).then(() => true, () => false),
    new Promise((resolve) => setTimeout(() => resolve(false), 1000)),
  ]);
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
 * Append the user's message.
 * @param {string} question
 * @param {string[]|null} [documentIds] the documents it was limited to
 */
function appendUserMessage(question, documentIds = null) {
  dom.thread.querySelector(".empty")?.remove();
  for (const old of dom.thread.querySelectorAll(".followups")) old.remove();
  const wrap = el("article", "msg msg-user");
  wrap.setAttribute("aria-label", "Your question");
  wrap.appendChild(el("div", "bubble", question));
  if (documentIds) {
    const names = documentIds.map((id) => docName(findDoc(id) || {}));
    wrap.appendChild(el("p", "msg-meta", `In ${names.length > 2 ? `${names.length} documents` : names.join(" and ")}`));
  }
  wrap.appendChild(el("div", "msg-actions"));
  dom.thread.appendChild(wrap);
  state.turns.push({ role: "user", content: question });
  if (state.turns.length === 1) setChatTitle(question.length > 60 ? `${question.slice(0, 60).trimEnd()}…` : question);
}

/** Edit and Ask again belong to the latest turn only. */
function refreshTurnTools() {
  for (const old of dom.thread.querySelectorAll(".turn-tool")) old.remove();
  dom.exportBtn.hidden = !state.turns.length;
  if (state.streaming || !state.lastAsk) return;
  const ask = state.lastAsk;
  const user = [...dom.thread.querySelectorAll(".msg-user .msg-actions")].pop();
  user?.append(
    buttonEl("round-btn turn-tool", { icon: "edit", label: "Edit and send again", onClick: () => {
      dom.input.value = ask.question;
      autoGrowInput();
      updateSendState();
      dom.input.focus();
    } }),
    buttonEl("round-btn turn-tool", { icon: "redo", label: "Ask again", onClick: () => askQuestion(ask) }),
  );
}

/** Drop the answer in flight because the thread is about to change. */
function abandonRequest() {
  const request = state.activeRequest;
  if (!request) return;
  request.cancelled = true;
  request.finish();
  request.controller.abort();
  state.activeRequest = null;
  state.streaming = false;
  setComposerBusy(false);
  setLiveRegion(false);
}

/** Stop the answer in flight and keep what has arrived. */
function stopStreaming() {
  const request = state.activeRequest;
  if (!request) return;
  request.cancelled = true;
  request.controller.abort();
}

/**
 * After a stop or a cut the server saves the question with the partial answer,
 * a moment later. Refresh the sidebar then, and give a chat that was new its
 * id, so the next question continues in it.
 * @param {string} question
 * @param {Set<string>|null} known chats that existed before, when the chat was new
 * @param {number} version the thread it belongs to
 */
async function followSaved(question, known, version) {
  for (const delay of known ? [200, 600, 1500, 3000] : [300, 2000]) {
    await sleep(delay);
    await refreshConversations();
    if (!known) continue;
    const start = question.replace(/\s+/g, " ").slice(0, 24);
    const saved = state.conversations.find((item) => !known.has(item.id) && item.title.replace(/\s+/g, " ").startsWith(start));
    if (!saved) continue;
    if (version === state.threadVersion && !state.conversationId) {
      setConversation(saved.id);
      renderConversations();
    }
    return;
  }
}

/**
 * Run a question through the API: stream first, fall back to plain POST.
 * @param {{question: string, documentIds: string[]|null}} ask
 */
async function runAnswer(ask) {
  abandonRequest();
  const version = state.threadVersion;
  const shell = createAssistantShell();
  dom.thread.appendChild(shell.root);

  const request = createRequest(CHAT_TIMEOUT_MS);
  state.activeRequest = request;
  state.streaming = true;
  state.lastAsk = ask;
  refreshTurnTools();
  updateSendState();
  setComposerBusy(true);
  setLiveRegion(true);
  scrollToBottom(true);

  if (!state.conversationId) await state.adopting;
  const known = state.conversationId ? null : new Set(state.conversations.map((item) => item.id));
  const payload = { question: ask.question, conversation_id: state.conversationId, document_ids: ask.documentIds };
  let citations = [];
  let donePayload = null;
  let streamError = null;
  let sawToken = false;
  let opened = false; // the server saves a stopped turn once it has sent a frame

  try {
    await streamChat(
      payload,
      {
        onCitations(list) {
          opened = true;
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

  // The thread now shows another chat, but the server may still store this turn.
  if (version !== state.threadVersion) {
    followSaved(ask.question, opened ? known : null, version);
    return;
  }
  // `incomplete` means the server gave up: that frame is not a finished answer.
  const done = donePayload?.incomplete ? null : donePayload;
  const text = donePayload?.answer || "";
  // Stopped by the user, before the answer was complete.
  if (request.cancelled && !done) {
    shell.cancel(true);
    state.adopting = followSaved(ask.question, opened ? known : null, version);
    finishTurn(request);
    return;
  }

  const retry = () => {
    const next = liveAsk(ask);
    if (next) state.turn = runAnswer(next);
    return Boolean(next);
  };
  // The `done` frame is authoritative: a guardrail override or a stripped
  // citation replaces the raw streamed text.
  if (done && (sawToken || typeof done.answer === "string")) {
    if (typeof done.answer === "string") shell.setAnswer(done.answer);
    shell.finish(done);
    finishTurn(request);
    return;
  }
  // Text arrived but the end did not. Never re-POST by itself: the server may
  // have stored the turn.
  if (sawToken || text) {
    if (text) shell.setAnswer(text);
    shell.finish({ citations: donePayload?.citations || citations, conversation_id: donePayload?.conversation_id });
    shell.cutShort(retry);
    toast(`The answer was cut short.${streamError ? ` ${streamError.message}` : ""}`, "warn");
    state.adopting = followSaved(ask.question, known, version);
    finishTurn(request);
    return;
  }
  if (donePayload) {
    shell.fail(streamError?.message || "The server could not finish the answer.", retry);
    finishTurn(request);
    return;
  }

  // Timeout: no point retrying with the same budget. A client error: the
  // plain endpoint would refuse it for the same reason.
  if (request.timedOut || (streamError?.status >= 400 && streamError.status < 500)) {
    shell.fail(
      request.timedOut
        ? `No answer within ${Math.round(CHAT_TIMEOUT_MS / 1000)} seconds. The model may be busy.`
        : streamError.message,
      retry,
    );
    finishTurn(request);
    return;
  }

  // Nothing streamed at all: only now is the non-streaming endpoint safe.
  try {
    const data = await postJson(`${API}/chat`, payload, { timeout: CHAT_TIMEOUT_MS, signal: request.signal });
    if (version !== state.threadVersion) return;
    shell.setAnswer(data.answer);
    shell.finish(data);
  } catch (err) {
    if (version !== state.threadVersion) return;
    if (request.cancelled) shell.cancel(true);
    else shell.fail(errorText(err, "Something went wrong while answering."), retry);
  }
  finishTurn(request);
}

function finishTurn(request) {
  if (state.activeRequest !== request) return;
  state.activeRequest = null;
  state.streaming = false;
  updateSendState();
  setComposerBusy(false);
  setLiveRegion(false);
  refreshTurnTools();
  refreshConversations(); // the new turn (and its title) belongs in the sidebar
  refreshHealth(); // Gemini may have just failed, or recovered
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
 * A question with only the documents that still exist, or null when every
 * document it was limited to is gone: asking all of them instead would answer
 * a different question.
 */
function liveAsk(ask) {
  if (!ask.documentIds || state.documentsStatus !== "ready") return ask;
  const documentIds = ask.documentIds.filter(findDoc);
  if (documentIds.length) return { question: ask.question, documentIds };
  toast(`Not sent: ${ask.documentIds.length === 1 ? "the document" : "the documents"} this question was about ${ask.documentIds.length === 1 ? "has" : "have"} been deleted.`, "warn");
  return null;
}

/** Put a question in the thread and answer it. */
function askQuestion(ask) {
  if (state.streaming || state.opening) return;
  const live = liveAsk(ask);
  if (!live) return;
  appendUserMessage(live.question, live.documentIds);
  closeDrawer();
  state.turn = runAnswer(live);
}

const currentScope = () => (state.scope.size ? [...state.scope] : null);

/** Validate and send whatever is in the composer. */
function sendComposer() {
  const question = dom.input.value.trim();
  if (!question || state.opening) return;
  if (state.streaming) {
    toast("Still answering. Press Esc to stop first.", "info", 2800);
    return;
  }
  dom.input.value = "";
  autoGrowInput();
  updateSendState();
  askQuestion({ question, documentIds: currentScope() });
}

/* ==========================================================================
   12. Composer and suggestions
   ========================================================================== */

function autoGrowInput() {
  dom.input.style.height = "auto";
  dom.input.style.height = `${Math.min(dom.input.scrollHeight, 176)}px`;
}

function updateSendState() {
  const value = dom.input.value.trim();
  dom.sendBtn.disabled = !state.streaming && (state.opening || !value);
  dom.charCount.textContent = value.length > 3000 ? `${value.length} / ${MAX_QUESTION_CHARS}` : "";
}

/** While an answer arrives the send button is a stop button. */
function setComposerBusy(busy) {
  dom.sendBtn.classList.toggle("is-stop", busy);
  dom.sendBtn.setAttribute("aria-label", busy ? "Stop answering" : "Send question");
  dom.sendIcon.setAttribute("href", busy ? "#i-stop" : "#i-arrow-up");
  dom.composerStatus.textContent = busy ? "Answering. Press Esc to stop" : "Enter to send, Shift + Enter for a new line";
}

/** @type {Map<string, Promise<string[]>>} */
const suggestionCache = new Map();

function suggestionsFor(id) {
  if (!suggestionCache.has(id)) {
    suggestionCache.set(
      id,
      apiJson(`${API}/documents/${encodeURIComponent(id)}/suggestions`)
        .then((data) => (data.suggestions?.length ? data.suggestions : [DEFAULT_QUESTION]))
        .catch(() => {
          suggestionCache.delete(id); // try again next time
          return [DEFAULT_QUESTION];
        }),
    );
  }
  return suggestionCache.get(id);
}

const FOLLOW_UPS = 3;
/** The same question, however it was spaced or capitalised. */
const sameQuestion = (text) => String(text).replace(/\s+/g, " ").trim().toLowerCase();

/**
 * After an answer that cites a document, offer a few questions about that
 * document, leaving out anything this chat has already asked.
 * @param {HTMLElement} root the answer this belongs to
 * @param {Array<object>} citations the sources of that answer
 */
async function offerFollowUps(root, citations) {
  const source = (citations || []).find((citation) => citation && citation.document_id);
  if (!source) return;
  const version = state.threadVersion;
  const questions = await suggestionsFor(source.document_id);
  if (version !== state.threadVersion || !root.isConnected) return;

  const asked = new Set(state.turns.filter((turn) => turn.role === "user").map((turn) => sameQuestion(turn.content)));
  const picks = questions.filter((question) => question && !asked.has(sameQuestion(question))).slice(0, FOLLOW_UPS);
  if (!picks.length) return;

  for (const old of dom.thread.querySelectorAll(".followups")) old.remove();
  const wrap = el("div", "followups");
  const list = el("ul", "followup-list");
  list.append(...picks.map((question) => {
    const item = el("li");
    const button = buttonEl("chip chip-ask", {
      text: question,
      label: `Ask: ${question}`,
      // The suggestions are about this one document, so ask only it unless
      // the user has chosen documents.
      onClick: () => askQuestion({ question, documentIds: currentScope() || [source.document_id] }),
    });
    button.title = question; // a long one is clipped to one line
    button.appendChild(iconEl("arrow-right"));
    item.appendChild(button);
    return item;
  }));
  wrap.append(el("p", "label", "Ask next"), list);
  root.appendChild(wrap);
  if (state.pinned) scrollToBottom();
}

/** What a blank chat shows: suggested questions, or how to add a document. */
function refreshEmptyState() {
  const existing = dom.thread.querySelector(".empty");
  if (state.opening || (dom.thread.firstElementChild && !existing)) return;

  const doc = state.documents.find((item) => state.scope.has(item.id)) || state.documents[0];
  const sample = nextSample();
  const key = doc ? `${doc.id} ${docName(doc)}` : `${state.documentsStatus} ${sample?.name}`;
  if (existing?.dataset.key === key) return;

  const wrap = el("div", "empty");
  wrap.dataset.key = key;
  if (doc) {
    wrap.append(el("h2", "", "Ask away"), el("p", "label", `From ${docName(doc)}`));
    const list = el("ul", "suggestions");
    wrap.appendChild(list);
    suggestionsFor(doc.id).then((questions) => {
      list.replaceChildren(...questions.map((question) => {
        const item = el("li");
        const button = buttonEl("suggest", { text: question, onClick: () =>
          // These questions are about this one document, so ask only it unless
          // the user has chosen documents.
          askQuestion({ question, documentIds: currentScope() || [doc.id] }) });
        button.appendChild(iconEl("arrow-right"));
        item.appendChild(button);
        return item;
      }));
    });
  } else if (state.documentsStatus === "ready") {
    wrap.append(el("h2", "", "Add a document"), el("p", "empty-copy", "Bring a file, paste some text or use a web link, then ask about it here."));
    const actions = el("div", "empty-actions");
    const upload = buttonEl("btn btn-solid", { icon: "plus", text: "Add" });
    upload.dataset.action = "add";
    actions.appendChild(upload);
    if (sample) {
      const load = buttonEl("btn btn-line", { text: "Load sample" });
      load.addEventListener("click", () => loadSample(sample.name, load));
      actions.appendChild(load);
    }
    wrap.appendChild(actions);
  } else {
    wrap.append(el("h2", "", state.documentsStatus === "error" ? "Not connected" : "One moment"));
    if (state.documentsStatus === "error") {
      wrap.append(el("p", "empty-copy", state.documentsError), buttonEl("btn btn-solid", { text: "Try again", onClick: () => { refreshAll(); } }));
    }
  }
  dom.thread.replaceChildren(wrap);
}

/** Empty the thread and wait for the next question. */
function startNewChat() {
  resetThread();
  renderConversations();
  closeDrawer();
  if (location.hash !== "#/ask") location.hash = "#/ask";
  dom.input.focus();
}

function initComposer() {
  dom.input.addEventListener("input", () => {
    autoGrowInput();
    updateSendState();
  });
  dom.input.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
    event.preventDefault();
    sendComposer();
  });
  dom.composer.addEventListener("submit", (event) => {
    event.preventDefault();
    if (state.streaming) stopStreaming();
    else sendComposer();
  });

  dom.messages.addEventListener("scroll", updatePinned, { passive: true });
  dom.jumpBtn.addEventListener("click", () => scrollToBottom(true));
  dom.messages.addEventListener("click", (event) => {
    const chip = event.target instanceof Element ? event.target.closest(".cite") : null;
    if (chip) revealSource(chip.closest(".msg"), Number(chip.dataset.citeIndex));
  });
  window.addEventListener("resize", () => {
    if (state.pinned) scrollToBottom(true);
  });

  dom.newChat.addEventListener("click", startNewChat);
  dom.exportBtn.addEventListener("click", exportChat);
  for (const [form, input] of [[dom.heroAsk, dom.heroInput], [dom.footerAsk, dom.footerInput]]) {
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      const question = input.value.trim();
      if (!question) return;
      input.value = "";
      resetThread();
      askQuestion({ question, documentIds: currentScope() });
      location.hash = "#/ask";
    });
  }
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
 * its controls stayed in the tab order and the accessibility tree; open
 * it is a modal dialog and the page behind it must not be reachable.
 */
function syncDrawerA11y() {
  const modal = drawerIsModal();
  const open = dom.viewAsk.classList.contains("drawer-open");
  dom.sidebar.inert = modal && !open;
  dom.main.inert = modal && open;
  dom.nav.inert = modal && open;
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
  dom.viewAsk.classList.add("drawer-open");
  dom.backdrop.hidden = false;
  dom.menuBtn.setAttribute("aria-expanded", "true");
  syncDrawerA11y();
  dom.sidebarClose.focus({ preventScroll: true });
}

function closeDrawer() {
  if (!dom.viewAsk.classList.contains("drawer-open")) return;
  const hadFocusInside = dom.sidebar.contains(document.activeElement);
  dom.viewAsk.classList.remove("drawer-open");
  dom.backdrop.hidden = true;
  dom.menuBtn.setAttribute("aria-expanded", "false");
  syncDrawerA11y();
  if (hadFocusInside) dom.menuBtn.focus({ preventScroll: true });
}

function initDrawer() {
  dom.menuBtn.addEventListener("click", () => {
    if (dom.viewAsk.classList.contains("drawer-open")) closeDrawer();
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
    if (!drawerIsModal() || !dom.viewAsk.classList.contains("drawer-open")) return;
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
      dom.viewAsk.classList.remove("drawer-open");
      dom.backdrop.hidden = true;
      dom.menuBtn.setAttribute("aria-expanded", "false");
    }
    syncDrawerA11y();
  });

  syncDrawerA11y();
}

/* ==========================================================================
   14. Views, motion and boot
   ========================================================================== */

/** Show the view named by the address: #/, #/library, #/ask, #/ask/<id>. */
function route() {
  const [name = "", rawId = ""] = location.hash.replace(/^#\/?/, "").split("/");
  const view = name === "ask" ? "ask" : "home";
  const root = document.documentElement;
  const changed = root.dataset.view !== view || (dom.viewHome.hidden && dom.viewAsk.hidden);

  root.dataset.view = view;
  dom.viewHome.hidden = view !== "home";
  dom.viewAsk.hidden = view !== "ask";
  for (const link of document.querySelectorAll("[data-nav]")) {
    if (link.dataset.nav === view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  toggleScopePanel(false);
  closeDrawer();
  dom.reader.close();
  dom.add.close();
  dom.settings.close();
  dom.keys.close();

  if (view === "home") {
    document.title = "DocuChat";
    const top = name === "library" ? dom.library.getBoundingClientRect().top + window.scrollY : 0;
    if (changed) window.scrollTo(0, top);
    else glideTo(top);
    onScroll();
    return;
  }

  let id = rawId;
  try {
    id = decodeURIComponent(rawId);
  } catch {
    /* a malformed address: the server will answer 404 */
  }
  if (id && id !== state.conversationId) loadConversation(id);
  else if (!id && state.conversationId) {
    resetThread();
    renderConversations();
  }
  setChatTitle(dom.chatTitle.textContent);
  dom.nav.dataset.tone = "";
  if (changed) {
    autoGrowInput();
    scrollToBottom(true);
    // On a touch screen this would open the keyboard unasked.
    if (window.matchMedia("(pointer: fine)").matches) dom.input.focus({ preventScroll: true });
  }
}

/** Open the chat view, keeping the chat in progress. */
function goAsk() {
  if (document.documentElement.dataset.view === "ask") dom.input.focus({ preventScroll: true });
  else location.hash = document.querySelector("[data-ask-link]").getAttribute("href"); // route() focuses
}

const revealer = new IntersectionObserver((entries) => {
  for (const entry of entries) {
    if (!entry.isIntersecting) continue;
    entry.target.classList.add("is-in");
    revealer.unobserve(entry.target);
  }
}, { rootMargin: "0px 0px -4% 0px" });

/** Slide an element up when it first scrolls into view. */
function reveal(node) {
  node.classList.add("reveal");
  revealer.observe(node);
}

let glide = 0;
/** Scroll with the same easing as everything else; any wheel or touch takes over. */
function glideTo(top, node = document.scrollingElement) {
  if (REDUCED_MOTION) {
    node.scrollTop = top;
    return;
  }
  const from = node.scrollTop;
  const started = performance.now();
  const id = (glide += 1);
  const step = (now) => {
    if (id !== glide) return;
    const t = clamp((now - started) / 1200, 0, 1);
    node.scrollTop = from + (top - from) * (t === 1 ? 1 : 1 - 2 ** (-10 * t));
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

let scrollFrame = 0;
/** Parallax for the hero images, and light nav text over the dark footer. */
function onScroll() {
  if (scrollFrame) return;
  scrollFrame = requestAnimationFrame(() => {
    scrollFrame = 0;
    if (dom.viewHome.hidden) return;
    const y = window.scrollY;
    if (!REDUCED_MOTION && y < window.innerHeight * 1.2) {
      for (const node of document.querySelectorAll("[data-drift]")) {
        node.style.transform = `translateY(${(y * 0.05 * Number(node.dataset.drift)).toFixed(1)}px)`;
      }
    }
    const footerTop = document.querySelector(".footer").getBoundingClientRect().top;
    dom.nav.dataset.tone = footerTop < 48 ? "dark" : "";
    dom.nav.classList.toggle("is-scrolled", y > 24);
  });
}

const refreshAll = () => Promise.all([refreshHealth(), refreshDocuments(), refreshSamples(), refreshConversations()]);

/* ---------- keyboard shortcuts ------------------------------------------ */

const CHORD_MS = 1500; // how long "g" waits for its second key
let chordAt = 0;

/** True where the keys belong to what is being typed, not to the page. */
function isTyping(target) {
  return (
    target instanceof Element &&
    Boolean(target.closest('input, textarea, select, [contenteditable=""], [contenteditable="true"]'))
  );
}

function onShortcut(event) {
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  const dialog = document.querySelector("dialog[open]");
  // Esc still stops an answer from inside the composer; a dialog closes itself.
  if (event.key === "Escape") {
    if (dialog) return;
    if (!dom.scopePanel.hidden) toggleScopePanel(false);
    else if (dom.viewAsk.classList.contains("drawer-open")) closeDrawer();
    else if (state.streaming && !dom.viewAsk.hidden) stopStreaming();
    return;
  }
  if (isTyping(event.target)) return; // never swallow a letter being typed
  if (event.key === "?") {
    event.preventDefault();
    if (!dialog && !dom.keys.open) dom.keys.showModal();
    return;
  }
  if (dialog) return; // the rest moves between views, which a dialog covers

  const chorded = chordAt && event.timeStamp - chordAt < CHORD_MS;
  chordAt = 0;
  if (event.key === "g") {
    chordAt = event.timeStamp;
    return;
  }
  if (chorded && (event.key === "l" || event.key === "a")) {
    event.preventDefault();
    if (event.key === "a") goAsk();
    else if (location.hash === "#/library") route();
    else location.hash = "#/library";
    return;
  }
  if (event.key === "/") {
    event.preventDefault();
    goAsk(); // the chat view, with the question box focused
  } else if (event.key === "n") {
    event.preventDefault();
    startNewChat();
  }
}

function initPage() {
  document.addEventListener("click", (event) => {
    const button = event.target instanceof Element ? event.target.closest("[data-action]") : null;
    if (!button) return;
    if (button.dataset.action === "add") openAdd();
    else if (button.dataset.action === "theme") toggleTheme();
    else if (button.dataset.action === "sample") loadSample();
    else if (button.dataset.action === "settings") openSettings();
    else if (button.dataset.action === "keys" && !dom.keys.open) dom.keys.showModal();
  });
  dom.skip.addEventListener("click", (event) => {
    event.preventDefault();
    const target = dom.viewHome.hidden ? dom.main : dom.viewHome;
    target.tabIndex = -1;
    target.focus();
  });
  document.addEventListener("keydown", onShortcut);
  wireSearch(dom.librarySearch, { ids: () => [], show: showLibraryResults });
  dom.chatFilter.addEventListener("input", renderConversations);
  for (const dialog of [dom.reader, dom.add, dom.settings, dom.keys]) dialog.addEventListener("close", () => document.body.appendChild(dom.toasts));
  window.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("hashchange", route);
  for (const type of ["wheel", "touchstart", "keydown"]) window.addEventListener(type, () => { glide += 1; }, { passive: true });
  // Following a link to the address already shown fires no hashchange.
  document.addEventListener("click", (event) => {
    const link = event.target instanceof Element ? event.target.closest('a[href^="#/"]') : null;
    if (link && link.getAttribute("href") === location.hash) route();
  });
  document.querySelectorAll("[data-reveal]").forEach(reveal);
}

const systemDark = window.matchMedia("(prefers-color-scheme: dark)");
// No choice of their own means the computer's: the dark Mac gets the dark app,
// and keeps up if they switch while this page is open.
applyTheme((readStore(THEME_KEY) || (systemDark.matches ? "dark" : "light")) === "dark" ? "dark" : "light");
systemDark.addEventListener("change", (event) => {
  if (!readStore(THEME_KEY)) applyTheme(event.matches ? "dark" : "light");
});
drawHero();
initPage();
initAdd();
initSettings();
initScope();
initReader();
initComposer();
initDrawer();
renderDocuments();
route();
refreshAll();
