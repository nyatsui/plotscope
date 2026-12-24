/**
 * Lightweight REST + WebSocket client for PlotScope API v1.
 */

const _urlToken = new URLSearchParams(window.location.search).get("token");
if (_urlToken) {
  try { sessionStorage.setItem("plotscope_token", _urlToken); } catch (_) {}
}
let TOKEN = _urlToken || (() => { try { return sessionStorage.getItem("plotscope_token") || ""; } catch (_) { return ""; } })();
let _onUnauthorized = null;

export function setToken(newToken) {
  TOKEN = (newToken || "").trim();
  try {
    if (TOKEN) sessionStorage.setItem("plotscope_token", TOKEN);
    else sessionStorage.removeItem("plotscope_token");
  } catch (_) {}
}

export function onUnauthorized(cb) {
  _onUnauthorized = cb;
}

export function authUrl(path) {
  if (!TOKEN) return path;
  const sep = path.includes("?") ? "&" : "?";
  return `${path}${sep}token=${encodeURIComponent(TOKEN)}`;
}

function authHeaders(extra = {}) {
  const h = { "Content-Type": "application/json", ...extra };
  if (TOKEN) h["Authorization"] = `Bearer ${TOKEN}`;
  return h;
}

export async function api(path, { method = "GET", body = null } = {}) {
  const opts = { method, headers: authHeaders() };
  if (body !== null) opts.body = JSON.stringify(body);
  const res = await fetch(`/api/v1${path}`, opts);
  if (res.status === 401 && _onUnauthorized) {
    _onUnauthorized();
  }
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      msg = err.detail?.message || (err.detail?.errors ? err.detail.errors.join("; ") : JSON.stringify(err.detail));
    } catch (_) {}
    throw new Error(msg);
  }
  return res.json();
}

export class WSClient {
  constructor(onEvent, onStatus) {
    this.onEvent = onEvent;
    this.onStatus = onStatus;
    this.ws = null;
    this.backoffMs = 500;
    this.closed = false;
  }

  connect() {
    if (this.closed) return;
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const qs = TOKEN ? `?token=${encodeURIComponent(TOKEN)}` : "";
    const url = `${proto}//${window.location.host}/api/v1/ws${qs}`;
    this.onStatus("connecting");
    try {
      this.ws = new WebSocket(url);
    } catch (_) {
      this._scheduleReconnect();
      return;
    }
    this.ws.onopen = () => {
      this.backoffMs = 500;
      this.onStatus("connected");
    };
    this.ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        this.onEvent(msg);
      } catch (_) {}
    };
    this.ws.onclose = () => {
      this.onStatus("disconnected");
      this._scheduleReconnect();
    };
    this.ws.onerror = () => {
      try { this.ws.close(); } catch (_) {}
    };
  }

  send(obj) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(obj));
    }
  }

  _scheduleReconnect() {
    if (this.closed) return;
    setTimeout(() => this.connect(), this.backoffMs);
    this.backoffMs = Math.min(this.backoffMs * 1.6, 8000);
  }
}
