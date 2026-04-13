/**
 * Backend base URL for API and WebSocket.
 * - Local (localhost / 127.0.0.1): always use http://localhost:8000 so it works without proxy.
 * - Production (e.g. Vercel): set VITE_API_URL to your deployed backend URL.
 */
const base = import.meta.env.VITE_API_URL as string | undefined;

function isLocal(): boolean {
  if (typeof window === "undefined") return false;
  const h = window.location.hostname;
  return h === "localhost" || h === "127.0.0.1";
}

/** Backend base URL for HTTP (e.g. /api/pause). Use this when making fetch calls. */
export function getApiBase(): string {
  if (isLocal()) return "http://localhost:8000";
  return base?.replace(/\/$/, "") ?? "";
}

export const API_BASE = base?.replace(/\/$/, "") ?? "";

/** True when VITE_API_URL was not set (used to show production hint). */
export const BACKEND_URL_NOT_SET = !base;

export function getWsBaseUrl(): string {
  if (isLocal()) return "ws://localhost:8000";
  if (!base) {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${protocol}//${window.location.host}`;
  }
  const u = new URL(base);
  const wsProtocol = u.protocol === "https:" ? "wss:" : "ws:";
  return `${wsProtocol}//${u.host}`;
}
