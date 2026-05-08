import { useEffect, useRef, useState, useCallback } from "react";
import type { StreamPayload, StreamStatusDetail, Alert, HallStatus } from "../types";
import { getWsBaseUrl, BACKEND_URL_NOT_SET } from "../config";

const getWsUrl = () => `${getWsBaseUrl()}/ws/admin`;

function isLikelyProduction(): boolean {
  if (typeof window === "undefined") return false;
  const h = window.location.hostname;
  return h !== "localhost" && h !== "127.0.0.1";
}

const VERCEL_HINT =
  "Set VITE_API_URL in Vercel (Environment Variables) to your backend URL (e.g. https://your-backend.railway.app), then redeploy.";

export function useStream() {
  const [frame, setFrame] = useState<string | null>(null);
  const [status, setStatus] = useState<string>("");
  const [statusDetail, setStatusDetail] = useState<StreamStatusDetail>({});
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [paused, setPaused] = useState(false);
  const [hallStatus, setHallStatus] = useState<HallStatus | null>(null);
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimeoutRef = useRef<ReturnType<typeof setTimeout>>(0);
  const reconnectAttemptsRef = useRef(0);
  const mountedRef = useRef(true);

  const connect = useCallback(() => {
    if (!mountedRef.current) return;
    if (wsRef.current?.readyState === WebSocket.OPEN) return;
    if (wsRef.current?.readyState === WebSocket.CONNECTING) return;
    setError(null);
    const ws = new WebSocket(getWsUrl());
    wsRef.current = ws;

    ws.onopen = () => {
      reconnectAttemptsRef.current = 0;
      setConnected(true);
      setError(null);
    };

    ws.onmessage = (event) => {
      try {
        const data: StreamPayload = JSON.parse(event.data);
        if (data.error) {
          setError(data.error);
          return;
        }
        if (data.frame != null) setFrame(data.frame);
        if (typeof data.status === "string") setStatus(data.status);
        if (data.status_detail) setStatusDetail(data.status_detail);
        if (Array.isArray(data.alerts)) {
          setAlerts((prev) => {
            const merged = [...data.alerts!, ...prev];
            const seen = new Set<number>();
            const deduped: Alert[] = [];
            for (const a of merged) {
              if (seen.has(a.id)) continue;
              seen.add(a.id);
              deduped.push(a);
            }
            return deduped.slice(0, 100);
          });
        }
        if (typeof data.paused === "boolean") setPaused(data.paused);
      } catch {
        setError("Invalid payload");
      }
    };

    ws.onclose = () => {
      setConnected(false);
      wsRef.current = null;
      reconnectAttemptsRef.current += 1;
      const backoffMs = Math.min(10000, 2000 * reconnectAttemptsRef.current);
      if (BACKEND_URL_NOT_SET && isLikelyProduction()) {
        setError(VERCEL_HINT);
      } else {
        setError("WebSocket disconnected. Reconnecting…");
      }
      reconnectTimeoutRef.current = setTimeout(connect, backoffMs);
    };

    ws.onerror = () => {
      setError(
        BACKEND_URL_NOT_SET && isLikelyProduction()
          ? VERCEL_HINT
          : "WebSocket error"
      );
    };
  }, []);

  const clearAlerts = useCallback(() => {
    setAlerts([]);
  }, []);

  const disconnect = useCallback(() => {
    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current);
      reconnectTimeoutRef.current = 0;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setConnected(false);
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    connect();
    const onVisible = () => {
      if (document.visibilityState === "visible" && (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN)) {
        connect();
      }
    };
    window.addEventListener("visibilitychange", onVisible);
    return () => {
      mountedRef.current = false;
      window.removeEventListener("visibilitychange", onVisible);
      disconnect();
    };
  }, [connect, disconnect]);

  return { frame, status, statusDetail, alerts, paused, connected, error, reconnect: connect, clearAlerts };
}
