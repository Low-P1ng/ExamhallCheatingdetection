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

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return;
    setError(null);
    const ws = new WebSocket(getWsUrl());
    wsRef.current = ws;

    ws.onopen = () => {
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
        if (data.hall_status) setHallStatus(data.hall_status);
        if (Array.isArray(data.alerts)) setAlerts((prev) => [...data.alerts!, ...prev].slice(0, 100));
        if (typeof data.paused === "boolean") setPaused(data.paused);
      } catch {
        setError("Invalid payload");
      }
    };

    ws.onclose = () => {
      setConnected(false);
      wsRef.current = null;
      if (BACKEND_URL_NOT_SET && isLikelyProduction()) {
        setError(VERCEL_HINT);
      } else {
        setError("WebSocket disconnected. Reconnecting…");
      }
      reconnectTimeoutRef.current = setTimeout(connect, 2000);
    };

    ws.onerror = () => {
      setError(
        BACKEND_URL_NOT_SET && isLikelyProduction()
          ? VERCEL_HINT
          : "WebSocket error"
      );
    };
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
    connect();
    return () => disconnect();
  }, [connect, disconnect]);

  return {
    frame,
    status,
    statusDetail,
    hallStatus,
    alerts,
    paused,
    connected,
    error,
    reconnect: connect,
  };
}
