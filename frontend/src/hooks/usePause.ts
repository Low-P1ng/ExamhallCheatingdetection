import { useCallback, useState } from "react";
import { getApiBase } from "../config";

export function usePause() {
  const [paused, setPaused] = useState(false);
  const [loading, setLoading] = useState(false);

  const setPause = useCallback(async (value: boolean) => {
    setLoading(true);
    try {
      const res = await fetch(`${getApiBase()}/api/pause`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ paused: value }),
      });
      const data = await res.json();
      if (typeof data.paused === "boolean") setPaused(data.paused);
    } finally {
      setLoading(false);
    }
  }, []);

  const fetchPause = useCallback(async () => {
    try {
      const res = await fetch(`${getApiBase()}/api/pause`);
      const data = await res.json();
      if (typeof data.paused === "boolean") setPaused(data.paused);
    } catch {
      // ignore
    }
  }, []);

  return { paused, setPause, loading, fetchPause };
}
