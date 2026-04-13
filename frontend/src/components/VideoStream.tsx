import { useEffect, useRef } from "react";

interface VideoStreamProps {
  frame: string | null;
  connected: boolean;
  error: string | null;
}

/** Renders the live Base64 JPEG feed from the WebSocket in a card. */
export function VideoStream({ frame, connected, error }: VideoStreamProps) {
  const imgRef = useRef<HTMLImageElement>(null);

  useEffect(() => {
    if (!frame || !imgRef.current) return;
    imgRef.current.src = `data:image/jpeg;base64,${frame}`;
  }, [frame]);

  return (
    <div className="rounded-xl bg-surface-900 border border-surface-800 overflow-hidden shadow-xl">
      <div className="p-3 border-b border-surface-800 flex items-center gap-2">
        <span
          className={`w-2 h-2 rounded-full ${connected ? "bg-green-500" : "bg-red-500"} animate-pulse`}
          aria-hidden
        />
        <span className="text-slate-300 text-sm font-medium">
          {connected ? "Live feed" : "Disconnected"}
        </span>
      </div>
      <div className="aspect-video bg-black flex items-center justify-center min-h-[280px] relative">
        {error && (
          <div className="absolute inset-0 flex items-center justify-center bg-surface-950/90 text-red-400 p-4 text-center">
            {error}
          </div>
        )}
        {!frame && !error && (
          <p className="text-slate-500">Waiting for stream…</p>
        )}
        <img
          ref={imgRef}
          alt="Live exam hall feed"
          className="max-w-full max-h-full object-contain"
        />
      </div>
    </div>
  );
}
