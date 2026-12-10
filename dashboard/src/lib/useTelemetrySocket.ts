"use client";

import { useEffect, useRef, useState } from "react";
import { getBackendWsBase } from "@/lib/api";
import type { TelemetryMessageV6 } from "@/types/api";

export type SocketStatus =
  | "connecting"
  | "connected"
  | "reconnecting"
  | "stale"
  | "disconnected";

export interface TelemetrySocketState {
  status: SocketStatus;
  telemetry: TelemetryMessageV6 | null;
  lastReceivedMs: number | null;
  clientReceiveHz: number;
  reconnectAttempts: number;
  lastError: string | null;
}

export function useTelemetrySocket(
  sessionId: string | null,
  options?: {
    maxHz?: number;
    includeGroundTruth?: boolean;
    onResetGeneration?: (gen: number) => void;
  }
): TelemetrySocketState {
  const maxHz = options?.maxHz ?? 15;
  const includeGt = options?.includeGroundTruth ?? true;
  const onResetRef = useRef(options?.onResetGeneration);
  onResetRef.current = options?.onResetGeneration;

  const [status, setStatus] = useState<SocketStatus>("connecting");
  const [telemetry, setTelemetry] = useState<TelemetryMessageV6 | null>(null);
  const [lastReceivedMs, setLastReceivedMs] = useState<number | null>(null);
  const [clientReceiveHz, setClientReceiveHz] = useState<number>(0);
  const [reconnectAttempts, setReconnectAttempts] = useState<number>(0);
  const [lastError, setLastError] = useState<string | null>(null);

  const resetGenRef = useRef<number | null>(null);
  const msgTimestampsRef = useRef<number[]>([]);

  useEffect(() => {
    if (!sessionId) {
      setStatus("disconnected");
      return;
    }

    let disposed = false;
    let ws: WebSocket | null = null;
    let retryTimer: ReturnType<typeof setTimeout> | null = null;
    let attempt = 0;
    resetGenRef.current = null;
    msgTimestampsRef.current = [];

    const connect = () => {
      if (disposed) return;
      setStatus(attempt === 0 ? "connecting" : "reconnecting");
      const url = `${getBackendWsBase()}/ws/v1/sessions/${encodeURIComponent(
        sessionId
      )}/telemetry?max_hz=${maxHz}&include_ground_truth=${includeGt}`;

      try {
        ws = new WebSocket(url);
      } catch (err) {
        setLastError(err instanceof Error ? err.message : "WebSocket init error");
        scheduleRetry();
        return;
      }

      ws.onopen = () => {
        if (disposed) return;
        attempt = 0;
        setReconnectAttempts(0);
        setLastError(null);
        setStatus("connected");
      };

      ws.onmessage = (event) => {
        if (disposed) return;
        try {
          const msg = JSON.parse(event.data as string) as TelemetryMessageV6;
          if (msg.schema_version !== "6.0.0") return;
          const now = performance.now();
          msgTimestampsRef.current.push(now);
          const cutoff = now - 2000;
          while (
            msgTimestampsRef.current.length > 0 &&
            msgTimestampsRef.current[0] < cutoff
          ) {
            msgTimestampsRef.current.shift();
          }
          const hz = msgTimestampsRef.current.length / 2.0;
          setClientReceiveHz(Number(hz.toFixed(1)));
          setLastReceivedMs(Date.now());
          setTelemetry(msg);
          setStatus(msg.stale ? "stale" : "connected");

          if (
            resetGenRef.current !== null &&
            msg.reset_generation !== resetGenRef.current
          ) {
            onResetRef.current?.(msg.reset_generation);
          }
          resetGenRef.current = msg.reset_generation;
        } catch (err) {
          setLastError(
            err instanceof Error ? err.message : "Malformed telemetry frame"
          );
        }
      };

      ws.onerror = () => {
        if (disposed) return;
        setLastError("WebSocket transport error");
      };

      ws.onclose = (ev) => {
        if (disposed) return;
        if (ev.code === 1008 || ev.code === 4404) {
          setStatus("disconnected");
          setLastError(ev.reason || `Closed (${ev.code})`);
          return;
        }
        scheduleRetry();
      };
    };

    const scheduleRetry = () => {
      if (disposed) return;
      attempt += 1;
      setReconnectAttempts(attempt);
      setStatus("reconnecting");
      const delayMs = Math.min(4000, 350 * Math.pow(1.6, Math.min(attempt, 6)));
      retryTimer = setTimeout(connect, delayMs);
    };

    connect();

    return () => {
      disposed = true;
      if (retryTimer) clearTimeout(retryTimer);
      if (ws) {
        try {
          ws.close(1000, "client unmount");
        } catch {
          // ignore close errors
        }
      }
    };
  }, [sessionId, maxHz, includeGt]);

  return {
    status,
    telemetry,
    lastReceivedMs,
    clientReceiveHz,
    reconnectAttempts,
    lastError,
  };
}
