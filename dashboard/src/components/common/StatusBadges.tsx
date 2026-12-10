"use client";

import clsx from "clsx";
import type { SocketStatus } from "@/lib/useTelemetrySocket";
import type { StreamKind, ValidityState } from "@/types/api";

export function ValidityBadge({ state }: { state: ValidityState | string }) {
  const styles: Record<string, string> = {
    VALID: "bg-emerald-950/80 text-emerald-300 border-emerald-700/60",
    DEGRADED: "bg-amber-950/80 text-amber-300 border-amber-700/60",
    STALE: "bg-amber-950/80 text-amber-200 border-amber-600/70",
    FALLBACK: "bg-orange-950/80 text-orange-300 border-orange-600/70",
    NO_VALID_PLAN: "bg-rose-950/90 text-rose-200 border-rose-600/80",
    NO_METRIC_PLANNING: "bg-rose-950/90 text-rose-200 border-rose-600/80",
    COLLISION: "bg-rose-950 text-rose-100 border-rose-500",
    READ_ONLY_REPLAY: "bg-sky-950/80 text-sky-300 border-sky-700/60",
    INITIALIZING: "bg-slate-900 text-slate-300 border-slate-700",
  };
  return (
    <span
      data-testid="validity-badge"
      className={clsx(
        "inline-flex items-center px-2 py-0.5 text-[10px] font-mono-num font-semibold uppercase tracking-wider border rounded-xs",
        styles[state] ?? "bg-slate-900 text-slate-300 border-slate-700"
      )}
    >
      {state}
    </span>
  );
}

export function ModeBadge({ mode }: { mode: string }) {
  const map: Record<string, { label: string; cls: string }> = {
    sim_oracle: {
      label: "SIM_ORACLE (GT)",
      cls: "bg-violet-950/70 text-violet-200 border-violet-700/60",
    },
    sim_perception_synthetic: {
      label: "SIM_PERCEPTION_SYNTHETIC",
      cls: "bg-sky-950/70 text-sky-200 border-sky-700/60",
    },
    sim_neural_camera: {
      label: "SIM_NEURAL_CAMERA (FROZEN AI)",
      cls: "bg-teal-950/80 text-teal-200 border-teal-600/70",
    },
  };
  const info = map[mode] ?? {
    label: mode.toUpperCase(),
    cls: "bg-slate-900 text-slate-300 border-slate-700",
  };
  return (
    <span
      data-testid="mode-badge"
      className={clsx(
        "inline-flex items-center px-2 py-0.5 text-[10px] font-mono-num font-semibold tracking-wider border rounded-xs",
        info.cls
      )}
    >
      {info.label}
    </span>
  );
}

export function StreamKindBadge({ kind }: { kind: StreamKind | string }) {
  const isReplay = kind !== "live_simulation";
  return (
    <span
      data-testid="stream-kind-badge"
      className={clsx(
        "inline-flex items-center px-2 py-0.5 text-[10px] font-mono-num font-semibold uppercase tracking-wider border rounded-xs",
        isReplay
          ? "bg-sky-950/80 text-sky-200 border-sky-600/70"
          : "bg-emerald-950/60 text-emerald-300 border-emerald-700/50"
      )}
    >
      {kind === "live_simulation"
        ? "LIVE SIMULATION"
        : kind === "recorded_simulation_replay"
          ? "READ-ONLY REPLAY"
          : "PASSIVE REAL-WORLD REPLAY"}
    </span>
  );
}

export function ConnectionBadge({
  status,
  hz,
  dropped,
}: {
  status: SocketStatus;
  hz: number;
  dropped: number;
}) {
  const dot: Record<SocketStatus, string> = {
    connected: "bg-emerald-400",
    connecting: "bg-sky-400 animate-pulse",
    reconnecting: "bg-amber-400 animate-pulse",
    stale: "bg-amber-500",
    disconnected: "bg-rose-500",
  };
  return (
    <div
      data-testid="ws-connection-badge"
      className="inline-flex items-center gap-1.5 px-2 py-0.5 text-[11px] font-mono-num border border-studio-border bg-studio-graphite rounded-xs text-arctic-muted"
      title={`WebSocket: ${status} | Client Rx: ${hz} Hz | Dropped: ${dropped}`}
    >
      <span className={clsx("w-2 h-2 rounded-full", dot[status])} />
      <span className="uppercase text-[10px] text-arctic">{status}</span>
      <span className="text-arctic-dim">|</span>
      <span>{hz.toFixed(1)} Hz</span>
      {dropped > 0 && (
        <span className="text-amber-400 font-semibold">drop:{dropped}</span>
      )}
    </div>
  );
}

export function MetricTile({
  label,
  value,
  sub,
  tone = "default",
  testId,
}: {
  label: string;
  value: string;
  sub?: string;
  tone?: "default" | "accent" | "ok" | "warn" | "danger" | "gt";
  testId?: string;
}) {
  const valColor: Record<string, string> = {
    default: "text-arctic",
    accent: "text-aurora-bright",
    ok: "text-emerald-300",
    warn: "text-amber-300",
    danger: "text-rose-300",
    gt: "text-violet-300",
  };
  return (
    <div
      data-testid={testId}
      className="px-2.5 py-2 bg-studio-graphite border border-studio-hairline rounded-xs min-w-0"
    >
      <div className="text-[10px] uppercase tracking-wider text-arctic-muted truncate">
        {label}
      </div>
      <div
        className={clsx(
          "mt-0.5 text-sm font-mono-num font-semibold truncate",
          valColor[tone]
        )}
      >
        {value}
      </div>
      {sub && (
        <div className="text-[10px] text-arctic-dim font-mono-num truncate">
          {sub}
        </div>
      )}
    </div>
  );
}
