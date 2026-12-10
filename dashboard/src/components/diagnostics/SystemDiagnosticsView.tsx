"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  Cpu,
  HardDrive,
  Radio,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";
import { MetricTile } from "@/components/common/StatusBadges";
import { api, fmtNum } from "@/lib/api";
import type { DiagnosticsResponse, ReadinessResponse } from "@/types/api";

interface SystemDiagnosticsViewProps {
  client3dFps: number;
  clientWsHz: number;
  readiness: ReadinessResponse | null;
}

export function SystemDiagnosticsView({
  client3dFps,
  clientWsHz,
  readiness,
}: SystemDiagnosticsViewProps) {
  const [diag, setDiag] = useState<DiagnosticsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const res = await api.diagnostics();
      setDiag(res);
      setError(null);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to fetch diagnostics"
      );
    }
  }, []);

  useEffect(() => {
    void refresh();
    const timer = setInterval(() => void refresh(), 2000);
    return () => clearInterval(timer);
  }, [refresh]);

  const gpu = diag?.hardware.gpu;
  const host = diag?.hardware.host;
  const vramPct =
    gpu?.torch_reserved_mb != null && gpu.neural_vram_budget_mb > 0
      ? Math.min(100, (gpu.torch_reserved_mb / gpu.neural_vram_budget_mb) * 100)
      : 0;

  return (
    <div
      data-testid="system-diagnostics-view"
      className="flex flex-col gap-3 pb-4"
    >
      <div className="studio-panel px-3 py-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Activity className="w-4 h-4 text-aurora" />
          <div>
            <div className="text-xs font-semibold text-arctic uppercase tracking-wider">
              System Diagnostics — Real Measured Hardware, Latency & Memory Semantics
            </div>
            <div className="text-[11px] font-mono-num text-arctic-muted">
              Unavailable counters explicitly show N/A · Client 3D FPS and Backend
              Streaming measured independently
            </div>
          </div>
        </div>
        <button
          type="button"
          onClick={() => void refresh()}
          className="studio-btn"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          Refresh Now
        </button>
      </div>

      {error && (
        <div className="px-3 py-2 bg-rose-950/60 border border-rose-700 text-rose-200 text-xs rounded-xs">
          {error}
        </div>
      )}

      {/* Host & GPU Measured Counters */}
      <div className="studio-panel p-3 space-y-2.5">
        <div className="flex items-center justify-between">
          <span className="studio-label flex items-center gap-1.5">
            <Cpu className="w-3.5 h-3.5 text-aurora" />
            Host Compute & RTX GPU Telemetry ({gpu?.name ?? "No CUDA Device"})
          </span>
          <span className="text-[10px] font-mono-num text-arctic-dim">
            {gpu?.availability_note ?? ""}
          </span>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-8 gap-2">
          <MetricTile
            label="CPU Util"
            value={
              host?.cpu_percent != null ? `${host.cpu_percent.toFixed(1)}%` : "N/A"
            }
            sub={`${host?.cpu_count_logical ?? "?"} logical`}
          />
          <MetricTile
            label="Process RSS"
            value={fmtNum(host?.process_rss_mb, 1, "MiB")}
            sub="Backend PID"
          />
          <MetricTile
            label="System RAM"
            value={
              host
                ? `${host.ram_used_gb.toFixed(1)}/${host.ram_total_gb.toFixed(
                    1
                  )} GiB`
                : "N/A"
            }
          />
          <MetricTile
            label="CUDA Allocated"
            value={fmtNum(gpu?.torch_allocated_mb, 1, "MiB")}
            sub={`Peak ${fmtNum(gpu?.torch_peak_allocated_mb, 0, "MiB")}`}
            tone="accent"
          />
          <MetricTile
            label="CUDA Reserved"
            value={fmtNum(gpu?.torch_reserved_mb, 1, "MiB")}
            sub={`Cap ${fmtNum(gpu?.neural_vram_budget_mb, 0, "MiB")}`}
          />
          <MetricTile
            label="Device VRAM"
            value={fmtNum(gpu?.device_total_mb, 0, "MiB")}
            sub={
              gpu?.driver_vram_used_mb != null
                ? `Driver ${gpu.driver_vram_used_mb.toFixed(0)} MiB`
                : "Driver N/A"
            }
          />
          <MetricTile
            label="GPU Util"
            value={
              gpu?.driver_utilization_pct != null
                ? `${gpu.driver_utilization_pct.toFixed(0)}%`
                : "N/A"
            }
            sub={gpu?.cuda_version ? `CUDA ${gpu.cuda_version}` : "CPU"}
          />
          <MetricTile
            label="Client 3D FPS"
            value={`${client3dFps} FPS`}
            sub={`WS Rx ${clientWsHz.toFixed(1)} Hz`}
            tone={client3dFps >= 30 ? "ok" : "warn"}
          />
        </div>

        {/* Neural VRAM Budget Gauge */}
        <div className="space-y-1 pt-1">
          <div className="flex justify-between text-[10px] font-mono-num text-arctic-muted">
            <span>PyTorch Reserved vs 3.5 GiB (3584 MiB) Neural Cap</span>
            <span>
              {fmtNum(gpu?.torch_reserved_mb, 1, "MiB")} / 3584 MiB (
              {vramPct.toFixed(1)}%)
            </span>
          </div>
          <div className="h-2 bg-studio-obsidian border border-studio-hairline rounded-xs overflow-hidden">
            <div
              className={`h-full ${
                vramPct > 90
                  ? "bg-rose-500"
                  : vramPct > 70
                    ? "bg-amber-500"
                    : "bg-aurora"
              }`}
              style={{ width: `${vramPct}%` }}
            />
          </div>
        </div>
      </div>

      {/* Neural Bridge + WebSocket Streaming Health */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
        <div className="studio-panel p-3 space-y-2">
          <div className="studio-label flex items-center gap-1.5">
            <HardDrive className="w-3.5 h-3.5 text-aurora" />
            Shared Neural Bridge (Cold-Start vs Warm Sustained)
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
            <MetricTile
              label="Loaded / Copies"
              value={
                diag
                  ? `${diag.neural_bridge.loaded ? "LOADED" : "LAZY_IDLE"} (${
                      diag.neural_bridge.load_count
                    })`
                  : "N/A"
              }
              sub={diag?.neural_bridge.device ?? "N/A"}
              tone={
                (diag?.neural_bridge.load_count ?? 0) > 1 ? "danger" : "ok"
              }
            />
            <MetricTile
              label="Cold-Start Load"
              value={fmtNum(diag?.neural_bridge.cold_start_ms, 0, "ms")}
              sub="1-time init"
            />
            <MetricTile
              label="Perception + Fusion FPS"
              value={fmtNum(diag?.neural_bridge.neural_fps, 2, "FPS")}
              sub={`P95 ${fmtNum(
                diag?.neural_bridge.warm_inference_p95_ms,
                1,
                "ms"
              )}`}
            />
          </div>
        </div>

        <div className="studio-panel p-3 space-y-2">
          <div className="studio-label flex items-center gap-1.5">
            <Radio className="w-3.5 h-3.5 text-aurora" />
            WebSocket Streaming & Backpressure Health
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            <MetricTile
              label="Active Clients"
              value={String(diag?.websocket.active_connections ?? 0)}
              sub={`Qcap ${diag?.websocket.queue_capacity ?? 16}`}
            />
            <MetricTile
              label="Delivered"
              value={String(diag?.websocket.total_delivered_messages ?? 0)}
            />
            <MetricTile
              label="Dropped"
              value={String(diag?.websocket.total_dropped_messages ?? 0)}
              tone={
                (diag?.websocket.total_dropped_messages ?? 0) > 0
                  ? "warn"
                  : "ok"
              }
            />
            <MetricTile
              label="WS Send P95"
              value={fmtNum(diag?.websocket.send_latency_ms.p95, 2, "ms")}
              sub={`MaxQ ${diag?.websocket.max_queue_depth ?? 0}`}
            />
          </div>
        </div>
      </div>

      {/* Component Latencies + v6.0.0 Memory Semantics */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
        <div className="studio-panel p-3 space-y-2">
          <div className="studio-label">
            Active Session Pipeline Latencies (P50 / P95 / P99 ms)
          </div>
          <div className="grid grid-cols-2 gap-2">
            <MetricTile label="Physics Throughput" value={fmtNum(diag?.active_session_timings.physics_steps_per_sec, 1, "steps/s")} />
            <MetricTile label="Simulation RTF" value={fmtNum(diag?.active_session_timings.rtf, 2, "x")} />
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono-num">
              <thead className="bg-studio-graphite text-[10px] uppercase text-arctic-muted border-b border-studio-hairline">
                <tr>
                  <th className="px-2 py-1.5">Component</th>
                  <th className="px-2 py-1.5">P50</th>
                  <th className="px-2 py-1.5">P95</th>
                  <th className="px-2 py-1.5">P99</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-studio-hairline/50">
                {(
                  [
                    ["Sensor", diag?.active_session_timings.sensor_ms],
                    ["Perception", diag?.active_session_timings.perception_ms],
                    ["Planner caller", diag?.active_session_timings.planner_ms],
                    ["Controller", diag?.active_session_timings.controller_ms],
                  ] as const
                ).map(([name, stats]) => (
                  <tr key={name}>
                    <td className="px-2 py-1.5 text-arctic">{name}</td>
                    <td className="px-2 py-1.5">{fmtNum(stats?.p50, 2, "ms")}</td>
                    <td className="px-2 py-1.5 text-aurora-bright">
                      {fmtNum(stats?.p95, 2, "ms")}
                    </td>
                    <td className="px-2 py-1.5">{fmtNum(stats?.p99, 2, "ms")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div
          data-testid="memory-stability-v6-panel"
          className="studio-panel p-3 space-y-2"
        >
          <div className="flex items-center justify-between">
            <span className="studio-label flex items-center gap-1.5">
              <ShieldCheck className="w-3.5 h-3.5 text-aurora" />
              Memory Stability Semantics (v6.0.0 — Reconciled F-03)
            </span>
            <span className="text-[10px] font-mono-num text-aurora-bright">
              {diag?.memory_stability_v6?.status ?? "sampling"}
            </span>
          </div>
          <div className="grid grid-cols-3 gap-2">
            <MetricTile
              label="Proven Stable"
              value={
                diag?.memory_stability_v6?.proven_stable === undefined
                  ? "N/A"
                  : String(diag.memory_stability_v6.proven_stable)
              }
              tone={
                diag?.memory_stability_v6?.proven_stable ? "ok" : "warn"
              }
            />
            <MetricTile
              label="Net RSS Drift"
              value={fmtNum(diag?.memory_stability_v6?.net_drift_mb, 2, "MiB")}
              sub={`n=${diag?.memory_stability_v6?.sample_count ?? 0}`}
            />
            <MetricTile
              label="Peak Above Start"
              value={fmtNum(
                diag?.memory_stability_v6?.peak_above_start_mb,
                2,
                "MiB"
              )}
              sub={`Rebound ${fmtNum(
                diag?.memory_stability_v6?.post_trough_rebound_mb,
                2,
                "MiB"
              )}`}
            />
          </div>
          {diag?.memory_stability_v6?.explanation && (
            <p className="text-[11px] text-arctic-muted leading-relaxed">
              {diag.memory_stability_v6.explanation}
            </p>
          )}
        </div>
      </div>

      {/* Frozen SHA-256 Readiness Verification */}
      {readiness && (
        <div className="studio-panel p-3 space-y-2">
          <div className="studio-label">
            Frozen Phase 01–05 Artifact SHA-256 Readiness Check
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-1.5 text-[11px] font-mono-num">
            {Object.entries(readiness.frozen_hashes).map(([name, info]) => (
              <div
                key={name}
                className="px-2.5 py-1.5 bg-studio-graphite border border-studio-hairline rounded-xs flex items-center justify-between gap-2"
              >
                <span className="truncate text-arctic">{name}</span>
                <span
                  className={
                    info.match
                      ? "text-emerald-300 shrink-0"
                      : "text-rose-400 shrink-0 font-semibold"
                  }
                >
                  {info.match ? "VERIFIED" : "MISMATCH"}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
