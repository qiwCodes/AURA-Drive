"use client";

import { useState } from "react";
import {
  Activity,
  AlertTriangle,
  Cpu,
  Gauge,
  Pause,
  Play,
  RotateCcw,
  ShieldAlert,
  StepForward,
} from "lucide-react";
import { CameraFrameViewer } from "@/components/common/CameraFrameViewer";
import { ResizableSplitPane } from "@/components/common/ResizableSplitPane";
import { MetricTile, ValidityBadge } from "@/components/common/StatusBadges";
import { World3DViewport } from "@/components/world3d/World3DViewport";
import { fmtNum } from "@/lib/api";
import type {
  FrameKind,
  HardwareResponse,
  RoadPreview,
  TelemetryMessageV6,
  ViewMode,
} from "@/types/api";

interface CommandCenterViewProps {
  sessionId: string;
  readOnly: boolean;
  viewMode: ViewMode;
  roadPreview: RoadPreview | null;
  telemetry: TelemetryMessageV6 | null;
  hardware: HardwareResponse | null;
  client3dFps: number;
  onClient3dFps: (fps: number) => void;
  onControl: (
    action: "start" | "pause" | "resume" | "reset" | "single_step"
  ) => Promise<void>;
  busy: boolean;
}

export function CommandCenterView({
  sessionId,
  readOnly,
  viewMode,
  roadPreview,
  telemetry,
  hardware,
  client3dFps,
  onClient3dFps,
  onControl,
  busy,
}: CommandCenterViewProps) {
  const [camLayer, setCamLayer] = useState<FrameKind>("overlay");
  const p = telemetry?.payload;
  const ego = p?.ego_observed;
  const progressPct =
    p && p.duration_sec > 0
      ? Math.min(100, (telemetry.sim_timestamp_sec / p.duration_sec) * 100)
      : 0;

  const isRunning = Boolean(p?.running && !p?.paused && !p?.is_finished);
  const availFrames: FrameKind[] = p?.perception.available_frame_kinds ?? [
    "camera",
    "overlay",
  ];
  const activeCamLayer: FrameKind = availFrames.includes(camLayer)
    ? camLayer
    : availFrames[0] ?? "camera";

  const lifecycleHeadline = p?.is_finished
    ? `FINISHED — ${(p.outcome || "completed").toUpperCase()}`
    : p?.paused
      ? (p?.step_index ?? 0) === 0
        ? "READY (PAUSED AT STEP 0)"
        : "SIMULATOR PAUSED"
      : p?.is_standstill
        ? "PHYSICAL STANDSTILL (ACTIVE)"
        : p?.running
          ? "SIMULATION RUNNING"
          : "READY (PAUSED AT STEP 0)";

  const alertPills: string[] = [];
  if (p?.safety.collision_count) alertPills.push(`COLLISION (${p.safety.collision_count})`);
  if (p?.planning.is_no_valid_plan) alertPills.push("NO VALID PLAN");
  if (p?.planning.is_no_metric_planning) alertPills.push("NO METRIC PLANNING");
  if (p?.planning.deadline_missed) alertPills.push("DEADLINE MISSED");
  const statusHeadline =
    alertPills.length > 0
      ? `${lifecycleHeadline} · ${alertPills.join(" · ")}`
      : lifecycleHeadline;

  const rightColumn = (
    <div className="flex flex-col gap-2 min-h-0 overflow-y-auto pr-0.5">
      {/* Live Camera + Overlay */}
      <div className="flex flex-col gap-1">
        <div className="flex items-center justify-between px-1">
          <span className="studio-label">Front Camera Feed</span>
          <div className="flex items-center gap-1">
            {(["overlay", "camera", "detection", "segmentation", "depth"] as FrameKind[]).map(
              (k) => {
                const enabled = availFrames.includes(k);
                return (
                  <button
                    key={k}
                    type="button"
                    disabled={!enabled}
                    onClick={() => setCamLayer(k)}
                    className={`px-1.5 py-0.5 text-[10px] font-mono-num uppercase rounded-xs border ${
                      activeCamLayer === k
                        ? "bg-aurora-deep border-aurora text-arctic"
                        : enabled
                          ? "bg-studio-graphite border-studio-hairline text-arctic-muted hover:text-arctic"
                          : "bg-studio-obsidian border-studio-hairline/50 text-arctic-dim opacity-45 cursor-not-allowed"
                    }`}
                  >
                    {k}
                  </button>
                );
              }
            )}
          </div>
        </div>
        <CameraFrameViewer
          sessionId={sessionId}
          kind={activeCamLayer}
          step={p?.perception.camera_frame_step ?? p?.step_index ?? 0}
          resetGeneration={telemetry?.reset_generation ?? 0}
          availableKinds={availFrames}
          title={`Front Camera · ${activeCamLayer.toUpperCase()}`}
          nonMetricNotice={activeCamLayer === "depth"}
        />
      </div>

      {/* Primary Vehicle & Planner Readout */}
      <div className="studio-panel p-2.5 space-y-2">
        <div className="flex items-center justify-between">
          <span className="studio-label flex items-center gap-1.5">
            <Gauge className="w-3.5 h-3.5 text-aurora" />
            Vehicle & Trajectory State
          </span>
          {telemetry && <ValidityBadge state={telemetry.validity_state} />}
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-3 gap-1.5">
          <MetricTile
            label="Observed Ego Speed"
            value={fmtNum(ego?.v_mps, 2, "m/s")}
            sub={
              ego?.v_mps !== undefined
                ? `${(ego.v_mps * 3.6).toFixed(1)} km/h`
                : "N/A"
            }
            tone="accent"
            testId="metric-ego-speed"
          />
          <MetricTile
            label="Behavior"
            value={p?.planning.behavior_state ?? "N/A"}
            sub={p?.planning.selected_candidate_id ?? "no candidate"}
            tone={
              p?.planning.is_no_valid_plan
                ? "danger"
                : p?.planning.is_fallback
                  ? "warn"
                  : "ok"
            }
            testId="metric-behavior-state"
          />
          <MetricTile
            label="Min Clearance"
            value={fmtNum(p?.safety.min_clearance_m, 2, "m")}
            sub={`Collisions: ${p?.safety.collision_count ?? 0}`}
            tone={
              (p?.safety.collision_count ?? 0) > 0
                ? "danger"
                : (p?.safety.min_clearance_m ?? 99) < 2.0
                  ? "warn"
                  : "ok"
            }
          />
          <MetricTile
            label="Steering / Brake"
            value={
              p
                ? `${((p.control.steering_rad * 180) / Math.PI).toFixed(1)}°`
                : "N/A"
            }
            sub={
              p
                ? `Thr ${p.control.throttle.toFixed(2)} · Brk ${p.control.brake.toFixed(
                    2
                  )}`
                : "N/A"
            }
          />
          <MetricTile
            label="Planner Effective Latency"
            value={fmtNum(p?.planning.compute_latency_ms, 1, "ms")}
            sub={`Caller misses ${
              p?.safety.planner_deadline_misses ?? "N/A"
            }`}
            tone={p?.planning.deadline_missed ? "danger" : "default"}
          />
          <MetricTile
            label={p?.safety.data_freshness_status ?? "Observation Age"}
            value={fmtNum(telemetry?.data_age_sec, 3, "s")}
            sub={`RTF ${fmtNum(p?.real_time_factor, 2, "x")}`}
            tone={telemetry?.stale ? "warn" : "default"}
          />
        </div>
      </div>

      {/* Research View Extra Cards: Hardware + Event Feed */}
      {viewMode === "research" && (
        <>
          <div className="studio-panel p-2.5 space-y-2">
            <div className="flex items-center justify-between">
              <span className="studio-label flex items-center gap-1.5">
                <Cpu className="w-3.5 h-3.5 text-aurora" />
                Local Hardware Telemetry (Measured)
              </span>
              <span className="text-[10px] font-mono-num text-arctic-dim">
                Browser Render: {client3dFps} FPS
              </span>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
              <MetricTile
                label="CPU Load"
                value={
                  hardware?.host.cpu_percent != null
                    ? `${hardware.host.cpu_percent.toFixed(0)}%`
                    : "N/A"
                }
                sub={`${hardware?.host.cpu_count_logical ?? "?"}T`}
              />
              <MetricTile
                label="Process RSS"
                value={fmtNum(hardware?.host.process_rss_mb, 0, "MiB")}
                sub={
                  hardware
                    ? `${hardware.host.ram_used_gb.toFixed(1)}/${hardware.host.ram_total_gb.toFixed(
                        0
                      )} GiB`
                    : "N/A"
                }
              />
              <MetricTile
                label="CUDA Alloc"
                value={fmtNum(hardware?.gpu.torch_allocated_mb, 0, "MiB")}
                sub={`Resv ${fmtNum(hardware?.gpu.torch_reserved_mb, 0, "MiB")}`}
                tone="accent"
              />
              <MetricTile
                label="GPU Util"
                value={
                  hardware?.gpu.driver_utilization_pct != null
                    ? `${hardware.gpu.driver_utilization_pct.toFixed(0)}%`
                    : "N/A"
                }
                sub={hardware?.gpu.name?.replace("NVIDIA GeForce ", "") ?? "CPU"}
              />
            </div>
          </div>

          <div className="studio-panel p-2.5 flex flex-col gap-1.5">
            <div className="flex items-center justify-between">
              <span className="studio-label flex items-center gap-1.5">
                <Activity className="w-3.5 h-3.5 text-aurora" />
                Recent Events & Safety Notifications
              </span>
              <span className="text-[10px] font-mono-num text-arctic-dim">
                {(p?.recent_events ?? []).length} events
              </span>
            </div>
            <div className="max-h-36 overflow-y-auto space-y-1 font-mono-num text-[11px]">
              {(p?.recent_events ?? []).length === 0 ? (
                <div className="text-arctic-dim text-[11px] py-2">
                  No faults or alerts emitted yet for this session.
                </div>
              ) : (
                [...(p?.recent_events ?? [])]
                  .reverse()
                  .slice(0, 12)
                  .map((ev, i) => (
                    <div
                      key={i}
                      className={`px-2 py-1 rounded-xs border flex items-start gap-1.5 ${
                        ev.severity === "error" || ev.severity === "critical"
                          ? "bg-rose-950/50 border-rose-800/60 text-rose-200"
                          : ev.severity === "warning"
                            ? "bg-amber-950/50 border-amber-800/60 text-amber-200"
                            : "bg-studio-graphite border-studio-hairline text-arctic-muted"
                      }`}
                    >
                      <AlertTriangle className="w-3 h-3 mt-0.5 shrink-0" />
                      <div className="min-w-0 flex-1">
                        <span className="text-arctic-dim mr-1.5">
                          t={fmtNum(ev.sim_time_sec, 2)}s
                        </span>
                        <span className="font-semibold mr-1">
                          [{ev.event_type ?? "event"}]
                        </span>
                        <span className="break-words">{ev.message ?? ""}</span>
                      </div>
                    </div>
                  ))
              )}
            </div>
          </div>
        </>
      )}
    </div>
  );

  const leftColumn = (
    <div className="flex flex-col gap-2 min-h-0 h-full">
      {/* Execution Strip + Quick Controls */}
      <div className="studio-panel px-3 py-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          {(p?.safety.collision_count ?? 0) > 0 || p?.planning.is_no_valid_plan ? (
            <ShieldAlert className="w-4 h-4 text-rose-400 shrink-0" />
          ) : (
            <Activity className="w-4 h-4 text-aurora shrink-0" />
          )}
          <div className="min-w-0">
            <div
              data-testid="command-status-headline"
              className="text-xs font-mono-num font-semibold text-arctic truncate"
            >
              {statusHeadline}
            </div>
            <div className="text-[11px] font-mono-num text-arctic-muted truncate">
              {p?.scenario_id ?? "No session"} · t=
              {fmtNum(telemetry?.sim_timestamp_sec, 2, "s")} /{" "}
              {fmtNum(p?.duration_sec, 1, "s")} · step #{p?.step_index ?? 0}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-1.5">
          {!readOnly ? (
            <>
              {isRunning ? (
                <button
                  type="button"
                  data-testid="quick-pause-btn"
                  disabled={busy}
                  onClick={() => onControl("pause")}
                  className="studio-btn"
                >
                  <Pause className="w-3.5 h-3.5" />
                  Pause
                </button>
              ) : (
                <button
                  type="button"
                  data-testid="quick-play-btn"
                  disabled={busy || p?.is_finished}
                  onClick={() =>
                    onControl((p?.step_index ?? 0) === 0 ? "start" : "resume")
                  }
                  className="studio-btn studio-btn-primary"
                >
                  <Play className="w-3.5 h-3.5" />
                  {(p?.step_index ?? 0) === 0 ? "Start" : "Resume"}
                </button>
              )}
              <button
                type="button"
                data-testid="quick-step-btn"
                disabled={busy || p?.is_finished}
                onClick={() => onControl("single_step")}
                className="studio-btn"
              >
                <StepForward className="w-3.5 h-3.5" />
                Step
              </button>
              <button
                type="button"
                data-testid="quick-reset-btn"
                disabled={busy}
                onClick={() => onControl("reset")}
                className="studio-btn"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Reset
              </button>
            </>
          ) : (
            <span className="px-2 py-1 text-[11px] font-mono-num bg-sky-950/70 border border-sky-700/60 text-sky-200 rounded-xs">
              READ-ONLY REPLAY — Use Replay Studio for Playback
            </span>
          )}
        </div>
      </div>

      {/* Interactive 3D World Model */}
      <World3DViewport
        roadPreview={roadPreview}
        telemetry={telemetry}
        compact={viewMode === "research"}
        onClientFps={onClient3dFps}
        className="flex-1 min-h-[380px]"
      />

      {/* Timeline Progress Strip */}
      <div className="studio-panel px-3 py-2 flex items-center gap-3">
        <span className="text-[10px] font-mono-num uppercase text-arctic-muted shrink-0">
          Scenario Timeline
        </span>
        <div className="flex-1 h-2 bg-studio-obsidian border border-studio-hairline rounded-xs overflow-hidden">
          <div
            className={`h-full transition-all duration-150 ${
              (p?.safety.collision_count ?? 0) > 0
                ? "bg-rose-500"
                : p?.planning.is_fallback
                  ? "bg-amber-500"
                  : "bg-aurora"
            }`}
            style={{ width: `${progressPct}%` }}
          />
        </div>
        <span className="text-[11px] font-mono-num text-arctic shrink-0">
          {progressPct.toFixed(0)}% · {p?.total_recorded_frames ?? 0} frames
        </span>
      </div>
    </div>
  );

  return (
    <div data-testid="command-center-view" className="h-full min-h-0">
      <ResizableSplitPane
        left={leftColumn}
        right={rightColumn}
        initialLeftPercent={viewMode === "automotive" ? 68 : 62}
      />
    </div>
  );
}
