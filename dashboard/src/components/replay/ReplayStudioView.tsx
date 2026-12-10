"use client";

import { RouteEvidence } from "@/components/common/EvaluationEvidence";
import type { Phase07rRouteMetrics } from "@/types/api";

import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  Film,
  Lock,
  Pause,
  Play,
  RefreshCw,
  ShieldCheck,
  StepBack,
  StepForward,
} from "lucide-react";
import { CameraFrameViewer } from "@/components/common/CameraFrameViewer";
import { MetricTile } from "@/components/common/StatusBadges";
import { World3DViewport } from "@/components/world3d/World3DViewport";
import { api, fmtNum } from "@/lib/api";
import type {
  ReplayCatalogItem,
  ReplayInfo,
  RoadPreview,
  SessionStateResponse,
  TelemetryMessageV6,
} from "@/types/api";

interface ReplayStudioViewProps {
  sessionId: string;
  readOnly: boolean;
  roadPreview: RoadPreview | null;
  telemetry: TelemetryMessageV6 | null;
  replayInfo: ReplayInfo | null;
  onSessionChanged: (state: SessionStateResponse) => void;
}

export function ReplayStudioView({
  sessionId,
  readOnly,
  roadPreview,
  telemetry,
  replayInfo,
  onSessionChanged,
}: ReplayStudioViewProps) {
  const [replays, setReplays] = useState<ReplayCatalogItem[]>([]);
  const [loadingId, setLoadingId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadCatalog = useCallback(async () => {
    try {
      const res = await api.replays();
      setReplays(res.replays);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to list replays");
    }
  }, []);

  useEffect(() => {
    void loadCatalog();
  }, [loadCatalog]);

  const handleLoadReplay = async (replayId: string) => {
    setLoadingId(replayId);
    setError(null);
    try {
      const state = await api.loadReplay(replayId);
      onSessionChanged(state);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load replay");
    } finally {
      setLoadingId(null);
    }
  };

  const handleReplayControl = async (
    action:
      | "play"
      | "pause"
      | "seek"
      | "step_forward"
      | "step_backward"
      | "set_speed",
    extra?: { step_index?: number; speed_multiplier?: number }
  ) => {
    if (!readOnly) return;
    try {
      const state = await api.controlReplay(sessionId, { action, ...extra });
      onSessionChanged(state);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Replay playback failed");
    }
  };

  const p = telemetry?.payload;
  const maxFrame = Math.max(0, (replayInfo?.frame_count ?? 1) - 1);
  const curStep = p?.step_index ?? 0;

  return (
    <div
      data-testid="replay-studio-view"
      className="grid grid-cols-1 lg:grid-cols-12 gap-3 pb-4"
    >
      {/* Left: Verified Local Replay Catalog */}
      <div className="studio-panel lg:col-span-4 flex flex-col overflow-hidden max-h-[760px]">
        <div className="studio-panel-header">
          <span className="studio-label flex items-center gap-1.5">
            <Film className="w-3.5 h-3.5 text-aurora" />
            Local Replay Archive ({replays.length})
          </span>
          <button
            type="button"
            onClick={() => void loadCatalog()}
            className="studio-btn py-0.5 px-1.5 text-[10px]"
          >
            <RefreshCw className="w-3 h-3" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto divide-y divide-studio-hairline/50">
          {replays.length === 0 ? (
            <div className="p-4 text-xs text-arctic-dim">
              No saved `.json` / `.json.gz` replays found in allowed local
              directories. Save a run from Simulation Studio to inspect it here.
            </div>
          ) : (
            replays.map((rp) => (
              <div
                key={rp.replay_id}
                data-testid={`replay-item-${rp.filename}`}
                className={`p-2.5 space-y-1 ${
                  replayInfo?.replay_id === rp.replay_id
                    ? "bg-sky-950/35 border-l-2 border-l-sky-400"
                    : "hover:bg-studio-elevated/40"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-mono-num font-semibold text-arctic truncate">
                    {rp.filename}
                  </span>
                  {rp.sha256_verified ? (
                    <span className="inline-flex items-center gap-0.5 text-[10px] font-mono-num text-emerald-300 shrink-0">
                      <ShieldCheck className="w-3 h-3" />
                      SHA-256
                    </span>
                  ) : (
                    <span className="text-[10px] font-mono-num text-rose-300 shrink-0">
                      UNVERIFIED
                    </span>
                  )}
                </div>
                <div className="text-[11px] font-mono-num text-arctic-muted truncate">
                  {rp.scenario_id ?? "unknown"} · {rp.simulation_mode ?? "N/A"}
                </div>
                <div className="flex items-center justify-between text-[10px] font-mono-num text-arctic-dim">
                  <span>
                    {rp.frame_count ?? "?"} frames · {rp.outcome ?? "N/A"}
                  </span>
                  <button
                    type="button"
                    data-testid={`load-replay-btn-${rp.filename}`}
                    disabled={loadingId === rp.replay_id}
                    onClick={() => void handleLoadReplay(rp.replay_id)}
                    className="studio-btn py-0.5 px-2 text-[10px]"
                  >
                    {loadingId === rp.replay_id ? "Loading..." : "Load Read-Only"}
                  </button>
                </div>
                {rp.error && (
                  <div className="text-[10px] text-rose-300">{rp.error}</div>
                )}
              </div>
            ))
          )}
        </div>
      </div>

      {/* Right: Read-Only Playback Deck, 3D + Synchronized Camera & Events */}
      <div className="lg:col-span-8 flex flex-col gap-3">
        {error && (
          <div className="px-3 py-2 bg-rose-950/60 border border-rose-700 text-rose-200 text-xs rounded-xs">
            {error}
          </div>
        )}

        {!readOnly || !replayInfo ? (
          <div className="studio-panel p-6 text-center space-y-2">
            <Lock className="w-8 h-8 text-sky-400 mx-auto" />
            <div className="text-sm font-semibold text-arctic">
              Select a Verified Local Replay to Enter Read-Only Playback Mode
            </div>
            <p className="text-xs text-arctic-muted max-w-md mx-auto">
              Replay Studio strictly verifies embedded SHA-256 payload integrity
              before playback and isolates recorded simulation replays from live
              closed-loop actuation and fault injection.
            </p>
          </div>
        ) : (
          <>
            {/* Strict Read-Only Provenance Banner */}
            <div
              data-testid="replay-readonly-banner"
              className="px-3 py-2 bg-sky-950/50 border border-sky-600/70 rounded-xs flex flex-wrap items-center justify-between gap-2 text-xs text-sky-100"
            >
              <div className="flex items-center gap-2">
                <Lock className="w-4 h-4 text-sky-400 shrink-0" />
                <span>
                  <strong>READ-ONLY REPLAY MODE ({telemetry?.stream_kind}):</strong>{" "}
                  Live actuation, fault injection, and session mutation are
                  disabled.
                </span>
              </div>
              <span className="font-mono-num text-[10px] text-sky-300">
                SHA-256: {replayInfo.integrity_sha256.slice(0, 16)}…
                {replayInfo.phase07 && ` · Inspection at export: ${replayInfo.phase07.inspection_profile_at_export}`}
              </span>
            </div>

            {/* Unavailable Overlay Notice (Epistemic Honesty) */}
            {replayInfo.unavailable_layers.length > 0 && (
              <div
                data-testid="replay-unavailable-overlays-notice"
                className="px-3 py-1.5 bg-amber-950/40 border border-amber-700/60 rounded-xs flex items-center gap-2 text-[11px] text-amber-200"
              >
                <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                <span>
                  <strong>Unstored Replay Layers Honestly Omitted:</strong>{" "}
                  {replayInfo.unavailable_layers.join(", ")} were not persisted
                  inside this v5.0.0 replay file and are NOT fabricated during
                  playback. Front camera is geometrically reconstructed from
                  recorded states.
                </span>
              </div>
            )}

            {/* Playback Transport + Timeline Scrubber */}
            <div className="studio-panel p-3 space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1.5">
                  {p?.running && !p?.paused ? (
                    <button
                      type="button"
                      data-testid="replay-pause-btn"
                      onClick={() => void handleReplayControl("pause")}
                      className="studio-btn"
                    >
                      <Pause className="w-3.5 h-3.5" />
                      Pause
                    </button>
                  ) : (
                    <button
                      type="button"
                      data-testid="replay-play-btn"
                      onClick={() => void handleReplayControl("play")}
                      className="studio-btn studio-btn-primary"
                    >
                      <Play className="w-3.5 h-3.5" />
                      Play
                    </button>
                  )}
                  <button
                    type="button"
                    data-testid="replay-step-back-btn"
                    onClick={() => void handleReplayControl("step_backward")}
                    className="studio-btn"
                  >
                    <StepBack className="w-3.5 h-3.5" />
                    -1
                  </button>
                  <button
                    type="button"
                    data-testid="replay-step-fwd-btn"
                    onClick={() => void handleReplayControl("step_forward")}
                    className="studio-btn"
                  >
                    <StepForward className="w-3.5 h-3.5" />
                    +1
                  </button>

                  <div className="flex items-center gap-1 ml-2">
                    {[0.5, 1.0, 2.0].map((spd) => (
                      <button
                        key={spd}
                        type="button"
                        onClick={() =>
                          void handleReplayControl("set_speed", {
                            speed_multiplier: spd,
                          })
                        }
                        className={`px-2 py-0.5 text-[11px] font-mono-num rounded-xs border ${
                          Math.abs((p?.speed_multiplier ?? 1) - spd) < 0.05
                            ? "bg-aurora-deep border-aurora text-arctic"
                            : "bg-studio-graphite border-studio-hairline text-arctic-muted"
                        }`}
                      >
                        {spd}x
                      </button>
                    ))}
                  </div>
                </div>

                <div className="text-xs font-mono-num text-arctic">
                  Frame #{curStep} / {maxFrame} · t=
                  {fmtNum(telemetry?.sim_timestamp_sec, 2, "s")} /{" "}
                  {fmtNum(replayInfo.duration_sec, 2, "s")}
                </div>
              </div>

              <input
                type="range"
                data-testid="replay-scrubber"
                min={0}
                max={maxFrame}
                value={curStep}
                onChange={(e) =>
                  void handleReplayControl("seek", {
                    step_index: Number(e.target.value),
                  })
                }
                className="w-full accent-teal-500"
              />
            </div>

            {/* Synchronized 3D + Reconstructed Camera */}
            <div className="grid grid-cols-1 xl:grid-cols-12 gap-2.5">
              <World3DViewport
                roadPreview={roadPreview}
                telemetry={telemetry}
                compact
                className="xl:col-span-7 min-h-[320px]"
              />
              <div className="xl:col-span-5 flex flex-col gap-2">
                <CameraFrameViewer
                  sessionId={sessionId}
                  kind="camera"
                  step={curStep}
                  availableKinds={
                    p?.perception.available_frame_kinds ?? ["camera"]
                  }
                  title="Synchronized Replay Camera"
                  badgeText="RECONSTRUCTED"
                />
                <div className="grid grid-cols-2 gap-1.5">
                  <MetricTile
                    label="Recorded Outcome"
                    value={replayInfo.outcome}
                    tone={
                      replayInfo.outcome.includes("collision")
                        ? "danger"
                        : "ok"
                    }
                  />
                  <MetricTile
                    label="Termination"
                    value={replayInfo.termination_reason}
                  />
                </div>
                <RouteEvidence route={(replayInfo.evaluation_summary.phase07r as { route_metrics?: Phase07rRouteMetrics } | undefined)?.route_metrics} />
              </div>
            </div>

            {/* Event Markers */}
            <div className="studio-panel p-3 space-y-1.5">
              <div className="studio-label">
                Recorded Event Markers ({replayInfo.event_markers.length}) —
                Click to Jump
              </div>
              <div className="max-h-36 overflow-y-auto flex flex-wrap gap-1.5">
                {replayInfo.event_markers.length === 0 ? (
                  <span className="text-xs text-arctic-dim">
                    No discrete anomaly events recorded in this replay.
                  </span>
                ) : (
                  replayInfo.event_markers.map((ev, i) => (
                    <button
                      key={i}
                      type="button"
                      onClick={() =>
                        void handleReplayControl("seek", {
                          step_index: ev.step_index,
                        })
                      }
                      className="px-2 py-1 text-[11px] font-mono-num bg-studio-graphite hover:bg-studio-elevated border border-studio-hairline rounded-xs text-left"
                    >
                      <span className="text-aurora-bright">
                        #{ev.step_index} ({ev.sim_time_sec.toFixed(2)}s)
                      </span>{" "}
                      <span className="text-arctic">{ev.event_type}</span>
                    </button>
                  ))
                )}
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
