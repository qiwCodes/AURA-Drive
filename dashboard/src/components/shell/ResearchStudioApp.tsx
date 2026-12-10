"use client";

import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  Box,
  Compass,
  Eye,
  Film,
  FlaskConical,
  GitBranch,
  PlayCircle,
  RefreshCw,
  ShieldAlert,
  SlidersHorizontal,
} from "lucide-react";
import { CommandCenterView } from "@/components/command/CommandCenterView";
import {
  ConnectionBadge,
  ModeBadge,
  StreamKindBadge,
  ValidityBadge,
} from "@/components/common/StatusBadges";
import { SystemDiagnosticsView } from "@/components/diagnostics/SystemDiagnosticsView";
import { ExperimentHubView } from "@/components/experiments/ExperimentHubView";
import { PerceptionLabView } from "@/components/perception/PerceptionLabView";
import { PlanningLabView } from "@/components/planning/PlanningLabView";
import { ReplayStudioView } from "@/components/replay/ReplayStudioView";
import { SimulationStudioView } from "@/components/simulation/SimulationStudioView";
import { World3DViewport } from "@/components/world3d/World3DViewport";
import { api, BACKEND_HTTP_BASE } from "@/lib/api";
import { useTelemetrySocket } from "@/lib/useTelemetrySocket";
import type {
  HardwareResponse,
  ModelRegistryResponse,
  ReadinessResponse,
  ReplayInfo,
  RoadPreview,
  ScenarioCatalogResponse,
  SessionStateResponse,
  TelemetryMessageV6,
  ViewMode,
  WorkspaceTab,
} from "@/types/api";

const NAV_ITEMS: Array<{
  id: WorkspaceTab;
  label: string;
  short: string;
  keyHint: string;
  icon: typeof Compass;
}> = [
  { id: "command", label: "Command Center", short: "Command", keyHint: "1", icon: Compass },
  { id: "world3d", label: "3D World Model", short: "3D World", keyHint: "2", icon: Box },
  { id: "perception", label: "Perception Lab", short: "Perception", keyHint: "3", icon: Eye },
  { id: "planning", label: "Planning Lab", short: "Planning", keyHint: "4", icon: GitBranch },
  { id: "simulation", label: "Simulation Studio", short: "Simulation", keyHint: "5", icon: PlayCircle },
  { id: "replay", label: "Replay Studio", short: "Replay", keyHint: "6", icon: Film },
  { id: "experiments", label: "Experiment Hub", short: "Experiments", keyHint: "7", icon: FlaskConical },
  { id: "diagnostics", label: "System Diagnostics", short: "Diagnostics", keyHint: "8", icon: Activity },
];

export function ResearchStudioApp() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("command");
  const [viewMode, setViewMode] = useState<ViewMode>("research");

  const [sessionId, setSessionId] = useState<string>("default");
  const [readOnly, setReadOnly] = useState<boolean>(false);
  const [roadPreview, setRoadPreview] = useState<RoadPreview | null>(null);
  const [replayInfo, setReplayInfo] = useState<ReplayInfo | null>(null);
  const [fallbackTelemetry, setFallbackTelemetry] =
    useState<TelemetryMessageV6 | null>(null);

  const [scenarios, setScenarios] = useState<ScenarioCatalogResponse | null>(null);
  const [models, setModels] = useState<ModelRegistryResponse | null>(null);
  const [readiness, setReadiness] = useState<ReadinessResponse | null>(null);
  const [hardware, setHardware] = useState<HardwareResponse | null>(null);

  const [client3dFps, setClient3dFps] = useState<number>(0);
  const [busy, setBusy] = useState<boolean>(false);
  const [bootstrapError, setBootstrapError] = useState<string | null>(null);

  const refreshSessionState = useCallback(async (sid: string) => {
    const state = await api.sessionState(sid);
    setSessionId(state.session_id);
    setReadOnly(state.read_only);
    setRoadPreview(state.road_preview);
    setReplayInfo(state.replay_info);
    setFallbackTelemetry(state.telemetry);
  }, []);

  const handleSessionChanged = useCallback((state: SessionStateResponse) => {
    setSessionId(state.session_id);
    setReadOnly(state.read_only);
    setRoadPreview(state.road_preview);
    setReplayInfo(state.replay_info);
    setFallbackTelemetry(state.telemetry);
  }, []);

  const socket = useTelemetrySocket(sessionId, {
    maxHz: 15,
    includeGroundTruth: true,
    onResetGeneration: () => {
      void refreshSessionState(sessionId).catch(() => undefined);
    },
  });

  const activeTelemetry: TelemetryMessageV6 | null =
    socket.telemetry && socket.telemetry.session_id === sessionId
      ? socket.telemetry
      : fallbackTelemetry;

  // Initial bootstrap from real backend endpoints (zero fake fallbacks!)
  const bootstrap = useCallback(async () => {
    setBootstrapError(null);
    try {
      const [sc, md, rd, hw, sessList] = await Promise.all([
        api.scenarios(),
        api.models(),
        api.readiness(),
        api.hardware(),
        api.sessions(),
      ]);
      setScenarios(sc);
      setModels(md);
      setReadiness(rd);
      setHardware(hw);

      const initialId =
        sessList.sessions.find((s) => s.session_id === "default")?.session_id ??
        sessList.sessions[0]?.session_id;
      if (initialId) {
        await refreshSessionState(initialId);
      } else {
        const created = await api.createSession({
          scenario_id: "p5_dev_01_straight_offset_recovery",
          simulation_mode: "sim_oracle",
          auto_start: false,
        });
        handleSessionChanged(created);
      }
    } catch (err) {
      setBootstrapError(
        err instanceof Error
          ? err.message
          : `Unable to reach AURA Drive backend at ${BACKEND_HTTP_BASE}`
      );
    }
  }, [refreshSessionState, handleSessionChanged]);

  useEffect(() => {
    void bootstrap();
  }, [bootstrap]);

  // Periodic lightweight hardware polling (every 2.5s)
  useEffect(() => {
    const id = setInterval(() => {
      void api
        .hardware()
        .then(setHardware)
        .catch(() => undefined);
    }, 2500);
    return () => clearInterval(id);
  }, []);

  const handleControl = useCallback(
    async (
      action:
        | "start"
        | "pause"
        | "resume"
        | "reset"
        | "single_step"
        | "set_speed"
        | "set_policy"
        | "set_mode"
        | "set_controllers"
        | "set_inspection_mode",
      extra?: Record<string, unknown>
    ) => {
      if (readOnly) return;
      setBusy(true);
      try {
        const nextState = await api.controlSession(sessionId, {
          action,
          ...(extra ?? {}),
        });
        handleSessionChanged(nextState);
      } finally {
        setBusy(false);
      }
    },
    [sessionId, readOnly, handleSessionChanged]
  );

  // Keyboard shortcuts (1-8 tabs, Space play/pause, . single-step)
  useEffect(() => {
    const onKeyDown = (ev: KeyboardEvent) => {
      const target = ev.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }
      if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
      const idx = Number(ev.key) - 1;
      if (idx >= 0 && idx < NAV_ITEMS.length) {
        setActiveTab(NAV_ITEMS[idx].id);
        return;
      }
      if (ev.key === "." && !readOnly && !busy) {
        ev.preventDefault();
        void handleControl("single_step");
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [readOnly, busy, handleControl]);

  return (
    <div className="min-h-screen h-screen flex flex-col bg-studio-obsidian text-arctic overflow-hidden">
      {/* Persistent Non-Dismissible Safety Scope Banner */}
      <div
        data-testid="safety-scope-banner"
        className="shrink-0 bg-[#18120B] border-b border-amber-700/60 px-3 py-1 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono-num"
      >
        <div className="flex items-center gap-2 text-amber-200">
          <ShieldAlert className="w-3.5 h-3.5 text-amber-400 shrink-0" />
          <span className="font-semibold tracking-wider uppercase">
            SIMULATION ONLY — EXPERIMENTAL RESEARCH
          </span>
          <span className="hidden md:inline text-amber-200/75">
            No physical vehicle actuation, live CAN, or real-road deployment.
            Frozen Phase 01–05 checkpoints preserved.
          </span>
        </div>
        <div className="flex items-center gap-2 text-[10px] text-amber-300/90">
          <span>Contract v6.0.0</span>
          <span>·</span>
          <span>
            Frozen Hashes:{" "}
            {readiness
              ? readiness.checks.frozen_hashes_ok
                ? "VERIFIED"
                : "CHECK FAILED"
              : "CHECKING"}
          </span>
        </div>
      </div>

      {/* Top Studio Header */}
      <header className="shrink-0 bg-studio-graphite border-b border-studio-hairline px-3 py-1.5 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-6 h-6 rounded-xs bg-aurora-deep border border-aurora flex items-center justify-center font-mono-num font-bold text-xs text-arctic shrink-0">
            A
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h1 className="text-sm font-semibold tracking-tight text-arctic truncate">
                AURA Drive Research Studio
              </h1>
              {activeTelemetry && (
                <StreamKindBadge kind={activeTelemetry.stream_kind} />
              )}
              {activeTelemetry && (
                <ModeBadge mode={activeTelemetry.operating_mode} />
              )}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2 flex-wrap">
          {activeTelemetry && (
            <ValidityBadge state={activeTelemetry.validity_state} />
          )}

          {/* Automotive vs Research View Toggle */}
          <div
            data-testid="view-mode-toggle"
            className="inline-flex border border-studio-border rounded-xs overflow-hidden bg-studio-obsidian"
          >
            <button
              type="button"
              data-testid="view-mode-automotive"
              onClick={() => setViewMode("automotive")}
              className={`px-2 py-0.5 text-[11px] font-medium transition-colors ${
                viewMode === "automotive"
                  ? "bg-aurora-deep text-arctic"
                  : "text-arctic-muted hover:text-arctic"
              }`}
            >
              Automotive
            </button>
            <button
              type="button"
              data-testid="view-mode-research"
              onClick={() => setViewMode("research")}
              className={`px-2 py-0.5 text-[11px] font-medium inline-flex items-center gap-1 transition-colors ${
                viewMode === "research"
                  ? "bg-aurora-deep text-arctic"
                  : "text-arctic-muted hover:text-arctic"
              }`}
            >
              <SlidersHorizontal className="w-3 h-3" />
              Research
            </button>
          </div>

          <ConnectionBadge
            status={socket.status}
            hz={socket.clientReceiveHz}
            dropped={activeTelemetry?.backpressure.dropped_messages ?? 0}
          />
        </div>
      </header>

      {/* Main Body: Left Nav Rail + Active Workspace */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        <nav
          aria-label="Research Studio Workspaces"
          className="w-14 xl:w-48 shrink-0 bg-studio-graphite border-r border-studio-hairline flex flex-col py-2 px-1.5 gap-1 overflow-y-auto"
        >
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                data-testid={`nav-${item.id}`}
                title={`${item.label} (Shortcut: ${item.keyHint})`}
                onClick={() => setActiveTab(item.id)}
                className={`flex items-center justify-center xl:justify-between px-2 py-2 rounded-xs text-xs font-medium border transition-colors ${
                  active
                    ? "bg-studio-elevated border-aurora/70 text-arctic"
                    : "border-transparent text-arctic-muted hover:bg-studio-navy hover:text-arctic"
                }`}
              >
                <span className="flex items-center gap-2 min-w-0">
                  <Icon
                    className={`w-4 h-4 shrink-0 ${
                      active ? "text-aurora-bright" : "text-arctic-dim"
                    }`}
                  />
                  <span className="hidden xl:inline truncate">
                    {item.label}
                  </span>
                </span>
                <span className="hidden xl:inline text-[10px] font-mono-num text-arctic-dim">
                  {item.keyHint}
                </span>
              </button>
            );
          })}

          <div className="mt-auto pt-2 border-t border-studio-hairline hidden xl:block px-1.5 text-[10px] font-mono-num text-arctic-dim space-y-0.5">
            <div className="truncate">Session: {sessionId}</div>
            <div className="truncate">
              Scenario: {activeTelemetry?.payload.scenario_id ?? "—"}
            </div>
            <div>Keys: 1–8 tabs · . step</div>
          </div>
        </nav>

        <main className="flex-1 min-w-0 min-h-0 overflow-y-auto p-2.5 bg-studio-obsidian">
          {bootstrapError && (
            <div
              data-testid="backend-unreachable-banner"
              className="mb-3 p-3 bg-rose-950/70 border border-rose-600 rounded-xs flex flex-wrap items-center justify-between gap-2 text-xs text-rose-100"
            >
              <div>
                <strong>Backend Disconnected ({BACKEND_HTTP_BASE}):</strong>{" "}
                {bootstrapError}. No mock or synthetic fallback values are shown.
              </div>
              <button
                type="button"
                onClick={() => void bootstrap()}
                className="studio-btn"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                Retry Connection
              </button>
            </div>
          )}

          {activeTab === "command" && (
            <CommandCenterView
              sessionId={sessionId}
              readOnly={readOnly}
              viewMode={viewMode}
              roadPreview={roadPreview}
              telemetry={activeTelemetry}
              hardware={hardware}
              client3dFps={client3dFps}
              onClient3dFps={setClient3dFps}
              onControl={(a) => handleControl(a)}
              busy={busy}
            />
          )}

          {activeTab === "world3d" && (
            <div className="h-full min-h-[560px] flex flex-col gap-2">
              <World3DViewport
                roadPreview={roadPreview}
                telemetry={activeTelemetry}
                onClientFps={setClient3dFps}
                className="flex-1"
              />
            </div>
          )}

          {activeTab === "perception" && (
            <PerceptionLabView
              sessionId={sessionId}
              telemetry={activeTelemetry}
              models={models}
              readOnly={readOnly}
              onSwitchMode={async (m) => {
                await handleControl("set_mode", { simulation_mode: m });
              }}
            />
          )}

          {activeTab === "planning" && (
            <PlanningLabView
              sessionId={sessionId}
              telemetry={activeTelemetry}
            />
          )}

          {activeTab === "simulation" && (
            <SimulationStudioView
              sessionId={sessionId}
              readOnly={readOnly}
              scenarios={scenarios}
              telemetry={activeTelemetry}
              onSessionChanged={handleSessionChanged}
              onControl={handleControl}
              onNavigateReplay={() => setActiveTab("replay")}
              busy={busy}
            />
          )}

          {activeTab === "replay" && (
            <ReplayStudioView
              sessionId={sessionId}
              readOnly={readOnly}
              roadPreview={roadPreview}
              telemetry={activeTelemetry}
              replayInfo={replayInfo}
              onSessionChanged={handleSessionChanged}
            />
          )}

          {activeTab === "experiments" && (
            <ExperimentHubView
              activeSessionId={sessionId}
              readOnly={readOnly}
            />
          )}

          {activeTab === "diagnostics" && (
            <SystemDiagnosticsView
              client3dFps={client3dFps}
              clientWsHz={socket.clientReceiveHz}
              readiness={readiness}
            />
          )}
        </main>
      </div>
    </div>
  );
}
