"use client";

import { EvaluationEvidence, RouteEvidence } from "@/components/common/EvaluationEvidence";

import { useMemo, useState } from "react";
import {
  AlertTriangle,
  BookmarkPlus,
  FileJson,
  Pause,
  Play,
  RotateCcw,
  Save,
  Search,
  Sliders,
  StepForward,
  Trash2,
  Zap,
} from "lucide-react";
import { MetricTile, ModeBadge } from "@/components/common/StatusBadges";
import { api, fmtNum } from "@/lib/api";
import type {
  ExecutionPolicy,
  InspectionMode,
  ScenarioCatalogResponse,
  ScenarioSummary,
  SessionStateResponse,
  SimulationMode,
  TelemetryMessageV6,
} from "@/types/api";

interface SimulationStudioViewProps {
  sessionId: string;
  readOnly: boolean;
  scenarios: ScenarioCatalogResponse | null;
  telemetry: TelemetryMessageV6 | null;
  onSessionChanged: (state: SessionStateResponse) => void;
  onControl: (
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
  ) => Promise<void>;
  onNavigateReplay?: () => void;
  busy: boolean;
}

const FAULT_OPTIONS = [
  {
    id: "false_positive_obstacle",
    label: "False Positive Obstacle (22m ahead)",
    params: { dx_m: 22.0, dy_m: 0.0 },
  },
  {
    id: "planner_deadline_overrun",
    label: "Planner Deadline Overrun (70ms)",
    params: { latency_ms: 70.0 },
  },
  {
    id: "planner_no_valid_plan",
    label: "Planner NO_VALID_PLAN (Fail-Closed)",
    params: {},
  },
  {
    id: "sensor_delay",
    label: "Sensor Delay (0.25s)",
    params: { delay_sec: 0.25 },
  },
  {
    id: "actuator_delay",
    label: "Actuator Delay (0.12s)",
    params: { delay_sec: 0.12 },
  },
  {
    id: "perception_noise_burst",
    label: "Perception Noise Burst (2.0x)",
    params: { scale: 2.0 },
  },
  {
    id: "actor_occlusion",
    label: "Actor Occlusion (18m)",
    params: { distance_m: 18.0 },
  },
  {
    id: "drop_planner_output",
    label: "Drop Planner Output",
    params: {},
  },
];

export function SimulationStudioView({
  sessionId,
  readOnly,
  scenarios,
  telemetry,
  onSessionChanged,
  onControl,
  onNavigateReplay,
  busy,
}: SimulationStudioViewProps) {
  const [suiteFilter, setSuiteFilter] = useState<string>("all");
  const [search, setSearch] = useState<string>("");
  const [selectedScenarioId, setSelectedScenarioId] = useState<string>(
    telemetry?.payload.scenario_id || "p5_dev_01_straight_offset_recovery"
  );
  const [mode, setMode] = useState<SimulationMode>("sim_oracle");
  const [policy, setPolicy] = useState<ExecutionPolicy>(
    "deterministic_sim_time"
  );
  const [seed, setSeed] = useState<number>(42);
  const [inspectionMode, setInspectionMode] = useState<InspectionMode>("full_research");
  const [evaluationEnabled, setEvaluationEnabled] = useState(false);
  const [latCtrl, setLatCtrl] = useState<string>("stanley");
  const [lonCtrl, setLonCtrl] = useState<string>("pid");
  const [autoStart, setAutoStart] = useState<boolean>(false);

  // Experimental overrides
  const [useOverrides, setUseOverrides] = useState<boolean>(false);
  const [ovDuration, setOvDuration] = useState<string>("");
  const [ovTargetSpeed, setOvTargetSpeed] = useState<string>("");
  const [ovLighting, setOvLighting] = useState<string>("");
  const [ovEnforceDeadline, setOvEnforceDeadline] = useState<boolean>(false);

  // Custom JSON manifest
  const [showCustomJson, setShowCustomJson] = useState<boolean>(false);
  const [customJsonText, setCustomJsonText] = useState<string>("");

  // Fault injection
  const [faultType, setFaultType] = useState<string>("false_positive_obstacle");
  const [faultDuration, setFaultDuration] = useState<number>(2.5);

  const [actionMsg, setActionMsg] = useState<{
    tone: "ok" | "err";
    text: string;
  } | null>(null);
  const [launching, setLaunching] = useState<boolean>(false);

  const filteredScenarios = useMemo(() => {
    const list = scenarios?.scenarios ?? [];
    const q = search.trim().toLowerCase();
    return list.filter((s) => {
      if (suiteFilter !== "all" && s.suite !== suiteFilter) return false;
      if (
        q &&
        !s.scenario_id.toLowerCase().includes(q) &&
        !s.description.toLowerCase().includes(q) &&
        !s.category.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [scenarios, suiteFilter, search]);

  const selectedSpec: ScenarioSummary | undefined = useMemo(
    () => scenarios?.scenarios.find((s) => s.scenario_id === selectedScenarioId),
    [scenarios, selectedScenarioId]
  );

  const launchScenario = async () => {
    setLaunching(true);
    setActionMsg(null);
    try {
      const overrides: Record<string, unknown> = {};
      if (useOverrides) {
        if (ovDuration.trim()) overrides.duration_sec = Number(ovDuration);
        if (ovTargetSpeed.trim())
          overrides.target_speed_mps = Number(ovTargetSpeed);
        if (ovLighting.trim()) overrides.lighting_preset = ovLighting;
        if (ovEnforceDeadline) overrides.enforce_planner_deadline = true;
      }

      const body: Parameters<typeof api.createSession>[0] = {
        simulation_mode: mode,
        execution_policy: policy,
        seed,
        lateral_controller: latCtrl,
        longitudinal_controller: lonCtrl,
        inspection_mode: inspectionMode,
        phase07r_evaluation: evaluationEnabled,
        auto_start: autoStart,
      };
      if (showCustomJson && customJsonText.trim()) {
        body.custom_manifest = JSON.parse(customJsonText) as Record<
          string,
          unknown
        >;
      } else {
        body.scenario_id = selectedScenarioId;
        if (Object.keys(overrides).length > 0) {
          body.parameter_overrides = overrides;
        }
      }

      const state = await api.createSession(body);
      onSessionChanged(state);
      setActionMsg({
        tone: "ok",
        text: `Loaded session ${state.session_id} (${state.telemetry.payload.scenario_id}${
          state.telemetry.payload.is_experimental_manifest
            ? ` · EXPERIMENTAL: ${state.telemetry.payload.experimental_manifest_id}`
            : " · FROZEN"
        }).`,
      });
    } catch (err) {
      setActionMsg({
        tone: "err",
        text: err instanceof Error ? err.message : "Failed to create session",
      });
    } finally {
      setLaunching(false);
    }
  };

  const handleLoadJsonTemplate = async () => {
    try {
      const detail = await api.scenarioDetail(selectedScenarioId);
      setCustomJsonText(JSON.stringify(detail.manifest, null, 2));
      setShowCustomJson(true);
    } catch (err) {
      setActionMsg({
        tone: "err",
        text: err instanceof Error ? err.message : "Failed to fetch manifest JSON",
      });
    }
  };

  const handleInjectFault = async () => {
    setActionMsg(null);
    const chosen = FAULT_OPTIONS.find((f) => f.id === faultType);
    try {
      await api.injectFault(sessionId, {
        fault_type: faultType,
        duration_sec: faultDuration,
        params: chosen?.params ?? {},
      });
      setActionMsg({
        tone: "ok",
        text: `Injected live fault '${faultType}' for ${faultDuration}s.`,
      });
    } catch (err) {
      setActionMsg({
        tone: "err",
        text: err instanceof Error ? err.message : "Fault injection failed",
      });
    }
  };

  const handleClearFaults = async () => {
    try {
      await api.clearFaults(sessionId);
      setActionMsg({ tone: "ok", text: "Cleared active live faults." });
    } catch (err) {
      setActionMsg({
        tone: "err",
        text: err instanceof Error ? err.message : "Clear faults failed",
      });
    }
  };

  const handleSaveReplay = async () => {
    setActionMsg(null);
    try {
      const res = await api.saveReplay({ session_id: sessionId, include_phase07_metadata: true });
      setActionMsg({
        tone: "ok",
        text: `Saved SHA-256 verified replay '${res.replay_id}' (${res.frame_count} frames).`,
      });
    } catch (err) {
      setActionMsg({
        tone: "err",
        text: err instanceof Error ? err.message : "Save replay failed",
      });
    }
  };

  const handleRecordExperiment = async () => {
    setActionMsg(null);
    try {
      const rec = await api.recordExperiment(
        sessionId,
        "Recorded manually from Simulation Studio"
      );
      setActionMsg({
        tone: "ok",
        text: `Recorded experiment ${rec.experiment_id} into local SQLite registry.`,
      });
    } catch (err) {
      setActionMsg({
        tone: "err",
        text: err instanceof Error ? err.message : "Record experiment failed",
      });
    }
  };

  const p = telemetry?.payload;
  const isRunning = Boolean(p?.running && !p?.paused && !p?.is_finished);

  return (
    <div
      data-testid="simulation-studio-view"
      className="grid grid-cols-1 lg:grid-cols-12 gap-3 pb-4"
    >
      {p?.phase07r && <div className="lg:col-span-12 flex flex-wrap gap-2">
        <EvaluationEvidence kind="occupancy" evidence={p.phase07r} />
        <div className="studio-panel p-3"><RouteEvidence route={p.phase07r.route_metrics} /></div>
      </div>}
      {/* Left: Frozen 47-Scenario Catalog */}
      <div className="studio-panel lg:col-span-5 flex flex-col overflow-hidden max-h-[760px]">
        <div className="studio-panel-header">
          <span className="studio-label">
            Frozen Scenario Catalog ({scenarios?.total ?? 0})
          </span>
          <span className="text-[10px] font-mono-num text-arctic-dim">
            Read-Only Frozen Specs
          </span>
        </div>

        <div className="p-2.5 border-b border-studio-hairline space-y-2">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-arctic-dim absolute left-2.5 top-2" />
            <input
              type="text"
              data-testid="scenario-search-input"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search scenario ID, category, description..."
              className="studio-input w-full pl-8"
            />
          </div>
          <div className="flex flex-wrap gap-1">
            {["all", "dev", "mandatory", "heldout", "sanity_unavoidable"].map(
              (suite) => (
                <button
                  key={suite}
                  type="button"
                  data-testid={`suite-filter-${suite}`}
                  onClick={() => setSuiteFilter(suite)}
                  className={`px-2 py-0.5 text-[10px] font-mono-num uppercase rounded-xs border ${
                    suiteFilter === suite
                      ? "bg-aurora-deep border-aurora text-arctic"
                      : "bg-studio-graphite border-studio-hairline text-arctic-muted hover:text-arctic"
                  }`}
                >
                  {suite}
                  {suite !== "all" && scenarios?.suites?.[suite] !== undefined
                    ? ` (${scenarios.suites[suite]})`
                    : ""}
                </button>
              )
            )}
          </div>
        </div>

        <div className="flex-1 overflow-y-auto divide-y divide-studio-hairline/50">
          {filteredScenarios.map((sc) => (
            <button
              key={sc.scenario_id}
              type="button"
              data-testid={`scenario-item-${sc.scenario_id}`}
              onClick={() => {
                setSelectedScenarioId(sc.scenario_id);
                setShowCustomJson(false);
              }}
              className={`w-full text-left px-3 py-2 transition-colors ${
                selectedScenarioId === sc.scenario_id
                  ? "bg-aurora-deep/25 border-l-2 border-l-aurora"
                  : "hover:bg-studio-elevated/50"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-mono-num font-semibold text-arctic truncate">
                  {sc.scenario_id}
                </span>
                <span className="text-[10px] font-mono-num px-1.5 py-0.5 bg-studio-graphite border border-studio-hairline rounded-xs text-arctic-muted shrink-0">
                  {sc.suite}
                </span>
              </div>
              <div className="text-[11px] text-arctic-muted line-clamp-1 mt-0.5">
                {sc.description}
              </div>
              <div className="flex items-center gap-2 mt-1 text-[10px] font-mono-num text-arctic-dim">
                <span>{sc.road_geometry_type}</span>
                <span>· {sc.duration_sec}s</span>
                <span>· {sc.actor_count} actors</span>
                {sc.fault_count > 0 && (
                  <span className="text-amber-400">
                    · {sc.fault_count} faults
                  </span>
                )}
                {sc.expect_collision_unavoidable && (
                  <span className="text-rose-400 font-semibold">
                    · UNAVOIDABLE SANITY
                  </span>
                )}
              </div>
            </button>
          ))}
        </div>
      </div>

      {/* Right: Launch Config, Live Controls & Fault Injection */}
      <div className="lg:col-span-7 flex flex-col gap-3">
        {actionMsg && (
          <div
            data-testid="sim-studio-status-banner"
            className={`px-3 py-2 rounded-xs border text-xs font-mono-num ${
              actionMsg.tone === "ok"
                ? "bg-emerald-950/50 border-emerald-700/70 text-emerald-200"
                : "bg-rose-950/60 border-rose-700 text-rose-200"
            }`}
          >
            {actionMsg.text}
          </div>
        )}

        {/* Active Session Runtime State & Physical Standstill vs Pause Clarity */}
        <div className="studio-panel p-3 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="studio-label">
                Active Session: {sessionId}{" "}
                {p?.is_experimental_manifest && (
                  <span className="ml-1 px-1.5 py-0.5 bg-amber-950/80 border border-amber-600/70 text-amber-200 text-[10px] rounded-xs">
                    EXPERIMENTAL ({p.experimental_manifest_id})
                  </span>
                )}
              </div>
              <div className="text-xs font-mono-num text-arctic mt-0.5">
                {p?.scenario_id ?? "None"} · outcome:{" "}
                <span className="text-aurora-bright">{p?.outcome ?? "N/A"}</span>
              </div>
            </div>
            {telemetry && <ModeBadge mode={telemetry.operating_mode} />}
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            <MetricTile
              label="Lifecycle State"
              value={
                p?.is_finished
                  ? "FINISHED"
                  : p?.paused
                    ? "PAUSED"
                    : p?.is_standstill
                      ? "PHYSICAL STANDSTILL"
                      : p?.running
                        ? "RUNNING"
                        : "IDLE"
              }
              tone={
                p?.safety.collision_count
                  ? "danger"
                  : p?.is_standstill
                    ? "warn"
                    : p?.running && !p?.paused
                      ? "ok"
                      : "default"
              }
              testId="sim-lifecycle-state"
            />
            <MetricTile
              label="Sim Time / Step"
              value={`${fmtNum(telemetry?.sim_timestamp_sec, 2)} s`}
              sub={`step #${p?.step_index ?? 0}`}
            />
            <MetricTile
              label="Speed Multiplier"
              value={`${fmtNum(p?.speed_multiplier, 2)}x`}
              sub={p?.execution_policy ?? "N/A"}
            />
            <MetricTile
              label="Controllers"
              value={`${p?.control.lateral_controller ?? "?"} + ${
                p?.control.longitudinal_controller ?? "?"
              }`}
              sub={`seed=${p?.seed ?? "?"}`}
            />
          </div>

          {/* Live Transport Controls */}
          <div className="flex flex-wrap items-center gap-1.5 pt-1 border-t border-studio-hairline">
            {!readOnly ? (
              <>
                <select
                  aria-label="Active inspection profile"
                  value={p?.inspection_mode ?? "full_research"}
                  disabled={busy || !p}
                  className="studio-select"
                  onChange={async (event) => {
                    try {
                      await onControl("set_inspection_mode", { inspection_mode: event.target.value });
                    } catch (error) {
                      setActionMsg({ tone: "err", text: error instanceof Error ? error.message : "Could not change inspection profile." });
                    }
                  }}
                >
                  <option value="full_research">Full research</option>
                  <option value="lightweight">Lightweight</option>
                </select>
                {isRunning ? (
                  <button
                    type="button"
                    data-testid="sim-pause-btn"
                    disabled={busy}
                    onClick={() => void onControl("pause")}
                    className="studio-btn"
                  >
                    <Pause className="w-3.5 h-3.5" />
                    Pause
                  </button>
                ) : (
                  <button
                    type="button"
                    data-testid="sim-start-btn"
                    disabled={busy || p?.is_finished}
                    onClick={() =>
                      void onControl(
                        (p?.step_index ?? 0) === 0 ? "start" : "resume"
                      )
                    }
                    className="studio-btn studio-btn-primary"
                  >
                    <Play className="w-3.5 h-3.5" />
                    {(p?.step_index ?? 0) === 0 ? "Start" : "Resume"}
                  </button>
                )}
                <button
                  type="button"
                  data-testid="sim-step-btn"
                  disabled={busy || p?.is_finished}
                  onClick={() => void onControl("single_step")}
                  className="studio-btn"
                >
                  <StepForward className="w-3.5 h-3.5" />
                  Single Step
                </button>
                <button
                  type="button"
                  data-testid="sim-reset-btn"
                  disabled={busy}
                  onClick={() => void onControl("reset")}
                  className="studio-btn"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  Reset
                </button>

                <div className="flex items-center gap-1 ml-1">
                  {[0.5, 1.0, 2.0].map((spd) => (
                    <button
                      key={spd}
                      type="button"
                      disabled={busy}
                      onClick={() =>
                        void onControl("set_speed", { speed_multiplier: spd })
                      }
                      className={`px-2 py-1 text-[11px] font-mono-num rounded-xs border ${
                        Math.abs((p?.speed_multiplier ?? 1) - spd) < 0.05
                          ? "bg-aurora-deep border-aurora text-arctic"
                          : "bg-studio-graphite border-studio-hairline text-arctic-muted"
                      }`}
                    >
                      {spd}x
                    </button>
                  ))}
                </div>

                <div className="flex-1" />

                <button
                  type="button"
                  data-testid="sim-save-replay-btn"
                  disabled={busy}
                  onClick={() => void handleSaveReplay()}
                  className="studio-btn"
                >
                  <Save className="w-3.5 h-3.5 text-aurora" />
                  Save Replay
                </button>
                <button
                  type="button"
                  data-testid="sim-record-exp-btn"
                  disabled={busy}
                  onClick={() => void handleRecordExperiment()}
                  className="studio-btn"
                >
                  <BookmarkPlus className="w-3.5 h-3.5 text-sky-400" />
                  Record Run
                </button>
              </>
            ) : (
              <div className="flex items-center justify-between w-full text-xs text-sky-200">
                <span>
                  Currently viewing a read-only replay. Launch a new live
                  scenario below or return to Replay Studio.
                </span>
                {onNavigateReplay && (
                  <button
                    type="button"
                    onClick={onNavigateReplay}
                    className="studio-btn"
                  >
                    Open Replay Studio
                  </button>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Scenario Session Builder */}
        <div className="studio-panel p-3 space-y-3">
          <div className="flex items-center justify-between">
            <span className="studio-label flex items-center gap-1.5">
              <Sliders className="w-3.5 h-3.5 text-aurora" />
              Configure & Launch Live Session
            </span>
            <button
              type="button"
              onClick={() => void handleLoadJsonTemplate()}
              className="studio-btn text-[11px]"
            >
              <FileJson className="w-3.5 h-3.5" />
              {showCustomJson ? "Reload JSON" : "Custom Manifest JSON"}
            </button>
          </div>

          {selectedSpec && !showCustomJson && (
            <div className="p-2 bg-studio-graphite border border-studio-hairline rounded-xs text-[11px] text-arctic-muted">
              <span className="font-mono-num font-semibold text-arctic">
                {selectedSpec.scenario_id}
              </span>
              : {selectedSpec.description} (expected:{" "}
              <span className="font-mono-num text-aurora-bright">
                {selectedSpec.expected_outcome}
              </span>
              )
            </div>
          )}

          <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 text-xs">
            <label className="flex flex-col gap-1">
              <span className="text-[10px] uppercase text-arctic-muted">
                Perception Mode
              </span>
              <select
                data-testid="launch-mode-select"
                value={mode}
                onChange={(e) => setMode(e.target.value as SimulationMode)}
                className="studio-select"
              >
                <option value="sim_oracle">SIM_ORACLE (Ground Truth)</option>
                <option value="sim_perception_synthetic">
                  SIM_PERCEPTION_SYNTHETIC
                </option>
                <option value="sim_neural_camera">
                  SIM_NEURAL_CAMERA (Frozen RTX AI)
                </option>
              </select>
            </label>

            <label className="flex flex-col gap-1">
              <span className="text-[10px] uppercase text-arctic-muted">
                Execution Policy
              </span>
              <select
                data-testid="launch-policy-select"
                value={policy}
                onChange={(e) => setPolicy(e.target.value as ExecutionPolicy)}
                className="studio-select"
              >
                <option value="deterministic_sim_time">
                  deterministic_sim_time
                </option>
                <option value="wall_clock_paced">wall_clock_paced</option>
              </select>
            </label>

            <label className="flex flex-col gap-1">
              <span className="text-[10px] uppercase text-arctic-muted">
                Inspection Profile
              </span>
              <select
                value={inspectionMode}
                onChange={(e) => setInspectionMode(e.target.value as InspectionMode)}
                className="studio-select"
              >
                <option value="full_research">Full research</option>
                <option value="lightweight">Lightweight</option>
              </select>
            </label>

            <label className="flex items-center gap-2 text-xs">
              <input type="checkbox" checked={evaluationEnabled} onChange={(event) => setEvaluationEnabled(event.target.checked)} />
              Evaluation diagnostics
            </label>

            <label className="flex flex-col gap-1">
              <span className="text-[10px] uppercase text-arctic-muted">Random Seed</span>
              <input
                type="number"
                data-testid="launch-seed-input"
                min={0}
                step={1}
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value))}
                className="studio-input font-mono-num"
              />
            </label>

            <label className="flex flex-col gap-1">
              <span className="text-[10px] uppercase text-arctic-muted">
                Lateral Controller
              </span>
              <select
                value={latCtrl}
                onChange={(e) => setLatCtrl(e.target.value)}
                className="studio-select"
              >
                <option value="stanley">stanley (Primary)</option>
                <option value="pure_pursuit">pure_pursuit</option>
                <option value="simple_reference">simple_reference</option>
              </select>
            </label>

            <label className="flex flex-col gap-1">
              <span className="text-[10px] uppercase text-arctic-muted">
                Longitudinal Controller
              </span>
              <select
                value={lonCtrl}
                onChange={(e) => setLonCtrl(e.target.value)}
                className="studio-select"
              >
                <option value="pid">pid (Primary)</option>
                <option value="proportional">proportional</option>
              </select>
            </label>

            <label className="flex items-center gap-2 pt-4 text-xs text-arctic-muted cursor-pointer">
              <input
                type="checkbox"
                checked={autoStart}
                onChange={(e) => setAutoStart(e.target.checked)}
                className="accent-teal-500"
              />
              Auto-start playback
            </label>
          </div>

          {/* Optional Experimental Parameter Overrides */}
          <div className="pt-2 border-t border-studio-hairline space-y-2">
            <label className="inline-flex items-center gap-2 text-xs text-amber-200 cursor-pointer">
              <input
                type="checkbox"
                data-testid="enable-overrides-checkbox"
                checked={useOverrides}
                onChange={(e) => setUseOverrides(e.target.checked)}
                className="accent-amber-500"
              />
              Apply Experimental Parameter Overrides (creates separate
              experimental manifest ID; frozen manifest untouched)
            </label>

            {useOverrides && (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 p-2 bg-amber-950/20 border border-amber-800/50 rounded-xs">
                <label className="flex flex-col gap-1 text-[10px] text-arctic-muted">
                  Duration (s)
                  <input
                    type="number"
                    step="0.5"
                    placeholder="default"
                    value={ovDuration}
                    onChange={(e) => setOvDuration(e.target.value)}
                    className="studio-input font-mono-num"
                  />
                </label>
                <label className="flex flex-col gap-1 text-[10px] text-arctic-muted">
                  Target Speed (m/s)
                  <input
                    type="number"
                    step="0.5"
                    placeholder="default"
                    value={ovTargetSpeed}
                    onChange={(e) => setOvTargetSpeed(e.target.value)}
                    className="studio-input font-mono-num"
                  />
                </label>
                <label className="flex flex-col gap-1 text-[10px] text-arctic-muted">
                  Lighting Preset
                  <select
                    value={ovLighting}
                    onChange={(e) => setOvLighting(e.target.value)}
                    className="studio-select"
                  >
                    <option value="">(scenario default)</option>
                    <option value="daylight">daylight</option>
                    <option value="dusk">dusk</option>
                    <option value="glare">glare</option>
                    <option value="overcast">overcast</option>
                  </select>
                </label>
                <label className="flex items-center gap-1.5 pt-3 text-[11px] text-amber-200 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={ovEnforceDeadline}
                    onChange={(e) => setOvEnforceDeadline(e.target.checked)}
                    className="accent-amber-500"
                  />
                  Enforce 40ms deadline
                </label>
              </div>
            )}
          </div>

          {showCustomJson && (
            <div className="space-y-1">
              <div className="flex items-center justify-between text-[11px] text-amber-200">
                <span>
                  Custom Validated Scenario JSON Manifest (tagged Experimental)
                </span>
                <button
                  type="button"
                  onClick={() => setShowCustomJson(false)}
                  className="text-arctic-dim hover:text-arctic"
                >
                  Cancel JSON
                </button>
              </div>
              <textarea
                rows={7}
                value={customJsonText}
                onChange={(e) => setCustomJsonText(e.target.value)}
                className="studio-input w-full font-mono-num text-[11px]"
              />
            </div>
          )}

          <div className="flex justify-end">
            <button
              type="button"
              data-testid="launch-scenario-btn"
              disabled={launching}
              onClick={() => void launchScenario()}
              className="studio-btn studio-btn-primary px-4 py-1.5"
            >
              <Play className="w-3.5 h-3.5" />
              {launching ? "Creating Session..." : "Load Scenario Session"}
            </button>
          </div>
        </div>

        {/* Live Fault Injection Console */}
        <div className="studio-panel p-3 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="studio-label flex items-center gap-1.5 text-amber-300">
              <Zap className="w-3.5 h-3.5" />
              Live Fault Injection (Simulation Only)
            </span>
            <span className="text-[10px] font-mono-num text-arctic-dim">
              Active faults: {p?.safety.active_faults.length ?? 0}
            </span>
          </div>

          <div className="flex flex-wrap items-end gap-2">
            <label className="flex-1 min-w-[200px] flex flex-col gap-1 text-[10px] uppercase text-arctic-muted">
              Fault Type
              <select
                data-testid="fault-type-select"
                value={faultType}
                onChange={(e) => setFaultType(e.target.value)}
                disabled={readOnly}
                className="studio-select"
              >
                {FAULT_OPTIONS.map((f) => (
                  <option key={f.id} value={f.id}>
                    {f.label}
                  </option>
                ))}
              </select>
            </label>
            <label className="w-28 flex flex-col gap-1 text-[10px] uppercase text-arctic-muted">
              Duration (s)
              <input
                type="number"
                min={0.2}
                max={30}
                step={0.5}
                value={faultDuration}
                onChange={(e) => setFaultDuration(Number(e.target.value))}
                disabled={readOnly}
                className="studio-input font-mono-num"
              />
            </label>
            <button
              type="button"
              data-testid="inject-fault-btn"
              disabled={readOnly || busy}
              onClick={() => void handleInjectFault()}
              className="studio-btn studio-btn-danger"
            >
              <AlertTriangle className="w-3.5 h-3.5" />
              Inject Fault
            </button>
            <button
              type="button"
              data-testid="clear-faults-btn"
              disabled={readOnly || busy}
              onClick={() => void handleClearFaults()}
              className="studio-btn"
            >
              <Trash2 className="w-3.5 h-3.5" />
              Clear Faults
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
