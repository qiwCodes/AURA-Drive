"use client";

import { EvaluationEvidence, RouteEvidence } from "@/components/common/EvaluationEvidence";
import type { Phase07rRouteMetrics, Phase07rSemantic } from "@/types/api";

import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  BookmarkPlus,
  CheckCircle2,
  Download,
  FlaskConical,
  GitCompare,
  RefreshCw,
} from "lucide-react";
import { api, fmtNum } from "@/lib/api";
import type {
  ExperimentCompareResponse,
  ExperimentRecord,
} from "@/types/api";

interface ExperimentHubViewProps {
  activeSessionId: string;
  readOnly: boolean;
}

export function ExperimentHubView({
  activeSessionId,
  readOnly,
}: ExperimentHubViewProps) {
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([]);
  const [modeFilter, setModeFilter] = useState<string>("");
  const [sourceFilter, setSourceFilter] = useState<string>("");
  const [scenarioFilter, setScenarioFilter] = useState<string>("");
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [comparison, setComparison] =
    useState<ExperimentCompareResponse | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadExperiments = useCallback(async () => {
    try {
      const res = await api.experiments({
        mode: modeFilter || undefined,
        source: sourceFilter || undefined,
        scenario_id: scenarioFilter || undefined,
        limit: 150,
      });
      setExperiments(res.experiments);
      setError(null);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to load experiment history"
      );
    }
  }, [modeFilter, sourceFilter, scenarioFilter]);

  useEffect(() => {
    void loadExperiments();
  }, [loadExperiments]);

  const toggleSelect = (id: string) => {
    setSelectedIds((prev) =>
      prev.includes(id)
        ? prev.filter((x) => x !== id)
        : prev.length < 4
          ? [...prev, id]
          : prev
    );
  };

  const handleCompare = async () => {
    if (selectedIds.length < 2) return;
    setError(null);
    try {
      const res = await api.compareExperiments(selectedIds);
      setComparison(res);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to compare experiments"
      );
    }
  };

  const handleRecordActive = async () => {
    setStatusMsg(null);
    setError(null);
    try {
      const rec = await api.recordExperiment(
        activeSessionId,
        "Recorded from Experiment Hub"
      );
      setStatusMsg(`Recorded experiment ${rec.experiment_id}`);
      await loadExperiments();
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to record active session"
      );
    }
  };

  return (
    <div
      data-testid="experiment-hub-view"
      className="flex flex-col gap-3 pb-4"
    >
      {/* Header & Controls */}
      <div className="studio-panel px-3 py-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <FlaskConical className="w-4 h-4 text-aurora" />
          <div>
            <div className="text-xs font-semibold text-arctic uppercase tracking-wider">
              Experiment Hub — SQLite Registry & Compatibility-Qualified Compare
            </div>
            <div className="text-[11px] font-mono-num text-arctic-muted">
              {experiments.length} experiments indexed · Select 2–4 runs for
              side-by-side scientific comparison
            </div>
          </div>
        </div>

        <div className="flex items-center gap-1.5 flex-wrap">
          {!readOnly && (
            <button
              type="button"
              data-testid="exp-record-active-btn"
              onClick={() => void handleRecordActive()}
              className="studio-btn studio-btn-primary"
            >
              <BookmarkPlus className="w-3.5 h-3.5" />
              Record Active Session
            </button>
          )}
          <button
            type="button"
            data-testid="exp-compare-btn"
            disabled={selectedIds.length < 2}
            onClick={() => void handleCompare()}
            className="studio-btn"
          >
            <GitCompare className="w-3.5 h-3.5 text-aurora" />
            Compare ({selectedIds.length})
          </button>
          <a
            href={api.exportExperimentsUrl("json")}
            download="aura_experiments.json"
            data-testid="exp-export-json"
            className="studio-btn"
          >
            <Download className="w-3.5 h-3.5" />
            JSON
          </a>
          <a
            href={api.exportExperimentsUrl("csv")}
            download="aura_experiments.csv"
            data-testid="exp-export-csv"
            className="studio-btn"
          >
            <Download className="w-3.5 h-3.5" />
            CSV
          </a>
          <button
            type="button"
            onClick={() => void loadExperiments()}
            className="studio-btn"
          >
            <RefreshCw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Filters */}
      <div className="studio-panel p-2.5 flex flex-wrap items-center gap-2 text-xs">
        <input
          type="text"
          value={scenarioFilter}
          onChange={(e) => setScenarioFilter(e.target.value)}
          placeholder="Filter by scenario ID..."
          className="studio-input w-56"
        />
        <select
          value={modeFilter}
          onChange={(e) => setModeFilter(e.target.value)}
          className="studio-select"
        >
          <option value="">All Modes</option>
          <option value="sim_oracle">sim_oracle</option>
          <option value="sim_perception_synthetic">
            sim_perception_synthetic
          </option>
          <option value="sim_neural_camera">sim_neural_camera</option>
        </select>
        <select
          value={sourceFilter}
          onChange={(e) => setSourceFilter(e.target.value)}
          className="studio-select"
        >
          <option value="">All Sources</option>
          <option value="phase06_live">Phase 06 Live Runs</option>
          <option value="phase05_archived_eval">
            Phase 05 Archived Evaluations
          </option>
          <option value="phase07_archived_eval">Phase 07 Neural Ablations</option>
          <option value="phase07r_archived_eval">Phase 07R Corrected Evaluation</option>
        </select>
        {statusMsg && (
          <span className="text-emerald-300 font-mono-num text-[11px] ml-auto">
            {statusMsg}
          </span>
        )}
        {error && (
          <span className="text-rose-300 font-mono-num text-[11px] ml-auto">
            {error}
          </span>
        )}
      </div>

      {/* Side-by-Side Comparison + Explicit Compatibility Audit */}
      {comparison && (
        <div
          data-testid="experiment-comparison-panel"
          className="studio-panel p-3 space-y-2.5 border-aurora/60"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="studio-label flex items-center gap-1.5">
              <GitCompare className="w-3.5 h-3.5 text-aurora" />
              Side-by-Side Comparison ({comparison.experiments.length} Runs)
            </span>
            {comparison.compatibility.is_directly_comparable ? (
              <span
                data-testid="exp-compatibility-badge"
                className="inline-flex items-center gap-1 px-2 py-0.5 text-[10px] font-mono-num bg-emerald-950/80 border border-emerald-600/70 text-emerald-200 rounded-xs"
              >
                <CheckCircle2 className="w-3 h-3" />
                DIRECTLY COMPARABLE
              </span>
            ) : (
              <span
                data-testid="exp-compatibility-badge"
                className="inline-flex items-center gap-1 px-2 py-0.5 text-[10px] font-mono-num bg-amber-950/80 border border-amber-600/70 text-amber-200 rounded-xs"
              >
                <AlertTriangle className="w-3 h-3" />
                QUALIFIED COMPARISON ({comparison.compatibility.warning_count}{" "}
                CONDITION DIFFERENCES)
              </span>
            )}
          </div>

          {comparison.compatibility.differences.length > 0 && (
            <div className="p-2 bg-amber-950/30 border border-amber-700/60 rounded-xs space-y-1 text-[11px]">
              {comparison.compatibility.differences.map((d, i) => (
                <div key={i} className="text-amber-200 font-mono-num">
                  <strong>[{d.field}]</strong> {d.explanation}
                </div>
              ))}
            </div>
          )}

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs font-mono-num">
              <thead className="bg-studio-graphite text-[10px] uppercase text-arctic-muted border-b border-studio-hairline">
                <tr>
                  <th className="px-2 py-1.5">Metric</th>
                  {comparison.experiments.map((e) => (
                    <th key={e.experiment_id} className="px-2 py-1.5 text-aurora-bright">
                      {e.experiment_id.slice(0, 14)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-studio-hairline/50">
                {(
                  [
                    ["Scenario", (e: ExperimentRecord) => e.scenario_id],
                    ["Mode", (e: ExperimentRecord) => e.simulation_mode],
                    ["Profile", (e: ExperimentRecord) =>
                      typeof e.metrics_json?.profile === "string" ? e.metrics_json.profile : "N/A"],
                    ["Source", (e: ExperimentRecord) => e.source],
                    ["Outcome", (e: ExperimentRecord) => e.outcome],
                    [
                      "Collisions",
                      (e: ExperimentRecord) => String(e.collision_count ?? "N/A"),
                    ],
                    [
                      "Min Clearance",
                      (e: ExperimentRecord) => fmtNum(e.min_clearance_m, 2, "m"),
                    ],
                    [
                      "Progress",
                      (e: ExperimentRecord) => fmtNum(e.progress_m, 1, "m"),
                    ],
                    [
                      "CTE RMSE",
                      (e: ExperimentRecord) => fmtNum(e.cte_rmse_m, 3, "m"),
                    ],
                    [
                      "Planner P95",
                      (e: ExperimentRecord) => fmtNum(e.planner_p95_ms, 2, "ms"),
                    ],
                    [
                      "Config SHA-256",
                      (e: ExperimentRecord) =>
                        e.config_sha256 ? `${e.config_sha256.slice(0, 10)}…` : "N/A",
                    ],
                  ] as Array<[string, (e: ExperimentRecord) => string]>
                ).map(([label, getter]) => (
                  <tr key={label}>
                    <td className="px-2 py-1 text-arctic-muted">{label}</td>
                    {comparison.experiments.map((e) => (
                      <td key={e.experiment_id} className="px-2 py-1 text-arctic">
                        {getter(e)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="grid gap-2 lg:grid-cols-2">
            {comparison.experiments.filter((e) => e.source === "phase07r_archived_eval").map((e) => {
              const evaluation = e.metrics_json?.evaluation as { route_metrics?: Phase07rRouteMetrics } | undefined;
              const spatial = e.metrics_json?.localization_support as { visible_instances: number; resolved_instances: number; distance_bins: Record<string, { resolved: number }> } | null;
              return <article key={e.experiment_id} className="studio-panel p-3 space-y-2">
                <h3 className="studio-label">{String(e.metrics_json?.profile ?? "Profile unavailable")}</h3>
                <RouteEvidence route={evaluation?.route_metrics} />
                <EvaluationEvidence kind="semantic" evidence={{ semantic_evaluation: e.metrics_json?.semantic_evaluation as Phase07rSemantic | null }} />
                {spatial && <div className="text-xs">D2 suite localization support · {spatial.resolved_instances}/{spatial.visible_instances} resolved · {Object.entries(spatial.distance_bins).map(([bin, values]) => `${bin} ${values.resolved}`).join(" · ")}</div>}
              </article>;
            })}
          </div>
        </div>
      )}

      {/* Experiment History Table */}
      <div className="studio-panel overflow-hidden">
        <div className="overflow-x-auto max-h-[460px]">
          <table className="w-full text-left text-xs font-mono-num">
            <thead className="bg-studio-graphite text-[10px] uppercase text-arctic-muted border-b border-studio-hairline sticky top-0">
              <tr>
                <th className="px-2 py-2 w-8">Cmp</th>
                <th className="px-2.5 py-2">Scenario</th>
                <th className="px-2.5 py-2">Mode</th>
                <th className="px-2.5 py-2">Source</th>
                <th className="px-2.5 py-2">Outcome</th>
                <th className="px-2.5 py-2">Coll</th>
                <th className="px-2.5 py-2">MinClr</th>
                <th className="px-2.5 py-2">CTE</th>
                <th className="px-2.5 py-2">Plan P95</th>
                <th className="px-2.5 py-2">Created (UTC)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-studio-hairline/50">
              {experiments.map((exp) => (
                <tr
                  key={exp.experiment_id}
                  data-testid={`exp-row-${exp.experiment_id}`}
                  className="hover:bg-studio-elevated/40"
                >
                  <td className="px-2 py-1.5">
                    <input
                      type="checkbox"
                      checked={selectedIds.includes(exp.experiment_id)}
                      onChange={() => toggleSelect(exp.experiment_id)}
                      className="accent-teal-500"
                    />
                  </td>
                  <td className="px-2.5 py-1.5 text-arctic">
                    {exp.scenario_id}
                  </td>
                  <td className="px-2.5 py-1.5 text-sky-300">
                    {exp.simulation_mode}
                  </td>
                  <td className="px-2.5 py-1.5 text-arctic-muted">
                    {exp.source}
                  </td>
                  <td className="px-2.5 py-1.5">
                    <span
                      className={
                        exp.outcome.includes("collision") ||
                        exp.outcome.includes("fail")
                          ? "text-rose-300"
                          : "text-emerald-300"
                      }
                    >
                      {exp.outcome}
                    </span>
                  </td>
                  <td className="px-2.5 py-1.5">
                    {exp.collision_count ?? "N/A"}
                  </td>
                  <td className="px-2.5 py-1.5">
                    {fmtNum(exp.min_clearance_m, 2, "m")}
                  </td>
                  <td className="px-2.5 py-1.5">
                    {fmtNum(exp.cte_rmse_m, 3, "m")}
                  </td>
                  <td className="px-2.5 py-1.5">
                    {fmtNum(exp.planner_p95_ms, 1, "ms")}
                  </td>
                  <td className="px-2.5 py-1.5 text-arctic-dim">
                    {exp.created_utc ? exp.created_utc.slice(0, 19) : "Archived"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
