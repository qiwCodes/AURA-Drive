"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertOctagon,
  AlertTriangle,
  CheckCircle2,
  GitBranch,
  Info,
  RefreshCw,
  XCircle,
} from "lucide-react";
import { MetricTile } from "@/components/common/StatusBadges";
import { EvaluationEvidence } from "@/components/common/EvaluationEvidence";
import { api, fmtNum } from "@/lib/api";
import type {
  PlanningCandidateDetail,
  PlanningInspectionResponse,
  TelemetryMessageV6,
} from "@/types/api";

interface PlanningLabViewProps {
  sessionId: string;
  telemetry: TelemetryMessageV6 | null;
}

export function PlanningLabView({
  sessionId,
  telemetry,
}: PlanningLabViewProps) {
  const [data, setData] = useState<PlanningInspectionResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [inspectStep, setInspectStep] = useState<number | null>(null);
  const [filterMode, setFilterMode] = useState<"all" | "feasible" | "rejected">(
    "all"
  );
  const [selectedCandidateId, setSelectedCandidateId] = useState<string | null>(
    null
  );

  const liveStep = telemetry?.payload.step_index ?? 0;
  const maxStep = Math.max(0, (telemetry?.payload.total_recorded_frames ?? 1) - 1);

  const fetchPlanning = useCallback(async () => {
    try {
      const res = await api.planning(
        sessionId,
        inspectStep !== null ? inspectStep : undefined
      );
      setData(res);
      setError(null);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to load planning details"
      );
    }
  }, [sessionId, inspectStep]);

  useEffect(() => {
    void fetchPlanning();
  }, [fetchPlanning, liveStep]);

  const filteredCandidates = useMemo(() => {
    const list = data?.candidates ?? [];
    if (filterMode === "feasible") return list.filter((c) => c.is_feasible);
    if (filterMode === "rejected") return list.filter((c) => !c.is_feasible);
    return list;
  }, [data, filterMode]);

  const activeCandidate: PlanningCandidateDetail | null = useMemo(() => {
    if (!data?.candidates.length) return null;
    if (selectedCandidateId) {
      const found = data.candidates.find(
        (c) => c.candidate_id === selectedCandidateId
      );
      if (found) return found;
    }
    return (
      data.candidates.find((c) => c.is_selected) ?? data.candidates[0] ?? null
    );
  }, [data, selectedCandidateId]);

  // SVG bounding box for local candidate trajectories
  const svgPaths = useMemo(() => {
    const cands = data?.candidates ?? [];
    const allPts: Array<[number, number]> = [];
    for (const c of cands) {
      for (const pt of c.points_xy ?? []) {
        if (pt.length >= 2) allPts.push([pt[0], pt[1]]);
      }
    }
    if (allPts.length === 0) return null;
    let minX = Infinity,
      maxX = -Infinity,
      minY = Infinity,
      maxY = -Infinity;
    for (const [x, y] of allPts) {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    const padX = Math.max(4, (maxX - minX) * 0.12);
    const padY = Math.max(4, (maxY - minY) * 0.25);
    const spanX = Math.max(10, maxX - minX + padX * 2);
    const spanY = Math.max(10, maxY - minY + padY * 2);
    const W = 540;
    const H = 220;
    const mapPt = (x: number, y: number): string => {
      const px = ((x - (minX - padX)) / spanX) * W;
      const py = H - ((y - (minY - padY)) / spanY) * H;
      return `${px.toFixed(1)},${py.toFixed(1)}`;
    };
    return {
      W,
      H,
      lines: cands.map((c) => ({
        id: c.candidate_id,
        selected: c.is_selected,
        feasible: c.is_feasible,
        fallback: c.is_fallback,
        d: (c.points_xy ?? [])
          .map((pt, i) => `${i === 0 ? "M" : "L"}${mapPt(pt[0], pt[1])}`)
          .join(" "),
      })),
    };
  }, [data]);

  return (
    <div data-testid="planning-lab-view" className="flex flex-col gap-3 pb-4">
      <EvaluationEvidence kind="publication" evidence={telemetry?.payload.phase07r} />
      {/* Header + Frame-by-Frame Decision Scrubber */}
      <div className="studio-panel px-3 py-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <GitBranch className="w-4 h-4 text-aurora" />
          <div>
            <div className="text-xs font-semibold text-arctic uppercase tracking-wider">
              Planning Lab — Lattice Candidates, Constraints & Safety States
            </div>
            <div className="text-[11px] font-mono-num text-arctic-muted">
              Inspecting step #{data?.step_index ?? liveStep} (t=
              {fmtNum(data?.sim_time_sec, 2, "s")}) ·{" "}
              {inspectStep === null ? "Tracking Live Step" : "Pinned Historical Frame"}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2 flex-wrap">
          <label className="flex items-center gap-1.5 text-[11px] font-mono-num text-arctic-muted">
            <span>Frame:</span>
            <input
              type="range"
              min={0}
              max={maxStep}
              value={inspectStep ?? liveStep}
              onChange={(e) => setInspectStep(Number(e.target.value))}
              className="w-32 accent-teal-500"
            />
            <span className="w-12 text-right">#{inspectStep ?? liveStep}</span>
          </label>
          {inspectStep !== null && (
            <button
              type="button"
              onClick={() => setInspectStep(null)}
              className="studio-btn studio-btn-primary"
            >
              Follow Live
            </button>
          )}
          <button
            type="button"
            onClick={() => void fetchPlanning()}
            className="studio-btn"
          >
            <RefreshCw className="w-3 h-3" />
            Refresh
          </button>
        </div>
      </div>

      {/* First-Class Safety / Failure State Banners */}
      {data?.is_no_valid_plan && (
        <div
          data-testid="planning-no-valid-plan-banner"
          className="px-3 py-2 bg-rose-950/80 border border-rose-500 rounded-xs flex items-center gap-2 text-xs text-rose-100"
        >
          <AlertOctagon className="w-4 h-4 text-rose-400 shrink-0" />
          <span>
            <strong>NO_VALID_PLAN (Fail-Closed):</strong> No collision-free primary
            or fallback trajectory passed hard kinematic/occupancy checks. Reason:{" "}
            {data.reason ?? "infeasible_scene"}.
          </span>
        </div>
      )}
      {data?.is_no_metric_planning && (
        <div
          data-testid="planning-no-metric-banner"
          className="px-3 py-2 bg-rose-950/80 border border-rose-500 rounded-xs flex items-center gap-2 text-xs text-rose-100"
        >
          <AlertOctagon className="w-4 h-4 text-rose-400 shrink-0" />
          <span>
            <strong>NO_METRIC_PLANNING:</strong> Eligibility gate blocked metric
            trajectory planning ({data.eligibility_reasons.join(", ") || "non-metric input"}).
          </span>
        </div>
      )}
      {(data?.deadline_missed ||
        data?.late_plan_discarded ||
        data?.is_plan_expired ||
        data?.is_retained_plan) && (
        <div className="px-3 py-2 bg-amber-950/60 border border-amber-600/80 rounded-xs flex flex-wrap items-center gap-3 text-xs text-amber-100">
          <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
          {data.deadline_missed && (
            <span className="font-mono-num">
              DEADLINE_MISSED ({fmtNum(data.compute_latency_ms, 1)} ms &gt;{" "}
              {fmtNum(data.deadline_ms, 0)} ms)
            </span>
          )}
          {data.late_plan_discarded && (
            <span className="font-mono-num">LATE_PLAN_DISCARDED</span>
          )}
          {data.is_retained_plan && (
            <span className="font-mono-num">RETAINED_PRIOR_PLAN</span>
          )}
          {data.is_plan_expired && (
            <span className="font-mono-num">
              PLAN_EXPIRED (age {fmtNum(data.plan_age_sec, 3)} s)
            </span>
          )}
        </div>
      )}

      {error && (
        <div className="px-3 py-2 bg-rose-950/60 border border-rose-700 text-rose-200 text-xs rounded-xs">
          {error}
        </div>
      )}

      {/* KPI Strip */}
      <div className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-7 gap-2">
        <MetricTile
          label="Planner State"
          value={data?.planner_state ?? "N/A"}
          tone={data?.is_no_valid_plan ? "danger" : "accent"}
        />
        <MetricTile
          label="Behavior FSM"
          value={data?.behavior_state ?? "N/A"}
          tone={data?.is_fallback ? "warn" : "ok"}
        />
        <MetricTile
          label="Acceptance"
          value={data?.acceptance_status ?? "N/A"}
        />
        <MetricTile
          label="Candidates"
          value={
            data?.candidates_available
              ? `${data.feasible_candidate_count} / ${data.candidate_count}`
              : "Unstored"
          }
          sub="feasible / evaluated"
          tone={data?.candidates_available ? "accent" : "warn"}
        />
        <MetricTile
          label="Effective Planner Latency"
          value={fmtNum(data?.compute_latency_ms, 2, "ms")}
          sub={`Caller ${fmtNum(data?.measured_latency_ms, 2, "ms")}`}
          tone={data?.deadline_missed ? "danger" : "default"}
        />
        <MetricTile
          label="Plan Age"
          value={fmtNum(data?.plan_age_sec, 3, "s")}
          sub={data?.is_plan_expired ? "EXPIRED" : "within 0.60s cap"}
          tone={data?.is_plan_expired ? "danger" : "default"}
        />
        <MetricTile
          label="Fallback Active"
          value={data ? (data.is_fallback ? "YES" : "NO") : "N/A"}
          tone={data?.is_fallback ? "warn" : "ok"}
        />
      </div>

      {telemetry?.stream_kind === "live_simulation" && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
          <MetricTile label="Planner Caller Misses" value={String(telemetry.payload.safety.planner_deadline_misses ?? "N/A")} />
          <MetricTile label="Controller Misses" value={String(telemetry.payload.safety.controller_deadline_misses ?? "N/A")} />
          <MetricTile label="Late Plans Rejected" value={String(telemetry.payload.safety.late_plan_rejections ?? "N/A")} />
          <MetricTile label="Valid Plan Availability" value={fmtNum(telemetry.payload.safety.valid_plan_availability_pct, 1, "%")} />
        </div>
      )}

      {/* Honest Unavailable Notice for Recorded Replay */}
      {data && !data.candidates_available && (
        <div
          data-testid="planning-candidates-unavailable"
          className="studio-panel p-3 border-sky-700/60 bg-sky-950/20 flex items-start gap-2 text-xs text-sky-200"
        >
          <Info className="w-4 h-4 text-sky-400 mt-0.5 shrink-0" />
          <div>
            <div className="font-semibold uppercase tracking-wider text-[11px]">
              Detailed Candidate Lattice Not Stored in Replay Record
            </div>
            <p className="text-arctic-muted mt-0.5">
              {data.unavailable_reason ||
                "Recorded v5.0.0 replays store only the selected trajectory and planning summary. Rejected candidate breakdowns are honestly omitted rather than reconstructed."}
            </p>
          </div>
        </div>
      )}

      {/* Lattice Visualizer + Selected Candidate Cost & Constraint Inspector */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-2.5">
        <div className="studio-panel lg:col-span-7 overflow-hidden">
          <div className="studio-panel-header">
            <span className="studio-label">
              Evaluated Lattice Fan (Selected vs Feasible vs Rejected)
            </span>
            <div className="flex items-center gap-3 text-[10px] font-mono-num">
              <span className="text-aurora-bright">■ Selected</span>
              <span className="text-sky-400">■ Feasible</span>
              <span className="text-rose-400/80">■ Rejected</span>
            </div>
          </div>
          <div className="p-2.5 bg-studio-obsidian">
            {svgPaths ? (
              <svg
                viewBox={`0 0 ${svgPaths.W} ${svgPaths.H}`}
                className="w-full h-52 block"
              >
                {svgPaths.lines
                  .filter((l) => !l.selected)
                  .map((l) => (
                    <path
                      key={l.id}
                      d={l.d}
                      fill="none"
                      stroke={l.feasible ? "#38BDF8" : "#F43F5E"}
                      strokeOpacity={l.feasible ? 0.35 : 0.22}
                      strokeWidth={l.id === activeCandidate?.candidate_id ? 2.4 : 1.1}
                    />
                  ))}
                {svgPaths.lines
                  .filter((l) => l.selected)
                  .map((l) => (
                    <path
                      key={l.id}
                      d={l.d}
                      fill="none"
                      stroke={l.fallback ? "#F59E0B" : "#2DD4BF"}
                      strokeWidth={3.2}
                    />
                  ))}
              </svg>
            ) : (
              <div className="h-52 flex items-center justify-center text-xs text-arctic-dim font-mono-num">
                No candidate lattice geometry available for step #{data?.step_index ?? liveStep}.
              </div>
            )}
          </div>
        </div>

        {/* Cost Breakdown & Occupancy Summary */}
        <div className="studio-panel lg:col-span-5 p-3 space-y-3">
          <div>
            <div className="studio-label mb-1.5">
              Candidate Inspector:{" "}
              <span className="text-aurora-bright font-mono-num">
                {activeCandidate?.candidate_id ?? "None"}
              </span>
            </div>
            {activeCandidate ? (
              <div className="space-y-2 text-xs font-mono-num">
                <div className="grid grid-cols-2 gap-1.5 text-[11px]">
                  <div>
                    Feasible:{" "}
                    <span
                      className={
                        activeCandidate.is_feasible
                          ? "text-emerald-300"
                          : "text-rose-300"
                      }
                    >
                      {String(activeCandidate.is_feasible)}
                    </span>
                  </div>
                  <div>
                    Collision-Free:{" "}
                    <span
                      className={
                        activeCandidate.collision_free
                          ? "text-emerald-300"
                          : "text-rose-300"
                      }
                    >
                      {String(activeCandidate.collision_free)}
                    </span>
                  </div>
                  <div>
                    Lat Offset:{" "}
                    {fmtNum(activeCandidate.target_lateral_offset_m, 2, "m")}
                  </div>
                  <div>
                    Min Clear: {fmtNum(activeCandidate.min_clearance_m, 2, "m")}
                  </div>
                  <div>
                    Target Spd: {fmtNum(activeCandidate.target_speed_mps, 2, "m/s")}
                  </div>
                  <div>Total Cost: {fmtNum(activeCandidate.total_cost, 3)}</div>
                </div>

                {activeCandidate.rejection_reasons.length > 0 && (
                  <div className="p-2 bg-rose-950/40 border border-rose-800/60 rounded-xs text-[11px] text-rose-200">
                    <div className="font-semibold mb-0.5">Rejection Reasons:</div>
                    {activeCandidate.rejection_reasons.join(" · ")}
                  </div>
                )}

                {Object.keys(activeCandidate.cost_breakdown ?? {}).length > 0 && (
                  <div className="space-y-1">
                    <div className="text-[10px] uppercase text-arctic-dim">
                      Cost Breakdown
                    </div>
                    {Object.entries(activeCandidate.cost_breakdown).map(
                      ([k, v]) => (
                        <div key={k} className="flex items-center gap-2 text-[11px]">
                          <span className="w-36 truncate text-arctic-muted">
                            {k}
                          </span>
                          <div className="flex-1 h-1.5 bg-studio-obsidian rounded-xs overflow-hidden">
                            <div
                              className="h-full bg-aurora"
                              style={{
                                width: `${Math.min(100, Math.max(2, v * 12))}%`,
                              }}
                            />
                          </div>
                          <span className="w-12 text-right">{v.toFixed(2)}</span>
                        </div>
                      )
                    )}
                  </div>
                )}
              </div>
            ) : (
              <div className="text-xs text-arctic-dim">
                Select a candidate row below to inspect cost & constraints.
              </div>
            )}
          </div>

          {data?.occupancy_summary?.state_counts && (
            <div className="pt-2 border-t border-studio-hairline">
              <div className="studio-label mb-1">
                Occupancy Grid Evidence Cells (
                {fmtNum(data.occupancy_summary.resolution_m, 2, "m")} res)
              </div>
              <div className="grid grid-cols-2 gap-1 text-[11px] font-mono-num">
                {Object.entries(data.occupancy_summary.state_counts).map(
                  ([state, cnt]) => (
                    <div
                      key={state}
                      className="flex justify-between px-2 py-1 bg-studio-graphite border border-studio-hairline rounded-xs"
                    >
                      <span className="text-arctic-muted truncate">{state}</span>
                      <span className="text-arctic">{cnt}</span>
                    </div>
                  )
                )}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Full Evaluated Candidate Table */}
      {data?.candidates_available && (
        <div className="studio-panel overflow-hidden">
          <div className="studio-panel-header flex-wrap gap-2">
            <span className="studio-label">
              Evaluated Candidate Table ({filteredCandidates.length} shown of{" "}
              {data.candidate_count})
            </span>
            <div className="flex items-center gap-1">
              {(["all", "feasible", "rejected"] as const).map((f) => (
                <button
                  key={f}
                  type="button"
                  onClick={() => setFilterMode(f)}
                  className={`px-2 py-0.5 text-[10px] font-mono-num uppercase rounded-xs border ${
                    filterMode === f
                      ? "bg-aurora-deep border-aurora text-arctic"
                      : "bg-studio-graphite border-studio-hairline text-arctic-muted"
                  }`}
                >
                  {f}
                </button>
              ))}
            </div>
          </div>
          <div className="overflow-x-auto max-h-72">
            <table className="w-full text-left text-xs font-mono-num">
              <thead className="bg-studio-graphite text-[10px] uppercase text-arctic-muted border-b border-studio-hairline sticky top-0">
                <tr>
                  <th className="px-2.5 py-1.5">Candidate ID</th>
                  <th className="px-2.5 py-1.5">Status</th>
                  <th className="px-2.5 py-1.5">d_lat (m)</th>
                  <th className="px-2.5 py-1.5">v_tgt (m/s)</th>
                  <th className="px-2.5 py-1.5">Clearance</th>
                  <th className="px-2.5 py-1.5">Cost</th>
                  <th className="px-2.5 py-1.5">Rejection / Constraint Reasons</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-studio-hairline/50">
                {filteredCandidates.map((c) => (
                  <tr
                    key={c.candidate_id}
                    onClick={() => setSelectedCandidateId(c.candidate_id)}
                    className={`cursor-pointer ${
                      c.is_selected
                        ? "bg-aurora-deep/25"
                        : activeCandidate?.candidate_id === c.candidate_id
                          ? "bg-studio-elevated"
                          : "hover:bg-studio-elevated/40"
                    }`}
                  >
                    <td className="px-2.5 py-1.5 text-arctic">
                      {c.candidate_id}
                      {c.is_selected && (
                        <span className="ml-1.5 px-1 py-0.2 bg-aurora/20 text-aurora-bright text-[9px] rounded-xs">
                          SELECTED
                        </span>
                      )}
                    </td>
                    <td className="px-2.5 py-1.5">
                      {c.is_feasible ? (
                        <span className="inline-flex items-center gap-1 text-emerald-300">
                          <CheckCircle2 className="w-3 h-3" />
                          OK
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 text-rose-300">
                          <XCircle className="w-3 h-3" />
                          REJ
                        </span>
                      )}
                    </td>
                    <td className="px-2.5 py-1.5">
                      {fmtNum(c.target_lateral_offset_m, 2)}
                    </td>
                    <td className="px-2.5 py-1.5">
                      {fmtNum(c.target_speed_mps, 2)}
                    </td>
                    <td className="px-2.5 py-1.5">
                      {fmtNum(c.min_clearance_m, 2, "m")}
                    </td>
                    <td className="px-2.5 py-1.5">{fmtNum(c.total_cost, 2)}</td>
                    <td className="px-2.5 py-1.5 text-rose-300/90 max-w-xs truncate">
                      {[...c.rejection_reasons, ...c.constraint_violations].join(
                        ", "
                      ) || "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
