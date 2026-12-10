"use client";

import { useCallback, useEffect, useState } from "react";
import {
  AlertOctagon,
  AlertTriangle,
  Eye,
  Info,
  Layers,
  RefreshCw,
  ShieldAlert,
} from "lucide-react";
import { CameraFrameViewer } from "@/components/common/CameraFrameViewer";
import { EvaluationEvidence } from "@/components/common/EvaluationEvidence";
import { MetricTile } from "@/components/common/StatusBadges";
import { api, fmtNum } from "@/lib/api";
import type {
  FrameKind,
  ModelRegistryResponse,
  PerceptionInspectionResponse,
  TelemetryMessageV6,
} from "@/types/api";

interface PerceptionLabViewProps {
  sessionId: string;
  telemetry: TelemetryMessageV6 | null;
  models: ModelRegistryResponse | null;
  onSwitchMode?: (mode: string) => Promise<void>;
  readOnly: boolean;
}

export function PerceptionLabView({
  sessionId,
  telemetry,
  models,
  onSwitchMode,
  readOnly,
}: PerceptionLabViewProps) {
  const [data, setData] = useState<PerceptionInspectionResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showGtCompare, setShowGtCompare] = useState(false);
  const [visiblePanels, setVisiblePanels] = useState<Record<FrameKind, boolean>>({
    camera: true,
    overlay: true,
    detection: true,
    segmentation: true,
    depth: true,
  });

  const step = telemetry?.payload.step_index ?? 0;

  const refresh = useCallback(async () => {
    try {
      const res = await api.perception(sessionId);
      setData(res);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to inspect perception");
    }
  }, [sessionId]);

  useEffect(() => {
    void refresh();
  }, [refresh, step]);

  const avail = data?.available_frame_kinds ??
    telemetry?.payload.perception.available_frame_kinds ?? ["camera", "overlay"];
  const reasons = data?.unavailable_frame_reasons ?? {};
  const frameStep =
    telemetry?.payload.perception.camera_frame_step ?? data?.step_index ?? step;
  const resetGen = telemetry?.reset_generation ?? 0;

  return (
    <div
      data-testid="perception-lab-view"
      className="flex flex-col gap-3 pb-4"
    >
      <EvaluationEvidence kind="semantic" evidence={telemetry?.payload.phase07r} />
      {/* Top Bar: Mode Switch & Visibility Toggles */}
      <div className="studio-panel px-3 py-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Eye className="w-4 h-4 text-aurora" />
          <div>
            <div className="text-xs font-semibold text-arctic uppercase tracking-wider">
              Perception Lab & Neural Failure Inspector
            </div>
            <div className="text-[11px] font-mono-num text-arctic-muted">
              Mode: {data?.operating_mode ?? telemetry?.operating_mode ?? "N/A"} ·
              Contains GT:{" "}
              <span
                className={
                  data?.contains_ground_truth
                    ? "text-violet-300 font-semibold"
                    : "text-emerald-300 font-semibold"
                }
              >
                {data ? String(data.contains_ground_truth) : "N/A"}
              </span>{" "}
              · Obs Age: {fmtNum(data?.observation_age_sec, 3, "s")}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-1.5 flex-wrap">
          {!readOnly && onSwitchMode && (
            <div className="flex items-center gap-1 mr-2">
              <span className="text-[10px] uppercase text-arctic-dim">Mode:</span>
              {["sim_oracle", "sim_perception_synthetic", "sim_neural_camera"].map(
                (m) => (
                  <button
                    key={m}
                    type="button"
                    data-testid={`perception-mode-${m}`}
                    onClick={() => void onSwitchMode(m)}
                    className={`px-2 py-0.5 text-[10px] font-mono-num rounded-xs border ${
                      telemetry?.operating_mode === m
                        ? "bg-aurora-deep border-aurora text-arctic"
                        : "bg-studio-graphite border-studio-hairline text-arctic-muted hover:text-arctic"
                    }`}
                  >
                    {m.replace("sim_", "")}
                  </button>
                )
              )}
            </div>
          )}

          {(["camera", "segmentation", "detection", "depth"] as FrameKind[]).map(
            (k) => (
              <label
                key={k}
                className="inline-flex items-center gap-1 px-2 py-0.5 text-[11px] bg-studio-graphite border border-studio-hairline rounded-xs text-arctic-muted cursor-pointer"
              >
                <input
                  type="checkbox"
                  checked={visiblePanels[k]}
                  onChange={() =>
                    setVisiblePanels((p) => ({ ...p, [k]: !p[k] }))
                  }
                  className="accent-teal-500"
                />
                <span className="capitalize">{k}</span>
              </label>
            )
          )}

          <button
            type="button"
            onClick={() => void refresh()}
            className="studio-btn"
          >
            <RefreshCw className="w-3 h-3" />
            Sync
          </button>
        </div>
      </div>

      {/* Explicit Non-Metric Relative Depth Scientific Notice */}
      <div
        data-testid="non-metric-depth-banner"
        className="px-3 py-1.5 bg-amber-950/40 border border-amber-700/60 rounded-xs flex items-center gap-2 text-[11px] text-amber-200"
      >
        <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
        <span>
          <strong>Epistemic Depth Boundary:</strong>{" "}
          {data?.relative_depth_non_metric_warning ??
            "Depth Anything V2 Small produces relative inverse depth only (NON-METRIC). It is NEVER used as metric distance for planning."}
        </span>
      </div>

      {error && (
        <div className="px-3 py-2 bg-rose-950/60 border border-rose-700 text-rose-200 text-xs rounded-xs">
          {error}
        </div>
      )}

      {/* 4-Channel Multi-Modal Camera & Perception Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-2.5">
        {visiblePanels.camera && (
          <CameraFrameViewer
            sessionId={sessionId}
            kind="camera"
            step={frameStep}
            resetGeneration={resetGen}
            availableKinds={avail}
            unavailableReason={reasons.camera}
            title="Front Camera RGB"
            badgeText={data?.stream_kind === "live_simulation" ? "SYNTHETIC" : "REPLAY"}
          />
        )}
        {visiblePanels.segmentation && (
          <CameraFrameViewer
            sessionId={sessionId}
            kind="segmentation"
            step={frameStep}
            resetGeneration={resetGen}
            availableKinds={avail}
            unavailableReason={reasons.segmentation}
            title="Semantic Segmentation"
            badgeText="MobileNetV3 U-Net"
          />
        )}
        {visiblePanels.detection && (
          <CameraFrameViewer
            sessionId={sessionId}
            kind="detection"
            step={frameStep}
            resetGeneration={resetGen}
            availableKinds={avail}
            unavailableReason={reasons.detection}
            title="2D Detections & Tracks"
            badgeText="RT-DETRv2 + ByteTrack"
          />
        )}
        {visiblePanels.depth && (
          <CameraFrameViewer
            sessionId={sessionId}
            kind="depth"
            step={frameStep}
            resetGeneration={resetGen}
            availableKinds={avail}
            unavailableReason={reasons.depth}
            title="Relative Depth Map"
            nonMetricNotice
          />
        )}
      </div>

      {/* BEV Localization, Uncertainty & 2D Detections */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-2.5">
        <div className="studio-panel overflow-hidden">
          <div className="studio-panel-header">
            <span className="studio-label">
              BEV Localized Objects & Uncertainty Bounds ({data?.bev_objects.length ?? 0})
            </span>
            <span className="text-[10px] font-mono-num text-arctic-dim">
              Unresolved Image-Plane: {data?.unresolved_image_plane_objects.length ?? 0}
            </span>
          </div>
          <div className="overflow-x-auto max-h-60">
            <table className="w-full text-left text-xs font-mono-num">
              <thead className="bg-studio-graphite text-[10px] uppercase text-arctic-muted border-b border-studio-hairline">
                <tr>
                  <th className="px-2.5 py-1.5">ID</th>
                  <th className="px-2.5 py-1.5">Class</th>
                  <th className="px-2.5 py-1.5">X / Y (m)</th>
                  <th className="px-2.5 py-1.5">Bound ±(m)</th>
                  <th className="px-2.5 py-1.5">Vel Prov</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-studio-hairline/50">
                {(data?.bev_objects ?? []).length === 0 ? (
                  <tr>
                    <td colSpan={5} className="px-2.5 py-4 text-center text-arctic-dim">
                      No BEV localized objects at step #{step}.
                    </td>
                  </tr>
                ) : (
                  (data?.bev_objects ?? []).map((obj) => (
                    <tr key={obj.object_id} className="hover:bg-studio-elevated/40">
                      <td className="px-2.5 py-1.5 text-aurora-bright">
                        {obj.object_id}
                      </td>
                      <td className="px-2.5 py-1.5 text-arctic">
                        {obj.canonical_class}
                      </td>
                      <td className="px-2.5 py-1.5">
                        {fmtNum(obj.x_m, 2)}, {fmtNum(obj.y_m, 2)}
                      </td>
                      <td className="px-2.5 py-1.5 text-sky-300">
                        ±{fmtNum(obj.bound_x_m ?? obj.pos_uncertainty_m, 2)} / ±
                        {fmtNum(obj.bound_y_m ?? obj.pos_uncertainty_m, 2)}
                      </td>
                      <td className="px-2.5 py-1.5 text-amber-300">
                        {obj.velocity_provenance ?? "unknown"}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>

        {/* Supported vs Unsupported Configuration Matrix + Separate GT Eval */}
        <div className="studio-panel p-3 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="studio-label flex items-center gap-1.5">
              <Layers className="w-3.5 h-3.5 text-aurora" />
              Verified Mode Capabilities & GT Separation
            </span>
            <label className="inline-flex items-center gap-1.5 text-[11px] text-violet-300 cursor-pointer">
              <input
                type="checkbox"
                checked={showGtCompare}
                onChange={(e) => setShowGtCompare(e.target.checked)}
                className="accent-violet-500"
              />
              Show Separate GT Eval Panel
            </label>
          </div>

          <div className="space-y-1.5">
            {(data?.supported_mode_matrix ?? []).map((row) => (
              <div
                key={row.mode}
                className={`p-2 rounded-xs border text-[11px] ${
                  row.mode === data?.operating_mode
                    ? "bg-studio-elevated/70 border-aurora/60"
                    : "bg-studio-graphite border-studio-hairline"
                }`}
              >
                <div className="flex items-center justify-between font-mono-num">
                  <span className="font-semibold text-arctic">{row.mode}</span>
                  <span className="text-[10px] text-emerald-300">
                    Active: {row.supported_layers.join(", ")}
                  </span>
                </div>
                {row.unsupported_layers.length > 0 && (
                  <div className="text-[10px] font-mono-num text-arctic-dim mt-0.5">
                    Unsupported (honestly unavailable):{" "}
                    {row.unsupported_layers.join(", ")}
                  </div>
                )}
                <div className="text-[11px] text-arctic-muted mt-0.5">
                  {row.notes}
                </div>
              </div>
            ))}
          </div>

          {showGtCompare && (
            <div className="p-2 bg-violet-950/30 border border-violet-700/60 rounded-xs text-[11px] font-mono-num">
              <div className="text-violet-200 font-semibold mb-1">
                SEPARATE GROUND-TRUTH EVALUATION COMPARISON (NEVER FED TO NEURAL MODELS)
              </div>
              <pre className="text-[10px] text-violet-100/90 overflow-x-auto max-h-28">
                {JSON.stringify(data?.ground_truth_comparison ?? { note: "No GT comparison available in this step" }, null, 2)}
              </pre>
            </div>
          )}
        </div>
      </div>

      {/* Failure Inspector — Backed by Reconciled F-07 Known-Limitations Ledger */}
      <div
        data-testid="perception-failure-inspector"
        className="studio-panel overflow-hidden"
      >
        <div className="studio-panel-header">
          <div className="flex items-center gap-1.5">
            <ShieldAlert className="w-4 h-4 text-amber-400" />
            <span className="studio-label">
              Failure Inspector — Frozen Neural Known-Limitations Ledger (F-07)
            </span>
          </div>
          <span className="text-[10px] font-mono-num text-arctic-dim">
            {(models?.known_limitations ?? data?.active_known_limitations ?? []).length}{" "}
            verified limitations · Frozen weights untouched
          </span>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-2 p-2.5">
          {(models?.known_limitations ?? data?.active_known_limitations ?? []).map(
            (lim, idx) => {
              const limId = lim.id ?? lim.limitation_id ?? `NL-0${idx + 1}`;
              const shortId = limId.split("_")[0] || limId;
              const category = lim.category ?? lim.subsystem ?? "perception";
              const policyText = lim.frozen_policy ?? lim.safety_handling ?? lim.summary;
              const evPairs = Object.entries(lim.evidence ?? {}).slice(0, 3);
              return (
                <div
                  key={limId}
                  className="p-2.5 bg-studio-graphite border border-studio-hairline rounded-xs space-y-1.5 flex flex-col"
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="text-[10px] font-mono-num font-semibold px-1.5 py-0.5 bg-amber-950/70 border border-amber-700/60 text-amber-200 rounded-xs">
                      {shortId}
                    </span>
                    <span className="text-[10px] font-mono-num uppercase text-arctic-dim truncate">
                      {lim.severity} · {category.replace(/_/g, " ")}
                    </span>
                  </div>
                  <div className="text-xs font-semibold text-arctic leading-snug">
                    {lim.title}
                  </div>
                  {evPairs.length > 0 && (
                    <div className="text-[10px] font-mono-num text-sky-300/90 space-y-0.5 bg-studio-obsidian/60 px-2 py-1 rounded-xs border border-studio-hairline/60">
                      {evPairs.map(([k, v]) => (
                        <div key={k} className="truncate">
                          <span className="text-arctic-dim">{k}:</span>{" "}
                          {typeof v === "object" ? JSON.stringify(v) : String(v)}
                        </div>
                      ))}
                    </div>
                  )}
                  {policyText && (
                    <div className="text-[10px] text-aurora-bright pt-1 mt-auto border-t border-studio-hairline/60 leading-relaxed">
                      Policy: {policyText}
                    </div>
                  )}
                </div>
              );
            }
          )}
        </div>
      </div>

      {/* Model Registry & Reconciled Detection Metric Definitions (F-04) */}
      {models && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-2.5">
          <div className="studio-panel p-3 space-y-2">
            <div className="studio-label flex items-center gap-1.5">
              <Info className="w-3.5 h-3.5 text-aurora" />
              Frozen Model Registry & SHA-256 Provenance
            </div>
            <div className="space-y-1.5">
              {models.models.map((m) => (
                <div
                  key={m.model_id}
                  className="p-2 bg-studio-graphite border border-studio-hairline rounded-xs text-[11px]"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-arctic">
                      {m.name}{" "}
                      <span className="text-arctic-dim font-mono-num">
                        ({m.phase})
                      </span>
                    </span>
                    <span
                      className={`text-[10px] font-mono-num px-1.5 py-0.5 rounded-xs border ${
                        m.verified
                          ? "bg-emerald-950/70 border-emerald-700/60 text-emerald-300"
                          : "bg-amber-950/70 border-amber-700/60 text-amber-200"
                      }`}
                    >
                      {m.status}
                    </span>
                  </div>
                  <div className="text-arctic-muted">{m.role}</div>
                  {m.sha256 && (
                    <div className="text-[10px] font-mono-num text-arctic-dim truncate">
                      SHA-256: {m.sha256}
                    </div>
                  )}
                  {m.non_metric_warning && (
                    <div className="text-[10px] text-amber-300 mt-0.5 flex items-center gap-1">
                      <AlertOctagon className="w-3 h-3 shrink-0" />
                      {m.non_metric_warning}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>

          <div
            data-testid="detection-metric-definitions"
            className="studio-panel p-3 space-y-2"
          >
            <div className="studio-label flex items-center gap-1.5">
              <Info className="w-3.5 h-3.5 text-aurora" />
              Detection Metric Aggregation Definitions (Reconciled F-04)
            </div>
            <div className="grid grid-cols-1 gap-1.5 max-h-72 overflow-y-auto pr-1">
              {Object.entries(models.detection_metric_definitions).map(
                ([k, v]) => (
                  <div
                    key={k}
                    className="p-2 bg-studio-graphite border border-studio-hairline rounded-xs"
                  >
                    <div className="text-[11px] font-mono-num font-semibold text-aurora-bright">
                      {k}
                    </div>
                    <div className="text-[11px] text-arctic-muted mt-0.5 leading-relaxed">
                      {typeof v === "string" ? v : JSON.stringify(v)}
                    </div>
                  </div>
                )
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
