import type { Phase07rRouteMetrics, Phase07rTelemetry } from "@/types/api";

export function criterion(value: boolean | null | undefined) {
  return value == null ? "Unavailable" : value ? "Met" : "Missed";
}

const hit = (value: boolean | null) => value == null ? "Indeterminate" : value ? "Observed" : "Clear in sampled evidence";
const percentage = (value: number | null) => value == null ? "Unavailable" : `${(value * 100).toFixed(1)}%`;

export function RouteEvidence({ route }: { route?: Phase07rRouteMetrics | null }) {
  if (!route) return <div data-testid="route-evaluation-evidence">Route evaluation unavailable</div>;
  return <dl data-testid="route-evaluation-evidence" className="grid grid-cols-2 gap-1 text-xs">
    <dt>Progress ratio</dt><dd>{percentage(route.progress_ratio)}</dd>
    <dt>Phase 07 progress criterion</dt><dd>{criterion(route.phase07_progress_criterion_met)}</dd>
    <dt>Absolute progress criterion</dt><dd>{criterion(route.absolute_progress_criterion_met)}</dd>
    <dt>Speed RMSE criterion</dt><dd>{criterion(route.speed_rmse_criterion_met)}</dd>
    <dt>Frozen evaluator</dt><dd>{route.frozen_evaluator_passed ? "Passed" : "Failed"}</dd>
    <dt>Executed unknown-space measurement</dt><dd>{route.unknown_space_evaluation_status}</dd>
  </dl>;
}

export function EvaluationEvidence({ evidence, kind }: {
  evidence?: Phase07rTelemetry | null;
  kind: "occupancy" | "publication" | "semantic";
}) {
  const occupancy = evidence?.executed_occupancy;
  const publication = evidence?.publication_attempt;
  const semantic = evidence?.semantic_evaluation;
  if (kind === "occupancy") return (
    <section className="studio-panel p-3 text-xs" data-testid="executed-occupancy-evidence">
      <h3 className="studio-label">Executed footprint evidence</h3>
      {occupancy ? <>
        <div>Observation {occupancy.status} · Interval {occupancy.interval_status}</div>
        <div>Unknown overlap · {hit(occupancy.unknown)}</div>
        <div>Occluded overlap · {hit(occupancy.occluded)}</div>
        <div>New unknown entry · {hit(occupancy.entered_unknown)}</div>
        <div>Swept unknown overlap · {hit(occupancy.swept_unknown)}</div>
      </> : <div>Unavailable</div>}
    </section>
  );
  if (kind === "publication") return (
    <section className="studio-panel p-3 text-xs" data-testid="publication-deadline-evidence">
      <h3 className="studio-label">Planner publication deadline</h3>
      {publication ? <div>{publication.budget_ms} ms · {publication.wallclock_enforced ? "Enforced" : "Timing observation"} · {publication.adapter_status}</div>
        : <div>Unavailable</div>}
    </section>
  );
  return (
    <section className="studio-panel p-3 text-xs" data-testid="semantic-evaluation-evidence">
      <h3 className="studio-label">Detection evaluation</h3>
      {semantic ? <>
        <div>Class-agnostic precision {percentage(semantic.class_agnostic.precision)} · Recall {percentage(semantic.class_agnostic.recall)}</div>
        <div>Class-aware precision {percentage(semantic.class_aware.precision)} · Recall {percentage(semantic.class_aware.recall)}</div>
        <div>Protected-class recall · {Object.entries(semantic.protected_class_recall).map(([label, score]) => `${label} ${percentage(score)}`).join(" · ")}</div>
        <details>
          <summary>Confusion by ground-truth and predicted class</summary>
          <ul>{Object.entries(semantic.confusion).flatMap(([truth, predictions]) =>
            Object.entries(predictions).map(([predicted, count]) =>
              <li key={`${truth}/${predicted}`}>{truth} → {predicted} · {count}</li>))}</ul>
        </details>
      </> : <div>Unavailable</div>}
    </section>
  );
}
