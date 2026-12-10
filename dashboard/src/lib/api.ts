import type {
  ApiErrorEnvelope,
  DiagnosticsResponse,
  ExperimentCompareResponse,
  ExperimentRecord,
  FrameKind,
  HardwareResponse,
  HealthResponse,
  InspectionMode,
  ModelRegistryResponse,
  PerceptionInspectionResponse,
  PlanningInspectionResponse,
  ReadinessResponse,
  ReplayCatalogItem,
  ScenarioCatalogResponse,
  SessionListItem,
  SessionStateResponse,
} from "@/types/api";

const LOCAL_API_RE = /^https?:\/\/(?:127\.0\.0\.1|localhost)(?::\d{1,5})?$/i;

export function getBackendHttpBase(): string {
  if (typeof window !== "undefined") {
    try {
      const params = new URLSearchParams(window.location.search);
      const queryApi = params.get("api")?.replace(/\/$/, "");
      if (queryApi && LOCAL_API_RE.test(queryApi)) {
        window.sessionStorage.setItem("aura_api_url", queryApi);
        return queryApi;
      }
      const saved = window.sessionStorage.getItem("aura_api_url");
      if (saved && LOCAL_API_RE.test(saved)) {
        return saved;
      }
    } catch {
      // ignore storage errors
    }
  }
  return (
    process.env.NEXT_PUBLIC_AURA_API_URL?.replace(/\/$/, "") ||
    "http://127.0.0.1:8000"
  );
}

export function getBackendWsBase(): string {
  return getBackendHttpBase().replace(/^http/, "ws");
}

export const BACKEND_HTTP_BASE =
  process.env.NEXT_PUBLIC_AURA_API_URL?.replace(/\/$/, "") ||
  "http://127.0.0.1:8000";

export const BACKEND_WS_BASE = BACKEND_HTTP_BASE.replace(/^http/, "ws");

export class AuraApiError extends Error {
  status: number;
  code: string;
  details: unknown;

  constructor(status: number, code: string, message: string, details?: unknown) {
    super(message);
    this.name = "AuraApiError";
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${getBackendHttpBase()}${path}`, {
    ...init,
    headers: {
      Accept: "application/json",
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
      ...(init?.headers ?? {}),
    },
    cache: "no-store",
  });
  if (!res.ok) {
    let code = `HTTP_${res.status}`;
    let msg = res.statusText || "Request failed";
    let details: unknown = undefined;
    try {
      const body = (await res.json()) as Partial<ApiErrorEnvelope> & {
        detail?: unknown;
      };
      if (body.error) {
        code = body.error.code || code;
        msg = body.error.message || msg;
        details = body.error.details;
      } else if (body.detail) {
        msg =
          typeof body.detail === "string"
            ? body.detail
            : JSON.stringify(body.detail);
      }
    } catch {
      // keep default HTTP status message
    }
    throw new AuraApiError(res.status, code, msg, details);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => requestJson<HealthResponse>("/api/v1/health"),
  readiness: () => requestJson<ReadinessResponse>("/api/v1/readiness?profile=synthetic"),
  hardware: () => requestJson<HardwareResponse>("/api/v1/hardware"),
  models: () => requestJson<ModelRegistryResponse>("/api/v1/models"),
  scenarios: () => requestJson<ScenarioCatalogResponse>("/api/v1/scenarios"),
  scenarioDetail: (scenarioId: string) =>
    requestJson<{ schema_version: string; scenario_id: string; manifest: Record<string, unknown> }>(
      `/api/v1/scenarios/${encodeURIComponent(scenarioId)}`
    ),

  sessions: () =>
    requestJson<{ schema_version: string; sessions: SessionListItem[] }>(
      "/api/v1/sessions"
    ),

  createSession: (body: {
    scenario_id?: string;
    custom_manifest?: Record<string, unknown>;
    simulation_mode?: string;
    execution_policy?: string;
    seed?: number;
    lateral_controller?: string;
    longitudinal_controller?: string;
    inspection_mode?: InspectionMode;
    phase07r_evaluation?: boolean;
    auto_start?: boolean;
    parameter_overrides?: Record<string, unknown>;
  }) =>
    requestJson<SessionStateResponse>("/api/v1/sessions", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  sessionState: (sessionId: string) =>
    requestJson<SessionStateResponse>(
      `/api/v1/sessions/${encodeURIComponent(sessionId)}/state`
    ),

  deleteSession: (sessionId: string) =>
    requestJson<{ deleted: boolean; session_id: string }>(
      `/api/v1/sessions/${encodeURIComponent(sessionId)}`,
      { method: "DELETE" }
    ),

  controlSession: (
    sessionId: string,
    body: {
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
        | "set_inspection_mode";
      speed_multiplier?: number;
      seed?: number;
      execution_policy?: string;
      simulation_mode?: string;
      lateral_controller?: string;
      longitudinal_controller?: string;
      inspection_mode?: InspectionMode;
    }
  ) =>
    requestJson<SessionStateResponse>(
      `/api/v1/sessions/${encodeURIComponent(sessionId)}/control`,
      { method: "POST", body: JSON.stringify(body) }
    ),

  injectFault: (
    sessionId: string,
    body: { fault_type: string; duration_sec?: number; params?: Record<string, unknown> }
  ) =>
    requestJson<{
      injected: boolean;
      fault: Record<string, unknown>;
      active_faults: Array<Record<string, unknown>>;
      session_id: string;
    }>(`/api/v1/sessions/${encodeURIComponent(sessionId)}/fault`, {
      method: "POST",
      body: JSON.stringify(body),
    }),

  clearFaults: (sessionId: string) =>
    requestJson<{ cleared: boolean; session_id: string }>(
      `/api/v1/sessions/${encodeURIComponent(sessionId)}/faults`,
      { method: "DELETE" }
    ),

  perception: (sessionId: string, step?: number) => {
    const q = step !== undefined ? `?step=${step}` : "";
    return requestJson<PerceptionInspectionResponse>(
      `/api/v1/sessions/${encodeURIComponent(sessionId)}/perception${q}`
    );
  },

  planning: (sessionId: string, step?: number) => {
    const q = step !== undefined ? `?step=${step}` : "";
    return requestJson<PlanningInspectionResponse>(
      `/api/v1/sessions/${encodeURIComponent(sessionId)}/planning${q}`
    );
  },

  frameUrl: (sessionId: string, kind: FrameKind, step: number, nonce?: number) => {
    const base = `${getBackendHttpBase()}/api/v1/sessions/${encodeURIComponent(
      sessionId
    )}/frames/${kind}.png?step=${step}`;
    return nonce !== undefined ? `${base}&r=${nonce}` : base;
  },

  replays: () =>
    requestJson<{ schema_version: string; replays: ReplayCatalogItem[] }>(
      "/api/v1/replays"
    ),

  saveReplay: (body: { session_id: string; filename?: string; include_phase07_metadata?: boolean }) =>
    requestJson<{
      saved: boolean;
      replay_id: string;
      integrity_sha256: string;
      frame_count: number;
      experiment_id: string | null;
    }>("/api/v1/replays/save", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  loadReplay: (replayId: string) =>
    requestJson<SessionStateResponse>("/api/v1/replays/load", {
      method: "POST",
      body: JSON.stringify({ replay_id: replayId }),
    }),

  controlReplay: (
    sessionId: string,
    body: {
      action:
        | "play"
        | "pause"
        | "seek"
        | "step_forward"
        | "step_backward"
        | "set_speed";
      step_index?: number;
      time_sec?: number;
      speed_multiplier?: number;
    }
  ) =>
    requestJson<SessionStateResponse>(
      `/api/v1/replays/${encodeURIComponent(sessionId)}/control`,
      { method: "POST", body: JSON.stringify(body) }
    ),

  experiments: (params?: {
    scenario_id?: string;
    mode?: string;
    suite?: string;
    outcome?: string;
    source?: string;
    limit?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params) {
      for (const [k, v] of Object.entries(params)) {
        if (v !== undefined && v !== "") qs.set(k, String(v));
      }
    }
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return requestJson<{
      schema_version: string;
      total: number;
      experiments: ExperimentRecord[];
    }>(`/api/v1/experiments${suffix}`);
  },

  recordExperiment: (sessionId: string, notes?: string) =>
    requestJson<ExperimentRecord>("/api/v1/experiments/record", {
      method: "POST",
      body: JSON.stringify({ session_id: sessionId, notes: notes ?? "" }),
    }),

  compareExperiments: (experimentIds: string[]) =>
    requestJson<ExperimentCompareResponse>("/api/v1/experiments/compare", {
      method: "POST",
      body: JSON.stringify({ experiment_ids: experimentIds }),
    }),

  exportExperimentsUrl: (format: "json" | "csv") =>
    `${getBackendHttpBase()}/api/v1/experiments/export?format=${format}`,

  diagnostics: () => requestJson<DiagnosticsResponse>("/api/v1/diagnostics"),
};

export function fmtNum(
  value: number | null | undefined,
  digits = 2,
  unit = ""
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "N/A";
  }
  return `${value.toFixed(digits)}${unit ? ` ${unit}` : ""}`;
}
