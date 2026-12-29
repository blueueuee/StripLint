import type {
  AuditRequest,
  AuditResponse,
  BudgetRequest,
  BudgetResponse,
  DesignDelta,
  DesignSnapshot,
  ExtractRequest,
  ExtractResponse,
  HealthResponse,
  OptimizeRequest,
  OptimizeResponse,
  ReplayRequest,
  ReplayResponse,
  ValidateRequest,
  ValidateResponse,
  VisualTestRequest,
  VisualTestResponse,
} from "@shared/striplint";
import type { DesignCode } from "@/lib/benchmarks";

const envBase = (
  import.meta as ImportMeta & { env?: Record<string, string | undefined> }
).env?.VITE_API_BASE_URL;
const API_BASE = envBase ? envBase.replace(/\/+$/, "") : "/api";

export interface FixtureApiResponse extends DesignSnapshot {
  revision_digest: string;
}

export interface AuditApiResponse extends AuditResponse {
  bundle_digest: string;
  revision_digest: string;
}

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;
  readonly path: string;

  constructor(status: number, detail: string, path: string) {
    super(detail || `HTTP ${status} on ${path}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.path = path;
  }
}

async function requestJson<T>(
  path: string,
  init?: RequestInit,
): Promise<T> {
  const url = `${API_BASE}${path.startsWith("/") ? path : `/${path}`}`;
  const response = await fetch(url, {
    ...init,
    headers: {
      Accept: "application/json",
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const parsed = (await response.json()) as { detail?: unknown; message?: unknown };
      if (typeof parsed.detail === "string" && parsed.detail.trim()) {
        detail = parsed.detail;
      } else if (Array.isArray(parsed.detail)) {
        detail = parsed.detail
          .map((item) => {
            if (typeof item === "string") return item;
            if (item && typeof item === "object" && "msg" in item) {
              const loc = "loc" in item && Array.isArray(item.loc) ? `${item.loc.join(".")}: ` : "";
              return `${loc}${String((item as { msg: unknown }).msg)}`;
            }
            return JSON.stringify(item);
          })
          .join("; ");
      } else if (typeof parsed.message === "string" && parsed.message.trim()) {
        detail = parsed.message;
      }
    } catch {
      try {
        const text = await response.text();
        if (text.trim()) detail = text.trim().slice(0, 320);
      } catch {
        // Keep HTTP status fallback detail
      }
    }
    throw new ApiError(response.status, detail, path);
  }

  return (await response.json()) as T;
}

export function checkHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health", { method: "GET", signal });
}

export function fetchFixture(
  code: DesignCode,
  signal?: AbortSignal,
): Promise<FixtureApiResponse> {
  return requestJson<FixtureApiResponse>(`/fixtures/${encodeURIComponent(code)}`, {
    method: "GET",
    signal,
  });
}

export function fetchCompare(
  candidateCode: DesignCode,
  baselineCode: DesignCode = "CG",
  signal?: AbortSignal,
): Promise<DesignDelta> {
  const qs = new URLSearchParams({ baseline_code: baselineCode }).toString();
  return requestJson<DesignDelta>(
    `/compare/${encodeURIComponent(candidateCode)}?${qs}`,
    { method: "GET", signal },
  );
}

export function postValidate(
  payload: ValidateRequest,
  signal?: AbortSignal,
): Promise<ValidateResponse> {
  return requestJson<ValidateResponse>("/validate", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  });
}

export function postAudit(
  payload: AuditRequest,
  signal?: AbortSignal,
): Promise<AuditApiResponse> {
  return requestJson<AuditApiResponse>("/audit", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  });
}

export function postReplay(
  payload: ReplayRequest,
  signal?: AbortSignal,
): Promise<ReplayResponse> {
  return requestJson<ReplayResponse>("/replay", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  });
}

export function postOptimize(
  payload: OptimizeRequest,
  signal?: AbortSignal,
): Promise<OptimizeResponse> {
  return requestJson<OptimizeResponse>("/optimize", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  });
}

export function postBudget(
  payload: BudgetRequest,
  signal?: AbortSignal,
): Promise<BudgetResponse> {
  return requestJson<BudgetResponse>("/budget", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  });
}

export function postExtract(
  payload: ExtractRequest,
  signal?: AbortSignal,
): Promise<ExtractResponse> {
  return requestJson<ExtractResponse>("/extract", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  });
}

export function postVisualTest(
  payload: VisualTestRequest,
  signal?: AbortSignal,
): Promise<VisualTestResponse> {
  return requestJson<VisualTestResponse>("/visual-test", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  });
}
