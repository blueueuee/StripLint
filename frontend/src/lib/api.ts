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
export const API_BASE = envBase ? envBase.replace(/\/+$/, "") : "/api";

export interface StructuredApiErrorItem {
  message: string;
  action_stage?: string;
  action_target?: string;
}

export interface StructuredApiErrorDetail {
  summary: string;
  items?: StructuredApiErrorItem[];
  technical_details?: string;
}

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
  readonly structuredDetail?: StructuredApiErrorDetail;

  constructor(
    status: number,
    detail: string,
    path: string,
    structuredDetail?: StructuredApiErrorDetail,
  ) {
    super(detail || `HTTP ${status} on ${path}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.path = path;
    this.structuredDetail = structuredDetail;
  }
}

export async function parseErrorResponse(
  response: Response,
  path: string,
): Promise<ApiError> {
  let detail = `${response.status} ${response.statusText}`;
  let structuredDetail: StructuredApiErrorDetail | undefined;

  try {
    const parsed = (await response.json()) as {
      detail?: unknown;
      message?: unknown;
    };
    if (typeof parsed.detail === "string" && parsed.detail.trim()) {
      detail = parsed.detail;
    } else if (
      parsed.detail &&
      typeof parsed.detail === "object" &&
      !Array.isArray(parsed.detail)
    ) {
      const obj = parsed.detail as Record<string, unknown>;
      if (typeof obj.summary === "string" && obj.summary.trim()) {
        const rawItems = Array.isArray(obj.items) ? obj.items : undefined;
        const items: StructuredApiErrorItem[] | undefined = rawItems
          ? rawItems.map((it) => {
              if (it && typeof it === "object") {
                const rec = it as Record<string, unknown>;
                return {
                  message:
                    typeof rec.message === "string"
                      ? rec.message
                      : JSON.stringify(rec),
                  action_stage:
                    typeof rec.action_stage === "string"
                      ? rec.action_stage
                      : undefined,
                  action_target:
                    typeof rec.action_target === "string"
                      ? rec.action_target
                      : undefined,
                };
              }
              return { message: String(it) };
            })
          : undefined;
        structuredDetail = {
          summary: obj.summary,
          items,
          technical_details:
            typeof obj.technical_details === "string"
              ? obj.technical_details
              : undefined,
        };
        detail = obj.summary;
      } else {
        detail = JSON.stringify(parsed.detail);
      }
    } else if (Array.isArray(parsed.detail)) {
      detail = parsed.detail
        .map((item) => {
          if (typeof item === "string") return item;
          if (item && typeof item === "object" && "msg" in item) {
            const loc =
              "loc" in item && Array.isArray(item.loc)
                ? `${item.loc.join(".")}: `
                : "";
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

  return new ApiError(response.status, detail, path, structuredDetail);
}

export const DEFAULT_TIMEOUT_MS = 30_000;
export const EXTRACT_TIMEOUT_MS = 160_000;
export const OPTIMIZE_TIMEOUT_MS = 90_000;

export interface RequestJsonInit extends RequestInit {
  timeoutMs?: number;
}

function isTimeoutError(error: unknown): boolean {
  return (
    typeof error === "object" &&
    error !== null &&
    "name" in error &&
    (error as { name?: unknown }).name === "TimeoutError"
  );
}

function createCombinedSignal(
  callerSignal: AbortSignal | null | undefined,
  timeoutMs: number,
): {
  signal: AbortSignal | undefined;
  didTimeout: () => boolean;
  cleanup: () => void;
} {
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
    return {
      signal: callerSignal ?? undefined,
      didTimeout: () => false,
      cleanup: () => {},
    };
  }

  if (callerSignal?.aborted) {
    return {
      signal: callerSignal,
      didTimeout: () => isTimeoutError(callerSignal.reason),
      cleanup: () => {},
    };
  }

  const controller = new AbortController();
  let timedOut = false;

  const timer = setTimeout(() => {
    timedOut = true;
    const reason =
      typeof DOMException !== "undefined"
        ? new DOMException("The operation timed out.", "TimeoutError")
        : Object.assign(new Error("The operation timed out."), {
            name: "TimeoutError",
          });
    controller.abort(reason);
  }, timeoutMs);

  const onCallerAbort = () => {
    controller.abort(callerSignal?.reason);
  };

  if (callerSignal) {
    callerSignal.addEventListener("abort", onCallerAbort, { once: true });
  }

  return {
    signal: controller.signal,
    didTimeout: () => timedOut,
    cleanup: () => {
      clearTimeout(timer);
      if (callerSignal) {
        callerSignal.removeEventListener("abort", onCallerAbort);
      }
    },
  };
}

export async function requestJson<T>(
  path: string,
  init?: RequestJsonInit,
): Promise<T> {
  const {
    timeoutMs = DEFAULT_TIMEOUT_MS,
    signal: callerSignal,
    headers,
    body,
    credentials,
    ...restInit
  } = init ?? {};
  const url = `${API_BASE}${path.startsWith("/") ? path : `/${path}`}`;
  const isFormData = typeof FormData !== "undefined" && body instanceof FormData;
  const combined = createCombinedSignal(callerSignal, timeoutMs);

  let response: Response;
  try {
    response = await fetch(url, {
      ...restInit,
      body,
      credentials: credentials ?? "include",
      signal: combined.signal,
      headers: {
        Accept: "application/json",
        ...(body && !isFormData ? { "Content-Type": "application/json" } : {}),
        ...(headers ?? {}),
      },
    });
  } catch (error) {
    if (combined.didTimeout() || isTimeoutError(error)) {
      throw new ApiError(
        0,
        "Request timed out. The server took too long to respond.",
        path,
      );
    }
    if (error instanceof TypeError) {
      throw new ApiError(
        0,
        "Cannot reach StripLint backend. Make sure the server is running and try again.",
        path,
      );
    }
    throw error;
  } finally {
    combined.cleanup();
  }

  if (!response.ok) {
    throw await parseErrorResponse(response, path);
  }

  try {
    return (await response.json()) as T;
  } catch (error) {
    if (error instanceof SyntaxError) {
      throw new ApiError(
        response.status,
        "Server returned an unexpected response format.",
        path,
      );
    }
    throw error;
  }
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
    timeoutMs: OPTIMIZE_TIMEOUT_MS,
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
    timeoutMs: OPTIMIZE_TIMEOUT_MS,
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
    timeoutMs: EXTRACT_TIMEOUT_MS,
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
    timeoutMs: EXTRACT_TIMEOUT_MS,
  });
}
