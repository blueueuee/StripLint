import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Loader2,
  XCircle,
} from "lucide-react";
import { checkHealth } from "@/lib/api";
import {
  DESIGN_ORDER,
  STRIP_2X5_TOTALS,
  VERIFIED_DESIGNS,
  type DesignCode,
} from "@/lib/benchmarks";
import { cn, formatPct } from "@/lib/utils";
import { BrandLogo } from "@/components/BrandLogo";
import { ErrorBoundary } from "../components/ErrorBoundary";
import {
  StripSvgCanvas,
  type CanvasEventHighlight,
} from "@/components/engine/StripSvgCanvas";
import {
  BudgetView,
  CompareView,
  MoreView,
  OptimizeView,
  ReplayView,
} from "@/components/engine/EngineSubViews";
import {
  BUNDLED_MOCK_BUNDLE,
  useEngineController,
} from "@/components/engine/useEngineController";
import {
  classifyInstanceState,
  computeCellFailureHeatmap,
  describeComponentOutcome,
  evaluateComponentLocal,
  evaluateCustomCutLocal,
  FIELD_PLAIN_LABELS,
  findExposedCutSeams,
  REQUIRED_FIELDS,
  resolveInstanceCells,
  sanitizeTranscribedText,
} from "@/components/engine/engineHelpers";
import type { FieldOutcomeState, Instance } from "@shared/striplint";

import {
  PhotoWorkflowView,
  type PhotoEvidenceBannerInfo,
} from "@/components/photo/PhotoWorkflowView";

type StripMode = "inspect" | "cut" | "heatmap";
type BottomTab = "compare" | "optimize" | "budget" | "replay" | "more";
type WorkspaceMode = "benchmarks" | "photo";

const PRESET_HINTS: Record<DesignCode, string> = {
  CG: "Baseline",
  CH: "Pair drop",
  DG: "Cut piece drop",
  CGJ: "Fixed +1",
  BEG: "Moved best",
};

const FOCUS_RING =
  "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709]";

const CANONICAL_STATE_LABELS: Record<FieldOutcomeState, string> = {
  PRESERVED: "PRESERVED",
  MISSING: "MISSING",
  UNKNOWN: "UNKNOWN",
};

function getUnknownReason(inst?: Instance): string | null {
  if (!inst) return null;
  if (inst.review_state === "blocked_conflict") return "Conflict";
  if (inst.observation_state === "unreadable") return "Unreadable";
  if (inst.observation_state === "partial") return "Partial";
  if (inst.review_state === "unreviewed") return "Unreviewed";
  if (!inst.raw || !inst.raw.trim()) return "Blank";
  return null;
}

const FOOTER_DISCLAIMER =
  "Engineering audit and decision-support prototype only. Not regulatory approval, clinical advice, stability or seal assurance, or manufacturing pack release.";

function formatEvidenceLabel(level: string): string {
  if (level === "photo_audit") return "Photo audit";
  if (level === "engineering_evaluation") return "Engineering evaluation";
  return "Design simulation";
}

function formatProvenanceLabel(raw: string): string {
  const lower = raw.toLowerCase();
  if (lower.includes("gemini-helium") || lower.includes("helium")) return "gemini-helium";
  if (lower.includes("gemini-4-neon") || lower.includes("neon")) return "gemini-4-neon";
  if (lower.includes("manual") || lower.includes("fixture")) return "Manual";
  return raw;
}

const BOTTOM_TABS: readonly { id: BottomTab; label: string }[] = [
  { id: "compare", label: "Compare" },
  { id: "optimize", label: "Optimize" },
  { id: "budget", label: "Budget" },
  { id: "replay", label: "Replay" },
  { id: "more", label: "Visual test & revisions" },
];

function parseCellsFromEventId(eventId: string, validCellIds: readonly string[]): string[] {
  const raw = eventId.replace(/^evt-/i, "").trim();
  if (!raw) return [];
  if (raw.includes("_")) {
    return raw.split("_").filter((c) => validCellIds.includes(c));
  }
  const chars = raw.split("").filter((c) => validCellIds.includes(c));
  return chars.length > 0 ? chars : validCellIds.includes(raw) ? [raw] : [];
}

export function EnginePage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialMode: WorkspaceMode =
    searchParams.get("mode") === "sandbox" ? "benchmarks" : "photo";
  const [workspaceMode, setWorkspaceModeState] = useState<WorkspaceMode>(initialMode);
  const [bottomTab, setBottomTab] = useState<BottomTab>("compare");
  const [rawDrafts, setRawDrafts] = useState<Record<string, string>>({});
  const [photoEvidence, setPhotoEvidence] = useState<PhotoEvidenceBannerInfo>({
    hasSession: false,
    levelLabel: "No photo loaded",
    tone: "muted",
    model: "None",
  });
  const [healthOnline, setHealthOnline] = useState<boolean | null>(null);
  const [retryingHealth, setRetryingHealth] = useState(false);
  const healthAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const requested: WorkspaceMode =
      searchParams.get("mode") === "sandbox" ? "benchmarks" : "photo";
    setWorkspaceModeState((prev) => (prev === requested ? prev : requested));
  }, [searchParams]);

  const setWorkspaceMode = (mode: WorkspaceMode) => {
    setWorkspaceModeState(mode);
    setSearchParams(mode === "benchmarks" ? { mode: "sandbox" } : {}, { replace: true });
  };

  const ctrl = useEngineController(workspaceMode === "benchmarks");

  const probeHealth = useCallback((showSpinner = false) => {
    healthAbortRef.current?.abort();
    const controller = new AbortController();
    healthAbortRef.current = controller;
    if (showSpinner) setRetryingHealth(true);
    checkHealth(controller.signal)
      .then((res) => {
        if (!controller.signal.aborted) {
          setHealthOnline(res.status === "ok" && res.ready !== false);
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setHealthOnline(false);
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setRetryingHealth(false);
        }
      });
  }, []);

  useEffect(() => {
    probeHealth(false);
    return () => {
      healthAbortRef.current?.abort();
    };
  }, [probeHealth]);

  const showOfflineBanner = healthOnline === false && !ctrl.apiOnline;

  useEffect(() => {
    if (!showOfflineBanner) return;
    const onFocusOrOnline = () => probeHealth(false);
    const intervalId = window.setInterval(() => probeHealth(false), 10000);
    window.addEventListener("focus", onFocusOrOnline);
    window.addEventListener("online", onFocusOrOnline);
    return () => {
      window.clearInterval(intervalId);
      window.removeEventListener("focus", onFocusOrOnline);
      window.removeEventListener("online", onFocusOrOnline);
    };
  }, [probeHealth, showOfflineBanner]);

  const stripMode: StripMode = ctrl.customSplitMode
    ? "cut"
    : ctrl.showHeatmap
      ? "heatmap"
      : "inspect";

  const setStripMode = (mode: StripMode) => {
    ctrl.setActiveReplayStepIndex(null);
    ctrl.setCustomSplitMode(mode === "cut");
    ctrl.setShowHeatmap(mode === "heatmap");
  };

  const customCutEval = useMemo(() => {
    if (!ctrl.customSplitMode && ctrl.customSplitCells.length === 0) return null;
    return evaluateCustomCutLocal(ctrl.geometry, ctrl.instances, ctrl.customSplitCells);
  }, [ctrl.customSplitCells, ctrl.customSplitMode, ctrl.geometry, ctrl.instances]);

  const canvasHighlight: CanvasEventHighlight | null = useMemo(() => {
    if (ctrl.activeReplayStepIndex != null && ctrl.replayResult) {
      const step = ctrl.replayResult.steps.find(
        (s) => s.step_index === ctrl.activeReplayStepIndex,
      );
      if (step) {
        const parentSet = new Set(step.parent_component_cells);
        const dispensed = ctrl.geometry.cells
          .map((c) => c.cell_id)
          .filter((cid) => !parentSet.has(cid));
        const outSet = new Set(step.outgoing_cells);
        const stockAll = new Set((step.remaining_stock_groups ?? []).flat());
        const cutSeams = findExposedCutSeams(ctrl.geometry, outSet, stockAll);

        return {
          label: `Step ${step.step_index}`,
          outgoingCells: step.outgoing_cells,
          outgoingStatus: step.outgoing_complete ? "COMPLETE" : "FAILED_MISSING",
          dispensedCells: dispensed,
          stockGroups: (step.remaining_stock_groups ?? []).map((grp, idx) => ({
            label: `Leftover ${idx + 1}`,
            cellIds: grp,
            status: evaluateComponentLocal(
              `replay-s${idx + 1}`,
              "stock",
              grp,
              ctrl.geometry,
              ctrl.instances,
              cutSeams,
            ).status,
          })),
          exposedCutSeams: cutSeams,
        };
      }
    }

    if (customCutEval?.valid && customCutEval.outgoing) {
      return {
        label: customCutEval.outgoing.cell_ids.join(""),
        outgoingCells: customCutEval.outgoing.cell_ids,
        outgoingStatus: customCutEval.outgoing.status,
        stockGroups: customCutEval.stockComponents.map((sc, idx) => ({
          label: `Leftover ${idx + 1}`,
          cellIds: sc.cell_ids,
          status: sc.status,
        })),
        exposedCutSeams: customCutEval.exposedCutSeams,
      };
    }

    return null;
  }, [
    ctrl.activeReplayStepIndex,
    ctrl.geometry,
    ctrl.instances,
    ctrl.replayResult,
    customCutEval,
  ]);

  const cellFailureMap = useMemo(
    () => computeCellFailureHeatmap(ctrl.geometry, ctrl.auditBundle?.sample_events ?? []),
    [ctrl.auditBundle?.sample_events, ctrl.geometry],
  );

  const availableVisualEventIds = useMemo(() => {
    const ids = new Set<string>(["evt-CH", "evt-ABC", "evt-FG"]);
    for (const ev of ctrl.auditBundle?.sample_events ?? []) ids.add(ev.event_id);
    return Array.from(ids);
  }, [ctrl.auditBundle?.sample_events]);

  const allConn = ctrl.auditBundle?.population_summary?.all_connected;
  const connStock = ctrl.auditBundle?.population_summary?.connected_stock;
  const rectPop = ctrl.auditBundle?.population_summary?.rectangular;

  const activeDesign = VERIFIED_DESIGNS[ctrl.activePreset];
  const safeCutsNum = allConn?.joint_successes ?? activeDesign?.connectedJoint ?? 0;
  const safeCutsDen = allConn?.total_events ?? STRIP_2X5_TOTALS.allConnectedEvents;
  const cutPieceNum =
    allConn?.outgoing_successes ?? activeDesign?.connectedOutgoing ?? 0;
  const connectedStockText = connStock
    ? `${connStock.joint_successes} / ${connStock.total_events}`
    : activeDesign?.connectedStockJoint != null
      ? `${activeDesign.connectedStockJoint} / ${STRIP_2X5_TOTALS.connectedStockEvents}`
      : "N/A";
  const rectangularText = rectPop
    ? `${rectPop.joint_successes} / ${rectPop.total_events}`
    : activeDesign?.rectJoint != null
      ? `${activeDesign.rectJoint} / ${STRIP_2X5_TOTALS.rectangularEvents}`
      : "N/A";
  const worstPile =
    ctrl.replayResult?.peak_incomplete_stock_units ??
    STRIP_2X5_TOTALS.replayBaselinePeakIncompleteUnits;
  const safeRatio = safeCutsDen > 0 ? safeCutsNum / safeCutsDen : 0;
  const photoTone: string = photoEvidence.tone;

  return (
    <div className="min-h-screen bg-[#070709] font-sans text-[#F5F6F7]">
      <a
        href="#main-content"
        className={cn(
          "sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-lg focus:bg-[#F5F6F7] focus:px-4 focus:py-2 focus:text-sm focus:font-medium focus:text-[#070709] focus:shadow-lg",
          FOCUS_RING,
        )}
      >
        Skip to main content
      </a>

      {/* Floating Raycast glass pill navbar */}
      <header className="fixed inset-x-2 top-3 z-40 mx-auto flex min-h-14 max-w-[1440px] flex-wrap items-center justify-between gap-x-2 gap-y-1.5 rounded-2xl border border-white/[0.08] bg-[#0F1014]/80 px-4 py-1.5 shadow-[0_12px_40px_rgba(0,0,0,0.45)] backdrop-blur-xl sm:inset-x-4 sm:top-4 sm:h-14 sm:flex-nowrap sm:gap-4 sm:px-6 sm:py-0 lg:px-8">
        <div className="flex shrink-0 items-center sm:min-w-[120px]">
          <Link
            to="/"
            aria-label="StripLint home"
            className={cn(
              "rounded-lg py-1 transition-[opacity,transform] duration-150 hover:opacity-90 active:scale-[0.98]",
              FOCUS_RING,
            )}
          >
            <BrandLogo size="sm" />
          </Link>
        </div>

        <nav
          aria-label="Workspace mode"
          className="flex min-w-0 shrink-0 items-center gap-0.5 rounded-xl border border-white/[0.06] bg-[#090A0D]/80 p-1"
        >
          <button
            type="button"
            onClick={() => setWorkspaceMode("photo")}
            aria-current={workspaceMode === "photo" ? "page" : undefined}
            className={cn(
              "shrink-0 whitespace-nowrap rounded-lg px-2.5 py-1 text-xs font-medium transition-[background-color,color,border-color,opacity,transform] duration-150 active:scale-[0.98] sm:px-3.5 sm:py-1.5 sm:text-sm",
              FOCUS_RING,
              workspaceMode === "photo"
                ? "bg-white/[0.1] text-[#F5F6F7]"
                : "text-[#949BA8] hover:text-[#F5F6F7]",
            )}
          >
            Audit Strip
          </button>
          <button
            type="button"
            onClick={() => setWorkspaceMode("benchmarks")}
            aria-current={workspaceMode === "benchmarks" ? "page" : undefined}
            className={cn(
              "shrink-0 whitespace-nowrap rounded-lg px-2.5 py-1 text-xs font-medium transition-[background-color,color,border-color,opacity,transform] duration-150 active:scale-[0.98] sm:px-3.5 sm:py-1.5 sm:text-sm",
              FOCUS_RING,
              workspaceMode === "benchmarks"
                ? "bg-white/[0.1] text-[#F5F6F7]"
                : "text-[#949BA8] hover:text-[#F5F6F7]",
            )}
          >
            Sandbox
          </button>
        </nav>

        <div
          className={cn(
            "shrink-0 items-center justify-end sm:min-w-[120px]",
            workspaceMode === "benchmarks" ? "flex" : "hidden sm:flex",
          )}
        >
          {workspaceMode === "benchmarks" && (
            <button
              type="button"
              onClick={ctrl.handleExportBundle}
              className={cn(
                "shrink-0 whitespace-nowrap rounded-lg border border-white/[0.08] bg-[#14151B] px-2.5 py-1 text-xs font-medium text-[#F5F6F7] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:border-white/[0.16] hover:bg-[#191B22] active:scale-[0.98] sm:px-3 sm:py-1.5",
                FOCUS_RING,
              )}
            >
              Export
            </button>
          )}
        </div>
      </header>

      <main
        id="main-content"
        tabIndex={-1}
        className="mx-auto max-w-[1440px] space-y-5 px-4 pb-12 pt-24 focus:outline-none sm:px-6 lg:px-8"
      >
        {/* Provenance & evidence-level strip (hidden on blank upload screen) */}
        {(workspaceMode === "benchmarks" || photoEvidence.hasSession) && (
          <div className="flex min-h-[46px] flex-wrap items-center justify-between gap-3 rounded-2xl border border-white/[0.06] bg-[#0F1014] px-4 py-2 font-mono-tech text-[11px]">
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="text-[#7C8494]">Evidence</span>
              <span
                className={cn(
                  "rounded-md border px-2 py-0.5 font-medium",
                  workspaceMode === "photo"
                    ? photoTone === "crimson"
                      ? "border-[#E5484D]/35 bg-[#E5484D]/10 text-[#FF6369]"
                      : photoTone === "emerald"
                        ? "border-[#34D399]/30 bg-[#34D399]/10 text-[#34D399]"
                        : photoTone === "sky"
                          ? "border-[#60A5FA]/35 bg-[#60A5FA]/10 text-[#60A5FA]"
                          : "border-white/[0.08] bg-[#14151B] text-[#B0B6C2]"
                    : "border-white/[0.1] bg-[#14151B] text-[#F5F6F7]",
                )}
              >
                {workspaceMode === "photo"
                  ? photoEvidence.levelLabel
                  : formatEvidenceLabel(ctrl.evidenceLevel)}
              </span>

              <span className="text-[#7C8494]">Model</span>
              <span className="rounded-md border border-white/[0.08] bg-[#14151B] px-2 py-0.5 text-[#B0B6C2]">
                {workspaceMode === "photo"
                  ? formatProvenanceLabel(photoEvidence.model)
                  : formatProvenanceLabel(ctrl.modelProvenance)}
              </span>
            </div>

            {workspaceMode === "benchmarks" && ctrl.downstreamStale ? (
              <div
                role="status"
                aria-live="polite"
                className="flex flex-wrap items-center gap-2.5 font-sans text-xs text-[#F5A524]"
              >
                <span className="inline-flex items-center gap-1.5">
                  <AlertCircle className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} />
                  <span>Strip changed</span>
                </span>
                <button
                  type="button"
                  onClick={() => void ctrl.runLiveAudit()}
                  disabled={ctrl.auditLoading}
                  className={cn(
                    "inline-flex min-w-[104px] items-center justify-center gap-1.5 rounded-lg bg-[#F5F6F7] px-2.5 py-1 text-[11px] font-medium text-[#070709] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:bg-white active:scale-[0.98] disabled:opacity-45",
                    FOCUS_RING,
                  )}
                >
                  {ctrl.auditLoading && (
                    <Loader2 className="h-3 w-3 shrink-0 animate-spin" strokeWidth={1.75} />
                  )}
                  <span>Recalculate</span>
                </button>
              </div>
            ) : (
              <span className="font-sans text-[#7C8494]">Non-regulatory engineering prototype</span>
            )}
          </div>
        )}

        {workspaceMode === "photo" ? (
          <ErrorBoundary
            fallbackTitle="Audit workflow interrupted"
            fallbackMessage="An unexpected error interrupted the photo audit view. Reset this view or switch to Sandbox."
          >
            <PhotoWorkflowView
              onEvidenceChange={setPhotoEvidence}
              onSwitchToBenchmarks={() => setWorkspaceMode("benchmarks")}
            />
          </ErrorBoundary>
        ) : (
          <>
            <h1 className="sr-only">StripLint 2×5 Reference Strip Sandbox</h1>

            {/* Preset bar */}
            <nav
              aria-label="2×5 benchmark layouts"
              className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-white/[0.08] bg-[#0F1014] px-5 py-4"
            >
              <div>
                <div className="text-sm font-medium text-[#F5F6F7]">2×5 reference strip</div>
                <div className="mt-0.5 text-xs text-[#949BA8]">
                  Deterministic oracle checking 274 connected cuts
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                {DESIGN_ORDER.map((code) => {
                  const active = ctrl.activePreset === code;
                  return (
                    <button
                      key={code}
                      type="button"
                      onClick={() => {
                        ctrl.setSelectedCompareCode(code);
                        void ctrl.handleSelectPreset(code);
                      }}
                      aria-pressed={active}
                      className={cn(
                        "inline-flex flex-col items-start rounded-xl border px-3 py-1.5 text-left transition-[background-color,color,border-color,opacity,transform] duration-150 active:scale-[0.98]",
                        FOCUS_RING,
                        active
                          ? "border-white/[0.22] bg-white/[0.1] text-[#F5F6F7]"
                          : "border-white/[0.08] bg-[#14151B] text-[#949BA8] hover:border-white/[0.14] hover:bg-[#191B22] hover:text-[#F5F6F7]",
                      )}
                    >
                      <span className="font-mono-tech text-xs font-medium">{code}</span>
                      <span
                        className={cn(
                          "text-[10px] leading-tight",
                          active ? "text-[#C8CFD8]" : "text-[#7C8494]",
                        )}
                      >
                        {PRESET_HINTS[code]}
                      </span>
                    </button>
                  );
                })}
              </div>
            </nav>

            {ctrl.auditError && (
              <div
                role="alert"
                className="flex items-start gap-2.5 rounded-2xl border border-[#E5484D]/35 bg-[#E5484D]/10 px-4 py-3 text-xs text-[#FF6369]"
              >
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" strokeWidth={1.75} />
                <div className="space-y-0.5">
                  <div className="font-medium">{ctrl.auditError}</div>
                  <div className="text-[11px] text-[#C8CFD8]">
                    Live audit error surfaced without overwriting current results with sample data.
                  </div>
                </div>
              </div>
            )}

            {ctrl.uploadNotice && (
              <div
                role="status"
                aria-live="polite"
                className="rounded-xl border border-[#F5A524]/30 bg-[#F5A524]/10 px-4 py-2.5 text-xs text-[#F5A524]"
              >
                {ctrl.uploadNotice}
              </div>
            )}

            {/* Main matte bento proof sheet: Canvas + Mode tabs + 3 metrics + Pocket Inspector */}
            <section className="space-y-6 rounded-2xl border border-white/[0.08] bg-[#0F1014] p-5 sm:p-6">
              <div className="flex flex-wrap items-center justify-between gap-4 border-b border-white/[0.06] pb-4">
                <div className="flex items-center gap-0.5 rounded-xl border border-white/[0.06] bg-[#090A0D] p-1">
                  {(
                    [
                      { id: "inspect", label: "Inspect" },
                      { id: "cut", label: "Cut simulator" },
                      { id: "heatmap", label: "Failure map" },
                    ] as const
                  ).map((m) => {
                    const active = stripMode === m.id;
                    return (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => setStripMode(m.id)}
                        className={cn(
                          "whitespace-nowrap rounded-lg px-3 py-1.5 text-xs font-medium transition-[background-color,color,border-color,opacity,transform] duration-150 active:scale-[0.98] sm:text-sm",
                          FOCUS_RING,
                          active
                            ? "bg-white/[0.1] text-[#F5F6F7]"
                            : "text-[#949BA8] hover:text-[#F5F6F7]",
                        )}
                      >
                        {m.label}
                      </button>
                    );
                  })}
                </div>

                <div className="flex flex-wrap items-center gap-2.5 text-xs">
                  {stripMode === "cut" && (
                    <>
                      {ctrl.geometry.cells.some((c) => c.cell_id === "C") &&
                        ctrl.geometry.cells.some((c) => c.cell_id === "H") && (
                          <button
                            type="button"
                            onClick={() => ctrl.setCustomSplitCells(["C", "H"])}
                            className={cn(
                              "rounded-lg border border-white/[0.1] bg-[#14151B] px-3 py-1.5 font-medium text-[#F5F6F7] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:border-white/[0.18] hover:bg-[#191B22] active:scale-[0.98]",
                              FOCUS_RING,
                            )}
                          >
                            Try CH cut
                          </button>
                        )}
                      <button
                        type="button"
                        onClick={() => ctrl.setCustomSplitCells([])}
                        className={cn(
                          "rounded-lg px-2.5 py-1.5 text-[#949BA8] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:bg-white/[0.04] hover:text-[#F5F6F7] active:scale-[0.98]",
                          FOCUS_RING,
                        )}
                      >
                        Clear
                      </button>
                    </>
                  )}

                  {ctrl.sourceImageUrl && (
                    <div className="flex items-center gap-3 text-[#949BA8]">
                      <button
                        type="button"
                        onClick={() => ctrl.setShowSourceImage((v) => !v)}
                        className={cn(
                          "min-w-[82px] rounded-md px-2 py-1 text-center text-[#C8CFD8] transition-[color,transform] duration-150 hover:text-[#F5F6F7] active:scale-[0.98]",
                          FOCUS_RING,
                        )}
                      >
                        {ctrl.showSourceImage ? "Hide photo" : "Show photo"}
                      </button>
                      {ctrl.showSourceImage && (
                        <>
                          <input
                            aria-label="Overlay opacity"
                            type="range"
                            min={0}
                            max={1}
                            step={0.05}
                            value={ctrl.overlayOpacity}
                            onChange={(e) => ctrl.setOverlayOpacity(Number(e.target.value))}
                            className={cn("w-24 rounded accent-[#F5F6F7]", FOCUS_RING)}
                          />
                          <span className="font-mono-tech tabular-nums text-[#C8CFD8]">
                            {Math.round(ctrl.overlayOpacity * 100)}%
                          </span>
                        </>
                      )}
                    </div>
                  )}
                </div>
              </div>

              <StripSvgCanvas
                geometry={ctrl.geometry}
                instances={ctrl.instances}
                selectedCellId={ctrl.selectedCellId}
                selectedInstanceId={ctrl.selectedInstanceId}
                onSelectCell={(cid) => {
                  ctrl.setSelectedCellId(cid);
                  const first = ctrl.instances.find(
                    (i) =>
                      i.cell_hint === cid ||
                      resolveInstanceCells(i, ctrl.geometry.cells).includes(cid),
                  );
                  if (first) ctrl.setSelectedInstanceId(first.instance_id);
                }}
                onSelectInstance={(iid) => {
                  ctrl.setSelectedInstanceId(iid);
                  const found = ctrl.instances.find((i) => i.instance_id === iid);
                  if (found?.cell_hint) ctrl.setSelectedCellId(found.cell_hint);
                }}
                customSplitMode={ctrl.customSplitMode}
                customSplitCells={ctrl.customSplitCells}
                onToggleCustomSplitCell={(cid) => {
                  ctrl.setActiveReplayStepIndex(null);
                  ctrl.setCustomSplitCells((prev) =>
                    prev.includes(cid) ? prev.filter((c) => c !== cid) : [...prev, cid],
                  );
                }}
                eventHighlight={canvasHighlight}
                showHeatmap={ctrl.showHeatmap}
                cellFailureMap={cellFailureMap}
                sourceImageUrl={ctrl.sourceImageUrl}
                showSourceImage={ctrl.showSourceImage}
                overlayOpacity={ctrl.overlayOpacity}
              />

              {/* 3 hairline-divided metrics */}
              <div className="space-y-3 border-t border-white/[0.06] pt-5">
                <div className="grid grid-cols-1 divide-y divide-white/[0.06] sm:grid-cols-3 sm:divide-x sm:divide-y-0">
                  <div className="py-3 sm:py-0 sm:pr-8">
                    <div className="flex items-baseline gap-2 tabular-nums">
                      <span
                        className={cn(
                          "text-2xl font-semibold tracking-tight tabular-nums",
                          safeRatio >= 0.35 ? "text-[#34D399]" : "text-[#F5F6F7]",
                        )}
                      >
                        {safeCutsNum} / {safeCutsDen}
                      </span>
                      <span className="text-sm tabular-nums text-[#949BA8]">
                        ({formatPct(safeCutsNum, safeCutsDen)})
                      </span>
                    </div>
                    <div className="mt-1 text-xs text-[#949BA8]">Both sides labeled</div>
                  </div>

                  <div className="py-3 sm:px-8 sm:py-0">
                    <div className="flex items-baseline gap-2 tabular-nums">
                      <span className="text-2xl font-semibold tracking-tight tabular-nums text-[#F5F6F7]">
                        {cutPieceNum} / {safeCutsDen}
                      </span>
                      <span className="text-sm tabular-nums text-[#949BA8]">
                        ({formatPct(cutPieceNum, safeCutsDen)})
                      </span>
                    </div>
                    <div className="mt-1 text-xs text-[#949BA8]">Cut piece labeled</div>
                  </div>

                  <div className="py-3 sm:py-0 sm:pl-8">
                    <div
                      className={cn(
                        "text-2xl font-semibold tracking-tight tabular-nums",
                        worstPile > 0 ? "text-[#FF6369]" : "text-[#34D399]",
                      )}
                    >
                      {worstPile} {worstPile === 1 ? "pill" : "pills"}
                    </div>
                    <div className="mt-1 text-xs text-[#949BA8]">Worst unlabeled pile</div>
                  </div>
                </div>

                <div className="flex flex-wrap gap-x-6 gap-y-1 text-xs tabular-nums text-[#7C8494]">
                  <span>
                    Connected stock:{" "}
                    <span className="tabular-nums text-[#B0B6C2]">{connectedStockText}</span>
                  </span>
                  <span>
                    Rectangular:{" "}
                    <span className="tabular-nums text-[#B0B6C2]">{rectangularText}</span>
                  </span>
                  {(allConn?.unknown_field_rate ?? 0) > 0 && (
                    <span className="font-medium text-[#F5A524]">
                      UNKNOWN: {((allConn?.unknown_field_rate ?? 0) * 100).toFixed(0)}%
                    </span>
                  )}
                </div>
              </div>

              {/* Contextual Pocket Inspector */}
              <div className="border-t border-white/[0.06] pt-5">
                {stripMode === "cut" ? (
                  <div className="space-y-1.5 text-sm">
                    {!customCutEval || !customCutEval.valid ? (
                      <p className="text-[#949BA8]">
                        {customCutEval?.rejectionReason ??
                          "Click connected pockets on the strip above, or select Try CH cut."}
                      </p>
                    ) : (
                      <>
                        <p className="font-medium text-[#F5F6F7]">
                          {customCutEval.outgoing &&
                            describeComponentOutcome(customCutEval.outgoing, "Cut piece")}{" "}
                          {customCutEval.stockComponents
                            .map((sc) => describeComponentOutcome(sc, "Leftover"))
                            .join(" ")}
                        </p>
                        <p
                          className={cn(
                            "text-xs font-medium",
                            customCutEval.jointPasses ? "text-[#34D399]" : "text-[#FF6369]",
                          )}
                        >
                          {customCutEval.jointPasses
                            ? "All pieces keep the 4 required labels."
                            : `${customCutEval.incompleteStockUnits} unlabeled ${
                                customCutEval.incompleteStockUnits === 1 ? "pill" : "pills"
                              } left behind.`}
                        </p>
                      </>
                    )}
                  </div>
                ) : (
                  <div className="space-y-4">
                    <div className="flex flex-wrap items-baseline justify-between gap-2">
                      <span className="text-sm font-medium text-[#F5F6F7]">
                        Pocket{" "}
                        <span className="font-mono-tech">
                          {sanitizeTranscribedText(ctrl.selectedCellId ?? "None")}
                        </span>
                      </span>
                      <div className="flex items-center gap-4 text-xs text-[#7C8494]">
                        <span className="font-mono-tech">j/k field, Enter confirm, u undo</span>
                        {ctrl.historyCursor > 0 && (
                          <button
                            type="button"
                            onClick={ctrl.handleUndoRevision}
                            className={cn(
                              "rounded px-1.5 py-0.5 font-medium text-[#F5F6F7] transition-[color,transform] duration-150 hover:text-white active:scale-[0.98]",
                              FOCUS_RING,
                            )}
                          >
                            Undo
                          </button>
                        )}
                      </div>
                    </div>

                    {ctrl.selectedPocketInstances.length === 0 ? (
                      <div className="flex flex-wrap items-center gap-2.5 text-sm text-[#949BA8]">
                        <span>
                          No labels printed on Pocket{" "}
                          <span className="font-mono-tech text-[#C8CFD8]">
                            {sanitizeTranscribedText(ctrl.selectedCellId)}
                          </span>
                          .
                        </span>
                        {ctrl.labeledCellIds.map((cid) => (
                          <button
                            key={cid}
                            type="button"
                            onClick={() => {
                              ctrl.setSelectedCellId(cid);
                              const first = ctrl.instances.find((i) => i.cell_hint === cid);
                              if (first) ctrl.setSelectedInstanceId(first.instance_id);
                            }}
                            className={cn(
                              "rounded-lg border border-white/[0.1] bg-[#14151B] px-2.5 py-1 font-mono-tech text-xs font-medium text-[#F5F6F7] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:border-white/[0.18] hover:bg-[#191B22] active:scale-[0.98]",
                              FOCUS_RING,
                            )}
                          >
                            Pocket {cid}
                          </button>
                        ))}
                      </div>
                    ) : (
                      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 md:grid-cols-4">
                        {REQUIRED_FIELDS.map((field) => {
                          const inst = ctrl.selectedPocketInstances.find((i) => i.type === field);
                          const state = inst ? classifyInstanceState(inst) : "MISSING";
                          const unknownReason = state === "UNKNOWN" ? getUnknownReason(inst) : null;
                          const isRawEmpty = Boolean(inst && !(inst.raw && inst.raw.trim()));
                          const draftValue = inst ? (rawDrafts[inst.instance_id] ?? "") : "";

                          return (
                            <div
                              key={field}
                              className="space-y-2 rounded-xl border border-white/[0.06] bg-[#090A0D] p-3.5"
                            >
                              <div className="text-xs font-medium text-[#949BA8]">
                                {FIELD_PLAIN_LABELS[field]}
                              </div>
                              <div
                                title={inst ? sanitizeTranscribedText(inst.raw, "Empty") : undefined}
                                className="truncate py-0.5 font-mono-tech text-sm font-medium leading-snug text-[#F5F6F7]"
                              >
                                {inst ? sanitizeTranscribedText(inst.raw, "Empty") : "Not printed"}
                              </div>

                              <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
                                {state === "PRESERVED" ? (
                                  <span className="inline-flex items-center gap-1 rounded-md border border-[#34D399]/30 bg-[#34D399]/10 px-1.5 py-0.5 text-[11px] font-medium text-[#34D399]">
                                    <CheckCircle2 className="h-3 w-3 shrink-0" strokeWidth={1.75} />
                                    <span className="font-mono-tech">{CANONICAL_STATE_LABELS[state]}</span>
                                  </span>
                                ) : state === "MISSING" ? (
                                  <span className="inline-flex items-center gap-1 rounded-md border border-[#E5484D]/35 bg-[#E5484D]/10 px-1.5 py-0.5 text-[11px] font-medium text-[#FF6369]">
                                    <XCircle className="h-3 w-3 shrink-0" strokeWidth={1.75} />
                                    <span className="font-mono-tech">{CANONICAL_STATE_LABELS[state]}</span>
                                  </span>
                                ) : (
                                  <span className="inline-flex items-center gap-1 rounded-md border border-[#F5A524]/30 bg-[#F5A524]/10 px-1.5 py-0.5 text-[11px] font-medium text-[#F5A524]">
                                    <AlertCircle className="h-3 w-3 shrink-0" strokeWidth={1.75} />
                                    <span className="font-mono-tech">{CANONICAL_STATE_LABELS[state]}</span>
                                    {unknownReason && (
                                      <span className="text-[#F5A524]/80">· {unknownReason}</span>
                                    )}
                                  </span>
                                )}

                                {inst &&
                                  (state === "PRESERVED" ? (
                                    <button
                                      type="button"
                                      onClick={() => ctrl.handleMarkUnreadable(inst)}
                                      className={cn(
                                        "rounded text-[11px] text-[#949BA8] transition-[color,transform] duration-150 hover:text-[#F5F6F7] active:scale-[0.98]",
                                        FOCUS_RING,
                                      )}
                                    >
                                      Flag unreadable
                                    </button>
                                  ) : (
                                    !isRawEmpty && (
                                      <button
                                        type="button"
                                        onClick={() => ctrl.handleConfirmInstance(inst)}
                                        className={cn(
                                          "rounded text-[11px] font-medium text-[#F5F6F7] transition-[color,transform] duration-150 hover:text-white active:scale-[0.98]",
                                          FOCUS_RING,
                                        )}
                                      >
                                        Confirm
                                      </button>
                                    )
                                  ))}
                              </div>

                              {inst && state !== "PRESERVED" && isRawEmpty && (
                                <div className="flex items-center gap-1.5 pt-1">
                                  <input
                                    type="text"
                                    aria-label={`Enter ${FIELD_PLAIN_LABELS[field]} text`}
                                    value={draftValue}
                                    onChange={(e) =>
                                      setRawDrafts((prev) => ({
                                        ...prev,
                                        [inst.instance_id]: e.target.value,
                                      }))
                                    }
                                    placeholder="Enter text…"
                                    className={cn(
                                      "min-w-0 flex-1 rounded-lg border border-white/[0.08] bg-[#14151B] px-2.5 py-1 font-mono-tech text-[11px] text-[#F5F6F7] placeholder:text-[#7C8494]",
                                      FOCUS_RING,
                                    )}
                                  />
                                  <button
                                    type="button"
                                    onClick={() => {
                                      ctrl.handleConfirmInstance(inst, draftValue);
                                      if (draftValue.trim()) {
                                        setRawDrafts((prev) => {
                                          const next = { ...prev };
                                          delete next[inst.instance_id];
                                          return next;
                                        });
                                      }
                                    }}
                                    className={cn(
                                      "shrink-0 rounded-lg bg-[#F5F6F7] px-2.5 py-1 text-[11px] font-medium text-[#070709] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:bg-white active:scale-[0.98]",
                                      FOCUS_RING,
                                    )}
                                  >
                                    Confirm
                                  </button>
                                </div>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </section>

            {/* Bottom matte bento analysis sheet */}
            <section className="rounded-2xl border border-white/[0.08] bg-[#0F1014] p-5 sm:p-6">
              <div
                role="tablist"
                aria-label="Analysis views"
                className="flex flex-nowrap items-center gap-1.5 overflow-x-auto border-b border-white/[0.06] pb-3"
              >
                {BOTTOM_TABS.map((tab) => {
                  const active = bottomTab === tab.id;
                  return (
                    <button
                      key={tab.id}
                      role="tab"
                      type="button"
                      aria-selected={active}
                      onClick={() => setBottomTab(tab.id)}
                      className={cn(
                        "shrink-0 whitespace-nowrap rounded-lg border px-3 py-1.5 text-sm font-medium transition-[background-color,color,border-color,opacity,transform] duration-150 active:scale-[0.98]",
                        FOCUS_RING,
                        active
                          ? "border-white/[0.12] bg-white/[0.1] text-[#F5F6F7]"
                          : "border-transparent text-[#949BA8] hover:bg-white/[0.04] hover:text-[#F5F6F7]",
                      )}
                    >
                      {tab.label}
                    </button>
                  );
                })}
              </div>

              <div className="pt-6">
                {bottomTab === "compare" && (
                  <CompareView
                    activePreset={ctrl.activePreset}
                    onSelectLayout={(code) => {
                      ctrl.setSelectedCompareCode(code);
                      void ctrl.handleSelectPreset(code);
                    }}
                    compareDelta={ctrl.compareDelta}
                    compareLoading={ctrl.compareLoading}
                    compareError={ctrl.compareError}
                    onHighlightEventId={(eid) => {
                      const parsed = parseCellsFromEventId(
                        eid,
                        ctrl.geometry.cells.map((c) => c.cell_id),
                      );
                      if (parsed.length === 0) return;
                      ctrl.setActiveReplayStepIndex(null);
                      ctrl.setShowHeatmap(false);
                      ctrl.setCustomSplitMode(true);
                      ctrl.setCustomSplitCells(parsed);
                      const prefersReducedMotion =
                        typeof window !== "undefined" &&
                        typeof window.matchMedia === "function" &&
                        window.matchMedia("(prefers-reduced-motion: reduce)").matches;
                      window.scrollTo({
                        top: 0,
                        behavior: prefersReducedMotion ? "auto" : "smooth",
                      });
                    }}
                  />
                )}

                {bottomTab === "optimize" && (
                  <OptimizeView
                    apiOnline={ctrl.apiOnline}
                    evidenceLevel={ctrl.evidenceLevel}
                    onSwitchToSimulation={() => ctrl.handleChangeEvidenceLevel("design_simulation")}
                    optPacketBudget={ctrl.optPacketBudget}
                    onChangeOptPacketBudget={ctrl.setOptPacketBudget}
                    optAllowRelocation={ctrl.optAllowRelocation}
                    onChangeOptAllowRelocation={ctrl.setOptAllowRelocation}
                    onRunOptimize={() => void ctrl.handleRunOptimize()}
                    optLoading={ctrl.optLoading}
                    optResult={ctrl.optResult}
                    optError={ctrl.optError}
                    onApplyOptimized={ctrl.handleApplyOptimized}
                  />
                )}

                {bottomTab === "budget" && (
                  <BudgetView
                    apiOnline={ctrl.apiOnline}
                    evidenceLevel={ctrl.evidenceLevel}
                    onSwitchToSimulation={() => ctrl.handleChangeEvidenceLevel("design_simulation")}
                    targetJointFraction={ctrl.budgetTargetJoint}
                    onChangeTargetJointFraction={ctrl.setBudgetTargetJoint}
                    allowRelocation={ctrl.budgetAllowRelocation}
                    onChangeAllowRelocation={ctrl.setBudgetAllowRelocation}
                    onRunBudget={() => void ctrl.handleRunBudget()}
                    loading={ctrl.budgetLoading}
                    result={ctrl.budgetResult}
                    fallbackScarcity={
                      ctrl.auditBundle?.scarcity_bound ?? BUNDLED_MOCK_BUNDLE.scarcity_bound ?? null
                    }
                    error={ctrl.budgetError}
                  />
                )}

                {bottomTab === "replay" && (
                  <ReplayView
                    apiOnline={ctrl.apiOnline}
                    replayResult={ctrl.replayResult}
                    activeStepIndex={ctrl.activeReplayStepIndex}
                    onSelectStepIndex={(idx) => {
                      ctrl.setCustomSplitMode(false);
                      ctrl.setActiveReplayStepIndex(idx);
                    }}
                    onRunReplay={() => void ctrl.handleRunReplay()}
                    loading={ctrl.replayLoading}
                    error={ctrl.replayError}
                  />
                )}

                {bottomTab === "more" && (
                  <MoreView
                    apiOnline={ctrl.apiOnline}
                    evidenceLevel={ctrl.evidenceLevel}
                    onChangeEvidenceLevel={ctrl.handleChangeEvidenceLevel}
                    coderDriftStress={ctrl.coderDriftStress}
                    onToggleCoderDrift={(next) => {
                      ctrl.setCoderDriftStress(next);
                      void ctrl.runLiveAudit(ctrl.currentEntry, next);
                    }}
                    modelProvenance={ctrl.modelProvenance}
                    history={ctrl.history}
                    historyCursor={ctrl.historyCursor}
                    onJumpRevision={ctrl.handleJumpRevision}
                    onUndoRevision={ctrl.handleUndoRevision}
                    availableEventIds={availableVisualEventIds}
                    visualEventId={ctrl.visualEventId}
                    onChangeVisualEventId={ctrl.setVisualEventId}
                    visualConditions={ctrl.visualConditions}
                    onToggleVisualCondition={(cond) =>
                      ctrl.setVisualConditions((prev) =>
                        prev.includes(cond) ? prev.filter((c) => c !== cond) : [...prev, cond],
                      )
                    }
                    visualModelId={ctrl.visualModelId}
                    onChangeVisualModelId={ctrl.setVisualModelId}
                    onRunVisualTest={() => void ctrl.handleRunVisualTest()}
                    visualLoading={ctrl.visualLoading}
                    visualResult={ctrl.visualResult}
                    visualError={ctrl.visualError}
                  />
                )}
              </div>
            </section>
          </>
        )}
      </main>

      <footer className="mt-12 border-t border-white/[0.06] bg-[#070709]">
        <div className="mx-auto max-w-[1440px] px-4 py-5 text-xs text-[#7C8494] sm:px-6 lg:px-8">
          {FOOTER_DISCLAIMER}
        </div>
      </footer>

      {showOfflineBanner && (
        <div
          role="alert"
          className="fixed bottom-5 left-5 z-50 flex max-w-sm items-start gap-2.5 rounded-2xl border border-[#F5A524]/30 bg-[#0F1014]/95 px-4 py-3 text-xs text-[#F5A524] shadow-[0_12px_40px_rgba(0,0,0,0.55)] backdrop-blur-xl"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" strokeWidth={1.75} />
          <div className="space-y-2">
            <div className="space-y-0.5">
              <div className="font-medium text-[#F5F6F7]">Backend unreachable</div>
              <div className="text-[#949BA8]">
                Local deterministic preview stays available in Sandbox. Live extraction, optimization, and budget calls resume when the API responds.
              </div>
            </div>
            <button
              type="button"
              onClick={() => probeHealth(true)}
              disabled={retryingHealth}
              className={cn(
                "inline-flex items-center gap-1.5 rounded-lg border border-white/[0.12] bg-[#14151B] px-2.5 py-1 text-[11px] font-medium text-[#F5F6F7] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:border-white/[0.2] hover:bg-[#191B22] active:scale-[0.98] disabled:opacity-50",
                FOCUS_RING,
              )}
            >
              {retryingHealth && (
                <Loader2 className="h-3 w-3 shrink-0 animate-spin" strokeWidth={1.75} />
              )}
              <span>Retry connection</span>
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
