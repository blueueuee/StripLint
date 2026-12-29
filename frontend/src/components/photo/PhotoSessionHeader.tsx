import { useEffect, useState } from "react";
import { Check, Clock, Download, Loader2, RotateCcw, ShieldCheck, Trash2 } from "lucide-react";
import { cn } from "@/lib/utils";
import type { PhotoSessionState, RulerSummary } from "@/lib/photoApi";
import type { PhotoStageTab, PhotoViewMode } from "@/components/photo/usePhotoWorkflow";

interface PhotoSessionHeaderProps {
  session: PhotoSessionState;
  rulerSummary: RulerSummary | null;
  viewMode: PhotoViewMode;
  activeTab: PhotoStageTab;
  hasAudit: boolean;
  hasOptimization: boolean;
  busy: {
    exporting: boolean;
    deletingSession?: boolean;
  };
  onChangeViewMode: (mode: PhotoViewMode) => void;
  onSelectTab: (tab: PhotoStageTab) => void;
  onResetSession: () => void;
  onDeleteSession?: () => void;
  onExportReport: () => void;
}

const INSPECTOR_TABS: readonly { id: PhotoStageTab; label: string }[] = [
  { id: "detect", label: "Geometry & Scale" },
  { id: "review", label: "Label Verification" },
  { id: "audit", label: "Cut Audit" },
  { id: "optimize", label: "Solver & Coordinates" },
];

export function PhotoSessionHeader({
  session,
  rulerSummary,
  viewMode,
  activeTab,
  hasAudit,
  hasOptimization,
  busy,
  onChangeViewMode,
  onSelectTab,
  onResetSession,
  onDeleteSession,
  onExportReport,
}: PhotoSessionHeaderProps) {
  const [confirmingDelete, setConfirmingDelete] = useState(false);

  useEffect(() => {
    setConfirmingDelete(false);
  }, [session.session_id]);
  const pocketCount =
    (session.pockets?.length ?? 0) > 0
      ? session.pockets.length
      : (session.cells?.length ?? 0) > 0
        ? session.cells.length
        : (session.snapshot?.geometry?.cells?.length ?? 0);
  const hasExtraction = Boolean(session.extraction);
  const hasCells = (session.cells?.length ?? 0) > 0;
  const hasExtractionOrReview = Boolean(
    hasExtraction || (session.ocr_evidence?.length ?? 0) > 0 || session.saved_review,
  );

  const isCalibrated = Boolean(
    rulerSummary &&
      (rulerSummary.status === "calibrated_single_axis" ||
        rulerSummary.status === "calibrated_two_point" ||
        rulerSummary.status === "calibrated_known_dimension" ||
        rulerSummary.reliable),
  );
  const calW = rulerSummary?.foil_aligned_width_mm ?? rulerSummary?.strip_width_mm;
  const calH = rulerSummary?.foil_aligned_height_mm ?? rulerSummary?.strip_height_mm;
  const pocketLabel = `${pocketCount} ${pocketCount === 1 ? "pocket" : "pockets"}`;
  const dimText =
    isCalibrated && calW && calH && calW > 0 && calH > 0
      ? `${Math.round(calW)} × ${Math.round(calH)} mm`
      : null;

  const completed: Record<PhotoStageTab, boolean> = {
    detect: hasCells,
    review: hasExtractionOrReview,
    audit: hasAudit,
    optimize: hasOptimization,
  };

  return (
    <div className="rounded-2xl border border-white/[0.08] bg-[#0F1014]">
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-5">
        <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2.5">
          <h1
            title={session.label}
            className="min-w-0 truncate font-sans text-base font-semibold tracking-[-0.025em] text-[#F5F6F7]"
          >
            {session.label}
          </h1>

          <span
            className={cn(
              "inline-flex shrink-0 items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium leading-4",
              hasAudit
                ? "border-[#34D399]/25 bg-[#34D399]/10 text-[#34D399]"
                : "border-[#F5A524]/30 bg-[#F5A524]/10 text-[#F5A524]",
            )}
          >
            {hasAudit ? (
              <ShieldCheck className="h-3 w-3 shrink-0" strokeWidth={2} aria-hidden="true" />
            ) : (
              <Clock className="h-3 w-3 shrink-0" strokeWidth={2} aria-hidden="true" />
            )}
            <span>{hasAudit ? "Confirmed audit" : "Provisional preview"}</span>
          </span>

          <span className="inline-flex shrink-0 items-center rounded-full border border-white/[0.08] bg-[#090A0D] px-2 py-0.5 font-mono-tech text-[11px] leading-4 tabular-nums text-[#C8CCD4]">
            Rev {session.session_revision}
          </span>

          <span className="shrink-0 font-mono-tech text-xs tabular-nums text-[#8F939D]">
            {dimText ? `${pocketLabel} · ${dimText}` : pocketLabel}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <button
            type="button"
            onClick={onResetSession}
            className="inline-flex shrink-0 items-center gap-1.5 rounded-xl border border-white/[0.1] bg-[#14151B] px-3 py-1.5 font-medium text-[#E4E6EB] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:bg-[#1C1E26] active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709]"
          >
            <RotateCcw className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />
            <span>New photo</span>
          </button>

          {onDeleteSession &&
            (confirmingDelete ? (
              <div className="inline-flex shrink-0 items-center gap-1 rounded-xl border border-[#FF6369]/30 bg-[#E5484D]/10 p-0.5">
                <button
                  type="button"
                  disabled={busy.deletingSession}
                  onClick={() => {
                    setConfirmingDelete(false);
                    onDeleteSession();
                  }}
                  className="inline-flex items-center gap-1 rounded-lg bg-[#E5484D] px-2.5 py-1 text-xs font-medium text-[#F5F6F7] transition-[background-color,opacity,transform] duration-150 hover:bg-[#FF6369] active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709] disabled:opacity-45"
                >
                  {busy.deletingSession && (
                    <Loader2 className="h-3 w-3 animate-spin" strokeWidth={2} />
                  )}
                  <span>Delete?</span>
                </button>
                <button
                  type="button"
                  disabled={busy.deletingSession}
                  onClick={() => setConfirmingDelete(false)}
                  className="rounded-lg px-2 py-1 text-xs font-medium text-[#C8CCD4] transition-[background-color,color] duration-150 hover:bg-white/[0.06] hover:text-[#F5F6F7] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709] disabled:opacity-45"
                >
                  Cancel
                </button>
              </div>
            ) : (
              <button
                type="button"
                disabled={busy.deletingSession}
                onClick={() => setConfirmingDelete(true)}
                aria-label="Delete photo session"
                className="inline-flex shrink-0 items-center gap-1.5 rounded-xl border border-white/[0.08] bg-transparent px-2.5 py-1.5 font-medium text-[#8F939D] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:border-[#FF6369]/30 hover:bg-[#E5484D]/10 hover:text-[#FF6369] active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709] disabled:opacity-45"
              >
                <Trash2 className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />
                <span>Delete</span>
              </button>
            ))}

          <div
            role="group"
            aria-label="Report view mode"
            className="inline-flex shrink-0 rounded-xl border border-white/[0.08] bg-[#090A0D] p-0.5"
          >
            {(
              [
                { id: "overview", label: "Overview" },
                { id: "inspector", label: "Engineering Details" },
              ] as const
            ).map((opt) => {
              const active = viewMode === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => onChangeViewMode(opt.id)}
                  className={cn(
                    "whitespace-nowrap rounded-lg px-3 py-1 text-xs font-medium transition-[background-color,color,border-color,opacity,transform] duration-150 active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709]",
                    active
                      ? "bg-[#191B22] text-[#F5F6F7]"
                      : "text-[#8F939D] hover:text-[#E4E6EB]",
                  )}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={onExportReport}
            disabled={busy.exporting}
            className="inline-flex min-w-[116px] shrink-0 items-center justify-center gap-1.5 rounded-xl border border-white/[0.1] bg-[#14151B] px-3 py-1.5 font-medium text-[#E4E6EB] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:bg-[#1C1E26] active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709] disabled:opacity-45"
          >
            {busy.exporting ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={1.75} />
            ) : (
              <Download className="h-3.5 w-3.5" strokeWidth={1.75} />
            )}
            <span>{busy.exporting ? "Exporting…" : "Export JSON"}</span>
          </button>
        </div>
      </div>

      {viewMode === "inspector" && (
        <div
          role="tablist"
          aria-label="Engineering inspector tabs"
          className="flex flex-nowrap gap-x-5 overflow-x-auto border-t border-white/[0.06] px-4 pt-1 sm:px-5"
        >
          {INSPECTOR_TABS.map((tab) => {
            const active = activeTab === tab.id;
            const done = completed[tab.id];
            return (
              <button
                key={tab.id}
                role="tab"
                type="button"
                aria-selected={active}
                onClick={() => onSelectTab(tab.id)}
                className={cn(
                  "-mb-px inline-flex shrink-0 whitespace-nowrap items-center gap-1.5 border-b-2 py-2.5 text-sm transition-[background-color,color,border-color,opacity,transform] duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709]",
                  active
                    ? "border-[#E5484D] font-medium text-[#F5F6F7]"
                    : "border-transparent text-[#8F939D] hover:text-[#E4E6EB]",
                )}
              >
                {done && (
                  <Check
                    className="h-3.5 w-3.5 shrink-0 text-[#34D399]"
                    strokeWidth={2.25}
                    aria-hidden="true"
                  />
                )}
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
