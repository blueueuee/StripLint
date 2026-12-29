import { useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowLeft, Loader2 } from "lucide-react";
import {
  DESIGN_ORDER,
  LEGAL_DISCLAIMER,
  STRIP_2X5_TOTALS,
  VERIFIED_DESIGNS,
} from "@/lib/benchmarks";
import { cn, formatPct } from "@/lib/utils";
import { BrandLogo } from "@/components/BrandLogo";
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
  STATE_PLAIN_LABELS,
} from "@/components/engine/engineHelpers";

type StripMode = "inspect" | "cut" | "heatmap";
type BottomTab = "compare" | "optimize" | "budget" | "replay" | "more";

const BOTTOM_TABS: readonly { id: BottomTab; label: string }[] = [
  { id: "compare", label: "Compare" },
  { id: "optimize", label: "Optimize" },
  { id: "budget", label: "Budget" },
  { id: "replay", label: "Replay" },
  { id: "more", label: "More" },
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
  const ctrl = useEngineController();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [bottomTab, setBottomTab] = useState<BottomTab>("compare");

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

  const safeCutsNum = allConn?.joint_successes ?? VERIFIED_DESIGNS[ctrl.activePreset].connectedJoint;
  const safeCutsDen = allConn?.total_events ?? STRIP_2X5_TOTALS.allConnectedEvents;
  const cutPieceNum =
    allConn?.outgoing_successes ?? VERIFIED_DESIGNS[ctrl.activePreset].connectedOutgoing;
  const worstPile =
    ctrl.replayResult?.peak_incomplete_stock_units ??
    STRIP_2X5_TOTALS.replayBaselinePeakIncompleteUnits;
  const safeRatio = safeCutsDen > 0 ? safeCutsNum / safeCutsDen : 0;

  return (
    <div className="min-h-screen bg-[#090A0D] text-[#F5F6F7]">
      {/* Whisper-quiet single header */}
      <header className="sticky top-0 z-30 border-b border-[#1E222B] bg-[#090A0D]">
        <div className="mx-auto flex h-14 max-w-5xl items-center justify-between gap-4 px-6">
          <div className="flex items-center gap-4">
            <Link
              to="/"
              aria-label="Back to story"
              className="text-[#788190] transition-colors hover:text-[#F5F6F7]"
            >
              <ArrowLeft className="h-4 w-4" strokeWidth={1.5} />
            </Link>
            <BrandLogo size="sm" />
          </div>

          <nav aria-label="Strip layouts" className="flex h-full items-center gap-5">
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
                  className={cn(
                    "flex h-full items-center border-b-2 font-mono-tech text-xs transition-colors",
                    active
                      ? "border-[#D4B475] font-medium text-[#F5E6C4]"
                      : "border-transparent text-[#788190] hover:text-[#F5F6F7]",
                  )}
                >
                  {code}
                </button>
              );
            })}
          </nav>

          <div className="flex items-center gap-5 text-xs">
            <input
              ref={fileInputRef}
              type="file"
              accept="image/jpeg,image/png"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) {
                  void ctrl.handleImageUpload(file);
                  e.target.value = "";
                }
              }}
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={ctrl.extractLoading}
              className="inline-flex items-center gap-1.5 text-[#A5AEBC] transition-colors hover:text-[#F5F6F7] disabled:opacity-45"
            >
              {ctrl.extractLoading && <Loader2 className="h-4 w-4 animate-spin" strokeWidth={1.5} />}
              <span>Upload</span>
            </button>

            <button
              type="button"
              onClick={ctrl.handleExportBundle}
              className="text-[#A5AEBC] transition-colors hover:text-[#F5F6F7]"
            >
              Export
            </button>

            <span className="hidden items-center gap-1.5 text-[#788190] sm:inline-flex">
              <span
                className={cn(
                  "h-1.5 w-1.5 rounded-full",
                  ctrl.apiOnline ? "bg-[#D4B475]" : "bg-[#788190]",
                )}
              />
              <span>{ctrl.apiOnline ? "Live" : "Sample"}</span>
            </span>
          </div>
        </div>
      </header>

      {/* Slim single-line stale notice */}
      {ctrl.downstreamStale && (
        <div className="border-b border-[#1E222B] bg-[#101217]">
          <div className="mx-auto flex max-w-5xl items-center justify-between gap-4 px-6 py-2.5 text-xs">
            <span className="text-[#A5AEBC]">Strip changed. Recalculate to refresh results.</span>
            <button
              type="button"
              onClick={() => void ctrl.runLiveAudit()}
              disabled={ctrl.auditLoading}
              className="inline-flex items-center gap-1.5 font-medium text-[#D4B475] transition-colors hover:text-[#F5E6C4] disabled:opacity-45"
            >
              {ctrl.auditLoading && <Loader2 className="h-4 w-4 animate-spin" strokeWidth={1.5} />}
              <span>Recalculate</span>
            </button>
          </div>
        </div>
      )}

      <main className="mx-auto max-w-5xl space-y-10 px-6 py-10">
        {ctrl.uploadNotice && (
          <p className="text-xs text-[#A5AEBC]">{ctrl.uploadNotice}</p>
        )}

        {/* Hero centerpiece: the blister strip */}
        <section className="space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-6 text-sm">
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
                      "border-b-2 pb-1 transition-colors",
                      active
                        ? "border-[#D4B475] font-medium text-[#F5F6F7]"
                        : "border-transparent text-[#788190] hover:text-[#A5AEBC]",
                    )}
                  >
                    {m.label}
                  </button>
                );
              })}
            </div>

            <div className="flex flex-wrap items-center gap-4 text-xs">
              {stripMode === "cut" && (
                <>
                  {ctrl.geometry.cells.some((c) => c.cell_id === "C") &&
                    ctrl.geometry.cells.some((c) => c.cell_id === "H") && (
                      <button
                        type="button"
                        onClick={() => ctrl.setCustomSplitCells(["C", "H"])}
                        className="text-[#D4B475] transition-colors hover:text-[#F5E6C4]"
                      >
                        Try CH cut
                      </button>
                    )}
                  <button
                    type="button"
                    onClick={() => ctrl.setCustomSplitCells([])}
                    className="text-[#788190] transition-colors hover:text-[#F5F6F7]"
                  >
                    Clear
                  </button>
                </>
              )}

              {ctrl.sourceImageUrl && (
                <div className="flex items-center gap-3 text-[#788190]">
                  <button
                    type="button"
                    onClick={() => ctrl.setShowSourceImage((v) => !v)}
                    className="text-[#A5AEBC] transition-colors hover:text-[#F5F6F7]"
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
                        className="w-24 accent-[#D4B475]"
                      />
                      <span className="font-mono-tech tabular-nums">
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
                  i.cell_hint === cid || resolveInstanceCells(i, ctrl.geometry.cells).includes(cid),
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
        </section>

        {/* Airy horizontal 3-stat band separated by 1px vertical hairlines */}
        <section className="space-y-3">
          <div className="grid grid-cols-1 divide-y divide-[#1E222B] sm:grid-cols-3 sm:divide-x sm:divide-y-0">
            <div className="py-3 sm:py-0 sm:pr-8">
              <div className="flex items-baseline gap-2.5">
                <span
                  className={cn(
                    "font-mono-tech text-2xl font-medium tabular-nums",
                    safeRatio >= 0.35 ? "text-[#D4B475]" : "text-[#F5F6F7]",
                  )}
                >
                  {safeCutsNum} / {safeCutsDen}
                </span>
                <span className="font-mono-tech text-sm tabular-nums text-[#A5AEBC]">
                  ({formatPct(safeCutsNum, safeCutsDen)})
                </span>
              </div>
              <div className="mt-1 text-xs text-[#788190]">Both sides labeled</div>
            </div>

            <div className="py-3 sm:px-8 sm:py-0">
              <div className="flex items-baseline gap-2.5">
                <span className="font-mono-tech text-2xl font-medium tabular-nums text-[#F5F6F7]">
                  {cutPieceNum} / {safeCutsDen}
                </span>
                <span className="font-mono-tech text-sm tabular-nums text-[#A5AEBC]">
                  ({formatPct(cutPieceNum, safeCutsDen)})
                </span>
              </div>
              <div className="mt-1 text-xs text-[#788190]">Cut piece labeled</div>
            </div>

            <div className="py-3 sm:py-0 sm:pl-8">
              <div
                className={cn(
                  "font-mono-tech text-2xl font-medium tabular-nums",
                  worstPile > 0 ? "text-[#F28B8D]" : "text-[#F5F6F7]",
                )}
              >
                {worstPile} {worstPile === 1 ? "pill" : "pills"}
              </div>
              <div className="mt-1 text-xs text-[#788190]">Worst unlabeled pile</div>
            </div>
          </div>

          <div className="flex flex-wrap gap-x-6 gap-y-1 font-mono-tech text-xs tabular-nums text-[#788190]">
            <span>
              Single-piece leftover:{" "}
              {connStock ? `${connStock.joint_successes} / ${connStock.total_events}` : "48 / 90"}
            </span>
            <span>
              Straight cuts:{" "}
              {rectPop ? `${rectPop.joint_successes} / ${rectPop.total_events}` : "19 / 44"}
            </span>
            {(allConn?.unknown_field_rate ?? 0) > 0 && (
              <span className="text-[#A5AEBC]">
                Unreadable: {((allConn?.unknown_field_rate ?? 0) * 100).toFixed(0)}%
              </span>
            )}
          </div>
        </section>

        {/* Flat contextual focus strip */}
        <section className="border-t border-b border-[#1E222B] py-5">
          {stripMode === "cut" ? (
            <div className="space-y-1.5 text-sm">
              {!customCutEval || !customCutEval.valid ? (
                <p className="text-[#788190]">
                  {customCutEval?.rejectionReason ??
                    "Click connected pockets on the strip above, or select Try CH cut"}
                </p>
              ) : (
                <>
                  <p className="text-[#F5F6F7]">
                    {customCutEval.outgoing &&
                      describeComponentOutcome(customCutEval.outgoing, "Cut piece")}{" "}
                    {customCutEval.stockComponents
                      .map((sc) => describeComponentOutcome(sc, "Leftover"))
                      .join(" ")}
                  </p>
                  <p className="text-xs text-[#788190]">
                    {customCutEval.jointPasses
                      ? "All pieces keep the 4 required labels"
                      : `${customCutEval.incompleteStockUnits} unlabeled ${
                          customCutEval.incompleteStockUnits === 1 ? "pill" : "pills"
                        } left behind`}
                  </p>
                </>
              )}
            </div>
          ) : (
            <div className="space-y-4">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <span className="text-sm font-medium text-[#F5F6F7]">
                  Pocket {sanitizeTranscribedText(ctrl.selectedCellId ?? "None")}
                </span>
                <div className="flex items-center gap-4 font-mono-tech text-xs text-[#788190]">
                  <span>j/k pocket, Enter confirm, u undo</span>
                  {ctrl.historyCursor > 0 && (
                    <button
                      type="button"
                      onClick={ctrl.handleUndoRevision}
                      className="text-[#D4B475] transition-colors hover:text-[#F5E6C4]"
                    >
                      Undo
                    </button>
                  )}
                </div>
              </div>

              {ctrl.selectedPocketInstances.length === 0 ? (
                <div className="flex flex-wrap items-center gap-3 text-sm text-[#788190]">
                  <span>No labels printed on Pocket {sanitizeTranscribedText(ctrl.selectedCellId)}</span>
                  {ctrl.labeledCellIds.map((cid) => (
                    <button
                      key={cid}
                      type="button"
                      onClick={() => {
                        ctrl.setSelectedCellId(cid);
                        const first = ctrl.instances.find((i) => i.cell_hint === cid);
                        if (first) ctrl.setSelectedInstanceId(first.instance_id);
                      }}
                      className="font-mono-tech text-xs text-[#D4B475] underline decoration-[#7A6132] underline-offset-4 transition-colors hover:text-[#F5E6C4]"
                    >
                      Pocket {cid}
                    </button>
                  ))}
                </div>
              ) : (
                <div className="grid grid-cols-2 gap-6 md:grid-cols-4">
                  {REQUIRED_FIELDS.map((field) => {
                    const inst = ctrl.selectedPocketInstances.find((i) => i.type === field);
                    const state = inst ? classifyInstanceState(inst) : "MISSING";
                    const stateColor =
                      state === "PRESERVED"
                        ? "text-[#D4B475]"
                        : state === "MISSING"
                          ? "text-[#F28B8D]"
                          : "text-[#8F98A6]";

                    return (
                      <div key={field} className="space-y-1">
                        <div className="text-xs text-[#788190]">{FIELD_PLAIN_LABELS[field]}</div>
                        <div className="truncate text-sm text-[#F5F6F7]">
                          {inst ? sanitizeTranscribedText(inst.raw, "Empty") : "Not printed"}
                        </div>
                        <div className="flex items-center gap-3 pt-0.5 text-xs">
                          <span className={cn("font-medium", stateColor)}>
                            {STATE_PLAIN_LABELS[state]}
                          </span>
                          {inst &&
                            (state === "PRESERVED" ? (
                              <button
                                type="button"
                                onClick={() => ctrl.handleMarkUnreadable(inst)}
                                className="text-[#788190] transition-colors hover:text-[#F5F6F7]"
                              >
                                Flag unreadable
                              </button>
                            ) : (
                              <button
                                type="button"
                                onClick={() => ctrl.handleConfirmInstance(inst)}
                                className="text-[#D4B475] transition-colors hover:text-[#F5E6C4]"
                              >
                                Confirm
                              </button>
                            ))}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}
        </section>

        {/* Quiet below-the-fold text tabs */}
        <section>
          <div
            role="tablist"
            aria-label="Analysis views"
            className="flex flex-wrap gap-8 border-b border-[#1E222B]"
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
                    "-mb-px border-b-2 pb-3 text-sm transition-colors",
                    active
                      ? "border-[#D4B475] font-medium text-[#F5F6F7]"
                      : "border-transparent text-[#788190] hover:text-[#A5AEBC]",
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
                  window.scrollTo({ top: 0, behavior: "smooth" });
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
      </main>

      <footer className="mt-16 border-t border-[#1E222B]">
        <div className="mx-auto max-w-5xl px-6 py-6 text-xs text-[#788190]">
          {LEGAL_DISCLAIMER}
        </div>
      </footer>
    </div>
  );
}
