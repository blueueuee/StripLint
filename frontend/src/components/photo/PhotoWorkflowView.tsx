import { useEffect } from "react";
import { Loader2, Play, X } from "lucide-react";
import { cn, formatPct } from "@/lib/utils";
import { usePhotoWorkflow } from "@/components/photo/usePhotoWorkflow";
import { PhotoUploadStage } from "@/components/photo/PhotoUploadStage";
import { PhotoSessionHeader } from "@/components/photo/PhotoSessionHeader";
import { PhotoOverviewReport } from "@/components/photo/PhotoOverviewReport";
import { PhotoDetectRulerView } from "@/components/photo/PhotoDetectRulerView";
import { PhotoReviewOcrView } from "@/components/photo/PhotoReviewOcrView";
import { PhotoOptimizeCompareView } from "@/components/photo/PhotoOptimizeCompareView";
import { ErrorChecklist } from "@/components/photo/PhotoPrimitives";

export interface PhotoEvidenceBannerInfo {
  hasSession: boolean;
  levelLabel: string;
  tone: "emerald" | "crimson" | "muted" | "sky";
  model: string;
}

export function PhotoWorkflowView({
  onEvidenceChange,
  onSwitchToBenchmarks,
}: {
  onEvidenceChange?: (info: PhotoEvidenceBannerInfo) => void;
  onSwitchToBenchmarks: () => void;
}) {
  const wf = usePhotoWorkflow();

  useEffect(() => {
    onEvidenceChange?.(wf.evidenceSummary);
  }, [onEvidenceChange, wf.evidenceSummary]);

  const popSummary = wf.auditResult?.audit?.bundle?.population_summary;
  const auditPopulations = popSummary
    ? [
        { key: "all_connected", label: "All connected", pop: popSummary.all_connected },
        ...(popSummary.connected_stock
          ? [{ key: "connected_stock", label: "Connected stock", pop: popSummary.connected_stock }]
          : []),
        ...(popSummary.rectangular
          ? [{ key: "rectangular", label: "Rectangular", pop: popSummary.rectangular }]
          : []),
      ]
    : [];

  return (
    <div className="space-y-5">
      {wf.globalNotice && (
        <div
          role="status"
          aria-live="polite"
          className={cn(
            "fixed bottom-5 right-5 z-50 flex max-h-32 w-[calc(100vw-2.5rem)] max-w-sm items-start gap-2.5 overflow-y-auto rounded-xl border px-3.5 py-2.5 text-xs font-medium shadow-lg shadow-black/40 backdrop-blur-md",
            wf.globalNotice.tone === "emerald"
              ? "border-[#34D399]/35 bg-[#0F1014]/95 text-[#34D399]"
              : wf.globalNotice.tone === "crimson"
                ? "border-[#FF6369]/35 bg-[#0F1014]/95 text-[#FF6369]"
                : wf.globalNotice.tone === "sky"
                  ? "border-white/[0.16] bg-[#0F1014]/95 text-[#E4E6EB]"
                  : "border-white/[0.12] bg-[#0F1014]/95 text-[#C8CCD4]",
          )}
        >
          <span className="min-w-0 flex-1 break-words leading-relaxed">
            {wf.globalNotice.text}
          </span>
          <button
            type="button"
            onClick={() => wf.setGlobalNotice(null)}
            aria-label="Dismiss notification"
            className="-mr-1 -mt-0.5 shrink-0 rounded-lg p-1 text-[#8F939D] transition-colors duration-150 hover:bg-white/[0.08] hover:text-[#F5F6F7] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40"
          >
            <X className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />
          </button>
        </div>
      )}

      {!wf.session ? (
        <PhotoUploadStage
          syntheticDemos={wf.syntheticDemos}
          localDemos={wf.localDemos}
          geminiConfigured={wf.geminiConfigured}
          cloudExtractionEnabled={wf.cloudExtractionEnabled}
          geminiReady={wf.geminiReady}
          uploadPhase={wf.uploadPhase}
          busy={{
            creatingSession: wf.busy.creatingSession,
            loadingDemos: wf.busy.loadingDemos,
          }}
          onUploadAndStart={(opts) => void wf.uploadAndStartAudit(opts)}
          onLoadDemo={(id) => void wf.loadDemoSession(id)}
          onSwitchToBenchmarks={onSwitchToBenchmarks}
        />
      ) : (
        <>
          <PhotoSessionHeader
            session={wf.session}
            rulerSummary={wf.rulerSummary}
            viewMode={wf.viewMode}
            activeTab={wf.activeTab}
            hasAudit={Boolean(wf.auditResult)}
            hasOptimization={Boolean(wf.optEnvelope)}
            busy={{
              exporting: wf.busy.exporting,
              deletingSession: wf.busy.deletingSession,
            }}
            onChangeViewMode={wf.setViewMode}
            onSelectTab={wf.setActiveTab}
            onResetSession={wf.resetSession}
            onDeleteSession={() => void wf.deleteCurrentSession()}
            onExportReport={() => void wf.exportReport()}
          />

          {wf.viewMode === "overview" ? (
            <PhotoOverviewReport
              session={wf.session}
              foilCorners={wf.foilCorners}
              pockets={wf.pockets}
              isSyntheticSession={wf.isSyntheticSession}
              isPiiHold={wf.isPiiHold}
              geminiConfigured={wf.geminiConfigured}
              cloudExtractionEnabled={wf.cloudExtractionEnabled}
              geminiReady={wf.geminiReady}
              uploadPhase={wf.uploadPhase}
              instEdits={wf.instEdits}
              optControls={wf.optControls}
              optEnvelope={wf.optEnvelope}
              optError={wf.optError}
              fragmentComparison={wf.fragmentComparison}
              fragmentError={wf.fragmentError}
              auditResult={wf.auditResult}
              busy={{
                extracting: wf.busy.extracting,
                projecting: wf.busy.projecting,
                analyzing: wf.busy.analyzing,
                comparing: wf.busy.comparing,
              }}
              onRunExtract={(opts) => void wf.runExtraction(opts)}
              onApplyQuickGrid={(rows, cols) => void wf.applyQuickGrid(rows, cols)}
              onUpdateOptControls={wf.updateOptControls}
              onRunAutoAnalyze={() => void wf.runAutoAnalyze()}
              onCompareFragment={(eid) => void wf.compareFragment(eid)}
              onOpenInspectorTab={wf.openInspectorTab}
            />
          ) : (
            <>
              {wf.activeTab === "detect" && (
                <PhotoDetectRulerView
                  session={wf.session}
                  mediaVersion={wf.mediaVersion}
                  hasFront={wf.hasFront}
                  hasRuler={wf.hasRuler}
                  isSyntheticSession={wf.isSyntheticSession}
                  foilCorners={wf.foilCorners}
                  frontCorners={wf.frontCorners}
                  pockets={wf.pockets}
                  selectedTransform={wf.selectedTransform}
                  partitionMode={wf.partitionMode}
                  selectedPocketIdx={wf.selectedPocketIdx}
                  selectedInstanceId={wf.selectedInstanceId}
                  rulerSummary={wf.rulerSummary}
                  busy={{
                    projecting: wf.busy.projecting,
                    analyzingRuler: wf.busy.analyzingRuler,
                    uploadingMedia: wf.busy.uploadingMedia,
                  }}
                  onSelectPocketIdx={wf.setSelectedPocketIdx}
                  onSelectInstanceId={wf.setSelectedInstanceId}
                  onUpdateFoilCorners={wf.updateFoilCorners}
                  onUpdateFrontCorners={wf.updateFrontCorners}
                  onUpdateTransform={wf.updateTransform}
                  onUpdatePockets={wf.updatePockets}
                  onReproject={(adj) => void wf.runProjectGeometry(adj)}
                  onAnalyzeRuler={() => void wf.analyzeRuler()}
                  onApplyTwoPoint={(p1, p2, dist) =>
                    void wf.applyTwoPointCalibration(p1, p2, dist)
                  }
                  onApplyKnownDimensions={(w, h) => void wf.applyKnownDimensions(w, h)}
                  onUploadMedia={(kind, file) => void wf.uploadMediaFile(kind, file)}
                  onApplyQuickGrid={(rows, cols) => void wf.applyQuickGrid(rows, cols)}
                />
              )}

              {wf.activeTab === "review" && (
                <PhotoReviewOcrView
                  session={wf.session}
                  selectedInstanceId={wf.selectedInstanceId}
                  instEdits={wf.instEdits}
                  reviewFlags={wf.reviewFlags}
                  reviewerName={wf.reviewerName}
                  reviewSaveStatus={wf.reviewSaveStatus}
                  auditError={wf.auditError}
                  busy={{
                    savingReview: wf.busy.savingReview,
                    auditing: wf.busy.auditing,
                    exporting: wf.busy.exporting,
                  }}
                  onSelectInstanceId={wf.setSelectedInstanceId}
                  onUpdateInstanceEdit={wf.updateInstanceEdit}
                  onToggleReviewFlag={wf.toggleReviewFlag}
                  onChangeReviewerName={wf.setReviewerName}
                  onAcceptAssumptionsQuick={() => {
                    wf.updateOptControls({ assumptionsAccepted: true });
                    wf.setGlobalNotice({
                      tone: "sky",
                      text: "Hypothetical simulation assumptions accepted for provisional runs (does not confirm a formal photo audit).",
                    });
                  }}
                  onJumpTab={wf.setActiveTab}
                  onSaveReview={() => void wf.saveReview()}
                  onRunFormalAudit={() => void wf.runFormalAudit()}
                  onRunProvisionalAnalyze={() => void wf.runAutoAnalyze()}
                  onExportReport={() => void wf.exportReport()}
                />
              )}

              {wf.activeTab === "audit" && (
                <section className="space-y-5 rounded-2xl border border-white/[0.08] bg-[#0F1014] p-5">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <h2 className="font-sans text-base font-semibold tracking-[-0.025em] text-[#F5F6F7]">
                        Deterministic fragmentation audit
                      </h2>
                      <p className="mt-0.5 text-xs text-[#8F939D]">
                        Runs the deterministic engine only after explicit human confirmation in
                        Label Verification.
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => void wf.runFormalAudit()}
                      disabled={wf.busy.auditing}
                      className="inline-flex min-w-[168px] shrink-0 items-center justify-center gap-1.5 rounded-full bg-[#F5F6F7] px-4 py-2 text-xs font-medium text-[#070709] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:bg-white active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709] disabled:opacity-40"
                    >
                      {wf.busy.auditing ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Play className="h-3.5 w-3.5" />
                      )}
                      <span>{wf.busy.auditing ? "Running audit…" : "Run confirmed audit"}</span>
                    </button>
                  </div>

                  <ErrorChecklist
                    error={wf.auditError}
                    onJumpStage={(stage) => {
                      if (
                        stage === "detect" ||
                        stage === "review" ||
                        stage === "audit" ||
                        stage === "optimize"
                      ) {
                        wf.setActiveTab(stage);
                      }
                    }}
                  />

                  {auditPopulations.length > 0 && wf.auditResult ? (
                    <div className="space-y-4">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="inline-flex items-center rounded-full border border-[#34D399]/25 bg-[#34D399]/10 px-2.5 py-0.5 text-[11px] font-medium leading-4 text-[#34D399]">
                          {wf.auditResult.evidence_level === "photo_audit"
                            ? "Photo audit"
                            : wf.auditResult.evidence_level === "engineering_evaluation"
                              ? "Engineering evaluation"
                              : wf.auditResult.evidence_level === "design_simulation"
                                ? "Design simulation"
                                : wf.auditResult.evidence_level}
                        </span>
                        <span className="inline-flex items-center rounded-full border border-white/[0.1] bg-[#14151B] px-2.5 py-0.5 font-mono-tech text-[11px] leading-4 text-[#E4E6EB]">
                          Mode: {wf.auditResult.audit.bundle.execution_mode_used}
                        </span>
                        <span className="inline-flex items-center rounded-full border border-white/[0.08] bg-[#090A0D] px-2.5 py-0.5 font-mono-tech text-[11px] leading-4 text-[#8F939D]">
                          Bundle: {wf.auditResult.audit.bundle.bundle_id}
                        </span>
                      </div>

                      <div className="grid grid-cols-1 divide-y divide-white/[0.06] overflow-hidden rounded-2xl border border-white/[0.08] bg-[#090A0D] md:grid-cols-3 md:divide-x md:divide-y-0">
                        {auditPopulations.map(({ key, label, pop }) => (
                          <div key={key} className="space-y-3 p-4">
                            <div className="flex items-center justify-between gap-2">
                              <span className="text-xs font-semibold text-[#F5F6F7]">{label}</span>
                              <span className="font-mono-tech text-[11px] tabular-nums text-[#8F939D]">
                                n = {pop.total_events}
                              </span>
                            </div>
                            <div className="grid grid-cols-2 gap-3 text-xs">
                              <div>
                                <div className="text-[11px] text-[#8F939D]">Both sides</div>
                                <div className="font-mono-tech text-sm font-semibold tabular-nums text-[#F5F6F7]">
                                  {pop.joint_successes} / {pop.total_events}
                                </div>
                                <div className="font-mono-tech text-[11px] tabular-nums text-[#C8CCD4]">
                                  {formatPct(pop.joint_successes, pop.total_events)}
                                </div>
                              </div>
                              <div>
                                <div className="text-[11px] text-[#8F939D]">Cut piece</div>
                                <div className="font-mono-tech text-sm font-semibold tabular-nums text-[#F5F6F7]">
                                  {pop.outgoing_successes} / {pop.total_events}
                                </div>
                                <div className="font-mono-tech text-[11px] tabular-nums text-[#C8CCD4]">
                                  {formatPct(pop.outgoing_successes, pop.total_events)}
                                </div>
                              </div>
                              <div>
                                <div className="text-[11px] text-[#8F939D]">Pairs</div>
                                <div className="font-mono-tech text-xs tabular-nums text-[#C8CCD4]">
                                  {pop.pair_successes} / {pop.pair_total}
                                </div>
                              </div>
                              <div>
                                <div className="text-[11px] text-[#8F939D]">Singletons</div>
                                <div className="font-mono-tech text-xs tabular-nums text-[#C8CCD4]">
                                  {pop.singleton_successes} / {pop.singleton_total}
                                </div>
                              </div>
                            </div>
                          </div>
                        ))}
                      </div>

                      <p className="text-[11px] text-[#8F939D]">
                        Engineering audit decision support only. Not regulatory approval, clinical
                        advice, or pack release clearance.
                      </p>
                    </div>
                  ) : (
                    !wf.auditError && (
                      <div className="rounded-xl border border-white/[0.06] bg-[#090A0D] px-4 py-6 text-center text-xs text-[#8F939D]">
                        No confirmed audit run yet for this revision. Confirm geometry and label
                        items in Label Verification, then run the confirmed audit.
                      </div>
                    )
                  )}
                </section>
              )}

              {wf.activeTab === "optimize" && (
                <PhotoOptimizeCompareView
                  session={wf.session}
                  foilCorners={wf.foilCorners}
                  isSyntheticSession={wf.isSyntheticSession}
                  controls={wf.optControls}
                  optEnvelope={wf.optEnvelope}
                  optError={wf.optError}
                  selectedFrontierIdx={wf.selectedFrontierIdx}
                  fragmentComparison={wf.fragmentComparison}
                  fragmentError={wf.fragmentError}
                  busy={{
                    analyzing: wf.busy.analyzing,
                    optimizing: wf.busy.optimizing,
                    comparing: wf.busy.comparing,
                  }}
                  onUpdateControls={wf.updateOptControls}
                  onSelectFrontierIdx={wf.setSelectedFrontierIdx}
                  onRunAutoAnalyze={() => void wf.runAutoAnalyze()}
                  onRunFormalOptimize={() => void wf.runFormalOptimize()}
                  onCompareFragment={(eid) => void wf.compareFragment(eid)}
                  onJumpTab={wf.setActiveTab}
                />
              )}
            </>
          )}
        </>
      )}
    </div>
  );
}
