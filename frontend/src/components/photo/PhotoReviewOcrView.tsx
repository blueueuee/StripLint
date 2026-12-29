import { useEffect, useState } from "react";
import { ChevronDown, ChevronUp, Download, Loader2, Play, Save } from "lucide-react";
import { cn } from "@/lib/utils";
import {
  OCR_PREVIEW_VARIANTS,
  photoOcrPreviewUrl,
  type OcrEvidenceItem,
  type PhotoInstanceDto,
  type PhotoSessionState,
  type SmartReviewItem,
} from "@/lib/photoApi";
import type { InstanceEdit, ReviewFlags } from "@/components/photo/usePhotoWorkflow";
import {
  ErrorChecklist,
  FieldStateBadge,
  StatusBadge,
  type FriendlyErrorValue,
} from "@/components/photo/PhotoPrimitives";
import { sanitizeTranscribedText } from "../engine/engineHelpers";

interface PhotoReviewOcrViewProps {
  session: PhotoSessionState;
  selectedInstanceId: string | null;
  instEdits: Record<string, InstanceEdit>;
  reviewFlags: ReviewFlags;
  reviewerName: string;
  reviewSaveStatus: string | null;
  auditError: FriendlyErrorValue | null;
  busy: {
    savingReview: boolean;
    auditing: boolean;
    exporting: boolean;
  };
  onSelectInstanceId: (id: string) => void;
  onUpdateInstanceEdit: (
    instanceId: string,
    edit: InstanceEdit,
    opts?: { clearReview?: boolean },
  ) => void;
  onToggleReviewFlag: (key: keyof ReviewFlags, checked: boolean) => void;
  onChangeReviewerName: (name: string) => void;
  onAcceptAssumptionsQuick: () => void;
  onJumpTab: (tab: "detect" | "review" | "audit" | "optimize") => void;
  onSaveReview: () => void;
  onRunFormalAudit: () => void;
  onRunProvisionalAnalyze: () => void;
  onExportReport: () => void;
}

const FOCUS_RING =
  "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709]";

const SECONDARY_BTN =
  `rounded-lg border border-white/[0.08] bg-[#14151B] text-[#D1D5DB] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:border-white/[0.16] hover:bg-[#191B22] hover:text-[#F5F6F7] active:scale-[0.98] disabled:opacity-45 ${FOCUS_RING}`;

const PRIMARY_BTN =
  `rounded-lg bg-[#F5F6F7] font-medium text-[#070709] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:bg-white active:scale-[0.98] disabled:opacity-45 ${FOCUS_RING}`;

const INPUT_CLS =
  `rounded-lg border border-white/[0.08] bg-[#14151B] text-[#F5F6F7] placeholder:text-[#8F939D] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:border-white/[0.14] focus:border-white/30 ${FOCUS_RING}`;

function formatReviewItem(item: SmartReviewItem): string {
  const fieldLabel = item.field_type
    ? item.field_type === "NAME"
      ? "Drug name"
      : item.field_type === "STRENGTH"
        ? "Strength"
        : item.field_type === "BATCH"
          ? "Batch"
          : item.field_type === "EXPIRY"
            ? "Expiry"
            : item.field_type
    : "";
  if (fieldLabel && item.representative_value) {
    return `${fieldLabel}: "${item.representative_value}" (${item.visible_occurrences ?? 1}×)`;
  }
  if (fieldLabel && item.display_candidate) {
    return `${fieldLabel}: ${item.display_candidate} (${item.reason ?? "needs review"})`;
  }
  if (item.pocket_id) {
    return `${item.pocket_id}: confidence ${Math.round(Number(item.confidence ?? 0) * 100)}%, ${item.reason ?? "check outline"}`;
  }
  if (item.examples && item.examples.length > 0) {
    return `${item.examples.join(" / ")} (${item.count ?? 1}×, ${item.script ?? "mixed"})`;
  }
  if (item.status && item.reason) {
    return item.reason;
  }
  if (item.strip_width_mm && item.strip_height_mm) {
    return `${Number(item.strip_width_mm).toFixed(1)} × ${Number(item.strip_height_mm).toFixed(1)} mm`;
  }
  return item.reason ?? item.kind?.replace(/_/g, " ") ?? "Review item";
}

function deriveThreeState(
  ev: OcrEvidenceItem,
  edit: InstanceEdit | undefined,
  inst?: PhotoInstanceDto | null,
): "PRESERVED" | "MISSING" | "UNKNOWN" {
  const obs = (
    edit?.observation_state ??
    inst?.observation_state ??
    (ev.raw === null ? "unreadable" : ev.is_incomplete_fragment ? "partial" : "visible")
  ).toLowerCase();
  const rev = (edit?.review_state ?? inst?.review_state ?? "unreviewed").toLowerCase();
  const effectiveRaw = edit?.raw !== undefined ? edit.raw : ev.raw;
  if (obs === "absent" || rev === "rejected") return "MISSING";

  const explicitlyEditedComplete =
    rev === "edited" &&
    edit?.raw !== undefined &&
    Boolean(edit.raw && edit.raw.trim().length > 0);
  const isFragmentUnresolved = Boolean(ev.is_incomplete_fragment) && !explicitlyEditedComplete;
  const isReviewedPreserved = rev === "confirmed" || rev === "edited";

  if (
    isReviewedPreserved &&
    obs === "visible" &&
    Boolean(effectiveRaw && effectiveRaw.trim().length > 0) &&
    !ev.display_is_placeholder &&
    !isFragmentUnresolved
  ) {
    return "PRESERVED";
  }
  return "UNKNOWN";
}

function deriveSnapshotInstanceState(
  inst: PhotoInstanceDto,
): "PRESERVED" | "MISSING" | "UNKNOWN" {
  const obs = String(inst.observation_state ?? "").toLowerCase();
  const rev = String(inst.review_state ?? "").toLowerCase();
  const hasRaw = Boolean(inst.raw && inst.raw.trim().length > 0);
  if (obs === "absent" || rev === "rejected") return "MISSING";
  if (obs === "visible" && (rev === "confirmed" || rev === "edited") && hasRaw) {
    return "PRESERVED";
  }
  return "UNKNOWN";
}

export function PhotoReviewOcrView({
  session,
  selectedInstanceId,
  instEdits,
  reviewFlags,
  reviewerName,
  reviewSaveStatus,
  auditError,
  busy,
  onSelectInstanceId,
  onUpdateInstanceEdit,
  onToggleReviewFlag,
  onChangeReviewerName,
  onAcceptAssumptionsQuick,
  onJumpTab,
  onSaveReview,
  onRunFormalAudit,
  onRunProvisionalAnalyze,
  onExportReport,
}: PhotoReviewOcrViewProps) {
  const ocrEvidence = session.ocr_evidence ?? [];
  const isSyntheticSession = session.source_kind === "synthetic";
  const snapshotInstances = session.snapshot?.instances ?? [];
  const useSyntheticFallback =
    isSyntheticSession && ocrEvidence.length === 0 && snapshotInstances.length > 0;
  const hasBatchOccurrence = ocrEvidence.some((e) => e.field_type === "BATCH");
  const selectedEv =
    ocrEvidence.find((e) => e.instance_id === selectedInstanceId) ?? ocrEvidence[0] ?? null;
  const selectedInst =
    session.extraction?.instances?.find((i) => i.instance_id === selectedEv?.instance_id) ?? null;

  const [edRaw, setEdRaw] = useState("");
  const [edObs, setEdObs] = useState("visible");
  const [edRev, setEdRev] = useState("unreviewed");
  const [edRef, setEdRef] = useState("");
  const [edValidationMsg, setEdValidationMsg] = useState<string | null>(null);
  const [showAllFilters, setShowAllFilters] = useState(false);
  const [showAdvancedFields, setShowAdvancedFields] = useState(false);

  useEffect(() => {
    if (!selectedEv) return;
    const edit = instEdits[selectedEv.instance_id];
    setEdRaw(
      edit?.raw !== undefined ? (edit.raw ?? "") : (selectedInst?.raw ?? selectedEv.raw ?? ""),
    );
    setEdObs(edit?.observation_state ?? selectedInst?.observation_state ?? "unreadable");
    setEdRev(edit?.review_state ?? selectedInst?.review_state ?? "unreviewed");
    setEdRef(edit?.approved_value_ref ?? selectedInst?.approved_value_ref ?? "");
    setEdValidationMsg(null);
    // Reset inline draft only when switching selected occurrence or session
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedEv?.instance_id, session.session_id]);

  const smartReview = session.smart_review;
  const reqCount =
    smartReview?.required_actions_count ?? smartReview?.required_human_actions_count ?? 0;

  const handleApplyEdit = () => {
    if (!selectedEv) return;
    const trimmedRaw = edRaw.trim();
    if (edObs === "visible" && edRev === "confirmed" && !trimmedRaw) {
      setEdValidationMsg(
        "Cannot confirm as visible with empty text. Enter verified text or mark unreadable/absent.",
      );
      return;
    }
    setEdValidationMsg(null);
    onUpdateInstanceEdit(
      selectedEv.instance_id,
      {
        raw: edObs === "unreadable" || edObs === "absent" ? null : trimmedRaw || null,
        observation_state: edObs,
        review_state: edRev,
        approved_value_ref: edRef.trim() || null,
        confirmed: false,
      },
      { clearReview: true },
    );
  };

  const handleConfirmCleanBatch = () => {
    for (const ev of ocrEvidence) {
      const edit = instEdits[ev.instance_id];
      const inst = session.extraction?.instances?.find(
        (i) => i.instance_id === ev.instance_id,
      );
      const effectiveRev = (
        edit?.review_state ??
        inst?.review_state ??
        "unreviewed"
      ).toLowerCase();
      if (effectiveRev === "blocked_conflict") continue;
      const effectiveRaw = edit?.raw !== undefined ? edit.raw : (inst?.raw ?? ev.raw);
      const effectiveObs = (
        edit?.observation_state ??
        inst?.observation_state ??
        (ev.raw === null ? "unreadable" : ev.is_incomplete_fragment ? "partial" : "visible")
      ).toLowerCase();
      const hasCleanRaw = Boolean(effectiveRaw && effectiveRaw.trim().length > 0);
      if (
        hasCleanRaw &&
        effectiveObs === "visible" &&
        !ev.display_is_placeholder &&
        !ev.is_incomplete_fragment
      ) {
        onUpdateInstanceEdit(ev.instance_id, {
          confirmed: true,
          observation_state: "visible",
          review_state: "confirmed",
        });
      }
    }
  };

  const ooq = session.out_of_quad_instances ?? [];
  const regErrors = session.registration_validation?.errors ?? [];
  const topoErrors = session.topology_validation?.errors ?? [];
  const blockers = [
    ...regErrors,
    ...topoErrors,
    ...ooq.map(
      (x) =>
        `Instance ${x.instance_id} (${x.type}) extends outside foil quad. Adjust boundary before formal audit.`,
    ),
  ];

  return (
    <div className="space-y-6">
      {/* Smart review summary */}
      <section className="space-y-4 rounded-2xl border border-white/[0.08] bg-[#0F1014] p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5">
            <h2 className="text-sm font-medium text-[#F5F6F7]">
              Smart review summary
            </h2>
            {smartReview && (
              <StatusBadge tone={reqCount > 0 ? "amber" : "emerald"}>
                {reqCount} action group{reqCount === 1 ? "" : "s"} to check
              </StatusBadge>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <button
              type="button"
              onClick={handleConfirmCleanBatch}
              disabled={ocrEvidence.length === 0}
              className={cn(PRIMARY_BTN, "px-3 py-1.5")}
            >
              Approve all clear labels
            </button>
            <button
              type="button"
              onClick={() => onJumpTab("detect")}
              className={cn(SECONDARY_BTN, "px-3 py-1.5")}
            >
              Check strip shape
            </button>
          </div>
        </div>

        {smartReview?.groups && smartReview.groups.length > 0 ? (
          <div className="divide-y divide-white/[0.06] border-t border-white/[0.06]">
            {smartReview.groups.map((grp, idx) => {
              const sev = grp.severity ?? "warning";
              const tone =
                sev === "info" ? "emerald" : sev === "action_required" ? "crimson" : "amber";
              const items = grp.items ?? [];
              return (
                <div
                  key={`${idx}-${grp.title}`}
                  className="flex flex-col gap-1.5 py-3 first:pt-3 last:pb-0 sm:flex-row sm:items-start sm:justify-between sm:gap-4"
                >
                  <div className="min-w-0 flex-1 space-y-1.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-xs font-medium text-[#F5F6F7]">{grp.title}</span>
                      <StatusBadge tone={tone}>{items.length}</StatusBadge>
                    </div>
                    <ul className="space-y-1 text-[11px] leading-relaxed text-[#D1D5DB]">
                      {items.length > 0 ? (
                        items.slice(0, 5).map((item, i2) => (
                          <li key={i2} className="flex items-start gap-2">
                            <span className="mt-0.5 shrink-0 text-[#8F939D]" aria-hidden="true">•</span>
                            <span className="min-w-0 flex-1 break-words tabular-nums">
                              {formatReviewItem(item)}
                            </span>
                          </li>
                        ))
                      ) : (
                        <li className="text-[#9BA1AE]">None</li>
                      )}
                    </ul>
                  </div>
                  {grp.recommended_action && (
                    <p className="shrink-0 text-[11px] text-[#9BA1AE] sm:max-w-[220px] sm:text-right">
                      {grp.recommended_action}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        ) : (
          <p className="text-xs text-[#9BA1AE]">
            Run Gemini OCR or analyze to populate grouped uncertainties. Top-level confirmation
            starts unchecked by default.
          </p>
        )}
      </section>

      {/* Main split: Occurrences table + Editor | OpenCV label crop preview */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="space-y-4 rounded-2xl border border-white/[0.08] bg-[#0F1014] p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-medium text-[#F5F6F7]">
              Extracted occurrences &amp; partial OCR evidence
            </h2>
            {hasBatchOccurrence && (
              <button
                type="button"
                onClick={() => {
                  const batchEv = ocrEvidence.find((e) => e.field_type === "BATCH");
                  if (batchEv) onSelectInstanceId(batchEv.instance_id);
                }}
                className={cn(
                  "rounded-md text-xs font-medium text-[#C8CCD4] underline decoration-white/25 underline-offset-4 transition-colors hover:text-[#F5F6F7]",
                  FOCUS_RING,
                )}
              >
                Review batch label
              </button>
            )}
          </div>

          <div className="max-h-[300px] overflow-x-auto overflow-y-auto rounded-xl border border-white/[0.06] bg-[#090A0D]">
            <table className="w-full min-w-[520px] table-fixed border-collapse text-left text-xs">
              <thead className="sticky top-0 z-10 bg-[#090A0D] text-[11px] font-medium text-[#9BA1AE]">
                <tr>
                  <th className="w-10 border-b border-white/[0.08] px-2 py-2">OK</th>
                  <th className="w-24 border-b border-white/[0.08] px-2 py-2">Field</th>
                  <th className="min-w-0 border-b border-white/[0.08] px-2 py-2">Detected text</th>
                  <th className="w-32 border-b border-white/[0.08] px-2 py-2 text-right">State</th>
                </tr>
              </thead>
              <tbody>
                {ocrEvidence.length === 0 ? (
                  useSyntheticFallback ? (
                    snapshotInstances.map((inst) => {
                      const outcome = deriveSnapshotInstanceState(inst);
                      const displayValue = sanitizeTranscribedText(inst.raw, "Empty");
                      return (
                        <tr
                          key={inst.instance_id}
                          className="border-b border-white/[0.06] last:border-b-0"
                        >
                          <td className="w-10 px-2 py-2 text-center font-mono-tech text-[10px] text-[#9BA1AE]">
                            RO
                          </td>
                          <td className="w-24 px-2 py-2">
                            <StatusBadge tone="sky">{inst.type}</StatusBadge>
                          </td>
                          <td
                            className="min-w-0 truncate px-2 py-2 font-mono-tech tabular-nums text-[#F5F6F7]"
                            title={displayValue}
                          >
                            {displayValue}
                            {inst.cell_hint ? (
                              <span className="ml-2 text-[10px] text-[#9BA1AE]">
                                ({inst.cell_hint})
                              </span>
                            ) : null}
                          </td>
                          <td className="w-32 px-2 py-2 text-right">
                            <FieldStateBadge state={outcome} />
                          </td>
                        </tr>
                      );
                    })
                  ) : (
                    <tr>
                      <td colSpan={4} className="px-3 py-6 text-center text-[#9BA1AE]">
                        No OCR occurrences available. Run Gemini OCR to inspect text evidence.
                      </td>
                    </tr>
                  )
                ) : (
                  ocrEvidence.map((ev) => {
                    const edit = instEdits[ev.instance_id];
                    const rowInst =
                      session.extraction?.instances?.find(
                        (i) => i.instance_id === ev.instance_id,
                      ) ?? null;
                    const isSel = selectedEv?.instance_id === ev.instance_id;
                    const outcome = deriveThreeState(ev, edit, rowInst);
                    const displayValue = sanitizeTranscribedText(
                      edit?.raw !== undefined
                        ? edit.raw
                        : (ev.display_candidate ?? ev.raw),
                      "—",
                    );
                    const placeholderText = sanitizeTranscribedText(
                      ev.display_candidate,
                      "partial",
                    );
                    return (
                      <tr
                        key={ev.instance_id}
                        tabIndex={0}
                        onClick={() => onSelectInstanceId(ev.instance_id)}
                        onKeyDown={(e) => {
                          if (
                            e.target === e.currentTarget &&
                            (e.key === "Enter" || e.key === " ")
                          ) {
                            e.preventDefault();
                            onSelectInstanceId(ev.instance_id);
                          }
                        }}
                        className={cn(
                          "cursor-pointer border-b border-white/[0.06] transition-[background-color,color,border-color] duration-150 last:border-b-0 focus-visible:ring-inset",
                          FOCUS_RING,
                          isSel ? "bg-white/[0.08]" : "hover:bg-white/[0.04]",
                        )}
                      >
                        <td
                          className="w-10 px-2 py-2"
                          onClick={(e) => e.stopPropagation()}
                        >
                          <input
                            type="checkbox"
                            checked={Boolean(edit?.confirmed)}
                            onChange={(e) => {
                              const checked = e.target.checked;
                              const inst = session.extraction?.instances?.find(
                                (i) => i.instance_id === ev.instance_id,
                              );
                              const effectiveRaw =
                                edit?.raw !== undefined ? edit.raw : (inst?.raw ?? ev.raw);
                              const effectiveObs = (
                                edit?.observation_state ??
                                inst?.observation_state ??
                                (ev.raw === null
                                  ? "unreadable"
                                  : ev.is_incomplete_fragment
                                    ? "partial"
                                    : "visible")
                              ).toLowerCase();
                              const currentRev = (
                                edit?.review_state ??
                                inst?.review_state ??
                                "unreviewed"
                              ).toLowerCase();
                              const canConfirmVisible =
                                currentRev !== "blocked_conflict" &&
                                effectiveObs === "visible" &&
                                Boolean(effectiveRaw && effectiveRaw.trim().length > 0);

                              if (checked) {
                                onUpdateInstanceEdit(ev.instance_id, {
                                  confirmed: true,
                                  ...(canConfirmVisible ? { review_state: "confirmed" } : {}),
                                });
                              } else {
                                onUpdateInstanceEdit(ev.instance_id, {
                                  confirmed: false,
                                  ...(currentRev === "confirmed"
                                    ? { review_state: "unreviewed" }
                                    : {}),
                                });
                              }
                            }}
                            aria-label={`Confirm ${ev.instance_id}`}
                            className={cn("accent-[#F5F6F7]", FOCUS_RING)}
                          />
                        </td>
                        <td className="w-24 px-2 py-2">
                          <StatusBadge tone="sky">{ev.field_type}</StatusBadge>
                        </td>
                        <td className="min-w-0 truncate px-2 py-2 font-mono-tech tabular-nums">
                          {ev.display_is_placeholder ? (
                            <span
                              className="inline-flex max-w-full min-w-0 items-center truncate"
                              title={placeholderText}
                            >
                              <StatusBadge tone="amber" className="max-w-full truncate">
                                ? {placeholderText}
                              </StatusBadge>
                            </span>
                          ) : (
                            <span
                              className="block truncate text-[#F5F6F7]"
                              title={displayValue}
                            >
                              {displayValue}
                            </span>
                          )}
                        </td>
                        <td className="w-32 px-2 py-2 text-right">
                          <FieldStateBadge state={outcome} />
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>

          {/* Inline occurrence editor */}
          {selectedEv && (
            <div className="space-y-3 rounded-xl border border-white/[0.06] bg-[#090A0D] p-4 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono-tech font-medium text-[#F5F6F7]">
                  {selectedEv.instance_id}
                </span>
                <StatusBadge tone="sky">{selectedEv.field_type}</StatusBadge>
                {selectedEv.display_is_placeholder && (
                  <StatusBadge tone="amber">Partial OCR placeholder</StatusBadge>
                )}
                {selectedEv.is_incomplete_fragment && (
                  <StatusBadge tone="crimson">Incomplete fragment stub</StatusBadge>
                )}
              </div>

              <div className="text-[11px] text-[#9BA1AE]">
                Prefix:{" "}
                <span className="font-mono-tech text-[#D1D5DB]">
                  {selectedEv.visible_prefix ?? "—"}
                </span>{" "}
                · Suffix:{" "}
                <span className="font-mono-tech text-[#D1D5DB]">
                  {selectedEv.visible_suffix ?? "—"}
                </span>{" "}
                · Reason:{" "}
                <span className="text-[#D1D5DB]">{selectedEv.uncertainty_reason ?? "—"}</span>
              </div>

              <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                <label className="space-y-1">
                  <span className="block text-[11px] text-[#9BA1AE]">Verified label text</span>
                  <input
                    type="text"
                    value={edRaw}
                    onChange={(e) => setEdRaw(e.target.value)}
                    placeholder="Empty if can't read"
                    className={cn(INPUT_CLS, "w-full px-2.5 py-1.5 font-mono-tech")}
                  />
                </label>

                <label className="space-y-1">
                  <span className="block text-[11px] text-[#9BA1AE]">Label condition</span>
                  <select
                    value={edObs}
                    onChange={(e) => setEdObs(e.target.value)}
                    className={cn(INPUT_CLS, "w-full px-2.5 py-1.5")}
                  >
                    <option value="visible">Readable</option>
                    <option value="partial">Partially cut off</option>
                    <option value="unreadable">Can&apos;t read</option>
                    <option value="absent">Not printed</option>
                  </select>
                </label>
              </div>

              <div className="space-y-2.5">
                <button
                  type="button"
                  aria-expanded={showAdvancedFields}
                  onClick={() => setShowAdvancedFields((v) => !v)}
                  className={cn(
                    "inline-flex items-center gap-1.5 rounded-md text-[11px] font-medium text-[#9BA1AE] transition-colors hover:text-[#F5F6F7]",
                    FOCUS_RING,
                  )}
                >
                  {showAdvancedFields ? (
                    <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
                  ) : (
                    <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                  <span>Advanced fields</span>
                </button>

                {showAdvancedFields && (
                  <div className="grid grid-cols-1 gap-2.5 rounded-lg border border-white/[0.06] bg-[#14151B]/50 p-3 sm:grid-cols-2">
                    <label className="space-y-1">
                      <span className="block text-[11px] text-[#9BA1AE]">Review state</span>
                      <select
                        value={edRev}
                        onChange={(e) => setEdRev(e.target.value)}
                        className={cn(INPUT_CLS, "w-full px-2.5 py-1.5")}
                      >
                        <option value="unreviewed">unreviewed</option>
                        <option value="confirmed">confirmed</option>
                        <option value="edited">edited</option>
                        <option value="rejected">rejected</option>
                      </select>
                    </label>

                    <label className="space-y-1">
                      <span className="block text-[11px] text-[#9BA1AE]">Approved value ref</span>
                      <input
                        type="text"
                        value={edRef}
                        onChange={(e) => setEdRef(e.target.value)}
                        placeholder="Optional spec ref"
                        className={cn(INPUT_CLS, "w-full px-2.5 py-1.5 font-mono-tech")}
                      />
                    </label>
                  </div>
                )}
              </div>

              {edValidationMsg && (
                <p role="alert" className="text-[11px] text-[#FF6369]">
                  {edValidationMsg}
                </p>
              )}

              <button
                type="button"
                onClick={handleApplyEdit}
                className={cn(
                  SECONDARY_BTN,
                  "border-white/[0.16] px-3 py-1.5 font-medium text-[#F5F6F7]",
                )}
              >
                Apply correction
              </button>
            </div>
          )}
        </section>

        {/* Deterministic OpenCV label crop preview */}
        <section className="space-y-4 rounded-2xl border border-white/[0.08] bg-[#0F1014] p-5">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <h2 className="text-sm font-medium text-[#F5F6F7]">
                Label crop preview
              </h2>
              <p className="mt-1 text-[11px] text-[#9BA1AE]">
                {selectedEv
                  ? `Deterministic OpenCV crop (${selectedEv.instance_id} · ${selectedEv.field_type}${selectedEv.is_vertical_text ? " · rotated upright" : ""}).`
                  : "Deterministic OpenCV crop, no AI generation."}
              </p>
            </div>

            {selectedEv && (
              <button
                type="button"
                aria-expanded={showAllFilters}
                onClick={() => setShowAllFilters((prev) => !prev)}
                className={cn(
                  SECONDARY_BTN,
                  "inline-flex items-center gap-1 px-2.5 py-1 text-[11px]",
                )}
              >
                {showAllFilters ? (
                  <ChevronUp className="h-3.5 w-3.5" />
                ) : (
                  <ChevronDown className="h-3.5 w-3.5" />
                )}
                <span>Show all 7 OpenCV filters</span>
              </button>
            )}
          </div>

          {selectedEv ? (
            showAllFilters ? (
              <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
                {OCR_PREVIEW_VARIANTS.map((variant) => (
                  <div
                    key={variant.id}
                    className="overflow-hidden rounded-xl border border-white/[0.06] bg-[#090A0D] p-2"
                  >
                    <div className="mb-1.5 truncate text-[10px] font-medium text-[#D1D5DB]">
                      {variant.label}
                    </div>
                    <img
                      src={photoOcrPreviewUrl(
                        session.session_id,
                        selectedEv.instance_id,
                        variant.id,
                      )}
                      alt={variant.label}
                      width={240}
                      height={96}
                      className="h-24 w-full rounded-lg border border-white/[0.06] bg-[#070709] object-contain"
                    />
                  </div>
                ))}
              </div>
            ) : (
              <div className="overflow-hidden rounded-xl border border-white/[0.06] bg-[#090A0D] p-3">
                <img
                  src={photoOcrPreviewUrl(
                    session.session_id,
                    selectedEv.instance_id,
                    "oriented_magnified",
                  )}
                  alt={`${selectedEv.field_type} upright magnified crop`}
                  width={512}
                  height={256}
                  className="h-64 w-full rounded-lg border border-white/[0.06] bg-[#070709] object-contain"
                />
              </div>
            )
          ) : useSyntheticFallback ? (
            <div className="flex h-48 flex-col items-center justify-center gap-1.5 rounded-xl border border-dashed border-white/[0.12] bg-[#090A0D] px-6 text-center">
              <p className="text-xs font-medium text-[#D1D5DB]">
                Synthetic layout view (read-only)
              </p>
              <p className="text-[11px] text-[#9BA1AE]">
                No photograph is attached to this synthetic fixture, so {snapshotInstances.length} structured layout {snapshotInstances.length === 1 ? "instance is" : "instances are"} listed without crop images.
              </p>
            </div>
          ) : (
            <div className="flex h-48 items-center justify-center rounded-xl border border-dashed border-white/[0.12] bg-[#090A0D] text-xs text-[#9BA1AE]">
              No occurrence selected.
            </div>
          )}
        </section>
      </div>

      {/* Explicit human confirmation checklist */}
      <section className="space-y-4 rounded-2xl border border-white/[0.08] bg-[#0F1014] p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="space-y-1">
            <h2 className="text-sm font-medium text-[#F5F6F7]">
              Confirm for formal audit
            </h2>
            <p className="text-xs text-[#9BA1AE]">
              Check these boxes to confirm the strip looks right before saving a formal report.
            </p>
          </div>
          {reviewSaveStatus && (
            <span
              role="status"
              aria-live="polite"
              className="font-mono-tech text-[11px] font-medium text-[#34D399]"
            >
              {reviewSaveStatus}
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-x-5 gap-y-2.5 text-xs text-[#D1D5DB]">
          <label className="inline-flex items-center gap-2">
            <span className="text-[#9BA1AE]">Reviewer</span>
            <input
              type="text"
              value={reviewerName}
              onChange={(e) => onChangeReviewerName(e.target.value)}
              placeholder="Your name"
              className={cn(INPUT_CLS, "w-40 px-2.5 py-1")}
            />
          </label>

          {(
            [
              ["foil", "Strip boundary"],
              ["orient", "Front-to-back alignment"],
              ["mirror", "Mirror check"],
              ["pockets", "Tablet pockets"],
              ["cells", "Cut lines"],
              ["top", "Final sign-off"],
            ] as const
          ).map(([key, label]) => (
            <label key={key} className="inline-flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={reviewFlags[key]}
                onChange={(e) => onToggleReviewFlag(key, e.target.checked)}
                className={cn("accent-[#F5F6F7]", FOCUS_RING)}
              />
              <span className={key === "top" ? "font-medium text-[#F5F6F7]" : undefined}>
                {label}
              </span>
            </label>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-3 pt-1 text-xs">
          <button
            type="button"
            onClick={onSaveReview}
            disabled={busy.savingReview}
            className={cn(
              SECONDARY_BTN,
              "inline-flex min-w-[116px] items-center justify-center gap-1.5 px-3 py-1.5 font-medium",
            )}
          >
            {busy.savingReview ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Save className="h-3.5 w-3.5" />
            )}
            <span>Save review</span>
          </button>

          <button
            type="button"
            onClick={onRunFormalAudit}
            disabled={busy.auditing}
            className={cn(
              PRIMARY_BTN,
              "inline-flex min-w-[216px] items-center justify-center gap-1.5 px-3.5 py-1.5",
            )}
          >
            {busy.auditing && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            <span>Run formal confirmed audit</span>
          </button>

          <button
            type="button"
            onClick={onExportReport}
            disabled={busy.exporting}
            className={cn(
              SECONDARY_BTN,
              "inline-flex min-w-[118px] items-center justify-center gap-1.5 px-3 py-1.5 font-medium",
            )}
          >
            {busy.exporting ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Download className="h-3.5 w-3.5" />
            )}
            <span>Export JSON</span>
          </button>

          <button
            type="button"
            onClick={onRunProvisionalAnalyze}
            className={cn(
              "inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs text-[#9BA1AE] underline decoration-white/20 underline-offset-4 transition-colors hover:text-[#F5F6F7]",
              FOCUS_RING,
            )}
          >
            <Play className="h-3 w-3" />
            <span>Quick preview</span>
          </button>

          <button
            type="button"
            onClick={onAcceptAssumptionsQuick}
            className={cn(
              "rounded-md px-2 py-1 text-xs text-[#9BA1AE] underline decoration-white/20 underline-offset-4 transition-colors hover:text-[#F5F6F7]",
              FOCUS_RING,
            )}
          >
            Accept sim assumptions
          </button>
        </div>

        {blockers.length > 0 && (
          <div
            role="alert"
            className="rounded-xl border border-[#F5A524]/30 bg-[#F5A524]/[0.08] p-3.5 text-xs text-[#F5A524]"
          >
            <div className="font-medium">Geometry / partition blockers</div>
            <ul className="mt-1.5 space-y-1 text-[#D1D5DB]">
              {blockers.map((b, i) => (
                <li key={i} className="flex items-start gap-2">
                  <span className="mt-0.5 shrink-0 text-[#F5A524]" aria-hidden="true">•</span>
                  <span className="min-w-0 flex-1 break-words">{b}</span>
                </li>
              ))}
            </ul>
          </div>
        )}

        <ErrorChecklist
          error={auditError}
          onJumpStage={(stage) => {
            if (stage === "detect" || stage === "review" || stage === "audit" || stage === "optimize") {
              onJumpTab(stage);
            }
          }}
        />
      </section>
    </div>
  );
}
