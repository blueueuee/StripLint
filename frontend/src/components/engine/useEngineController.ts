import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type {
  BudgetResponse,
  DesignDelta,
  DesignSnapshot,
  EvidenceLevel,
  Instance,
  OptimizeResponse,
  ProcessProfile,
  ReplayTraceResult,
  ResultBundle,
  VisualTestResponse,
} from "@shared/striplint";
import fixtureCgRaw from "@fixtures/strip_2x5_cg.json";
import fixtureCgjRaw from "@fixtures/strip_2x5_cgj.json";
import fixtureBegRaw from "@fixtures/strip_2x5_beg.json";
import mockBundleRaw from "@fixtures/mock_audit_cg_bundle.json";
import {
  ApiError,
  checkHealth,
  fetchCompare,
  fetchFixture,
  postAudit,
  postBudget,
  postExtract,
  postOptimize,
  postReplay,
  postValidate,
  postVisualTest,
} from "@/lib/api";
import { LEGAL_DISCLAIMER, type DesignCode } from "@/lib/benchmarks";
import type { VisualCondition } from "@/components/engine/EngineSubViews";
import {
  buildAuditPlan,
  buildDefaultReplayTrace,
  buildDesignFromBaseFixture,
  buildOfflineFallbackBundle,
  classifyInstanceState,
  createNextRevision,
  FIELD_PLAIN_LABELS,
  REQUIRED_FIELDS,
  resolveInstanceCells,
  sanitizeTranscribedText,
  type RevisionHistoryEntry,
} from "@/components/engine/engineHelpers";

const BUNDLED_CG = fixtureCgRaw as unknown as DesignSnapshot;
const BUNDLED_CGJ = fixtureCgjRaw as unknown as DesignSnapshot;
const BUNDLED_BEG = fixtureBegRaw as unknown as DesignSnapshot;
export const BUNDLED_MOCK_BUNDLE = mockBundleRaw as unknown as ResultBundle;

function loadBundledFixture(code: DesignCode): DesignSnapshot {
  if (code === "CG") return BUNDLED_CG;
  if (code === "CGJ") return BUNDLED_CGJ;
  if (code === "BEG") return BUNDLED_BEG;
  return buildDesignFromBaseFixture(BUNDLED_CG, code);
}

function makeInitialHistory(code: DesignCode, snap: DesignSnapshot): RevisionHistoryEntry[] {
  const insts = snap.instances ?? [];
  return [
    {
      revisionIndex: 1,
      label: `Loaded layout ${code}`,
      revision: snap.revision,
      instances: insts,
      processProfile: snap.process_profile ?? null,
      geometry: snap.geometry,
      sourceImageUrl: null,
      unknownCount: insts.filter((i) => classifyInstanceState(i) === "UNKNOWN").length,
    },
  ];
}

export function useEngineController(isSandboxActive = true) {
  const [apiOnline, setApiOnline] = useState(false);
  const hydratedRef = useRef(false);
  const [activePreset, setActivePreset] = useState<DesignCode>("CG");
  const [history, setHistory] = useState<RevisionHistoryEntry[]>(() =>
    makeInitialHistory("CG", BUNDLED_CG),
  );
  const [historyCursor, setHistoryCursor] = useState(0);
  const [downstreamStale, setDownstreamStale] = useState(false);

  const currentEntry = history[historyCursor] ?? history[history.length - 1];
  const { revision, geometry, instances, processProfile, sourceImageUrl } = currentEntry;
  const evidenceLevel: EvidenceLevel = revision.evidence_level ?? "design_simulation";
  const modelProvenance = revision.model_provenance ?? "manual_synthetic_fixture";

  const [extractLoading, setExtractLoading] = useState(false);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const [showSourceImage, setShowSourceImage] = useState(true);
  const [overlayOpacity, setOverlayOpacity] = useState(0.86);

  const [selectedCellId, setSelectedCellId] = useState<string | null>(
    () => BUNDLED_CG.geometry.cells[2]?.cell_id ?? BUNDLED_CG.geometry.cells[0]?.cell_id ?? null,
  );
  const [selectedInstanceId, setSelectedInstanceId] = useState<string | null>(
    () => BUNDLED_CG.instances?.[0]?.instance_id ?? null,
  );
  const [showHeatmap, setShowHeatmap] = useState(false);
  const [customSplitMode, setCustomSplitMode] = useState(false);
  const [customSplitCells, setCustomSplitCells] = useState<string[]>([]);
  const [activeReplayStepIndex, setActiveReplayStepIndex] = useState<number | null>(null);

  const [coderDriftStress, setCoderDriftStress] = useState(false);
  const [auditLoading, setAuditLoading] = useState(false);
  const [auditError, setAuditError] = useState<string | null>(null);
  const [auditBundle, setAuditBundle] = useState<ResultBundle | null>(BUNDLED_MOCK_BUNDLE);
  const [bundleDigest, setBundleDigest] = useState<string | null>(null);
  const [revisionDigest, setRevisionDigest] = useState<string | null>(null);

  const auditSeqRef = useRef(0);
  const presetSeqRef = useRef(0);
  const optSeqRef = useRef(0);
  const budgetSeqRef = useRef(0);
  const replaySeqRef = useRef(0);
  const compareSeqRef = useRef(0);
  const extractSeqRef = useRef(0);
  const visualSeqRef = useRef(0);
  const auditAbortRef = useRef<AbortController | null>(null);
  const presetAbortRef = useRef<AbortController | null>(null);
  const optAbortRef = useRef<AbortController | null>(null);
  const budgetAbortRef = useRef<AbortController | null>(null);
  const replayAbortRef = useRef<AbortController | null>(null);
  const compareAbortRef = useRef<AbortController | null>(null);
  const extractAbortRef = useRef<AbortController | null>(null);
  const visualAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      auditAbortRef.current?.abort();
      presetAbortRef.current?.abort();
      optAbortRef.current?.abort();
      budgetAbortRef.current?.abort();
      replayAbortRef.current?.abort();
      compareAbortRef.current?.abort();
      extractAbortRef.current?.abort();
      visualAbortRef.current?.abort();
    };
  }, []);

  const [selectedCompareCode, setSelectedCompareCode] = useState<DesignCode>("CGJ");
  const [compareDelta, setCompareDelta] = useState<DesignDelta | null>(null);
  const [compareLoading, setCompareLoading] = useState(false);
  const [compareError, setCompareError] = useState<string | null>(null);
  const [optPacketBudget, setOptPacketBudget] = useState(3);
  const [optAllowRelocation, setOptAllowRelocation] = useState(false);
  const [optLoading, setOptLoading] = useState(false);
  const [optResult, setOptResult] = useState<OptimizeResponse | null>(null);
  const [optError, setOptError] = useState<string | null>(null);

  const [budgetTargetJoint, setBudgetTargetJoint] = useState(0.35);
  const [budgetAllowRelocation, setBudgetAllowRelocation] = useState(false);
  const [budgetLoading, setBudgetLoading] = useState(false);
  const [budgetResult, setBudgetResult] = useState<BudgetResponse | null>(null);
  const [budgetError, setBudgetError] = useState<string | null>(null);

  const [replayResult, setReplayResult] = useState<ReplayTraceResult | null>(
    () => BUNDLED_MOCK_BUNDLE.replay_results?.[0] ?? null,
  );
  const [replayLoading, setReplayLoading] = useState(false);
  const [replayError, setReplayError] = useState<string | null>(null);

  const [visualEventId, setVisualEventId] = useState("evt-CH");
  const [visualConditions, setVisualConditions] = useState<VisualCondition[]>(["clean", "glare"]);
  const [visualModelId, setVisualModelId] = useState("gemini-helium");
  const [visualLoading, setVisualLoading] = useState(false);
  const [visualResult, setVisualResult] = useState<VisualTestResponse | null>(null);
  const [visualError, setVisualError] = useState<string | null>(null);

  const invalidateDownstream = useCallback(() => {
    setDownstreamStale(true);
    setBundleDigest(null);
    setOptResult(null);
    setOptError(null);
    setBudgetResult(null);
    setBudgetError(null);
    setVisualResult(null);
    setVisualError(null);
  }, []);

  const pushRevision = useCallback(
    (
      label: string,
      updater: (entry: RevisionHistoryEntry) => {
        revisionUpdates?: Partial<RevisionHistoryEntry["revision"]>;
        instances?: Instance[];
        processProfile?: ProcessProfile | null;
        sourceImageUrl?: string | null;
      },
    ) => {
      setHistory((prev) => {
        const base = prev.slice(0, historyCursor + 1);
        const latest = base[base.length - 1];
        const nextIndex = latest.revisionIndex + 1;
        const delta = updater(latest);
        const nextInstances = delta.instances ?? latest.instances;
        const nextEntry: RevisionHistoryEntry = {
          revisionIndex: nextIndex,
          label,
          revision: createNextRevision(latest.revision, nextIndex, delta.revisionUpdates),
          instances: nextInstances,
          processProfile:
            delta.processProfile !== undefined ? delta.processProfile : latest.processProfile,
          geometry: latest.geometry,
          sourceImageUrl:
            delta.sourceImageUrl !== undefined ? delta.sourceImageUrl : latest.sourceImageUrl,
          unknownCount: nextInstances.filter((i) => classifyInstanceState(i) === "UNKNOWN").length,
        };
        const updated = [...base, nextEntry];
        setHistoryCursor(updated.length - 1);
        return updated;
      });
      invalidateDownstream();
    },
    [historyCursor, invalidateDownstream],
  );

  const handleUndoRevision = useCallback(() => {
    if (historyCursor <= 0) return;
    setHistoryCursor((c) => Math.max(0, c - 1));
    invalidateDownstream();
  }, [historyCursor, invalidateDownstream]);

  const handleJumpRevision = useCallback(
    (index: number) => {
      if (index < 0 || index >= history.length || index === historyCursor) return;
      setHistoryCursor(index);
      invalidateDownstream();
    },
    [history.length, historyCursor, invalidateDownstream],
  );

  const runLiveAudit = useCallback(
    async (
      entryOverride?: RevisionHistoryEntry,
      driftOverride?: boolean,
      presetOverride?: DesignCode,
      onlineOverride?: boolean,
    ) => {
      const target = entryOverride ?? currentEntry;
      const drift = driftOverride ?? coderDriftStress;
      const preset = presetOverride ?? activePreset;
      const isOnline = onlineOverride ?? apiOnline;

      auditAbortRef.current?.abort();
      const seq = ++auditSeqRef.current;

      setAuditLoading(true);
      setAuditError(null);

      if (!isOnline) {
        setAuditBundle(
          buildOfflineFallbackBundle(
            preset,
            BUNDLED_MOCK_BUNDLE,
            target.revision,
            target.geometry,
            target.instances,
          ),
        );
        setBundleDigest(null);
        setRevisionDigest(null);
        setDownstreamStale(false);
        setAuditLoading(false);
        return;
      }

      const controller = new AbortController();
      auditAbortRef.current = controller;

      try {
        const val = await postValidate(
          {
            revision: target.revision,
            geometry: target.geometry,
            instances: target.instances,
            process_profile: target.processProfile,
          },
          controller.signal,
        );
        if (seq !== auditSeqRef.current) return;
        setRevisionDigest(val.revision_digest);

        const plan = buildAuditPlan({
          planId: `plan-${target.revision.design_id}-${drift ? "drift" : "nominal"}`,
          coderDriftStress: drift,
          targetJointFraction: budgetTargetJoint,
        });

        const auditRes = await postAudit(
          {
            revision: target.revision,
            geometry: target.geometry,
            instances: target.instances,
            process_profile: target.processProfile,
            plan,
            preliminary_draft: target.unknownCount > 0,
          },
          controller.signal,
        );
        if (seq !== auditSeqRef.current) return;

        setAuditBundle(auditRes.bundle);
        setBundleDigest(auditRes.bundle_digest);
        setRevisionDigest(auditRes.revision_digest);
        setAuditError(null);
        setDownstreamStale(false);
      } catch (err) {
        if (seq !== auditSeqRef.current) return;
        if (err instanceof DOMException && err.name === "AbortError") return;
        if (err instanceof Error && err.name === "AbortError") return;
        const msg = err instanceof ApiError ? err.detail : String(err);
        setAuditError(`Live audit failed: ${msg}`);
      } finally {
        if (seq === auditSeqRef.current) {
          setAuditLoading(false);
        }
      }
    },
    [activePreset, apiOnline, budgetTargetJoint, coderDriftStress, currentEntry],
  );

  const handleSelectPreset = useCallback(
    async (code: DesignCode, forceOnline?: boolean) => {
      const online = forceOnline ?? apiOnline;
      presetAbortRef.current?.abort();
      optAbortRef.current?.abort();
      budgetAbortRef.current?.abort();
      replayAbortRef.current?.abort();
      extractAbortRef.current?.abort();
      visualAbortRef.current?.abort();
      const presetSeq = ++presetSeqRef.current;
      optSeqRef.current += 1;
      budgetSeqRef.current += 1;
      replaySeqRef.current += 1;
      extractSeqRef.current += 1;
      visualSeqRef.current += 1;

      setActivePreset(code);
      setActiveReplayStepIndex(null);
      setCustomSplitCells([]);
      setCustomSplitMode(false);
      setUploadNotice(null);
      setAuditBundle(null);
      setBundleDigest(null);
      setRevisionDigest(null);
      setReplayResult(null);
      setDownstreamStale(false);
      setAuditError(null);
      setOptResult(null);
      setOptError(null);
      setOptLoading(false);
      setBudgetResult(null);
      setBudgetError(null);
      setBudgetLoading(false);
      setVisualResult(null);
      setVisualError(null);
      setVisualLoading(false);
      setReplayError(null);

      let snap = loadBundledFixture(code);
      if (online) {
        const controller = new AbortController();
        presetAbortRef.current = controller;
        try {
          snap = await fetchFixture(code, controller.signal);
        } catch (err) {
          if (presetSeq !== presetSeqRef.current) return;
          if (err instanceof Error && err.name === "AbortError") return;
          // Keep bundled fixture fallback if fixture fetch fails
        }
        if (presetSeq !== presetSeqRef.current) return;
      }

      const initHist = makeInitialHistory(code, snap);
      setHistory(initHist);
      setHistoryCursor(0);
      setSelectedCellId(snap.instances?.[0]?.cell_hint ?? snap.geometry.cells[0]?.cell_id ?? null);
      setSelectedInstanceId(snap.instances?.[0]?.instance_id ?? null);

      const entry = initHist[0];
      await runLiveAudit(entry, coderDriftStress, code, online);
      if (presetSeq !== presetSeqRef.current) return;

      if (online) {
        const rSeq = ++replaySeqRef.current;
        const rCtrl = new AbortController();
        replayAbortRef.current = rCtrl;
        try {
          const rep = await postReplay(
            {
              revision: entry.revision,
              geometry: entry.geometry,
              instances: entry.instances,
              plan: buildAuditPlan({ planId: `replay-${code}`, coderDriftStress }),
              traces: [buildDefaultReplayTrace(entry.geometry)],
            },
            rCtrl.signal,
          );
          if (presetSeq !== presetSeqRef.current || rSeq !== replaySeqRef.current) return;
          setReplayResult(rep.results[0] ?? null);
        } catch (err) {
          if (presetSeq !== presetSeqRef.current || rSeq !== replaySeqRef.current) return;
          if (err instanceof Error && err.name === "AbortError") return;
          setReplayResult(code === "CG" ? BUNDLED_MOCK_BUNDLE.replay_results?.[0] ?? null : null);
        }
      } else {
        setReplayResult(code === "CG" ? BUNDLED_MOCK_BUNDLE.replay_results?.[0] ?? null : null);
      }
    },
    [apiOnline, coderDriftStress, runLiveAudit],
  );

  useEffect(() => {
    if (!isSandboxActive || hydratedRef.current) return;
    let cancelled = false;
    const controller = new AbortController();
    (async () => {
      try {
        const h = await checkHealth(controller.signal);
        if (cancelled) return;
        const ready = h.status === "ok" && h.ready !== false;
        setApiOnline(ready);
        if (ready) {
          let snap = loadBundledFixture("CG");
          try {
            snap = await fetchFixture("CG", controller.signal);
          } catch (err) {
            if (cancelled || (err instanceof Error && err.name === "AbortError")) return;
            // Keep bundled CG
          }
          if (cancelled) return;
          const initHist = makeInitialHistory("CG", snap);
          setHistory(initHist);
          setHistoryCursor(0);
          const entry = initHist[0];
          await runLiveAudit(entry, false, "CG", true);
          if (cancelled) return;
          try {
            const cmp = await fetchCompare("CGJ", "CG", controller.signal);
            if (!cancelled) setCompareDelta(cmp);
          } catch (err) {
            if (cancelled || (err instanceof Error && err.name === "AbortError")) return;
            // Ignore prefetch failure
          }
          if (cancelled) return;
          try {
            const rep = await postReplay(
              {
                revision: entry.revision,
                geometry: entry.geometry,
                instances: entry.instances,
                plan: buildAuditPlan({ planId: "replay-cg-init", coderDriftStress: false }),
                traces: [buildDefaultReplayTrace(entry.geometry)],
              },
              controller.signal,
            );
            if (!cancelled) setReplayResult(rep.results[0] ?? null);
          } catch (err) {
            if (cancelled || (err instanceof Error && err.name === "AbortError")) return;
            // Keep bundled fallback
          }
        }
        if (!cancelled) hydratedRef.current = true;
      } catch (err) {
        if (cancelled || (err instanceof Error && err.name === "AbortError")) return;
        if (!cancelled) {
          setApiOnline(false);
          hydratedRef.current = true;
        }
      }
    })();
    return () => {
      cancelled = true;
      controller.abort();
    };
    // Hydrate once when entering the 2x5 Sandbox
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isSandboxActive]);

  useEffect(() => {
    compareAbortRef.current?.abort();
    const seq = ++compareSeqRef.current;

    if (!apiOnline) {
      setCompareDelta(null);
      setCompareError(null);
      setCompareLoading(false);
      return;
    }
    if (selectedCompareCode === "CG") {
      setCompareDelta({
        candidate_id: "CG",
        baseline_id: "CG",
        outgoing_lost_ids: [],
        outgoing_gained_ids: [],
        joint_lost_ids: [],
        joint_gained_ids: [],
        accepted_under_floors: true,
        rejection_reasons: [],
      });
      setCompareError(null);
      setCompareLoading(false);
      return;
    }
    let cancelled = false;
    const controller = new AbortController();
    compareAbortRef.current = controller;
    setCompareLoading(true);
    setCompareError(null);
    fetchCompare(selectedCompareCode, "CG", controller.signal)
      .then((delta) => {
        if (!cancelled && seq === compareSeqRef.current) setCompareDelta(delta);
      })
      .catch((err) => {
        if (cancelled || seq !== compareSeqRef.current) return;
        if (err instanceof Error && err.name === "AbortError") return;
        setCompareError(err instanceof ApiError ? err.detail : String(err));
        setCompareDelta(null);
      })
      .finally(() => {
        if (!cancelled && seq === compareSeqRef.current) setCompareLoading(false);
      });
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [apiOnline, selectedCompareCode]);

  const handleChangeEvidenceLevel = useCallback(
    (nextLevel: EvidenceLevel) => {
      if (nextLevel === evidenceLevel) return;
      const labelMap: Record<EvidenceLevel, string> = {
        design_simulation: "Switched to Design simulation",
        photo_audit: "Switched to Photo audit (read-only)",
        engineering_evaluation: "Switched to Engineering evaluation",
      };
      pushRevision(labelMap[nextLevel], () => ({
        revisionUpdates: { evidence_level: nextLevel },
      }));
    },
    [evidenceLevel, pushRevision],
  );

  const mutateInstance = useCallback(
    (instanceId: string, label: string, patch: Partial<Instance>) => {
      pushRevision(label, (entry) => ({
        instances: entry.instances.map((inst) =>
          inst.instance_id === instanceId ? { ...inst, ...patch } : inst,
        ),
      }));
    },
    [pushRevision],
  );

  const handleConfirmInstance = useCallback(
    (inst: Instance, overrideRaw?: string) => {
      const resolvedRaw = (overrideRaw ?? inst.raw ?? inst.approved_value_ref ?? "").trim();
      if (!resolvedRaw) {
        setUploadNotice(
          `Cannot mark ${FIELD_PLAIN_LABELS[inst.type]} as Preserved without text. Enter verified text or keep it Unreadable / Missing.`,
        );
        return;
      }
      setUploadNotice(null);
      mutateInstance(inst.instance_id, `Confirmed ${FIELD_PLAIN_LABELS[inst.type]}`, {
        observation_state: "visible",
        review_state: "confirmed",
        raw: resolvedRaw,
        issue: null,
        reason: null,
      });
    },
    [mutateInstance],
  );

  const handleMarkUnreadable = useCallback(
    (inst: Instance) => {
      mutateInstance(inst.instance_id, `Marked ${FIELD_PLAIN_LABELS[inst.type]} unreadable`, {
        observation_state: "unreadable",
        review_state: "unreviewed",
        issue: "Marked unreadable during review",
        reason: "Unreadable label awards zero credit until confirmed",
      });
    },
    [mutateInstance],
  );

  const handleMarkMissing = useCallback(
    (inst: Instance) => {
      mutateInstance(inst.instance_id, `Marked ${FIELD_PLAIN_LABELS[inst.type]} missing`, {
        observation_state: "absent",
        review_state: "confirmed",
        issue: null,
        reason: "absent_on_source",
      });
    },
    [mutateInstance],
  );

  const handleImageUpload = useCallback(
    async (file: File) => {
      setUploadNotice(null);
      const maxUploadBytes = 10 * 1024 * 1024;
      if (file.type !== "image/png" && file.type !== "image/jpeg") {
        setUploadNotice("Please upload a PNG or JPEG image file.");
        return;
      }
      if (file.size === 0) {
        setUploadNotice("Selected image file is empty.");
        return;
      }
      if (file.size > maxUploadBytes) {
        setUploadNotice("Image exceeds the 10 MiB limit. Choose a smaller PNG or JPEG file.");
        return;
      }
      const mimeType: "image/jpeg" | "image/png" = file.type;

      extractAbortRef.current?.abort();
      const seq = ++extractSeqRef.current;
      const controller = new AbortController();
      extractAbortRef.current = controller;

      const dataUrl = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result));
        reader.onerror = () => reject(new Error("Could not read image file"));
        reader.readAsDataURL(file);
      });
      if (seq !== extractSeqRef.current || controller.signal.aborted) return;

      const base64 = dataUrl.includes(",") ? dataUrl.split(",")[1] : dataUrl;

      if (!apiOnline) {
        pushRevision(`Uploaded ${file.name}`, () => ({
          sourceImageUrl: dataUrl,
          revisionUpdates: { evidence_level: "photo_audit", side: "foil_back" },
        }));
        setShowSourceImage(true);
        setUploadNotice("Photo mounted for review in Photo audit (read-only) mode");
        return;
      }

      setExtractLoading(true);
      try {
        const res = await postExtract(
          {
            design_id: revision.design_id,
            product_id: revision.product_id,
            source_authorized: true,
            source_permission: "authorized_synthetic_upload",
            image_base64: base64,
            mime_type: mimeType,
            view_id: "foil-upload-1",
            allow_fallback_neon: true,
          },
          controller.signal,
        );
        if (seq !== extractSeqRef.current) return;
        const extracted = res.instances ?? [];
        pushRevision(`Read labels from ${file.name}`, () => ({
          revisionUpdates: { ...res.revision, model_provenance: res.model_used },
          instances: extracted.length > 0 ? extracted : instances,
          sourceImageUrl: dataUrl,
        }));
        setShowSourceImage(true);
        setUploadNotice(
          `Found ${extracted.length} printed marks using ${res.model_used}` +
            (res.manual_review_required ? ". Manual confirmation required." : ""),
        );
      } catch (err) {
        if (seq !== extractSeqRef.current) return;
        if (err instanceof Error && err.name === "AbortError") return;
        const msg = err instanceof ApiError ? err.detail : String(err);
        pushRevision(`Uploaded ${file.name}`, () => ({
          sourceImageUrl: dataUrl,
          revisionUpdates: { evidence_level: "photo_audit" },
        }));
        setShowSourceImage(true);
        setUploadNotice(`Photo mounted for manual review (${sanitizeTranscribedText(msg)})`);
      } finally {
        if (seq === extractSeqRef.current) {
          setExtractLoading(false);
        }
      }
    },
    [apiOnline, instances, pushRevision, revision.design_id, revision.product_id],
  );

  // Automatic fresh audit handshake before optimization
  const handleRunOptimize = useCallback(async () => {
    if (!apiOnline || evidenceLevel === "photo_audit" || !processProfile) return;
    optAbortRef.current?.abort();
    const seq = ++optSeqRef.current;
    const controller = new AbortController();
    optAbortRef.current = controller;

    setOptLoading(true);
    setOptError(null);
    setOptResult(null);

    try {
      const targetProfile: ProcessProfile = {
        ...processProfile,
        repetition_bounds: REQUIRED_FIELDS.map((field) => ({
          field,
          min_copies: 1,
          max_copies: optPacketBudget,
        })),
        area_limits_mm2: {
          ...(processProfile.area_limits_mm2 ?? {}),
          registered_artwork: 240 * optPacketBudget,
        },
      };

      const targetPlan = buildAuditPlan({
        planId: `opt-${revision.design_id}-${optPacketBudget}pkt-${optAllowRelocation ? "reloc" : "fixed"}`,
        coderDriftStress,
        objectiveMode: "stable_joint",
        targetJointFraction: budgetTargetJoint,
        baselineFloors: {
          protect_outgoing_overall: true,
          protect_singletons: true,
          protect_pairs: true,
          protect_batch_and_expiry: true,
          protect_joint: true,
          pin_prior_successes: !optAllowRelocation,
        },
      });

      const freshAudit = await postAudit(
        {
          revision,
          geometry,
          instances,
          process_profile: targetProfile,
          plan: targetPlan,
        },
        controller.signal,
      );
      if (seq !== optSeqRef.current) return;
      setBundleDigest(freshAudit.bundle_digest);
      setRevisionDigest(freshAudit.revision_digest);

      const optRes = await postOptimize(
        {
          revision,
          geometry,
          instances,
          process_profile: targetProfile,
          plan: targetPlan,
          audit_digest: freshAudit.bundle_digest,
          objective_override: "stable_joint",
          allow_relocation: optAllowRelocation,
        },
        controller.signal,
      );
      if (seq !== optSeqRef.current) return;
      setOptResult(optRes);
    } catch (err) {
      if (seq !== optSeqRef.current) return;
      if (err instanceof Error && err.name === "AbortError") return;
      setOptError(err instanceof ApiError ? err.detail : String(err));
    } finally {
      if (seq === optSeqRef.current) {
        setOptLoading(false);
      }
    }
  }, [
    apiOnline,
    budgetTargetJoint,
    coderDriftStress,
    evidenceLevel,
    geometry,
    instances,
    optAllowRelocation,
    optPacketBudget,
    processProfile,
    revision,
  ]);

  const handleApplyOptimized = useCallback(() => {
    if (!optResult?.selected_instances || optResult.selected_instances.length === 0) return;
    const cells = Array.from(
      new Set(optResult.selected_instances.map((i) => i.cell_hint).filter(Boolean)),
    )
      .sort()
      .join("");
    pushRevision(`Applied optimized layout ${cells}`, (entry) => ({
      instances: optResult.selected_instances ?? entry.instances,
      processProfile: entry.processProfile
        ? {
            ...entry.processProfile,
            repetition_bounds: REQUIRED_FIELDS.map((field) => ({
              field,
              min_copies: 1,
              max_copies: Math.max(optPacketBudget, cells.length || optPacketBudget),
            })),
            area_limits_mm2: {
              ...(entry.processProfile.area_limits_mm2 ?? {}),
              registered_artwork: 240 * Math.max(optPacketBudget, cells.length || optPacketBudget),
            },
          }
        : null,
    }));
  }, [optPacketBudget, optResult, pushRevision]);

  // Automatic fresh audit handshake before budget frontier
  const handleRunBudget = useCallback(async () => {
    if (!apiOnline || evidenceLevel === "photo_audit" || !processProfile) return;
    budgetAbortRef.current?.abort();
    const seq = ++budgetSeqRef.current;
    const controller = new AbortController();
    budgetAbortRef.current = controller;

    setBudgetLoading(true);
    setBudgetError(null);
    setBudgetResult(null);

    try {
      const budgetPlan = buildAuditPlan({
        planId: `budget-${revision.design_id}-${Math.round(budgetTargetJoint * 100)}`,
        coderDriftStress,
        targetJointFraction: budgetTargetJoint,
      });

      const freshAudit = await postAudit(
        {
          revision,
          geometry,
          instances,
          process_profile: processProfile,
          plan: budgetPlan,
        },
        controller.signal,
      );
      if (seq !== budgetSeqRef.current) return;
      setBundleDigest(freshAudit.bundle_digest);
      setRevisionDigest(freshAudit.revision_digest);

      const res = await postBudget(
        {
          revision,
          geometry,
          instances,
          process_profile: processProfile,
          plan: budgetPlan,
          audit_digest: freshAudit.bundle_digest,
          target_joint_fraction: budgetTargetJoint,
          max_extra_copies: 3,
          allow_relocation: budgetAllowRelocation,
        },
        controller.signal,
      );
      if (seq !== budgetSeqRef.current) return;
      setBudgetResult(res);
    } catch (err) {
      if (seq !== budgetSeqRef.current) return;
      if (err instanceof Error && err.name === "AbortError") return;
      setBudgetError(err instanceof ApiError ? err.detail : String(err));
    } finally {
      if (seq === budgetSeqRef.current) {
        setBudgetLoading(false);
      }
    }
  }, [
    apiOnline,
    budgetAllowRelocation,
    budgetTargetJoint,
    coderDriftStress,
    evidenceLevel,
    geometry,
    instances,
    processProfile,
    revision,
  ]);

  const handleRunReplay = useCallback(async () => {
    if (!apiOnline) return;
    replayAbortRef.current?.abort();
    const seq = ++replaySeqRef.current;
    const controller = new AbortController();
    replayAbortRef.current = controller;

    setReplayLoading(true);
    setReplayError(null);
    try {
      const res = await postReplay(
        {
          revision,
          geometry,
          instances,
          plan: buildAuditPlan({ planId: `replay-${revision.design_id}`, coderDriftStress }),
          traces: [buildDefaultReplayTrace(geometry)],
        },
        controller.signal,
      );
      if (seq !== replaySeqRef.current) return;
      setReplayResult(res.results[0] ?? null);
      setActiveReplayStepIndex(res.results[0]?.steps[0]?.step_index ?? null);
    } catch (err) {
      if (seq !== replaySeqRef.current) return;
      if (err instanceof Error && err.name === "AbortError") return;
      setReplayError(err instanceof ApiError ? err.detail : String(err));
    } finally {
      if (seq === replaySeqRef.current) {
        setReplayLoading(false);
      }
    }
  }, [apiOnline, coderDriftStress, geometry, instances, revision]);

  const handleRunVisualTest = useCallback(async () => {
    if (!apiOnline || visualConditions.length === 0) return;
    visualAbortRef.current?.abort();
    const seq = ++visualSeqRef.current;
    const controller = new AbortController();
    visualAbortRef.current = controller;

    setVisualLoading(true);
    setVisualError(null);
    try {
      const res = await postVisualTest(
        {
          revision,
          geometry,
          instances,
          event_ids: [visualEventId],
          conditions: [...visualConditions],
          render_dpi: 300,
          seed: 42,
          model_id: visualModelId,
        },
        controller.signal,
      );
      if (seq !== visualSeqRef.current) return;
      setVisualResult(res);
    } catch (err) {
      if (seq !== visualSeqRef.current) return;
      if (err instanceof Error && err.name === "AbortError") return;
      setVisualError(err instanceof ApiError ? err.detail : String(err));
    } finally {
      if (seq === visualSeqRef.current) {
        setVisualLoading(false);
      }
    }
  }, [apiOnline, geometry, instances, revision, visualConditions, visualEventId, visualModelId]);

  const handleExportBundle = useCallback(() => {
    const payload = {
      exported_at: new Date().toISOString(),
      api_mode: apiOnline ? "live_engine" : "local_sample",
      evidence_level: evidenceLevel,
      model_provenance: modelProvenance,
      revision,
      bundle_digest: bundleDigest,
      revision_digest: revisionDigest,
      result_bundle: auditBundle,
      replay_result: replayResult,
      optimize_result: optResult,
      budget_result: budgetResult,
      visual_test_result: visualResult,
      export_restrictions: {
        non_regulatory_audit_only: true,
        permits_pack_release: false,
        permits_clinical_advice: false,
        withheld_operations:
          evidenceLevel === "photo_audit"
            ? ["optimize_process", "physical_budget", "export_engineering_comparison"]
            : [],
        disclaimer: LEGAL_DISCLAIMER,
      },
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `striplint-${revision.design_id}-${revision.revision_id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }, [
    apiOnline,
    auditBundle,
    budgetResult,
    bundleDigest,
    evidenceLevel,
    modelProvenance,
    optResult,
    replayResult,
    revision,
    revisionDigest,
    visualResult,
  ]);

  const selectedPocketInstances = useMemo(() => {
    if (!selectedCellId) return [];
    return instances.filter(
      (i) => i.cell_hint === selectedCellId || resolveInstanceCells(i, geometry.cells).includes(selectedCellId),
    );
  }, [geometry.cells, instances, selectedCellId]);

  const labeledCellIds = useMemo(() => {
    const set = new Set<string>();
    for (const inst of instances) {
      if (inst.cell_hint) set.add(inst.cell_hint);
      else for (const cid of resolveInstanceCells(inst, geometry.cells)) set.add(cid);
    }
    return geometry.cells.map((c) => c.cell_id).filter((cid) => set.has(cid));
  }, [geometry.cells, instances]);

  useEffect(() => {
    if (!isSandboxActive) return;
    const interactiveSelector =
      'tr[tabindex], g[role="button"], [role="button"], input, textarea, select, button, a';
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as Element | null;
      const activeEl = document.activeElement as Element | null;
      const tag = target?.tagName?.toLowerCase();
      if (
        tag === "input" ||
        tag === "textarea" ||
        tag === "select" ||
        Boolean((target as HTMLElement | null)?.isContentEditable) ||
        Boolean((activeEl as HTMLElement | null)?.isContentEditable)
      ) {
        return;
      }

      if (e.key === "u" && !e.metaKey && !e.ctrlKey && !e.altKey) {
        e.preventDefault();
        handleUndoRevision();
        return;
      }

      if ((e.key === "j" || e.key === "k") && instances.length > 0) {
        e.preventDefault();
        const dir = e.key === "j" ? 1 : -1;
        const curIdx = instances.findIndex((i) => i.instance_id === selectedInstanceId);
        const next = instances[(curIdx + dir + instances.length) % instances.length];
        setSelectedInstanceId(next.instance_id);
        if (next.cell_hint) setSelectedCellId(next.cell_hint);
        return;
      }

      if (e.key === "Enter") {
        const insideInteractive =
          Boolean(target?.closest?.(interactiveSelector)) ||
          Boolean(activeEl?.closest?.(interactiveSelector));
        if (insideInteractive) return;
        const activeInst =
          instances.find((i) => i.instance_id === selectedInstanceId) ??
          selectedPocketInstances[0];
        if (activeInst) {
          e.preventDefault();
          handleConfirmInstance(activeInst);
        }
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    handleConfirmInstance,
    handleUndoRevision,
    instances,
    isSandboxActive,
    selectedInstanceId,
    selectedPocketInstances,
  ]);

  return {
    apiOnline,
    activePreset,
    history,
    historyCursor,
    currentEntry,
    downstreamStale,
    evidenceLevel,
    modelProvenance,
    revision,
    geometry,
    instances,
    sourceImageUrl,
    extractLoading,
    uploadNotice,
    showSourceImage,
    setShowSourceImage,
    overlayOpacity,
    setOverlayOpacity,
    selectedCellId,
    setSelectedCellId,
    selectedInstanceId,
    setSelectedInstanceId,
    selectedPocketInstances,
    labeledCellIds,
    showHeatmap,
    setShowHeatmap,
    customSplitMode,
    setCustomSplitMode,
    customSplitCells,
    setCustomSplitCells,
    activeReplayStepIndex,
    setActiveReplayStepIndex,
    coderDriftStress,
    setCoderDriftStress,
    auditLoading,
    auditError,
    auditBundle,
    selectedCompareCode,
    setSelectedCompareCode,
    compareDelta,
    compareLoading,
    compareError,
    optPacketBudget,
    setOptPacketBudget,
    optAllowRelocation,
    setOptAllowRelocation,
    optLoading,
    optResult,
    optError,
    budgetTargetJoint,
    setBudgetTargetJoint,
    budgetAllowRelocation,
    setBudgetAllowRelocation,
    budgetLoading,
    budgetResult,
    budgetError,
    replayResult,
    replayLoading,
    replayError,
    visualEventId,
    setVisualEventId,
    visualConditions,
    setVisualConditions,
    visualModelId,
    setVisualModelId,
    visualLoading,
    visualResult,
    visualError,
    runLiveAudit,
    handleSelectPreset,
    handleChangeEvidenceLevel,
    handleConfirmInstance,
    handleMarkUnreadable,
    handleMarkMissing,
    handleImageUpload,
    handleRunOptimize,
    handleApplyOptimized,
    handleRunBudget,
    handleRunReplay,
    handleRunVisualTest,
    handleExportBundle,
    handleUndoRevision,
    handleJumpRevision,
  };
}
