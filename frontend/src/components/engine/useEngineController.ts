import { useCallback, useEffect, useMemo, useState } from "react";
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

export function useEngineController() {
  const [apiOnline, setApiOnline] = useState(false);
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
  const [auditBundle, setAuditBundle] = useState<ResultBundle | null>(BUNDLED_MOCK_BUNDLE);
  const [bundleDigest, setBundleDigest] = useState<string | null>(null);
  const [revisionDigest, setRevisionDigest] = useState<string | null>(null);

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

      setAuditLoading(true);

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

      try {
        const val = await postValidate({
          revision: target.revision,
          geometry: target.geometry,
          instances: target.instances,
          process_profile: target.processProfile,
        });
        setRevisionDigest(val.revision_digest);

        const plan = buildAuditPlan({
          planId: `plan-${target.revision.design_id}-${drift ? "drift" : "nominal"}`,
          coderDriftStress: drift,
          targetJointFraction: budgetTargetJoint,
        });

        const auditRes = await postAudit({
          revision: target.revision,
          geometry: target.geometry,
          instances: target.instances,
          process_profile: target.processProfile,
          plan,
          preliminary_draft: target.unknownCount > 0,
        });

        setAuditBundle(auditRes.bundle);
        setBundleDigest(auditRes.bundle_digest);
        setRevisionDigest(auditRes.revision_digest);
        setDownstreamStale(false);
      } catch {
        setAuditBundle(
          buildOfflineFallbackBundle(
            preset,
            BUNDLED_MOCK_BUNDLE,
            target.revision,
            target.geometry,
            target.instances,
          ),
        );
      } finally {
        setAuditLoading(false);
      }
    },
    [activePreset, apiOnline, budgetTargetJoint, coderDriftStress, currentEntry],
  );

  const handleSelectPreset = useCallback(
    async (code: DesignCode, forceOnline?: boolean) => {
      const online = forceOnline ?? apiOnline;
      setActivePreset(code);
      setActiveReplayStepIndex(null);
      setCustomSplitCells([]);
      setCustomSplitMode(false);
      setUploadNotice(null);
      setOptResult(null);
      setOptError(null);
      setBudgetResult(null);
      setBudgetError(null);
      setVisualResult(null);
      setVisualError(null);

      let snap = loadBundledFixture(code);
      if (online) {
        try {
          snap = await fetchFixture(code);
        } catch {
          // Keep bundled fixture fallback
        }
      }

      const initHist = makeInitialHistory(code, snap);
      setHistory(initHist);
      setHistoryCursor(0);
      setSelectedCellId(snap.instances?.[0]?.cell_hint ?? snap.geometry.cells[0]?.cell_id ?? null);
      setSelectedInstanceId(snap.instances?.[0]?.instance_id ?? null);

      const entry = initHist[0];
      await runLiveAudit(entry, coderDriftStress, code, online);

      if (online) {
        try {
          const rep = await postReplay({
            revision: entry.revision,
            geometry: entry.geometry,
            instances: entry.instances,
            plan: buildAuditPlan({ planId: `replay-${code}`, coderDriftStress }),
            traces: [buildDefaultReplayTrace(entry.geometry)],
          });
          setReplayResult(rep.results[0] ?? null);
        } catch {
          setReplayResult(code === "CG" ? BUNDLED_MOCK_BUNDLE.replay_results?.[0] ?? null : null);
        }
      } else {
        setReplayResult(code === "CG" ? BUNDLED_MOCK_BUNDLE.replay_results?.[0] ?? null : null);
      }
    },
    [apiOnline, coderDriftStress, runLiveAudit],
  );

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const h = await checkHealth();
        if (cancelled) return;
        const ready = h.status === "ok" && h.ready !== false;
        setApiOnline(ready);
        if (ready) {
          let snap = loadBundledFixture("CG");
          try {
            snap = await fetchFixture("CG");
          } catch {
            // Keep bundled CG
          }
          if (cancelled) return;
          const initHist = makeInitialHistory("CG", snap);
          setHistory(initHist);
          setHistoryCursor(0);
          const entry = initHist[0];
          await runLiveAudit(entry, false, "CG", true);
          try {
            const cmp = await fetchCompare("CGJ", "CG");
            if (!cancelled) setCompareDelta(cmp);
          } catch {
            // Ignore prefetch failure
          }
          try {
            const rep = await postReplay({
              revision: entry.revision,
              geometry: entry.geometry,
              instances: entry.instances,
              plan: buildAuditPlan({ planId: "replay-cg-init", coderDriftStress: false }),
              traces: [buildDefaultReplayTrace(entry.geometry)],
            });
            if (!cancelled) setReplayResult(rep.results[0] ?? null);
          } catch {
            // Keep bundled fallback
          }
        }
      } catch {
        if (!cancelled) setApiOnline(false);
      }
    })();
    return () => {
      cancelled = true;
    };
    // Run once on mount
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!apiOnline) {
      setCompareDelta(null);
      setCompareError(null);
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
      return;
    }
    let cancelled = false;
    setCompareLoading(true);
    setCompareError(null);
    fetchCompare(selectedCompareCode, "CG")
      .then((delta) => {
        if (!cancelled) setCompareDelta(delta);
      })
      .catch((err) => {
        if (!cancelled) {
          setCompareError(err instanceof ApiError ? err.detail : String(err));
          setCompareDelta(null);
        }
      })
      .finally(() => {
        if (!cancelled) setCompareLoading(false);
      });
    return () => {
      cancelled = true;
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
    (inst: Instance) => {
      mutateInstance(inst.instance_id, `Confirmed ${FIELD_PLAIN_LABELS[inst.type]}`, {
        observation_state: "visible",
        review_state: "confirmed",
        raw: inst.raw || inst.approved_value_ref || "Verified",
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
      const mimeType: "image/jpeg" | "image/png" =
        file.type === "image/jpeg" ? "image/jpeg" : "image/png";

      const dataUrl = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result));
        reader.onerror = () => reject(new Error("Could not read image file"));
        reader.readAsDataURL(file);
      });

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
        const res = await postExtract({
          design_id: revision.design_id,
          product_id: revision.product_id,
          source_authorized: true,
          source_permission: "authorized_synthetic_upload",
          image_base64: base64,
          mime_type: mimeType,
          view_id: "foil-upload-1",
          allow_fallback_neon: true,
        });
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
        const msg = err instanceof ApiError ? err.detail : String(err);
        pushRevision(`Uploaded ${file.name}`, () => ({
          sourceImageUrl: dataUrl,
          revisionUpdates: { evidence_level: "photo_audit" },
        }));
        setShowSourceImage(true);
        setUploadNotice(`Photo mounted for manual review (${sanitizeTranscribedText(msg)})`);
      } finally {
        setExtractLoading(false);
      }
    },
    [apiOnline, instances, pushRevision, revision.design_id, revision.product_id],
  );

  // Automatic fresh audit handshake before optimization
  const handleRunOptimize = useCallback(async () => {
    if (!apiOnline || evidenceLevel === "photo_audit" || !processProfile) return;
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

      const freshAudit = await postAudit({
        revision,
        geometry,
        instances,
        process_profile: targetProfile,
        plan: targetPlan,
      });
      setBundleDigest(freshAudit.bundle_digest);
      setRevisionDigest(freshAudit.revision_digest);

      const optRes = await postOptimize({
        revision,
        geometry,
        instances,
        process_profile: targetProfile,
        plan: targetPlan,
        audit_digest: freshAudit.bundle_digest,
        objective_override: "stable_joint",
        allow_relocation: optAllowRelocation,
      });
      setOptResult(optRes);
    } catch (err) {
      setOptError(err instanceof ApiError ? err.detail : String(err));
    } finally {
      setOptLoading(false);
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
    setBudgetLoading(true);
    setBudgetError(null);
    setBudgetResult(null);

    try {
      const budgetPlan = buildAuditPlan({
        planId: `budget-${revision.design_id}-${Math.round(budgetTargetJoint * 100)}`,
        coderDriftStress,
        targetJointFraction: budgetTargetJoint,
      });

      const freshAudit = await postAudit({
        revision,
        geometry,
        instances,
        process_profile: processProfile,
        plan: budgetPlan,
      });
      setBundleDigest(freshAudit.bundle_digest);
      setRevisionDigest(freshAudit.revision_digest);

      const res = await postBudget({
        revision,
        geometry,
        instances,
        process_profile: processProfile,
        plan: budgetPlan,
        audit_digest: freshAudit.bundle_digest,
        target_joint_fraction: budgetTargetJoint,
        max_extra_copies: 3,
        allow_relocation: budgetAllowRelocation,
      });
      setBudgetResult(res);
    } catch (err) {
      setBudgetError(err instanceof ApiError ? err.detail : String(err));
    } finally {
      setBudgetLoading(false);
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
    setReplayLoading(true);
    setReplayError(null);
    try {
      const res = await postReplay({
        revision,
        geometry,
        instances,
        plan: buildAuditPlan({ planId: `replay-${revision.design_id}`, coderDriftStress }),
        traces: [buildDefaultReplayTrace(geometry)],
      });
      setReplayResult(res.results[0] ?? null);
      setActiveReplayStepIndex(res.results[0]?.steps[0]?.step_index ?? null);
    } catch (err) {
      setReplayError(err instanceof ApiError ? err.detail : String(err));
    } finally {
      setReplayLoading(false);
    }
  }, [apiOnline, coderDriftStress, geometry, instances, revision]);

  const handleRunVisualTest = useCallback(async () => {
    if (!apiOnline || visualConditions.length === 0) return;
    setVisualLoading(true);
    setVisualError(null);
    try {
      const res = await postVisualTest({
        revision,
        geometry,
        instances,
        event_ids: [visualEventId],
        conditions: [...visualConditions],
        render_dpi: 300,
        seed: 42,
        model_id: visualModelId,
      });
      setVisualResult(res);
    } catch (err) {
      setVisualError(err instanceof ApiError ? err.detail : String(err));
    } finally {
      setVisualLoading(false);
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
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName?.toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select" || target?.isContentEditable) {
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

      if (e.key === "Enter" && tag !== "button" && tag !== "a") {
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
  }, [handleConfirmInstance, handleUndoRevision, instances, selectedInstanceId, selectedPocketInstances]);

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
