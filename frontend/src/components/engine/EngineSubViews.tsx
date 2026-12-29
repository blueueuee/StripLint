import { Check, Loader2, Lock } from "lucide-react";
import type {
  BudgetResponse,
  DesignDelta,
  EvidenceLevel,
  OptimizeResponse,
  ReplayTraceResult,
  ScarcityBound,
  VisualTestResponse,
} from "@shared/striplint";
import {
  sanitizeTranscribedText,
  type RevisionHistoryEntry,
} from "@/components/engine/engineHelpers";
import {
  DESIGN_ORDER,
  STRIP_2X5_TOTALS,
  VERIFIED_DESIGNS,
  type DesignCode,
} from "@/lib/benchmarks";
import { cn, formatPct } from "@/lib/utils";

export type VisualCondition = "clean" | "blur" | "glare" | "perspective" | "combined";

/* -------------------------------------------------------------------------- */
/*  1. Compare                                                                */
/* -------------------------------------------------------------------------- */

export interface CompareViewProps {
  activePreset: DesignCode;
  onSelectLayout: (code: DesignCode) => void;
  compareDelta: DesignDelta | null;
  compareLoading: boolean;
  compareError: string | null;
  onHighlightEventId: (eid: string) => void;
}

export function CompareView({
  activePreset,
  onSelectLayout,
  compareDelta,
  compareLoading,
  compareError,
  onHighlightEventId,
}: CompareViewProps) {
  const activeRow = VERIFIED_DESIGNS[activePreset];

  return (
    <div className="space-y-6">
      <div className="overflow-x-auto">
        <table className="w-full min-w-[640px] border-collapse text-left text-sm">
          <thead>
            <tr className="border-b border-[#1E222B] text-xs font-normal text-[#788190]">
              <th className="py-3 pr-4 font-normal">Layout</th>
              <th className="px-4 py-3 text-right font-normal">Safe cuts</th>
              <th className="px-4 py-3 text-right font-normal">Cut piece</th>
              <th className="px-4 py-3 text-right font-normal">Pairs</th>
              <th className="px-4 py-3 text-right font-normal">Change vs CG</th>
              <th className="py-3 pl-4 font-normal">Verdict</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#1E222B]">
            {DESIGN_ORDER.map((code) => {
              const row = VERIFIED_DESIGNS[code];
              const isActive = activePreset === code;
              const pairDropped = row.pairs < VERIFIED_DESIGNS.CG.pairs;
              const outDropped = row.connectedOutgoing < VERIFIED_DESIGNS.CG.connectedOutgoing;

              return (
                <tr
                  key={code}
                  onClick={() => onSelectLayout(code)}
                  className={cn(
                    "cursor-pointer transition-colors",
                    isActive ? "bg-[#101217]" : "hover:bg-[#101217]/60",
                  )}
                >
                  <td className="py-3.5 pr-4">
                    <span
                      className={cn(
                        "font-mono-tech font-medium",
                        isActive ? "text-[#F5E6C4]" : "text-[#F5F6F7]",
                      )}
                    >
                      {row.code}
                    </span>
                    <span className="ml-2 text-xs text-[#788190]">
                      {row.packets} {row.packets === 1 ? "label" : "labels"}
                    </span>
                  </td>
                  <td className="px-4 py-3.5 text-right font-mono-tech tabular-nums text-[#F5F6F7]">
                    {row.connectedJoint} / {STRIP_2X5_TOTALS.allConnectedEvents}{" "}
                    <span className="text-xs text-[#788190]">({row.connectedJointPct})</span>
                  </td>
                  <td
                    className={cn(
                      "px-4 py-3.5 text-right font-mono-tech tabular-nums",
                      outDropped ? "text-[#F28B8D]" : "text-[#A5AEBC]",
                    )}
                  >
                    {row.connectedOutgoing} / {STRIP_2X5_TOTALS.allConnectedEvents}
                  </td>
                  <td
                    className={cn(
                      "px-4 py-3.5 text-right font-mono-tech tabular-nums",
                      pairDropped ? "text-[#F28B8D]" : "text-[#A5AEBC]",
                    )}
                  >
                    {row.pairs} / {STRIP_2X5_TOTALS.adjacentPairs}
                  </td>
                  <td className="px-4 py-3.5 text-right font-mono-tech tabular-nums">
                    {code === "CG" ? (
                      <span className="text-[#788190]">Baseline</span>
                    ) : (
                      <span className={row.acceptedUnderFloors ? "text-[#D4B475]" : "text-[#F28B8D]"}>
                        +{row.jointGainedVsCg}, -{row.jointLostVsCg}
                      </span>
                    )}
                  </td>
                  <td className="py-3.5 pl-4 text-xs">
                    {row.status === "baseline" ? (
                      <span className="text-[#A5AEBC]">Reference baseline</span>
                    ) : row.acceptedUnderFloors ? (
                      <span className="text-[#D4B475]">
                        {row.jointLostVsCg === 0 ? "Best addition, 0 lost" : "Highest total, 4 lost"}
                      </span>
                    ) : (
                      <span className="text-[#F28B8D]">
                        {pairDropped ? "Rejected, pair drop" : "Rejected, cut piece drop"}
                      </span>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Quiet individual cut diff for active candidate */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-t border-[#1E222B] pt-4 text-xs text-[#788190]">
        {activePreset === "CG" ? (
          <span>Click any row above to load that layout on the strip and inspect changed cuts</span>
        ) : compareLoading ? (
          <span className="inline-flex items-center gap-2">
            <Loader2 className="h-4 w-4 animate-spin" strokeWidth={1.5} />
            <span>Loading cut changes vs CG</span>
          </span>
        ) : compareError ? (
          <span className="text-[#F28B8D]">{sanitizeTranscribedText(compareError)}</span>
        ) : (
          <div className="space-y-3">
            <div className="text-[#A5AEBC]">
              CG to {activePreset}:{" "}
              <span className="font-mono-tech tabular-nums text-[#D4B475]">
                +{compareDelta?.joint_gained_ids?.length ?? activeRow.jointGainedVsCg} gained
              </span>
              {", "}
              <span
                className={cn(
                  "font-mono-tech tabular-nums",
                  (compareDelta?.joint_lost_ids?.length ?? activeRow.jointLostVsCg) > 0
                    ? "text-[#F28B8D]"
                    : "text-[#A5AEBC]",
                )}
              >
                {compareDelta?.joint_lost_ids?.length ?? activeRow.jointLostVsCg} lost
              </span>
            </div>

            {compareDelta &&
              ((compareDelta.joint_lost_ids?.length ?? 0) > 0 ||
                (compareDelta.joint_gained_ids?.length ?? 0) > 0) && (
                <div className="flex flex-wrap gap-x-3 gap-y-1.5 font-mono-tech text-xs">
                  {(compareDelta.joint_lost_ids ?? []).slice(0, 10).map((eid) => (
                    <button
                      key={`lost-${eid}`}
                      type="button"
                      onClick={() => onHighlightEventId(eid)}
                      className="text-[#F28B8D] underline decoration-[#D9383A]/50 underline-offset-4 transition-colors hover:text-[#F5F6F7]"
                    >
                      Lost {eid.replace(/^evt-/, "")}
                    </button>
                  ))}
                  {(compareDelta.joint_gained_ids ?? []).slice(0, 12).map((eid) => (
                    <button
                      key={`gain-${eid}`}
                      type="button"
                      onClick={() => onHighlightEventId(eid)}
                      className="text-[#D4B475] underline decoration-[#7A6132] underline-offset-4 transition-colors hover:text-[#F5E6C4]"
                    >
                      Gained {eid.replace(/^evt-/, "")}
                    </button>
                  ))}
                </div>
              )}
          </div>
        )}
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/*  2. Optimize                                                               */
/* -------------------------------------------------------------------------- */

export interface OptimizeViewProps {
  apiOnline: boolean;
  evidenceLevel: EvidenceLevel;
  onSwitchToSimulation: () => void;
  optPacketBudget: number;
  onChangeOptPacketBudget: (n: number) => void;
  optAllowRelocation: boolean;
  onChangeOptAllowRelocation: (next: boolean) => void;
  onRunOptimize: () => void;
  optLoading: boolean;
  optResult: OptimizeResponse | null;
  optError: string | null;
  onApplyOptimized: () => void;
}

export function OptimizeView({
  apiOnline,
  evidenceLevel,
  onSwitchToSimulation,
  optPacketBudget,
  onChangeOptPacketBudget,
  optAllowRelocation,
  onChangeOptAllowRelocation,
  onRunOptimize,
  optLoading,
  optResult,
  optError,
  onApplyOptimized,
}: OptimizeViewProps) {
  const isPhotoAudit = evidenceLevel === "photo_audit";
  const winnerCells = optResult?.selected_instances
    ? Array.from(
        new Set(
          optResult.selected_instances
            .map((i) => i.cell_hint)
            .filter((c): c is string => Boolean(c)),
        ),
      ).sort()
    : [];

  if (isPhotoAudit) {
    return (
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#1E222B] pb-6">
        <div className="flex items-start gap-3 text-sm text-[#A5AEBC]">
          <Lock className="mt-0.5 h-4 w-4 shrink-0 text-[#788190]" strokeWidth={1.5} />
          <span>
            Layout search is disabled in Photo audit (read-only) mode. Switch to Design simulation to search pocket placements.
          </span>
        </div>
        <button
          type="button"
          onClick={onSwitchToSimulation}
          className="text-sm font-medium text-[#D4B475] transition-colors hover:text-[#F5E6C4]"
        >
          Switch to Design simulation
        </button>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-6 border-b border-[#1E222B] pb-6">
        <div className="flex flex-wrap items-center gap-6">
          <div className="flex items-center gap-4 text-sm">
            <span className="text-[#788190]">Labels</span>
            {[2, 3].map((n) => {
              const active = optPacketBudget === n;
              return (
                <button
                  key={n}
                  type="button"
                  onClick={() => onChangeOptPacketBudget(n)}
                  className={cn(
                    "border-b-2 pb-1 font-mono-tech text-sm tabular-nums transition-colors",
                    active
                      ? "border-[#D4B475] font-medium text-[#F5E6C4]"
                      : "border-transparent text-[#788190] hover:text-[#F5F6F7]",
                  )}
                >
                  {n}
                </button>
              );
            })}
          </div>

          <label className="inline-flex cursor-pointer items-center gap-2 text-sm text-[#A5AEBC]">
            <input
              type="checkbox"
              checked={optAllowRelocation}
              onChange={(e) => onChangeOptAllowRelocation(e.target.checked)}
              className="h-4 w-4 rounded accent-[#D4B475]"
            />
            <span>Allow moving labels</span>
          </label>
        </div>

        <button
          type="button"
          onClick={onRunOptimize}
          disabled={optLoading || !apiOnline}
          className="inline-flex items-center gap-2 rounded-lg bg-[#D4B475] px-4 py-2 text-sm font-medium text-[#090A0D] transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
        >
          {optLoading && <Loader2 className="h-4 w-4 animate-spin" strokeWidth={1.5} />}
          <span>{apiOnline ? "Find best layout" : "Backend offline"}</span>
        </button>
      </div>

      {optError && <p className="text-sm text-[#F28B8D]">{sanitizeTranscribedText(optError)}</p>}

      {optResult && (
        <div className="flex flex-wrap items-center justify-between gap-6 py-2">
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center gap-4">
              <span className="font-mono-tech text-lg font-medium text-[#F5E6C4]">
                {winnerCells.length > 0 ? winnerCells.join(", ") : "No feasible layout"}
              </span>
              {optResult.independent_check_passed && (
                <span className="inline-flex items-center gap-1.5 text-xs text-[#D4B475]">
                  <Check className="h-4 w-4" strokeWidth={1.5} />
                  <span>Verified</span>
                </span>
              )}
            </div>
            {optResult.bundle?.population_summary?.all_connected && (
              <p className="text-sm text-[#A5AEBC]">
                Safe cuts reach{" "}
                <span className="font-mono-tech tabular-nums text-[#F5F6F7]">
                  {optResult.bundle.population_summary.all_connected.joint_successes} /{" "}
                  {optResult.bundle.population_summary.all_connected.total_events}
                </span>{" "}
                (
                {formatPct(
                  optResult.bundle.population_summary.all_connected.joint_successes,
                  optResult.bundle.population_summary.all_connected.total_events,
                )}
                ), with {optResult.delta?.joint_gained_ids?.length ?? 0} gained and{" "}
                {optResult.delta?.joint_lost_ids?.length ?? 0} lost
              </p>
            )}
            {optResult.failure_reason && (
              <p className="text-sm text-[#F28B8D]">
                {sanitizeTranscribedText(optResult.failure_reason)}
              </p>
            )}
          </div>

          {winnerCells.length > 0 && (
            <button
              type="button"
              onClick={onApplyOptimized}
              className="text-sm font-medium text-[#D4B475] underline decoration-[#7A6132] underline-offset-4 transition-colors hover:text-[#F5E6C4]"
            >
              Apply to strip
            </button>
          )}
        </div>
      )}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/*  3. Budget                                                                 */
/* -------------------------------------------------------------------------- */

export interface BudgetViewProps {
  apiOnline: boolean;
  evidenceLevel: EvidenceLevel;
  onSwitchToSimulation: () => void;
  targetJointFraction: number;
  onChangeTargetJointFraction: (v: number) => void;
  allowRelocation: boolean;
  onChangeAllowRelocation: (v: boolean) => void;
  onRunBudget: () => void;
  loading: boolean;
  result: BudgetResponse | null;
  fallbackScarcity: ScarcityBound | null;
  error: string | null;
}

export function BudgetView({
  apiOnline,
  evidenceLevel,
  onSwitchToSimulation,
  targetJointFraction,
  onChangeTargetJointFraction,
  allowRelocation,
  onChangeAllowRelocation,
  onRunBudget,
  loading,
  result,
  fallbackScarcity,
  error,
}: BudgetViewProps) {
  const isPhotoAudit = evidenceLevel === "photo_audit";
  const scarcity = result?.scarcity_bound ?? fallbackScarcity;
  const frontier = result?.frontier ?? [];

  if (isPhotoAudit) {
    return (
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#1E222B] pb-6">
        <div className="flex items-start gap-3 text-sm text-[#A5AEBC]">
          <Lock className="mt-0.5 h-4 w-4 shrink-0 text-[#788190]" strokeWidth={1.5} />
          <span>
            Extra-label budget calculations are disabled in Photo audit (read-only) mode. Switch to Design simulation to estimate label additions.
          </span>
        </div>
        <button
          type="button"
          onClick={onSwitchToSimulation}
          className="text-sm font-medium text-[#D4B475] transition-colors hover:text-[#F5E6C4]"
        >
          Switch to Design simulation
        </button>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-6 border-b border-[#1E222B] pb-6">
        <div className="flex flex-wrap items-center gap-6">
          <div className="flex items-center gap-4">
            <label htmlFor="budget-slider" className="text-sm text-[#A5AEBC]">
              Target safe cuts
            </label>
            <input
              id="budget-slider"
              type="range"
              min={0.35}
              max={0.9}
              step={0.05}
              value={targetJointFraction}
              onChange={(e) => onChangeTargetJointFraction(Number(e.target.value))}
              className="w-40 accent-[#D4B475]"
            />
            <span className="w-10 font-mono-tech text-sm font-medium tabular-nums text-[#F5E6C4]">
              {Math.round(targetJointFraction * 100)}%
            </span>
          </div>

          <label className="inline-flex cursor-pointer items-center gap-2 text-sm text-[#A5AEBC]">
            <input
              type="checkbox"
              checked={allowRelocation}
              onChange={(e) => onChangeAllowRelocation(e.target.checked)}
              className="h-4 w-4 rounded accent-[#D4B475]"
            />
            <span>Allow moving labels</span>
          </label>
        </div>

        <button
          type="button"
          onClick={onRunBudget}
          disabled={loading || !apiOnline}
          className="inline-flex items-center gap-2 rounded-lg bg-[#D4B475] px-4 py-2 text-sm font-medium text-[#090A0D] transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
        >
          {loading && <Loader2 className="h-4 w-4 animate-spin" strokeWidth={1.5} />}
          <span>{apiOnline ? "Calculate" : "Backend offline"}</span>
        </button>
      </div>

      {error && <p className="text-sm text-[#F28B8D]">{sanitizeTranscribedText(error)}</p>}

      {scarcity && (
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-baseline justify-between gap-2 text-sm">
            <span className="text-[#788190]">Current ceiling</span>
            <span
              className={cn(
                "font-mono-tech tabular-nums",
                scarcity.rules_out_target ? "text-[#F28B8D]" : "text-[#D4B475]",
              )}
            >
              {scarcity.max_joint_events_by_count} / {scarcity.total_events} (
              {formatPct(scarcity.max_joint_events_by_count, scarcity.total_events)})
            </span>
          </div>
          <p className="text-sm text-[#A5AEBC]">{sanitizeTranscribedText(scarcity.explanation)}</p>
          {result?.diagnostic_message && (
            <p className="text-sm text-[#F5E6C4]">
              {sanitizeTranscribedText(result.diagnostic_message)}
            </p>
          )}
        </div>
      )}

      {frontier.length > 0 && (
        <div className="overflow-x-auto border-t border-[#1E222B] pt-4">
          <table className="w-full min-w-[520px] border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-[#1E222B] text-xs font-normal text-[#788190]">
                <th className="py-2 pr-4 font-normal">Extra labels</th>
                <th className="px-4 py-2 text-right font-normal">Extra area</th>
                <th className="px-4 py-2 text-right font-normal">Safe cuts</th>
                <th className="px-4 py-2 text-right font-normal">Cut piece</th>
                <th className="py-2 pl-4 font-normal">Pockets</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1E222B] font-mono-tech tabular-nums">
              {frontier.map((pt, idx) => (
                <tr key={`${pt.extra_copies}-${idx}`}>
                  <td className="py-3 pr-4 font-medium text-[#F5E6C4]">+{pt.extra_copies}</td>
                  <td className="px-4 py-3 text-right text-[#A5AEBC]">
                    +{pt.extra_area_mm2.toFixed(0)} mm²
                  </td>
                  <td className="px-4 py-3 text-right text-[#F5F6F7]">
                    {(pt.achieved_joint_fraction * 100).toFixed(2)}%
                  </td>
                  <td className="px-4 py-3 text-right text-[#A5AEBC]">
                    {(pt.achieved_outgoing_fraction * 100).toFixed(2)}%
                  </td>
                  <td className="py-3 pl-4 text-[#F5F6F7]">
                    {(pt.selected_cells ?? []).join(", ") || "None"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/*  4. Replay                                                                 */
/* -------------------------------------------------------------------------- */

export interface ReplayViewProps {
  apiOnline: boolean;
  replayResult: ReplayTraceResult | null;
  activeStepIndex: number | null;
  onSelectStepIndex: (stepIndex: number | null) => void;
  onRunReplay: () => void;
  loading: boolean;
  error: string | null;
}

export function ReplayView({
  apiOnline,
  replayResult,
  activeStepIndex,
  onSelectStepIndex,
  onRunReplay,
  loading,
  error,
}: ReplayViewProps) {
  const steps = replayResult?.steps ?? [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#1E222B] pb-4">
        <div className="flex flex-wrap items-center gap-6">
          {steps.map((step) => {
            const active = activeStepIndex === step.step_index;
            const failed = !step.outgoing_complete || step.stock_complete === false;
            return (
              <button
                key={step.step_index}
                type="button"
                onClick={() => onSelectStepIndex(active ? null : step.step_index)}
                className={cn(
                  "border-b-2 pb-1 font-mono-tech text-sm tabular-nums transition-colors",
                  active
                    ? "border-[#D4B475] font-medium text-[#F5E6C4]"
                    : failed
                      ? "border-transparent text-[#F28B8D] hover:text-[#F5F6F7]"
                      : "border-transparent text-[#A5AEBC] hover:text-[#F5F6F7]",
                )}
              >
                {step.step_index}. {step.outgoing_cells.join("")}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-4 text-xs">
          {activeStepIndex != null && (
            <button
              type="button"
              onClick={() => onSelectStepIndex(null)}
              className="text-[#788190] transition-colors hover:text-[#F5F6F7]"
            >
              Clear step
            </button>
          )}
          <button
            type="button"
            onClick={onRunReplay}
            disabled={loading || !apiOnline}
            className="inline-flex items-center gap-2 font-medium text-[#D4B475] transition-colors hover:text-[#F5E6C4] disabled:opacity-40"
          >
            {loading && <Loader2 className="h-4 w-4 animate-spin" strokeWidth={1.5} />}
            <span>{apiOnline ? "Run sequence" : "Sample sequence"}</span>
          </button>
        </div>
      </div>

      {error && <p className="text-sm text-[#F28B8D]">{sanitizeTranscribedText(error)}</p>}

      {replayResult && (
        <div className="space-y-4">
          <div className="overflow-x-auto">
            <table className="w-full min-w-[560px] border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-[#1E222B] text-xs font-normal text-[#788190]">
                  <th className="py-2 pr-4 font-normal">Step</th>
                  <th className="px-4 py-2 font-normal">Cut piece</th>
                  <th className="px-4 py-2 font-normal">Leftover</th>
                  <th className="px-4 py-2 font-normal">Outcome</th>
                  <th className="py-2 pl-4 text-right font-normal">Unlabeled pills</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1E222B]">
                {steps.map((step) => {
                  const active = activeStepIndex === step.step_index;
                  const leftover =
                    (step.remaining_stock_groups ?? []).length > 0
                      ? (step.remaining_stock_groups ?? []).map((g) => g.join("")).join(", ")
                      : "Finished";
                  const ok = step.outgoing_complete && step.stock_complete !== false;
                  return (
                    <tr
                      key={step.step_index}
                      onClick={() => onSelectStepIndex(step.step_index)}
                      className={cn(
                        "cursor-pointer transition-colors",
                        active ? "bg-[#101217]" : "hover:bg-[#101217]/60",
                      )}
                    >
                      <td className="py-3 pr-4 font-mono-tech tabular-nums text-[#788190]">
                        {step.step_index}
                      </td>
                      <td className="px-4 py-3 font-mono-tech font-medium text-[#F5F6F7]">
                        {step.outgoing_cells.join("")}
                      </td>
                      <td className="px-4 py-3 font-mono-tech text-[#A5AEBC]">{leftover}</td>
                      <td className="px-4 py-3 text-xs">
                        {ok ? (
                          <span className="text-[#D4B475]">Both sides labeled</span>
                        ) : !step.outgoing_complete ? (
                          <span className="text-[#F28B8D]">Cut piece missing labels</span>
                        ) : (
                          <span className="text-[#F28B8D]">Leftover unlabeled</span>
                        )}
                      </td>
                      <td
                        className={cn(
                          "py-3 pl-4 text-right font-mono-tech tabular-nums",
                          (step.incomplete_stock_units ?? 0) > 0
                            ? "font-medium text-[#F28B8D]"
                            : "text-[#788190]",
                        )}
                      >
                        {step.incomplete_stock_units ?? 0}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <p className="text-xs text-[#788190]">
            Peak unlabeled pile:{" "}
            <span className="font-mono-tech tabular-nums text-[#F28B8D]">
              {replayResult.peak_incomplete_stock_units} pills
            </span>{" "}
            ({replayResult.complete_issues} of {replayResult.total_issues} cuts fully labeled)
          </p>
        </div>
      )}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/*  5. More (Evidence mode, Drift stress, History, Provenance, Visual check)  */
/* -------------------------------------------------------------------------- */

export interface MoreViewProps {
  apiOnline: boolean;
  evidenceLevel: EvidenceLevel;
  onChangeEvidenceLevel: (level: EvidenceLevel) => void;
  coderDriftStress: boolean;
  onToggleCoderDrift: (next: boolean) => void;
  modelProvenance: string;
  history: readonly RevisionHistoryEntry[];
  historyCursor: number;
  onJumpRevision: (idx: number) => void;
  onUndoRevision: () => void;
  availableEventIds: readonly string[];
  visualEventId: string;
  onChangeVisualEventId: (eid: string) => void;
  visualConditions: readonly VisualCondition[];
  onToggleVisualCondition: (cond: VisualCondition) => void;
  visualModelId: string;
  onChangeVisualModelId: (m: string) => void;
  onRunVisualTest: () => void;
  visualLoading: boolean;
  visualResult: VisualTestResponse | null;
  visualError: string | null;
}

const EVIDENCE_CHOICES: readonly { value: EvidenceLevel; label: string }[] = [
  { value: "design_simulation", label: "Design simulation" },
  { value: "photo_audit", label: "Photo audit (read-only)" },
  { value: "engineering_evaluation", label: "Engineering evaluation" },
];

const VISUAL_CONDITIONS: readonly VisualCondition[] = [
  "clean",
  "blur",
  "glare",
  "perspective",
  "combined",
];

export function MoreView({
  apiOnline,
  evidenceLevel,
  onChangeEvidenceLevel,
  coderDriftStress,
  onToggleCoderDrift,
  modelProvenance,
  history,
  historyCursor,
  onJumpRevision,
  onUndoRevision,
  availableEventIds,
  visualEventId,
  onChangeVisualEventId,
  visualConditions,
  onToggleVisualCondition,
  visualModelId,
  onChangeVisualModelId,
  onRunVisualTest,
  visualLoading,
  visualResult,
  visualError,
}: MoreViewProps) {
  return (
    <div className="divide-y divide-[#1E222B]">
      {/* Evidence mode */}
      <div className="flex flex-wrap items-center justify-between gap-4 py-5 first:pt-0">
        <div>
          <div className="text-sm text-[#F5F6F7]">Evidence mode</div>
          <div className="mt-0.5 text-xs text-[#788190]">
            Photo audit locks placement search and extra-label budget calculations
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-5 text-sm">
          {EVIDENCE_CHOICES.map((opt) => {
            const active = evidenceLevel === opt.value;
            return (
              <button
                key={opt.value}
                type="button"
                onClick={() => onChangeEvidenceLevel(opt.value)}
                className={cn(
                  "border-b-2 pb-1 text-xs transition-colors",
                  active
                    ? "border-[#D4B475] font-medium text-[#F5E6C4]"
                    : "border-transparent text-[#788190] hover:text-[#F5F6F7]",
                )}
              >
                {opt.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Print drift stress test */}
      <div className="flex flex-wrap items-center justify-between gap-4 py-5">
        <div>
          <div className="text-sm text-[#F5F6F7]">Print drift stress test</div>
          <div className="mt-0.5 text-xs text-[#788190]">
            Simulate up to 1.8 mm coder shift and 1.25 mm cut edge loss band
          </div>
        </div>
        <label className="inline-flex cursor-pointer items-center gap-2 text-sm text-[#A5AEBC]">
          <input
            type="checkbox"
            checked={coderDriftStress}
            onChange={(e) => onToggleCoderDrift(e.target.checked)}
            className="h-4 w-4 rounded accent-[#D4B475]"
          />
          <span>{coderDriftStress ? "Enabled" : "Off"}</span>
        </label>
      </div>

      {/* Model provenance (read-only) */}
      <div className="flex flex-wrap items-center justify-between gap-4 py-5">
        <div>
          <div className="text-sm text-[#F5F6F7]">Model provenance</div>
          <div className="mt-0.5 text-xs text-[#788190]">Read-only source recorded on the current strip</div>
        </div>
        <span className="font-mono-tech text-xs text-[#A5AEBC]">
          {sanitizeTranscribedText(modelProvenance)}
        </span>
      </div>

      {/* Revision history and undo */}
      <div className="space-y-3 py-5">
        <div className="flex items-center justify-between">
          <div className="text-sm text-[#F5F6F7]">Revision history and undo</div>
          <button
            type="button"
            onClick={onUndoRevision}
            disabled={historyCursor <= 0}
            className="text-xs text-[#D4B475] transition-colors hover:text-[#F5E6C4] disabled:opacity-35"
          >
            Undo last edit
          </button>
        </div>
        <div className="flex flex-wrap gap-x-5 gap-y-2 text-xs">
          {history.map((entry, idx) => {
            const active = idx === historyCursor;
            return (
              <button
                key={`${entry.revision.revision_id}-${idx}`}
                type="button"
                onClick={() => onJumpRevision(idx)}
                className={cn(
                  "border-b pb-0.5 transition-colors",
                  active
                    ? "border-[#D4B475] text-[#F5E6C4]"
                    : "border-transparent text-[#788190] hover:text-[#A5AEBC]",
                )}
              >
                <span className="font-mono-tech">v{entry.revisionIndex}</span>{" "}
                {sanitizeTranscribedText(entry.label)}
              </button>
            );
          })}
        </div>
      </div>

      {/* Blind photo check */}
      <div className="space-y-4 py-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <div className="text-sm text-[#F5F6F7]">Blind photo check</div>
            <div className="mt-0.5 text-xs text-[#788190]">
              Compare model reading against geometry completeness without altering geometry scores
            </div>
          </div>
          <button
            type="button"
            onClick={onRunVisualTest}
            disabled={visualLoading || !apiOnline || visualConditions.length === 0}
            className="inline-flex items-center gap-2 rounded-lg border border-[#2E3442] bg-[#101217] px-3.5 py-1.5 text-xs font-medium text-[#F5F6F7] transition-colors hover:border-[#D4B475] disabled:cursor-not-allowed disabled:opacity-40"
          >
            {visualLoading && <Loader2 className="h-4 w-4 animate-spin" strokeWidth={1.5} />}
            <span>{apiOnline ? "Run check" : "Backend offline"}</span>
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-5 text-xs">
          <div className="flex items-center gap-2">
            <span className="text-[#788190]">Cut</span>
            <select
              value={visualEventId}
              onChange={(e) => onChangeVisualEventId(e.target.value)}
              className="rounded border border-[#1E222B] bg-[#101217] px-2 py-1 font-mono-tech text-xs text-[#F5F6F7]"
            >
              {availableEventIds.map((eid) => (
                <option key={eid} value={eid}>
                  {eid.replace(/^evt-/, "")}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-2">
            <span className="text-[#788190]">Model</span>
            <select
              value={visualModelId}
              onChange={(e) => onChangeVisualModelId(e.target.value)}
              className="rounded border border-[#1E222B] bg-[#101217] px-2 py-1 font-mono-tech text-xs text-[#F5F6F7]"
            >
              <option value="gemini-helium">gemini-helium</option>
              <option value="gemini-4-neon">gemini-4-neon</option>
            </select>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            {VISUAL_CONDITIONS.map((cond) => {
              const active = visualConditions.includes(cond);
              return (
                <button
                  key={cond}
                  type="button"
                  onClick={() => onToggleVisualCondition(cond)}
                  className={cn(
                    "border-b pb-0.5 capitalize transition-colors",
                    active
                      ? "border-[#D4B475] text-[#F5E6C4]"
                      : "border-transparent text-[#788190] hover:text-[#A5AEBC]",
                  )}
                >
                  {cond}
                </button>
              );
            })}
          </div>
        </div>

        {visualError && <p className="text-xs text-[#F28B8D]">{sanitizeTranscribedText(visualError)}</p>}

        {visualResult && (visualResult.trials?.length ?? 0) > 0 && (
          <div className="overflow-x-auto pt-2">
            <table className="w-full min-w-[560px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[#1E222B] text-[#788190]">
                  <th className="py-2 pr-4 font-normal">Fragment</th>
                  <th className="px-4 py-2 font-normal">Condition</th>
                  <th className="px-4 py-2 font-normal">Geometry</th>
                  <th className="px-4 py-2 font-normal">Model reading</th>
                  <th className="py-2 pl-4 font-normal">Transcript</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1E222B]">
                {(visualResult.trials ?? []).map((t) => (
                  <tr key={t.trial_id}>
                    <td className="py-2.5 pr-4 font-mono-tech text-[#F5F6F7]">
                      {sanitizeTranscribedText(t.event_id).replace(/^evt-/, "")} ({t.piece_role})
                    </td>
                    <td className="px-4 py-2.5 capitalize text-[#A5AEBC]">
                      {sanitizeTranscribedText(t.condition ?? "clean")}
                    </td>
                    <td className="px-4 py-2.5">
                      <span className={t.geometry_complete ? "text-[#D4B475]" : "text-[#F28B8D]"}>
                        {t.geometry_complete ? "Complete" : "Incomplete"}
                      </span>
                    </td>
                    <td className="px-4 py-2.5 text-[#A5AEBC]">
                      {sanitizeTranscribedText(t.recognition_outcome.replace(/_/g, " "))}
                    </td>
                    <td className="max-w-[220px] truncate py-2.5 pl-4 font-mono-tech text-[#788190]">
                      {t.transcribed_fields && Object.keys(t.transcribed_fields).length > 0
                        ? Object.entries(t.transcribed_fields)
                            .map(([k, v]) => `${k}: ${sanitizeTranscribedText(v, "empty")}`)
                            .join(", ")
                        : "None"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
