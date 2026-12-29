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

const FOCUS_RING =
  "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709]";

function formatBudgetCopy(text: string): string {
  return sanitizeTranscribedText(text)
    .replace(/mm\^2/gi, "mm²")
    .replace(
      /\(\s*\[\s*['"]NAME['"]\s*,\s*['"]STRENGTH['"]\s*,\s*['"]BATCH['"]\s*,\s*['"]EXPIRY['"]\s*\]\s*\)/g,
      "(all 4 required fields)",
    )
    .replace(
      /\[\s*['"]NAME['"]\s*,\s*['"]STRENGTH['"]\s*,\s*['"]BATCH['"]\s*,\s*['"]EXPIRY['"]\s*\]/g,
      "(all 4 required fields)",
    )
    .replace(/\(\(\s*all 4 required fields\s*\)\)/g, "(all 4 required fields)")
    .replace(/\s*\u2014\s*/g, ", ");
}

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
      {/* Clear population denominator strip */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div className="rounded-xl border border-white/[0.06] bg-[#090A0D] px-4 py-3">
          <div className="text-[11px] font-medium text-[#949BA8]">All connected /274</div>
          <div className="mt-1 flex items-baseline gap-2 tabular-nums">
            <span className="text-lg font-semibold text-[#F5F6F7]">
              {activeRow.connectedJoint} / {STRIP_2X5_TOTALS.allConnectedEvents}
            </span>
            <span className="text-xs text-[#949BA8]">({activeRow.connectedJointPct})</span>
          </div>
        </div>
        <div className="rounded-xl border border-white/[0.06] bg-[#090A0D] px-4 py-3">
          <div className="text-[11px] font-medium text-[#949BA8]">Connected stock /90</div>
          <div className="mt-1 flex items-baseline gap-2 tabular-nums">
            <span className="text-lg font-semibold text-[#F5F6F7]">
              {activeRow.connectedStockJoint} / {STRIP_2X5_TOTALS.connectedStockEvents}
            </span>
            <span className="text-xs text-[#949BA8]">
              ({formatPct(activeRow.connectedStockJoint, STRIP_2X5_TOTALS.connectedStockEvents)})
            </span>
          </div>
        </div>
        <div className="rounded-xl border border-white/[0.06] bg-[#090A0D] px-4 py-3">
          <div className="text-[11px] font-medium text-[#949BA8]">Rectangular /44</div>
          <div className="mt-1 flex items-baseline gap-2 tabular-nums">
            <span className="text-lg font-semibold text-[#F5F6F7]">
              {activeRow.rectJoint} / {STRIP_2X5_TOTALS.rectangularEvents}
            </span>
            <span className="text-xs text-[#949BA8]">
              ({formatPct(activeRow.rectJoint, STRIP_2X5_TOTALS.rectangularEvents)})
            </span>
          </div>
        </div>
      </div>

      <div className="overflow-x-auto rounded-xl border border-white/[0.06] bg-[#090A0D]">
        <table className="w-full min-w-[700px] border-collapse text-left text-sm">
          <thead>
            <tr className="border-b border-white/[0.06] text-xs font-normal text-[#7C8494]">
              <th className="px-4 py-3 font-normal">Layout</th>
              <th className="px-3 py-3 text-right font-normal">All connected /274</th>
              <th className="px-3 py-3 text-right font-normal">Connected stock /90</th>
              <th className="px-3 py-3 text-right font-normal">Rectangular /44</th>
              <th className="px-3 py-3 text-right font-normal">Cut piece /274</th>
              <th className="px-3 py-3 text-right font-normal">Pairs /13</th>
              <th className="px-3 py-3 text-right font-normal">vs CG</th>
              <th className="px-4 py-3 font-normal">Verdict</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-white/[0.06]">
            {DESIGN_ORDER.map((code) => {
              const row = VERIFIED_DESIGNS[code];
              const isActive = activePreset === code;
              const pairDropped = row.pairs < VERIFIED_DESIGNS.CG.pairs;
              const outDropped = row.connectedOutgoing < VERIFIED_DESIGNS.CG.connectedOutgoing;

              return (
                <tr
                  key={code}
                  tabIndex={0}
                  onClick={() => onSelectLayout(code)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      onSelectLayout(code);
                    }
                  }}
                  className={cn(
                    "cursor-pointer transition-[background-color,color] duration-150",
                    FOCUS_RING,
                    isActive ? "bg-white/[0.06]" : "hover:bg-white/[0.03]",
                  )}
                >
                  <td className="px-4 py-3.5">
                    <span
                      className={cn(
                        "font-mono-tech font-medium",
                        isActive ? "text-[#F5F6F7]" : "text-[#C8CFD8]",
                      )}
                    >
                      {row.code}
                    </span>
                    <span className="ml-2 text-xs text-[#7C8494]">
                      {row.packets} {row.packets === 1 ? "label" : "labels"}
                    </span>
                  </td>
                  <td className="px-3 py-3.5 text-right tabular-nums text-[#F5F6F7]">
                    {row.connectedJoint}/{STRIP_2X5_TOTALS.allConnectedEvents}{" "}
                    <span className="text-xs text-[#949BA8]">({row.connectedJointPct})</span>
                  </td>
                  <td className="px-3 py-3.5 text-right tabular-nums text-[#B0B6C2]">
                    {row.connectedStockJoint}/{STRIP_2X5_TOTALS.connectedStockEvents}
                  </td>
                  <td className="px-3 py-3.5 text-right tabular-nums text-[#B0B6C2]">
                    {row.rectJoint}/{STRIP_2X5_TOTALS.rectangularEvents}
                  </td>
                  <td
                    className={cn(
                      "px-3 py-3.5 text-right tabular-nums",
                      outDropped ? "text-[#FF6369]" : "text-[#B0B6C2]",
                    )}
                  >
                    {row.connectedOutgoing}/{STRIP_2X5_TOTALS.allConnectedEvents}
                  </td>
                  <td
                    className={cn(
                      "px-3 py-3.5 text-right tabular-nums",
                      pairDropped ? "text-[#FF6369]" : "text-[#B0B6C2]",
                    )}
                  >
                    {row.pairs}/{STRIP_2X5_TOTALS.adjacentPairs}
                  </td>
                  <td className="px-3 py-3.5 text-right tabular-nums">
                    {code === "CG" ? (
                      <span className="text-[#7C8494]">Baseline</span>
                    ) : (
                      <span className={row.acceptedUnderFloors ? "text-[#34D399]" : "text-[#FF6369]"}>
                        +{row.jointGainedVsCg}, -{row.jointLostVsCg}
                      </span>
                    )}
                  </td>
                  <td className="px-4 py-3.5 text-xs">
                    {row.status === "baseline" ? (
                      <span className="text-[#B0B6C2]">Reference baseline</span>
                    ) : row.acceptedUnderFloors ? (
                      <span className="text-[#34D399]">
                        {row.jointLostVsCg === 0 ? "Best addition, 0 lost" : "Highest total, 4 lost"}
                      </span>
                    ) : (
                      <span className="text-[#FF6369]">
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

      {/* Individual cut diff for active candidate */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-t border-white/[0.06] pt-4 text-xs text-[#949BA8]">
        {activePreset === "CG" ? (
          <span>Select any row above to load that layout on the strip and inspect changed cuts.</span>
        ) : compareLoading ? (
          <span className="inline-flex items-center gap-2">
            <Loader2 className="h-4 w-4 animate-spin" strokeWidth={1.75} />
            <span>Loading cut changes vs CG</span>
          </span>
        ) : compareError ? (
          <span role="alert" className="text-[#FF6369]">{sanitizeTranscribedText(compareError)}</span>
        ) : (
          <div className="space-y-3">
            <div className="text-[#B0B6C2]">
              <span className="font-mono-tech">CG</span> to{" "}
              <span className="font-mono-tech text-[#F5F6F7]">{activePreset}</span>:{" "}
              <span className="font-medium tabular-nums text-[#34D399]">
                +{compareDelta?.joint_gained_ids?.length ?? activeRow.jointGainedVsCg} gained
              </span>
              {", "}
              <span
                className={cn(
                  "font-medium tabular-nums",
                  (compareDelta?.joint_lost_ids?.length ?? activeRow.jointLostVsCg) > 0
                    ? "text-[#FF6369]"
                    : "text-[#B0B6C2]",
                )}
              >
                {compareDelta?.joint_lost_ids?.length ?? activeRow.jointLostVsCg} lost
              </span>
            </div>

            {compareDelta &&
              ((compareDelta.joint_lost_ids?.length ?? 0) > 0 ||
                (compareDelta.joint_gained_ids?.length ?? 0) > 0) && (
                <div className="flex flex-wrap gap-2 font-mono-tech text-xs">
                  {(compareDelta.joint_lost_ids ?? []).slice(0, 10).map((eid) => (
                    <button
                      key={`lost-${eid}`}
                      type="button"
                      onClick={() => onHighlightEventId(eid)}
                      className={cn(
                        "rounded-md border border-[#E5484D]/30 bg-[#E5484D]/10 px-2 py-0.5 text-[#FF6369] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:border-[#E5484D]/60 hover:bg-[#E5484D]/20 active:scale-[0.98]",
                        FOCUS_RING,
                      )}
                    >
                      Lost {eid.replace(/^evt-/, "")}
                    </button>
                  ))}
                  {(compareDelta.joint_gained_ids ?? []).slice(0, 12).map((eid) => (
                    <button
                      key={`gain-${eid}`}
                      type="button"
                      onClick={() => onHighlightEventId(eid)}
                      className={cn(
                        "rounded-md border border-[#34D399]/30 bg-[#34D399]/10 px-2 py-0.5 text-[#34D399] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:border-[#34D399]/60 hover:bg-[#34D399]/20 active:scale-[0.98]",
                        FOCUS_RING,
                      )}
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
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-white/[0.06] bg-[#090A0D] p-4">
        <div className="flex items-start gap-3 text-sm text-[#B0B6C2]">
          <Lock className="mt-0.5 h-4 w-4 shrink-0 text-[#7C8494]" strokeWidth={1.75} />
          <span>
            Layout search is disabled in Photo audit (read-only) mode. Switch to Design simulation to search pocket placements.
          </span>
        </div>
        <button
          type="button"
          onClick={onSwitchToSimulation}
          className={cn(
            "rounded-lg border border-white/[0.1] bg-[#14151B] px-3.5 py-1.5 text-sm font-medium text-[#F5F6F7] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:border-white/[0.18] hover:bg-[#191B22] active:scale-[0.98]",
            FOCUS_RING,
          )}
        >
          Switch to Design simulation
        </button>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-5 rounded-xl border border-white/[0.06] bg-[#090A0D] p-4">
        <div className="flex flex-wrap items-center gap-6">
          <div className="flex items-center gap-3 text-sm">
            <span className="text-[#949BA8]">Labels</span>
            <div className="flex items-center gap-0.5 rounded-lg border border-white/[0.06] bg-[#14151B] p-0.5">
              {[2, 3].map((n) => {
                const active = optPacketBudget === n;
                return (
                  <button
                    key={n}
                    type="button"
                    onClick={() => onChangeOptPacketBudget(n)}
                    className={cn(
                      "rounded-md px-3 py-1 text-sm font-medium tabular-nums transition-[background-color,color,border-color,opacity,transform] duration-150 active:scale-[0.98]",
                      FOCUS_RING,
                      active
                        ? "bg-white/[0.12] text-[#F5F6F7]"
                        : "text-[#949BA8] hover:text-[#F5F6F7]",
                    )}
                  >
                    {n}
                  </button>
                );
              })}
            </div>
          </div>

          <label className="inline-flex cursor-pointer items-center gap-2 text-sm text-[#B0B6C2]">
            <input
              type="checkbox"
              checked={optAllowRelocation}
              onChange={(e) => onChangeOptAllowRelocation(e.target.checked)}
              className={cn("h-4 w-4 rounded accent-[#F5F6F7]", FOCUS_RING)}
            />
            <span>Allow moving labels</span>
          </label>
        </div>

        <button
          type="button"
          onClick={onRunOptimize}
          disabled={optLoading || !apiOnline}
          className={cn(
            "inline-flex min-w-[156px] items-center justify-center gap-2 rounded-lg bg-[#F5F6F7] px-4 py-2 text-sm font-medium text-[#070709] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:bg-white active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-40",
            FOCUS_RING,
          )}
        >
          {optLoading && <Loader2 className="h-4 w-4 shrink-0 animate-spin" strokeWidth={1.75} />}
          <span>{apiOnline ? "Find best layout" : "Backend offline"}</span>
        </button>
      </div>

      {optError && (
        <p role="alert" className="text-sm text-[#FF6369]">
          {sanitizeTranscribedText(optError)}
        </p>
      )}

      {optResult && (
        <div className="flex flex-wrap items-center justify-between gap-6 rounded-xl border border-white/[0.06] bg-[#090A0D] p-4">
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center gap-3">
              <span className="font-mono-tech text-lg font-medium text-[#F5F6F7]">
                {winnerCells.length > 0 ? winnerCells.join(", ") : "No feasible layout"}
              </span>
              {optResult.independent_check_passed && (
                <span className="inline-flex items-center gap-1 rounded-md border border-[#34D399]/30 bg-[#34D399]/10 px-2 py-0.5 text-xs font-medium text-[#34D399]">
                  <Check className="h-3.5 w-3.5" strokeWidth={1.75} />
                  <span>Verified</span>
                </span>
              )}
            </div>
            {optResult.bundle?.population_summary?.all_connected && (
              <p className="text-sm text-[#B0B6C2]">
                Safe cuts reach{" "}
                <span className="font-medium tabular-nums text-[#F5F6F7]">
                  {optResult.bundle.population_summary.all_connected.joint_successes} /{" "}
                  {optResult.bundle.population_summary.all_connected.total_events}
                </span>{" "}
                (
                <span className="tabular-nums">
                  {formatPct(
                    optResult.bundle.population_summary.all_connected.joint_successes,
                    optResult.bundle.population_summary.all_connected.total_events,
                  )}
                </span>
                ), with{" "}
                <span className="tabular-nums text-[#34D399]">
                  {optResult.delta?.joint_gained_ids?.length ?? 0} gained
                </span>{" "}
                and{" "}
                <span className="tabular-nums text-[#FF6369]">
                  {optResult.delta?.joint_lost_ids?.length ?? 0} lost
                </span>
              </p>
            )}
            {optResult.failure_reason && (
              <p className="text-sm text-[#FF6369]">
                {sanitizeTranscribedText(optResult.failure_reason)}
              </p>
            )}
          </div>

          {winnerCells.length > 0 && (
            <button
              type="button"
              onClick={onApplyOptimized}
              className={cn(
                "rounded-lg border border-white/[0.1] bg-[#14151B] px-3.5 py-2 text-sm font-medium text-[#F5F6F7] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:border-white/[0.18] hover:bg-[#191B22] active:scale-[0.98]",
                FOCUS_RING,
              )}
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
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-white/[0.06] bg-[#090A0D] p-4">
        <div className="flex items-start gap-3 text-sm text-[#B0B6C2]">
          <Lock className="mt-0.5 h-4 w-4 shrink-0 text-[#7C8494]" strokeWidth={1.75} />
          <span>
            Extra-label budget calculations are disabled in Photo audit (read-only) mode. Switch to Design simulation to estimate label additions.
          </span>
        </div>
        <button
          type="button"
          onClick={onSwitchToSimulation}
          className={cn(
            "rounded-lg border border-white/[0.1] bg-[#14151B] px-3.5 py-1.5 text-sm font-medium text-[#F5F6F7] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:border-white/[0.18] hover:bg-[#191B22] active:scale-[0.98]",
            FOCUS_RING,
          )}
        >
          Switch to Design simulation
        </button>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-5 rounded-xl border border-white/[0.06] bg-[#090A0D] p-4">
        <div className="flex flex-wrap items-center gap-6">
          <div className="flex items-center gap-4">
            <label htmlFor="budget-slider" className="text-sm text-[#B0B6C2]">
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
              className={cn("w-40 rounded accent-[#F5F6F7]", FOCUS_RING)}
            />
            <span className="w-11 text-sm font-medium tabular-nums text-[#F5F6F7]">
              {Math.round(targetJointFraction * 100)}%
            </span>
          </div>

          <label className="inline-flex cursor-pointer items-center gap-2 text-sm text-[#B0B6C2]">
            <input
              type="checkbox"
              checked={allowRelocation}
              onChange={(e) => onChangeAllowRelocation(e.target.checked)}
              className={cn("h-4 w-4 rounded accent-[#F5F6F7]", FOCUS_RING)}
            />
            <span>Allow moving labels</span>
          </label>
        </div>

        <button
          type="button"
          onClick={onRunBudget}
          disabled={loading || !apiOnline}
          className={cn(
            "inline-flex min-w-[144px] items-center justify-center gap-2 rounded-lg bg-[#F5F6F7] px-4 py-2 text-sm font-medium text-[#070709] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:bg-white active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-40",
            FOCUS_RING,
          )}
        >
          {loading && <Loader2 className="h-4 w-4 shrink-0 animate-spin" strokeWidth={1.75} />}
          <span>{apiOnline ? "Calculate" : "Backend offline"}</span>
        </button>
      </div>

      {error && (
        <p role="alert" className="text-sm text-[#FF6369]">
          {sanitizeTranscribedText(error)}
        </p>
      )}

      {scarcity && (
        <div className="space-y-2 rounded-xl border border-white/[0.06] bg-[#090A0D] p-4">
          <div className="flex flex-wrap items-baseline justify-between gap-2 text-sm">
            <span className="text-[#949BA8]">Current ceiling</span>
            <span
              className={cn(
                "font-medium tabular-nums",
                scarcity.rules_out_target ? "text-[#FF6369]" : "text-[#34D399]",
              )}
            >
              {scarcity.max_joint_events_by_count} / {scarcity.total_events} (
              {formatPct(scarcity.max_joint_events_by_count, scarcity.total_events)})
            </span>
          </div>
          <p className="text-sm text-[#B0B6C2]">{formatBudgetCopy(scarcity.explanation)}</p>
          {result?.diagnostic_message && (
            <p className="text-sm font-medium text-[#F5F6F7]">
              {formatBudgetCopy(result.diagnostic_message)}
            </p>
          )}
        </div>
      )}

      {frontier.length > 0 && (
        <div className="overflow-x-auto rounded-xl border border-white/[0.06] bg-[#090A0D]">
          <table className="w-full min-w-[520px] border-collapse text-left text-sm">
            <thead>
              <tr className="border-b border-white/[0.06] text-xs font-normal text-[#7C8494]">
                <th className="px-4 py-3 font-normal">Extra labels</th>
                <th className="px-4 py-3 text-right font-normal">Extra area</th>
                <th className="px-4 py-3 text-right font-normal">Safe cuts</th>
                <th className="px-4 py-3 text-right font-normal">Cut piece</th>
                <th className="px-4 py-3 font-normal">Pockets</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.06] tabular-nums">
              {frontier.map((pt, idx) => (
                <tr key={`${pt.extra_copies}-${idx}`}>
                  <td className="px-4 py-3 font-medium text-[#F5F6F7]">+{pt.extra_copies}</td>
                  <td className="px-4 py-3 text-right font-mono-tech text-[#B0B6C2]">
                    {Number.isFinite(pt.extra_area_mm2)
                      ? `+${pt.extra_area_mm2.toFixed(0)} mm²`
                      : "N/A"}
                  </td>
                  <td className="px-4 py-3 text-right text-[#F5F6F7]">
                    {(pt.achieved_joint_fraction * 100).toFixed(2)}%
                  </td>
                  <td className="px-4 py-3 text-right text-[#B0B6C2]">
                    {(pt.achieved_outgoing_fraction * 100).toFixed(2)}%
                  </td>
                  <td className="px-4 py-3 font-mono-tech text-[#F5F6F7]">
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
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-white/[0.06] bg-[#090A0D] p-3">
        <div className="flex flex-wrap items-center gap-1.5">
          {steps.map((step) => {
            const active = activeStepIndex === step.step_index;
            const failed = !step.outgoing_complete || step.stock_complete === false;
            return (
              <button
                key={step.step_index}
                type="button"
                onClick={() => onSelectStepIndex(active ? null : step.step_index)}
                className={cn(
                  "rounded-lg border px-2.5 py-1.5 font-mono-tech text-xs font-medium tabular-nums transition-[background-color,color,border-color,opacity,transform] duration-150 active:scale-[0.98]",
                  FOCUS_RING,
                  active
                    ? "border-white/[0.18] bg-white/[0.1] text-[#F5F6F7]"
                    : failed
                      ? "border-[#E5484D]/25 bg-[#E5484D]/10 text-[#FF6369] hover:border-[#E5484D]/45"
                      : "border-white/[0.06] bg-[#14151B] text-[#B0B6C2] hover:border-white/[0.14] hover:bg-[#191B22] hover:text-[#F5F6F7]",
                )}
              >
                {step.step_index}. {step.outgoing_cells.join("")}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-2.5 text-xs">
          {activeStepIndex != null && (
            <button
              type="button"
              onClick={() => onSelectStepIndex(null)}
              className={cn(
                "rounded-lg px-2.5 py-1.5 text-[#949BA8] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:bg-white/[0.04] hover:text-[#F5F6F7] active:scale-[0.98]",
                FOCUS_RING,
              )}
            >
              Clear step
            </button>
          )}
          <button
            type="button"
            onClick={onRunReplay}
            disabled={loading || !apiOnline}
            className={cn(
              "inline-flex min-w-[144px] items-center justify-center gap-2 rounded-lg border border-white/[0.1] bg-[#14151B] px-3 py-1.5 font-medium text-[#F5F6F7] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:border-white/[0.18] hover:bg-[#191B22] active:scale-[0.98] disabled:opacity-40",
              FOCUS_RING,
            )}
          >
            {loading && <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" strokeWidth={1.75} />}
            <span>{apiOnline ? "Run sequence" : "Sample sequence"}</span>
          </button>
        </div>
      </div>

      {error && (
        <p role="alert" className="text-sm text-[#FF6369]">
          {sanitizeTranscribedText(error)}
        </p>
      )}

      {replayResult && (
        <div className="space-y-4">
          <div className="overflow-x-auto rounded-xl border border-white/[0.06] bg-[#090A0D]">
            <table className="w-full min-w-[560px] border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-white/[0.06] text-xs font-normal text-[#7C8494]">
                  <th className="px-4 py-3 font-normal">Step</th>
                  <th className="px-4 py-3 font-normal">Cut piece</th>
                  <th className="px-4 py-3 font-normal">Leftover</th>
                  <th className="px-4 py-3 font-normal">Outcome</th>
                  <th className="px-4 py-3 text-right font-normal">Unlabeled pills</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.06]">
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
                      tabIndex={0}
                      onClick={() => onSelectStepIndex(step.step_index)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          onSelectStepIndex(step.step_index);
                        }
                      }}
                      className={cn(
                        "cursor-pointer transition-[background-color,color] duration-150",
                        FOCUS_RING,
                        active ? "bg-white/[0.06]" : "hover:bg-white/[0.03]",
                      )}
                    >
                      <td className="px-4 py-3 tabular-nums text-[#7C8494]">
                        {step.step_index}
                      </td>
                      <td className="px-4 py-3 font-mono-tech font-medium text-[#F5F6F7]">
                        {step.outgoing_cells.join("")}
                      </td>
                      <td className="px-4 py-3 font-mono-tech text-[#B0B6C2]">{leftover}</td>
                      <td className="px-4 py-3 text-xs">
                        {ok ? (
                          <span className="text-[#34D399]">Both sides labeled</span>
                        ) : !step.outgoing_complete ? (
                          <span className="text-[#FF6369]">Cut piece missing labels</span>
                        ) : (
                          <span className="text-[#FF6369]">Leftover unlabeled</span>
                        )}
                      </td>
                      <td
                        className={cn(
                          "px-4 py-3 text-right tabular-nums",
                          (step.incomplete_stock_units ?? 0) > 0
                            ? "font-medium text-[#FF6369]"
                            : "text-[#7C8494]",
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

          <p className="text-xs text-[#949BA8]">
            Peak unlabeled pile:{" "}
            <span className="font-medium tabular-nums text-[#FF6369]">
              {replayResult.peak_incomplete_stock_units}{" "}
              {replayResult.peak_incomplete_stock_units === 1 ? "pill" : "pills"}
            </span>{" "}
            ·{" "}
            <span className="tabular-nums">
              {replayResult.complete_issues} of {replayResult.total_issues}{" "}
              {replayResult.total_issues === 1 ? "cut piece" : "cut pieces"} labeled ·{" "}
              {replayResult.joint_proper_splits} of {replayResult.total_proper_splits}{" "}
              {replayResult.total_proper_splits === 1 ? "split keeps" : "splits keep"} both sides labeled
            </span>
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
    <div className="divide-y divide-white/[0.06]">
      {/* Evidence mode */}
      <div className="flex flex-wrap items-center justify-between gap-4 py-5 first:pt-0">
        <div>
          <div className="text-sm font-medium text-[#F5F6F7]">Evidence mode</div>
          <div className="mt-0.5 text-xs text-[#949BA8]">
            Photo audit locks placement search and extra-label budget calculations
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-1 rounded-xl border border-white/[0.06] bg-[#090A0D] p-1">
          {EVIDENCE_CHOICES.map((opt) => {
            const active = evidenceLevel === opt.value;
            return (
              <button
                key={opt.value}
                type="button"
                onClick={() => onChangeEvidenceLevel(opt.value)}
                className={cn(
                  "rounded-lg px-2.5 py-1.5 text-xs font-medium transition-[background-color,color,border-color,opacity,transform] duration-150 active:scale-[0.98]",
                  FOCUS_RING,
                  active
                    ? "bg-white/[0.1] text-[#F5F6F7]"
                    : "text-[#949BA8] hover:text-[#F5F6F7]",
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
          <div className="text-sm font-medium text-[#F5F6F7]">Print drift stress test</div>
          <div className="mt-0.5 text-xs text-[#949BA8]">
            Simulate up to 1.8 mm coder shift and 1.25 mm cut edge loss band
          </div>
        </div>
        <label className="inline-flex cursor-pointer items-center gap-2 text-sm text-[#B0B6C2]">
          <input
            type="checkbox"
            checked={coderDriftStress}
            onChange={(e) => onToggleCoderDrift(e.target.checked)}
            className={cn("h-4 w-4 rounded accent-[#F5F6F7]", FOCUS_RING)}
          />
          <span>{coderDriftStress ? "Enabled" : "Off"}</span>
        </label>
      </div>

      {/* Model provenance (read-only) */}
      <div className="flex flex-wrap items-center justify-between gap-4 py-5">
        <div>
          <div className="text-sm font-medium text-[#F5F6F7]">Model provenance</div>
          <div className="mt-0.5 text-xs text-[#949BA8]">
            Read-only source recorded on the current strip
          </div>
        </div>
        <span className="rounded-md border border-white/[0.08] bg-[#14151B] px-2.5 py-1 font-mono-tech text-xs text-[#B0B6C2]">
          {sanitizeTranscribedText(modelProvenance)}
        </span>
      </div>

      {/* Revision history and undo */}
      <div className="space-y-3 py-5">
        <div className="flex items-center justify-between gap-4">
          <div className="text-sm font-medium text-[#F5F6F7]">Revision history and undo</div>
          <button
            type="button"
            onClick={onUndoRevision}
            disabled={historyCursor <= 0}
            className={cn(
              "rounded-lg border border-white/[0.08] bg-[#14151B] px-2.5 py-1 text-xs font-medium text-[#F5F6F7] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:border-white/[0.16] hover:bg-[#191B22] active:scale-[0.98] disabled:opacity-35",
              FOCUS_RING,
            )}
          >
            Undo last edit
          </button>
        </div>
        <div className="flex flex-wrap gap-2 text-xs">
          {history.map((entry, idx) => {
            const active = idx === historyCursor;
            return (
              <button
                key={`${entry.revision.revision_id}-${idx}`}
                type="button"
                onClick={() => onJumpRevision(idx)}
                className={cn(
                  "rounded-lg border px-2.5 py-1 transition-[background-color,color,border-color,opacity,transform] duration-150 active:scale-[0.98]",
                  FOCUS_RING,
                  active
                    ? "border-white/[0.16] bg-white/[0.1] text-[#F5F6F7]"
                    : "border-white/[0.06] bg-[#14151B] text-[#949BA8] hover:border-white/[0.12] hover:bg-[#191B22] hover:text-[#F5F6F7]",
                )}
              >
                <span className="font-mono-tech tabular-nums">v{entry.revisionIndex}</span>{" "}
                {sanitizeTranscribedText(entry.label)}
              </button>
            );
          })}
        </div>
      </div>

      {/* Blind photo check */}
      <div className="space-y-4 py-5 last:pb-0">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <div className="text-sm font-medium text-[#F5F6F7]">Blind photo check</div>
            <div className="mt-0.5 text-xs text-[#949BA8]">
              Compare model reading against geometry completeness without altering geometry scores
            </div>
          </div>
          <button
            type="button"
            onClick={onRunVisualTest}
            disabled={visualLoading || !apiOnline || visualConditions.length === 0}
            className={cn(
              "inline-flex min-w-[132px] items-center justify-center gap-2 rounded-lg border border-white/[0.1] bg-[#14151B] px-3.5 py-1.5 text-xs font-medium text-[#F5F6F7] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:border-white/[0.18] hover:bg-[#191B22] active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-40",
              FOCUS_RING,
            )}
          >
            {visualLoading && <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" strokeWidth={1.75} />}
            <span>{apiOnline ? "Run check" : "Backend offline"}</span>
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-4 text-xs">
          <div className="flex items-center gap-2">
            <label htmlFor="visual-event-select" className="text-[#949BA8]">
              Cut
            </label>
            <select
              id="visual-event-select"
              aria-label="Cut event"
              value={visualEventId}
              onChange={(e) => onChangeVisualEventId(e.target.value)}
              className={cn(
                "rounded-lg border border-white/[0.08] bg-[#14151B] px-2.5 py-1.5 font-mono-tech text-xs text-[#F5F6F7]",
                FOCUS_RING,
              )}
            >
              {availableEventIds.map((eid) => (
                <option key={eid} value={eid}>
                  {eid.replace(/^evt-/, "")}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-2">
            <label htmlFor="visual-model-select" className="text-[#949BA8]">
              Model
            </label>
            <select
              id="visual-model-select"
              aria-label="Visual test model"
              value={visualModelId}
              onChange={(e) => onChangeVisualModelId(e.target.value)}
              className={cn(
                "rounded-lg border border-white/[0.08] bg-[#14151B] px-2.5 py-1.5 font-mono-tech text-xs text-[#F5F6F7]",
                FOCUS_RING,
              )}
            >
              <option value="gemini-helium">gemini-helium</option>
              <option value="gemini-4-neon">gemini-4-neon</option>
            </select>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {VISUAL_CONDITIONS.map((cond) => {
              const active = visualConditions.includes(cond);
              return (
                <button
                  key={cond}
                  type="button"
                  onClick={() => onToggleVisualCondition(cond)}
                  className={cn(
                    "rounded-lg border px-2.5 py-1 capitalize transition-[background-color,color,border-color,opacity,transform] duration-150 active:scale-[0.98]",
                    FOCUS_RING,
                    active
                      ? "border-white/[0.16] bg-white/[0.1] text-[#F5F6F7]"
                      : "border-white/[0.06] bg-[#14151B] text-[#949BA8] hover:border-white/[0.12] hover:text-[#F5F6F7]",
                  )}
                >
                  {cond}
                </button>
              );
            })}
          </div>
        </div>

        {visualError && (
          <p role="alert" className="text-xs text-[#FF6369]">
            {sanitizeTranscribedText(visualError)}
          </p>
        )}

        {visualResult && (visualResult.trials?.length ?? 0) > 0 && (
          <div className="overflow-x-auto rounded-xl border border-white/[0.06] bg-[#090A0D]">
            <table className="w-full min-w-[560px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-white/[0.06] text-[#7C8494]">
                  <th className="px-4 py-2.5 font-normal">Fragment</th>
                  <th className="px-4 py-2.5 font-normal">Condition</th>
                  <th className="px-4 py-2.5 font-normal">Geometry</th>
                  <th className="px-4 py-2.5 font-normal">Model reading</th>
                  <th className="px-4 py-2.5 font-normal">Transcript</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.06]">
                {(visualResult.trials ?? []).map((t) => {
                  const transcriptText =
                    t.transcribed_fields && Object.keys(t.transcribed_fields).length > 0
                      ? Object.entries(t.transcribed_fields)
                          .map(([k, v]) => `${k}: ${sanitizeTranscribedText(v, "empty")}`)
                          .join(", ")
                      : "None";
                  return (
                    <tr key={t.trial_id}>
                      <td className="px-4 py-2.5 font-mono-tech text-[#F5F6F7]">
                        {sanitizeTranscribedText(t.event_id).replace(/^evt-/, "")} ({t.piece_role})
                      </td>
                      <td className="px-4 py-2.5 capitalize text-[#B0B6C2]">
                        {sanitizeTranscribedText(t.condition ?? "clean")}
                      </td>
                      <td className="px-4 py-2.5">
                        <span className={t.geometry_complete ? "text-[#34D399]" : "text-[#FF6369]"}>
                          {t.geometry_complete ? "Complete" : "Incomplete"}
                        </span>
                      </td>
                      <td className="px-4 py-2.5 text-[#B0B6C2]">
                        {sanitizeTranscribedText(t.recognition_outcome.replace(/_/g, " "))}
                      </td>
                      <td
                        title={transcriptText}
                        className="max-w-[220px] truncate px-4 py-2.5 font-mono-tech text-[#7C8494]"
                      >
                        {transcriptText}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
