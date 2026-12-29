import { AlertTriangle, CheckCircle2, HelpCircle, XCircle } from "lucide-react";
import { cn } from "@/lib/utils";
import type { StructuredApiErrorDetail } from "@/lib/api";

export type BadgeTone =
  | "emerald"
  | "amber"
  | "crimson"
  | "muted"
  | "ceramic"
  | "sky";

export function StatusBadge({
  tone = "muted",
  children,
  className,
}: {
  tone?: BadgeTone;
  children: React.ReactNode;
  className?: string;
}) {
  const toneClass: Record<BadgeTone, string> = {
    emerald: "border-[#34D399]/30 bg-[#34D399]/10 text-[#34D399]",
    amber: "border-[#F5A524]/30 bg-[#F5A524]/10 text-[#F5A524]",
    crimson: "border-[#FF6369]/30 bg-[#FF6369]/10 text-[#FF6369]",
    muted: "border-white/[0.08] bg-[#14151B] text-[#9BA1AE]",
    ceramic: "border-white/[0.12] bg-[#14151B] text-[#E5E7EB]",
    sky: "border-[#60A5FA]/30 bg-[#60A5FA]/10 text-[#60A5FA]",
  };

  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono-tech text-[11px] font-medium leading-4 tabular-nums",
        toneClass[tone],
        className,
      )}
    >
      {children}
    </span>
  );
}

/**
 * Three-state field outcome badge. Strictly maps PRESERVED | MISSING | UNKNOWN
 * (never treats unreviewed VISIBLE/CONFIRMED strings as PRESERVED). Always renders
 * icon + explicit label + color (never color alone per striplint-review-ui).
 */
export function FieldStateBadge({
  state,
  fieldLabel,
}: {
  state: string;
  fieldLabel?: string;
}) {
  const upper = state.trim().toUpperCase();
  const isPreserved = upper === "PRESERVED";
  const isMissing = upper === "MISSING";

  const pillClass = isPreserved
    ? "border-[#34D399]/30 bg-[#34D399]/10 text-[#34D399]"
    : isMissing
      ? "border-[#FF6369]/30 bg-[#FF6369]/10 text-[#FF6369]"
      : "border-[#F5A524]/30 bg-[#F5A524]/10 text-[#F5A524]";
  const label = isPreserved ? "PRESERVED" : isMissing ? "MISSING" : "UNKNOWN";

  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono-tech text-[11px] font-medium leading-4 tabular-nums",
        pillClass,
      )}
    >
      {isPreserved ? (
        <CheckCircle2 className="h-3 w-3 shrink-0" strokeWidth={1.75} />
      ) : isMissing ? (
        <XCircle className="h-3 w-3 shrink-0" strokeWidth={1.75} />
      ) : (
        <HelpCircle className="h-3 w-3 shrink-0" strokeWidth={1.75} />
      )}
      <span>{fieldLabel ? `${fieldLabel}: ${label}` : label}</span>
    </span>
  );
}

export interface FriendlyErrorValue {
  summary: string;
  structured?: StructuredApiErrorDetail;
}

export function ErrorChecklist({
  error,
  onJumpStage,
  className,
}: {
  error: FriendlyErrorValue | null;
  onJumpStage?: (stage: string, target?: string) => void;
  className?: string;
}) {
  if (!error) return null;
  const items = error.structured?.items ?? [];
  const tech = error.structured?.technical_details;

  return (
    <div
      role="alert"
      className={cn(
        "rounded-2xl border border-[#FF6369]/30 bg-[#FF6369]/[0.08] p-4 text-xs text-[#F5F6F7]",
        className,
      )}
    >
      <div className="flex items-start gap-2.5">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#FF6369]" strokeWidth={1.75} />
        <div className="min-w-0 flex-1 space-y-2">
          <div className="font-medium text-[#FF6369]">{error.summary}</div>

          {items.length > 0 && (
            <ul className="space-y-1.5 text-[#D1D5DB]">
              {items.map((item, idx) => (
                <li key={`${idx}-${item.message}`} className="flex items-start gap-2">
                  <span className="mt-0.5 shrink-0 text-[#9BA1AE]" aria-hidden="true">•</span>
                  <div className="flex min-w-0 flex-1 flex-wrap items-center gap-2">
                    <span className="min-w-0 break-words">{item.message}</span>
                    {item.action_stage && onJumpStage && (
                      <button
                        type="button"
                        onClick={() => onJumpStage(item.action_stage!, item.action_target)}
                        className="rounded-md border border-white/[0.12] bg-[#14151B] px-2.5 py-0.5 font-mono-tech text-[10px] font-medium text-[#F5F6F7] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:bg-[#191B22] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709] active:scale-[0.98]"
                      >
                        Go to {item.action_stage}
                      </button>
                    )}
                  </div>
                </li>
              ))}
            </ul>
          )}

          {tech && (
            <details className="pt-1">
              <summary className="cursor-pointer rounded text-[11px] text-[#9BA1AE] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:text-[#F5F6F7] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709]">
                Technical details
              </summary>
              <pre className="mt-2 max-h-48 overflow-auto rounded-lg border border-white/[0.06] bg-[#090A0D] p-2.5 font-mono-tech text-[11px] text-[#D1D5DB]">
                {tech}
              </pre>
            </details>
          )}
        </div>
      </div>
    </div>
  );
}
