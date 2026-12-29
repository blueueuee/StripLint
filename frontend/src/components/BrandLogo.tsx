import { useId } from "react";
import { cn } from "@/lib/utils";

export interface BrandLogoProps {
  size?: "sm" | "md";
  className?: string;
}

export function BrandLogo({ size = "md", className }: BrandLogoProps) {
  const isSmall = size === "sm";
  const uid = useId().replace(/:/g, "");
  const redGradId = `sl-red-${uid}`;
  const whiteGradId = `sl-white-${uid}`;

  return (
    <span
      className={cn(
        "inline-flex items-center select-none",
        isSmall ? "gap-2" : "gap-2.5",
        className
      )}
    >
      {/* Matte dark glass tile with geometric diagonal split-capsule emblem */}
      <span
        aria-hidden="true"
        className={cn(
          "relative inline-flex shrink-0 items-center justify-center rounded-[8px] border border-white/15 bg-gradient-to-b from-[#1A1C24] to-[#0D0E12] shadow-[inset_0_1px_0_rgba(255,255,255,0.16),0_4px_12px_rgba(0,0,0,0.45)]",
          isSmall ? "h-6 w-6" : "h-7 w-7"
        )}
      >
        <svg
          viewBox="0 0 24 24"
          fill="none"
          className={cn("shrink-0", isSmall ? "h-4 w-4" : "h-[18px] w-[18px]")}
        >
          <defs>
            <linearGradient id={redGradId} x1="4" y1="6" x2="12" y2="18" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="#FF6369" />
              <stop offset="100%" stopColor="#E5484D" />
            </linearGradient>
            <linearGradient id={whiteGradId} x1="12" y1="6" x2="20" y2="18" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="#FFFFFF" />
              <stop offset="100%" stopColor="#DCE0E7" />
            </linearGradient>
          </defs>

          <g transform="rotate(-32 12 12)">
            {/* Left crimson capsule half */}
            <path
              d="M7.5 8H10.9L9.9 16H7.5C5.29086 16 3.5 14.2091 3.5 12C3.5 9.79086 5.29086 8 7.5 8Z"
              fill={`url(#${redGradId})`}
            />
            {/* Right ceramic white capsule half */}
            <path
              d="M13.3 8H16.5C18.7091 8 20.5 9.79086 20.5 12C20.5 14.2091 18.7091 16 16.5 16H12.3L13.3 8Z"
              fill={`url(#${whiteGradId})`}
            />
          </g>
        </svg>
      </span>

      {/* Clean sans Inter wordmark */}
      <span
        translate="no"
        className={cn(
          "font-sans font-semibold leading-none tracking-[-0.025em]",
          isSmall ? "text-[14px]" : "text-[15px]"
        )}
      >
        <span className="text-[#F5F6F7]">Strip</span>
        <span className="text-[#A1A7B4]">Lint</span>
      </span>
    </span>
  );
}

export default BrandLogo;
