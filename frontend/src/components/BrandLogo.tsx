import { cn } from "@/lib/utils";

export interface BrandLogoProps {
  size?: "sm" | "md";
  className?: string;
}

export function BrandLogo({ size = "md", className }: BrandLogoProps) {
  const isSmall = size === "sm";

  return (
    <span
      className={cn(
        "inline-flex items-center select-none",
        isSmall ? "gap-2" : "gap-2.5",
        className
      )}
    >
      {/* Flat geometric 2-pocket split-strip perforated mark */}
      <svg
        aria-hidden="true"
        viewBox="0 0 28 20"
        fill="none"
        className={cn("shrink-0", isSmall ? "h-4 w-6" : "h-5 w-7")}
      >
        <rect
          x="1.25"
          y="1.75"
          width="25.5"
          height="16.5"
          rx="2.5"
          stroke="#8F98A6"
          strokeWidth="1.5"
        />
        <circle
          cx="7.75"
          cy="10"
          r="2.75"
          stroke="#8F98A6"
          strokeWidth="1.5"
        />
        <rect
          x="16.5"
          y="4.5"
          width="7.5"
          height="11"
          rx="1.25"
          fill="#D4B475"
        />
        <line
          x1="14"
          y1="1.75"
          x2="14"
          y2="18.25"
          stroke="#D9383A"
          strokeWidth="1.5"
          strokeDasharray="2.2 2"
          strokeLinecap="round"
        />
      </svg>

      {/* Instrument Serif wordmark echoing the Stage 4 3D monument */}
      <span
        className={cn(
          "font-display leading-none tracking-[-0.015em]",
          isSmall ? "text-[1.25rem]" : "text-[1.5rem]"
        )}
      >
        <span className="text-[#D9383A]">Strip</span>
        <span className="text-[#F5F6F7]">Lint</span>
      </span>
    </span>
  );
}

export default BrandLogo;
