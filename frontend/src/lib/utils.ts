import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs));
}

export function formatPct(num: number, den: number, decimals = 2): string {
  if (!Number.isFinite(num) || !Number.isFinite(den) || den <= 0) {
    return "N/A";
  }
  return `${((num / den) * 100).toFixed(decimals)}%`;
}
