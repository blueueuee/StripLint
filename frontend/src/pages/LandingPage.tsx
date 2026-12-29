import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import Lenis from "lenis";
import {
  ArrowDown,
  ArrowRight,
  ArrowUpRight,
  BarChart3,
  CheckCircle2,
  Lock,
  ScanLine,
  Scissors,
  ShieldCheck,
} from "lucide-react";
import { BrandLogo } from "@/components/BrandLogo";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import { SandCanvas } from "@/components/sand/SandCanvas";
import { STRIP_2X5_TOTALS, VERIFIED_DESIGNS } from "@/lib/benchmarks";

gsap.registerPlugin(ScrollTrigger);

const CG = VERIFIED_DESIGNS.CG;
const CGJ = VERIFIED_DESIGNS.CGJ;
const BEG = VERIFIED_DESIGNS.BEG;

const NON_REGULATORY_DISCLAIMER =
  "Engineering audit & decision-support prototype only. Not regulatory approval, clinical advice, stability/seal assurance, or manufacturing pack release.";

function resolveStageFromProgress(p: number): number {
  if (p < 0.19) return 0;
  if (p < 0.52) return 1;
  if (p < 0.84) return 2;
  return 3;
}

function getLockedGrainCount(): number {
  if (typeof window === "undefined") return 20000;
  return window.innerWidth < 768 ? 10000 : 20000;
}

function getInitialReducedMotion(): boolean {
  if (typeof window === "undefined") return false;
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

function getObsidianSpotlightBackground(stage: number): string {
  const anchors: readonly [string, string] =
    stage === 0
      ? ["72% 46%", "66% 56%"]
      : stage === 1
        ? ["28% 48%", "34% 52%"]
        : stage === 2
          ? ["68% 48%", "62% 54%"]
          : ["50% 42%", "50% 48%"];

  const [primaryPos, accentPos] = anchors;
  const accentTint =
    stage >= 2
      ? "rgba(245, 246, 247, 0.05)"
      : "rgba(229, 72, 77, 0.08)";

  return [
    `radial-gradient(ellipse 52% 48% at ${primaryPos}, rgba(245, 246, 247, 0.05) 0%, rgba(161, 167, 180, 0.015) 42%, transparent 72%)`,
    `radial-gradient(ellipse 38% 34% at ${accentPos}, ${accentTint} 0%, transparent 62%)`,
    "linear-gradient(180deg, #070709 0%, #070709 100%)",
  ].join(", ");
}

const REVIEW_ROWS = [
  { field: "Product name", state: "PRESERVED", tone: "emerald" as const },
  { field: "Batch code", state: "MISSING", tone: "crimson" as const },
  { field: "Expiry date", state: "UNKNOWN", tone: "amber" as const },
] as const;

const COMPARISON_ROWS = [
  {
    code: "CG",
    role: "baseline",
    value: CG.connectedJoint,
    pct: CG.connectedJointPct,
    width: 17.52,
    delta: "48/274",
    barClass: "bg-[#646B7A]",
    textClass: "text-[#A1A7B4]",
  },
  {
    code: "CGJ",
    role: "fixed +1",
    value: CGJ.connectedJoint,
    pct: CGJ.connectedJointPct,
    width: 38.69,
    delta: "106/274",
    barClass: "bg-[#E2E5EB]",
    textClass: "text-[#F5F6F7]",
  },
  {
    code: "BEG",
    role: "relocated",
    value: BEG.connectedJoint,
    pct: BEG.connectedJointPct,
    width: 41.61,
    delta: "114/274",
    barClass: "bg-[#E5484D]",
    textClass: "text-[#FF6369]",
  },
] as const;

const VERIFIER_CHECKS = [
  { label: "Connected proper sets", value: String(STRIP_2X5_TOTALS.allConnectedEvents) },
  { label: "Connected-stock events", value: String(STRIP_2X5_TOTALS.connectedStockEvents) },
  { label: "Rectangular proper sets", value: String(STRIP_2X5_TOTALS.rectangularEvents) },
  { label: "Scoring engine", value: "Pure Python" },
] as const;

export function LandingPage() {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const capabilitiesRef = useRef<HTMLElement | null>(null);
  const progressRef = useRef<number>(0);
  const progressBarRef = useRef<HTMLDivElement | null>(null);
  const activeStageRef = useRef<number>(0);
  const lenisRef = useRef<Lenis | null>(null);

  const [activeStage, setActiveStage] = useState<number>(0);
  const [reducedMotion, setReducedMotion] = useState<boolean>(getInitialReducedMotion);
  const [grainCount] = useState<number>(getLockedGrainCount);

  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const onChange = (event: MediaQueryListEvent) => {
      setReducedMotion(event.matches);
    };
    setReducedMotion(mq.matches);
    mq.addEventListener("change", onChange);
    return () => {
      mq.removeEventListener("change", onChange);
    };
  }, []);

  // Pure continuous scrub via Lenis + GSAP ScrollTrigger (0.0 to 1.0 across <main>)
  useEffect(() => {
    const trackEl = trackRef.current;
    if (!trackEl) return;

    let lenis: Lenis | null = null;
    let rafTick: ((time: number) => void) | null = null;

    if (!reducedMotion) {
      lenis = new Lenis({
        duration: 1.05,
        easing: (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
        smoothWheel: true,
        touchMultiplier: 1.25,
      });
      lenisRef.current = lenis;
      lenis.on("scroll", ScrollTrigger.update);

      rafTick = (time: number) => {
        lenis?.raf(time * 1000);
      };
      gsap.ticker.add(rafTick);
      gsap.ticker.lagSmoothing(0);
    } else {
      lenisRef.current = null;
    }

    const trigger = ScrollTrigger.create({
      trigger: trackEl,
      start: "top top",
      end: "bottom bottom",
      scrub: true,
      onUpdate: (self) => {
        const clamped = Math.min(1, Math.max(0, self.progress));
        progressRef.current = clamped;

        if (progressBarRef.current) {
          progressBarRef.current.style.transform = `scaleX(${clamped})`;
        }

        const nextStage = resolveStageFromProgress(clamped);
        if (nextStage !== activeStageRef.current) {
          activeStageRef.current = nextStage;
          setActiveStage(nextStage);
        }
      },
    });

    ScrollTrigger.refresh();

    return () => {
      trigger.kill();
      if (rafTick) {
        gsap.ticker.remove(rafTick);
      }
      lenis?.destroy();
      lenisRef.current = null;
    };
  }, [reducedMotion]);

  const scrollToTop = useCallback(() => {
    if (reducedMotion || !lenisRef.current) {
      window.scrollTo({ top: 0, behavior: "auto" });
      progressRef.current = 0;
      if (progressBarRef.current) {
        progressBarRef.current.style.transform = "scaleX(0)";
      }
      activeStageRef.current = 0;
      setActiveStage(0);
      return;
    }
    lenisRef.current.scrollTo(0, { duration: 1.05 });
  }, [reducedMotion]);

  const scrollToCapabilities = useCallback(() => {
    const el = capabilitiesRef.current;
    if (!el) return;
    if (reducedMotion || !lenisRef.current) {
      el.scrollIntoView({ behavior: "auto", block: "start" });
      return;
    }
    lenisRef.current.scrollTo(el, { duration: 1.05, offset: -84 });
  }, [reducedMotion]);

  return (
    <div className="relative min-h-screen w-full bg-[#070709] text-[#F5F6F7] overflow-x-clip">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-4 focus:left-4 focus:z-[60] focus:rounded-lg focus:bg-[#F5F6F7] focus:px-4 focus:py-2 focus:text-[13px] focus:font-medium focus:text-[#070709] focus:shadow-lg"
      >
        Skip to main content
      </a>

      {/* Layer 0: Stage-reactive matte-obsidian studio backdrop */}
      <div
        aria-hidden="true"
        className="fixed inset-0 z-0 pointer-events-none"
        style={{
          background: getObsidianSpotlightBackground(activeStage),
        }}
      />

      {/* Layer 1: Quiet radial-masked structural grid */}
      <div
        aria-hidden="true"
        className="fixed inset-0 z-[1] surgical-grid opacity-55"
      />

      {/* Layer 2: Fixed fullscreen 3D SandCanvas (red & white capsule particles) */}
      <div className="fixed inset-0 z-10">
        <ErrorBoundary
          fallback={<div aria-hidden="true" className="fixed inset-0 bg-[#070709]" />}
        >
          <SandCanvas
            progressRef={progressRef}
            reducedMotion={reducedMotion}
            grainCount={grainCount}
            lightingPreset="obsidian"
          />
        </ErrorBoundary>
      </div>

      {/* Layer 3: Subtle tactile studio grain */}
      <div aria-hidden="true" className="fixed inset-0 z-[15] studio-grain" />

      {/* Floating Raycast-style glass pill navbar */}
      <header className="fixed top-4 inset-x-4 z-50 mx-auto max-w-7xl rounded-2xl border border-white/[0.08] bg-[#0F1014]/80 h-14 px-6 lg:px-8 backdrop-blur-xl flex items-center justify-between shadow-[0_12px_40px_rgba(0,0,0,0.45)] overflow-hidden">
        <button
          type="button"
          onClick={scrollToTop}
          className="inline-flex shrink-0 items-center rounded-lg py-1 text-left transition-[background-color,color,border-color,opacity,transform] duration-150 ease-[var(--ease-out)] hover:opacity-90 active:scale-[0.98]"
          aria-label="StripLint home"
        >
          <BrandLogo size="sm" />
        </button>

        <nav aria-label="Primary" className="hidden sm:flex items-center gap-6">
          <button
            type="button"
            onClick={scrollToTop}
            className="whitespace-nowrap shrink-0 text-[13px] font-medium text-[#A1A7B4] transition-[background-color,color,border-color,opacity,transform] duration-150 ease-[var(--ease-out)] hover:text-[#F5F6F7] active:scale-[0.98]"
          >
            Overview
          </button>
          <button
            type="button"
            onClick={scrollToCapabilities}
            className="whitespace-nowrap shrink-0 text-[13px] font-medium text-[#A1A7B4] transition-[background-color,color,border-color,opacity,transform] duration-150 ease-[var(--ease-out)] hover:text-[#F5F6F7] active:scale-[0.98]"
          >
            Capabilities
          </button>
          <Link
            to="/engine?mode=sandbox"
            className="whitespace-nowrap shrink-0 text-[13px] font-medium text-[#A1A7B4] transition-[background-color,color,border-color,opacity,transform] duration-150 ease-[var(--ease-out)] hover:text-[#F5F6F7] active:scale-[0.98]"
          >
            Sandbox
          </Link>
        </nav>

        <Link
          to="/engine"
          data-cta="nav-launch-engine"
          className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded-full bg-[#F5F6F7] px-4 text-[13px] font-medium whitespace-nowrap text-[#070709] transition-[background-color,color,border-color,opacity,transform] duration-150 ease-[var(--ease-out)] hover:bg-white active:scale-[0.98]"
        >
          <span>Launch engine</span>
          <ArrowUpRight className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} aria-hidden="true" />
        </Link>

        {/* Subtle continuous scroll progress hairline inside pill bottom edge */}
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-x-4 bottom-0 h-px overflow-hidden bg-white/[0.04]"
        >
          <div
            ref={progressBarRef}
            className="h-full w-full origin-left bg-white/35"
            style={{ transform: "scaleX(0)" }}
          />
        </div>
      </header>

      {/* Main continuous scroll track (120vh + 140vh + 140vh + 120vh = 520vh) */}
      <main id="main-content" ref={trackRef} className="relative z-20 pointer-events-none">
        {/* Hero Stage: Full strip (left copy, capsule right) */}
        <section
          aria-labelledby="hero-heading"
          className="relative h-[120vh] w-full"
        >
          <div className="sticky top-0 flex h-screen w-full items-end lg:items-center">
            <div
              aria-hidden="true"
              className="absolute inset-x-0 bottom-0 h-[56vh] bg-gradient-to-t from-[#070709]/92 via-[#070709]/55 to-transparent lg:hidden"
            />
            <div
              aria-hidden="true"
              className="hidden lg:block absolute inset-y-0 left-0 w-[52%] bg-gradient-to-r from-[#070709]/75 via-[#070709]/35 to-transparent"
            />
            <div className="relative mx-auto flex w-full max-w-[1440px] flex-col px-6 pb-20 lg:px-12 lg:pb-0">
              <div className="w-full max-w-xl lg:w-[40%] lg:max-w-[500px]">
                <h1
                  id="hero-heading"
                  className="font-sans text-[2.5rem] sm:text-[3.25rem] lg:text-[3.75rem] font-semibold leading-[1.06] tracking-[-0.035em]"
                >
                  <span className="block text-[#F5F6F7]">Every split strip needs</span>
                  <span className="block text-[#7E8492]">a readable label.</span>
                </h1>

                <p className="mt-5 max-w-[44ch] text-[15px] sm:text-[16px] leading-relaxed text-[#949BA8]">
                  Cut a medicine strip in half, and StripLint checks whether both pieces still show the drug name, dose, batch, and expiry date.
                </p>

                <div className="mt-8 flex flex-wrap items-center gap-4">
                  <Link
                    to="/engine"
                    data-cta="hero-launch-engine"
                    className="pointer-events-auto inline-flex h-10 items-center gap-1.5 rounded-full bg-[#F5F6F7] px-5 text-[13.5px] font-medium text-[#070709] transition-[background-color,color,border-color,opacity,transform] duration-150 ease-[var(--ease-out)] hover:bg-white active:scale-[0.98]"
                  >
                    <span>Launch engine</span>
                    <ArrowUpRight className="h-4 w-4 shrink-0" strokeWidth={1.75} aria-hidden="true" />
                  </Link>

                  <button
                    type="button"
                    onClick={scrollToCapabilities}
                    className="pointer-events-auto inline-flex h-10 items-center gap-1.5 px-2 text-[13.5px] font-medium text-[#A1A7B4] transition-[background-color,color,border-color,opacity,transform] duration-150 ease-[var(--ease-out)] hover:text-[#F5F6F7] active:scale-[0.98]"
                  >
                    <span>How it works</span>
                    <ArrowRight className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} aria-hidden="true" />
                  </button>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Fragmentation Stage: After a cut (right copy, severed pocket left) */}
        <section
          aria-labelledby="cut-heading"
          className="relative h-[140vh] w-full"
        >
          <div className="sticky top-0 flex h-screen w-full items-end lg:items-center">
            <div
              aria-hidden="true"
              className="absolute inset-x-0 bottom-0 h-[60vh] bg-gradient-to-t from-[#070709]/92 via-[#070709]/60 to-transparent lg:hidden"
            />
            <div
              aria-hidden="true"
              className="hidden lg:block absolute inset-y-0 right-0 w-[52%] bg-gradient-to-l from-[#070709]/75 via-[#070709]/35 to-transparent"
            />
            <div className="relative mx-auto flex w-full max-w-[1440px] flex-col px-6 pb-20 lg:px-12 lg:pb-0">
              <div className="w-full max-w-xl lg:ml-auto lg:w-[40%] lg:max-w-[500px]">
                <h2
                  id="cut-heading"
                  className="font-sans text-[2.25rem] sm:text-[2.875rem] lg:text-[3.375rem] font-semibold leading-[1.06] tracking-[-0.035em]"
                >
                  <span className="block text-[#F5F6F7]">One cut can leave pills</span>
                  <span className="block text-[#7E8492]">without name or expiry.</span>
                </h2>

                <p className="mt-5 max-w-[44ch] text-[15px] sm:text-[16px] leading-relaxed text-[#949BA8]">
                  Most 10-pill strips only print the label twice. Cut off a few pills, and one side usually loses its drug info.
                </p>

                <div
                  role="group"
                  aria-label="Baseline 2x5 cut and replay results"
                  className="mt-7 space-y-2.5 border-l border-white/[0.12] pl-4 font-mono-tech text-[12px] leading-5"
                >
                  <p className="text-[#A1A7B4]">
                    {STRIP_2X5_TOTALS.allConnectedEvents} connected cuts ·{" "}
                    {STRIP_2X5_TOTALS.connectedStockEvents} single-piece leftovers ·{" "}
                    {STRIP_2X5_TOTALS.rectangularEvents} straight cuts
                  </p>
                  <p className="flex items-center gap-2 text-[#FF6369]">
                    <span
                      aria-hidden="true"
                      className="h-1.5 w-1.5 shrink-0 rounded-full bg-[#E5484D]"
                    />
                    <span>
                      Only {CG.connectedJoint} of {STRIP_2X5_TOTALS.allConnectedEvents} cuts (
                      {CG.connectedJointPct}) keep both sides fully labeled
                    </span>
                  </p>
                  <p className="text-[#7E8492]">
                    Up to {STRIP_2X5_TOTALS.replayBaselinePeakIncompleteUnits} leftover pills end
                    up with no label
                  </p>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Placement Stage: Better placement (left copy, 2x5 strip right) */}
        <section
          aria-labelledby="placement-heading"
          className="relative h-[140vh] w-full"
        >
          <div className="sticky top-0 flex h-screen w-full items-end lg:items-center">
            <div
              aria-hidden="true"
              className="absolute inset-x-0 bottom-0 h-[60vh] bg-gradient-to-t from-[#070709]/92 via-[#070709]/60 to-transparent lg:hidden"
            />
            <div
              aria-hidden="true"
              className="hidden lg:block absolute inset-y-0 left-0 w-[52%] bg-gradient-to-r from-[#070709]/75 via-[#070709]/35 to-transparent"
            />
            <div className="relative mx-auto flex w-full max-w-[1440px] flex-col px-6 pb-20 lg:px-12 lg:pb-0">
              <div className="w-full max-w-xl lg:w-[40%] lg:max-w-[500px]">
                <h2
                  id="placement-heading"
                  className="font-sans text-[2.25rem] sm:text-[2.875rem] lg:text-[3.375rem] font-semibold leading-[1.06] tracking-[-0.035em]"
                >
                  <span className="block text-[#F5F6F7]">One extra label</span>
                  <span className="block text-[#7E8492]">doubles safe cuts.</span>
                </h2>

                <p className="mt-5 max-w-[44ch] text-[15px] sm:text-[16px] leading-relaxed text-[#949BA8]">
                  Printing one extra label more than doubles safe cuts without breaking any existing ones. Moving all three to the best spots pushes safety even higher.
                </p>

                <div
                  role="group"
                  aria-label="CG to CGJ and BEG comparison"
                  className="mt-7 space-y-2.5 border-l border-[#E5484D]/70 pl-4 font-mono-tech text-[12px] leading-5"
                >
                  <p className="text-[#F5F6F7]">
                    Add 1 label (CG → CGJ):{" "}
                    <span>
                      {CGJ.connectedJoint}/{STRIP_2X5_TOTALS.allConnectedEvents} safe cuts (
                      {CGJ.connectedJointPct})
                    </span>{" "}
                    <span className="text-[#949BA8]">
                      · +{CGJ.jointGainedVsCg} gained, {CGJ.jointLostVsCg} lost
                    </span>
                  </p>
                  <p className="text-[#A1A7B4]">
                    Move all 3 (BEG):{" "}
                    <span className="text-[#FF6369]">
                      {BEG.connectedJoint}/{STRIP_2X5_TOTALS.allConnectedEvents} safe cuts (
                      {BEG.connectedJointPct})
                    </span>{" "}
                    <span className="text-[#7E8492]">
                      · +{BEG.jointGainedVsCg} gained, {BEG.jointLostVsCg} lost
                    </span>
                  </p>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Finale Stage: Beneath crystallized wordmark and rings */}
        <section
          aria-labelledby="finale-heading"
          className="relative h-[120vh] w-full"
        >
          <div className="sticky top-0 flex h-screen w-full items-end justify-center">
            <div className="relative mx-auto flex w-full max-w-3xl flex-col items-center px-6 pb-20 sm:pb-24 text-center">
              <h2
                id="finale-heading"
                className="font-sans text-[2.25rem] sm:text-[3rem] lg:text-[3.5rem] font-semibold leading-[1.06] tracking-[-0.035em]"
              >
                <span className="block text-[#F5F6F7]">Cut the strip.</span>
                <span className="block text-[#7E8492]">Keep the label.</span>
              </h2>

              <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
                <Link
                  to="/engine"
                  data-cta="finale-launch-engine"
                  className="pointer-events-auto inline-flex h-10 items-center gap-1.5 rounded-full bg-[#F5F6F7] px-5 text-[13.5px] font-medium text-[#070709] transition-[background-color,color,border-color,opacity,transform] duration-150 ease-[var(--ease-out)] hover:bg-white active:scale-[0.98]"
                >
                  <span>Launch engine</span>
                  <ArrowUpRight className="h-4 w-4 shrink-0" strokeWidth={1.75} aria-hidden="true" />
                </Link>

                <Link
                  to="/engine?mode=sandbox"
                  className="pointer-events-auto inline-flex h-10 items-center gap-1.5 rounded-full border border-white/[0.12] bg-[#0F1014]/80 px-5 text-[13.5px] font-medium text-[#E2E5EB] backdrop-blur-md transition-[background-color,color,border-color,opacity,transform] duration-150 ease-[var(--ease-out)] hover:border-white/25 hover:text-white active:scale-[0.98]"
                >
                  <span>Try 10-pill sandbox</span>
                </Link>
              </div>

              <button
                type="button"
                onClick={scrollToCapabilities}
                className="pointer-events-auto mt-6 inline-flex items-center gap-1.5 text-[12px] font-medium text-[#7E8492] transition-[background-color,color,border-color,opacity,transform] duration-150 ease-[var(--ease-out)] hover:text-[#F5F6F7] active:scale-[0.98]"
              >
                <span>See how it works</span>
                <ArrowDown className="h-3.5 w-3.5" strokeWidth={1.75} aria-hidden="true" />
              </button>
            </div>
          </div>
        </section>
      </main>

      {/* Capabilities matte bento section & clean footer (covers fixed 3D canvas cleanly) */}
      <div className="relative z-30 border-t border-white/[0.06] bg-[#070709]">
        <section
          id="capabilities"
          ref={capabilitiesRef}
          aria-labelledby="capabilities-heading"
          className="scroll-mt-24 px-6 py-24"
        >
          <div className="mx-auto max-w-7xl">
            <div className="max-w-2xl">
              <h2
                id="capabilities-heading"
                className="font-sans text-[2rem] sm:text-[2.625rem] font-semibold leading-[1.08] tracking-[-0.035em]"
              >
                <span className="block text-[#F5F6F7]">From phone photo</span>
                <span className="block text-[#7E8492]">to safer strip.</span>
              </h2>
              <p className="mt-4 max-w-[54ch] text-[15px] leading-relaxed text-[#949BA8]">
                Snap a photo of any blister strip. AI reads the text, exact geometry tests every possible cut, and you review anything unclear.
              </p>
            </div>

            {/* Row 1: 3 equal matte bento cards */}
            <div className="mt-12 grid grid-cols-1 gap-4 md:grid-cols-3">
              {/* Card 1: Photo rectification */}
              <article className="flex flex-col overflow-hidden rounded-2xl border border-white/[0.08] bg-[#0F1014]">
                <div className="relative flex h-44 items-center justify-center overflow-hidden border-b border-white/[0.06] bg-[#090A0D]/80 p-5">
                  <svg
                    viewBox="0 0 240 120"
                    fill="none"
                    aria-hidden="true"
                    className="h-full w-full max-w-[240px]"
                  >
                    {/* Skewed source quad */}
                    <polygon
                      points="18,34 86,20 96,94 26,102"
                      stroke="#646B7A"
                      strokeWidth="1.25"
                      strokeDasharray="3 3"
                      fill="#14151B"
                      fillOpacity="0.65"
                    />
                    <circle cx="18" cy="34" r="2.2" fill="#E5484D" />
                    <circle cx="86" cy="20" r="2.2" fill="#E5484D" />
                    <circle cx="96" cy="94" r="2.2" fill="#E5484D" />
                    <circle cx="26" cy="102" r="2.2" fill="#E5484D" />

                    {/* Arrow */}
                    <path
                      d="M106 60H126M122 55L127 60L122 65"
                      stroke="#7E8492"
                      strokeWidth="1.25"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />

                    {/* Calibrated 2x5 orthogonal grid */}
                    <rect
                      x="138"
                      y="30"
                      width="86"
                      height="52"
                      rx="4"
                      fill="#14151B"
                      stroke="#C8CFD8"
                      strokeOpacity="0.55"
                      strokeWidth="1.25"
                    />
                    {[155.2, 172.4, 189.6, 206.8].map((x) => (
                      <line
                        key={x}
                        x1={x}
                        y1="30"
                        x2={x}
                        y2="82"
                        stroke="#2A2E38"
                        strokeWidth="1"
                      />
                    ))}
                    <line x1="138" y1="56" x2="224" y2="56" stroke="#2A2E38" strokeWidth="1" />
                    <text
                      x="181"
                      y="98"
                      textAnchor="middle"
                      fill="#7E8492"
                      fontSize="9"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      100 × 40 mm (2×5 demo)
                    </text>
                  </svg>
                </div>

                <div className="flex flex-1 flex-col gap-2 p-5">
                  <div className="flex items-center gap-2">
                    <ScanLine className="h-4 w-4 text-[#A1A7B4]" strokeWidth={1.75} aria-hidden="true" />
                    <h3 className="text-[15px] font-medium tracking-[-0.015em] text-[#F5F6F7]">
                      Flatten any photo
                    </h3>
                  </div>
                  <p className="text-[13.5px] leading-relaxed text-[#949BA8]">
                    Straightens tilted phone photos into a flat grid so every pill pocket and printed label lines up accurately.
                  </p>
                </div>
              </article>

              {/* Card 2: Cut simulation */}
              <article className="flex flex-col overflow-hidden rounded-2xl border border-white/[0.08] bg-[#0F1014]">
                <div className="relative flex h-44 flex-col items-center justify-center gap-3 overflow-hidden border-b border-white/[0.06] bg-[#090A0D]/80 p-5">
                  <svg
                    viewBox="0 0 240 88"
                    fill="none"
                    aria-hidden="true"
                    className="w-full max-w-[230px]"
                  >
                    {/* Outgoing piece (2x2 left) */}
                    <rect
                      x="12"
                      y="10"
                      width="84"
                      height="68"
                      rx="6"
                      fill="#14151B"
                      stroke="#E5484D"
                      strokeOpacity="0.65"
                      strokeWidth="1.25"
                    />
                    {[
                      [33, 28],
                      [71, 28],
                      [33, 60],
                      [71, 60],
                    ].map(([cx, cy], idx) => (
                      <ellipse
                        key={idx}
                        cx={cx}
                        cy={cy}
                        rx="11"
                        ry="8"
                        fill="#090A0D"
                        stroke="#3A3F4C"
                        strokeWidth="1"
                      />
                    ))}

                    {/* Cut seam */}
                    <line
                      x1="108"
                      y1="4"
                      x2="108"
                      y2="84"
                      stroke="#E5484D"
                      strokeWidth="1.5"
                      strokeDasharray="4 3"
                    />

                    {/* Remaining stock piece (2x3 right) */}
                    <rect
                      x="120"
                      y="10"
                      width="108"
                      height="68"
                      rx="6"
                      fill="#14151B"
                      stroke="rgba(245,246,247,0.22)"
                      strokeWidth="1.25"
                    />
                    {[
                      [140, 28],
                      [174, 28],
                      [208, 28],
                      [140, 60],
                      [174, 60],
                      [208, 60],
                    ].map(([cx, cy], idx) => (
                      <ellipse
                        key={idx}
                        cx={cx}
                        cy={cy}
                        rx="11"
                        ry="8"
                        fill={idx === 1 ? "#E5484D" : "#090A0D"}
                        fillOpacity={idx === 1 ? 0.28 : 1}
                        stroke={idx === 1 ? "#FF6369" : "#3A3F4C"}
                        strokeWidth="1"
                      />
                    ))}
                  </svg>

                  <div className="flex flex-wrap items-center justify-center gap-1.5 font-mono-tech text-[10px]">
                    {["NAME", "STRENGTH", "BATCH", "EXPIRY"].map((token) => (
                      <span
                        key={token}
                        className="rounded border border-white/[0.1] bg-[#14151B] px-1.5 py-0.5 text-[#A1A7B4]"
                      >
                        {token}
                      </span>
                    ))}
                  </div>
                </div>

                <div className="flex flex-1 flex-col gap-2 p-5">
                  <div className="flex items-center gap-2">
                    <Scissors className="h-4 w-4 text-[#A1A7B4]" strokeWidth={1.75} aria-hidden="true" />
                    <h3 className="text-[15px] font-medium tracking-[-0.015em] text-[#F5F6F7]">
                      Test every cut
                    </h3>
                  </div>
                  <p className="text-[13.5px] leading-relaxed text-[#949BA8]">
                    Tries every possible way to tear the strip and checks if both sides still show all four key details.
                  </p>
                </div>
              </article>

              {/* Card 3: Human review gate */}
              <article className="flex flex-col overflow-hidden rounded-2xl border border-white/[0.08] bg-[#0F1014]">
                <div className="relative flex h-44 items-center justify-center overflow-hidden border-b border-white/[0.06] bg-[#090A0D]/80 px-5 py-3">
                  <div className="w-full divide-y divide-white/[0.06]">
                    {REVIEW_ROWS.map((row) => (
                      <div
                        key={row.field}
                        className="flex items-center justify-between py-2.5"
                      >
                        <span className="text-[12px] text-[#C8CFD8]">{row.field}</span>
                        <span
                          className={
                            row.tone === "emerald"
                              ? "rounded border border-emerald-500/25 bg-emerald-500/10 px-2 py-0.5 font-mono-tech text-[10px] font-medium text-emerald-400"
                              : row.tone === "crimson"
                                ? "rounded border border-[#E5484D]/30 bg-[#E5484D]/10 px-2 py-0.5 font-mono-tech text-[10px] font-medium text-[#FF6369]"
                                : "rounded border border-amber-400/25 bg-amber-400/10 px-2 py-0.5 font-mono-tech text-[10px] font-medium text-amber-300"
                          }
                        >
                          {row.state}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="flex flex-1 flex-col gap-2 p-5">
                  <div className="flex items-center gap-2">
                    <ShieldCheck className="h-4 w-4 text-[#A1A7B4]" strokeWidth={1.75} aria-hidden="true" />
                    <h3 className="text-[15px] font-medium tracking-[-0.015em] text-[#F5F6F7]">
                      Never guesses
                    </h3>
                  </div>
                  <p className="text-[13.5px] leading-relaxed text-[#949BA8]">
                    Blurry or cut-off text stays marked UNKNOWN and goes to a person to review. Every edit saves a fresh copy.
                  </p>
                </div>
              </article>
            </div>

            {/* Row 2: 2 wider matte bento cards */}
            <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
              {/* Card 4: Layout comparison */}
              <article className="flex flex-col overflow-hidden rounded-2xl border border-white/[0.08] bg-[#0F1014]">
                <div className="relative flex h-44 flex-col justify-center overflow-hidden border-b border-white/[0.06] bg-[#090A0D]/80 px-6 py-5">
                  <div className="mb-3 flex items-center justify-between font-mono-tech text-[10px] uppercase tracking-[0.06em] text-[#7E8492]">
                    <span>Both sides labeled</span>
                    <span>10-pill test strip</span>
                  </div>

                  <div className="space-y-3">
                    {COMPARISON_ROWS.map((row) => (
                      <div key={row.code} className="space-y-1">
                        <div className="flex items-center justify-between font-mono-tech text-[12px]">
                          <span className="text-[#E2E5EB]">
                            {row.code}{" "}
                            <span className="text-[#7E8492]">· {row.role}</span>
                          </span>
                          <span className={row.textClass}>
                            {row.delta} · {row.pct}
                          </span>
                        </div>
                        <div className="h-2 w-full overflow-hidden rounded-full bg-white/[0.06]">
                          <div
                            className={`h-full rounded-full ${row.barClass}`}
                            style={{ width: `${row.width}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="flex flex-1 flex-col gap-2 p-5">
                  <div className="flex items-center gap-2">
                    <BarChart3 className="h-4 w-4 text-[#A1A7B4]" strokeWidth={1.75} aria-hidden="true" />
                    <h3 className="text-[15px] font-medium tracking-[-0.015em] text-[#F5F6F7]">
                      Find better label spots
                    </h3>
                  </div>
                  <p className="text-[13.5px] leading-relaxed text-[#949BA8]">
                    Compare current labels against smarter spots. Adding one label (CGJ) gains {CGJ.jointGainedVsCg} safe cuts with {CGJ.jointLostVsCg} lost; moving all three (BEG) reaches {BEG.connectedJoint}/{STRIP_2X5_TOTALS.allConnectedEvents} ({BEG.connectedJointPct}).
                  </p>
                </div>
              </article>

              {/* Card 5: Independent verifier */}
              <article className="flex flex-col overflow-hidden rounded-2xl border border-white/[0.08] bg-[#0F1014]">
                <div className="relative flex h-44 flex-col justify-center overflow-hidden border-b border-white/[0.06] bg-[#090A0D]/80 px-6 py-3">
                  <div className="divide-y divide-white/[0.06]">
                    {VERIFIER_CHECKS.map((item, idx) => (
                      <div
                        key={item.label}
                        className="flex items-center justify-between py-2 font-mono-tech text-[12px]"
                      >
                        <span className="inline-flex items-center gap-2 text-[#C8CFD8]">
                          {idx === VERIFIER_CHECKS.length - 1 ? (
                            <Lock className="h-3.5 w-3.5 text-[#A1A7B4]" strokeWidth={1.75} aria-hidden="true" />
                          ) : (
                            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" strokeWidth={1.75} aria-hidden="true" />
                          )}
                          <span>{item.label}</span>
                        </span>
                        <span className="text-[#F5F6F7]">{item.value}</span>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="flex flex-1 flex-col gap-2 p-5">
                  <div className="flex items-center gap-2">
                    <CheckCircle2 className="h-4 w-4 text-[#A1A7B4]" strokeWidth={1.75} aria-hidden="true" />
                    <h3 className="text-[15px] font-medium tracking-[-0.015em] text-[#F5F6F7]">
                      Exact math, double-checked
                    </h3>
                  </div>
                  <p className="text-[13.5px] leading-relaxed text-[#949BA8]">
                    AI never picks the score. Plain geometry computes every cut, and a separate checker double-checks the math.
                  </p>
                </div>
              </article>
            </div>
          </div>
        </section>

        {/* Clean minimal footer */}
        <footer className="border-t border-white/[0.06] px-6 py-12">
          <div className="mx-auto flex max-w-7xl flex-col gap-6">
            <div className="flex flex-col items-start justify-between gap-4 sm:flex-row sm:items-center">
              <button
                type="button"
                onClick={scrollToTop}
                className="inline-flex items-center rounded-lg py-1 transition-[background-color,color,border-color,opacity,transform] duration-150 ease-[var(--ease-out)] hover:opacity-90 active:scale-[0.98]"
                aria-label="Back to top"
              >
                <BrandLogo size="sm" />
              </button>

              <nav aria-label="Footer" className="flex flex-wrap items-center gap-6">
                <Link
                  to="/engine"
                  className="text-[13px] font-medium text-[#A1A7B4] transition-[background-color,color,border-color,opacity,transform] duration-150 ease-[var(--ease-out)] hover:text-[#F5F6F7] active:scale-[0.98]"
                >
                  Launch engine
                </Link>
                <Link
                  to="/engine?mode=sandbox"
                  className="text-[13px] font-medium text-[#A1A7B4] transition-[background-color,color,border-color,opacity,transform] duration-150 ease-[var(--ease-out)] hover:text-[#F5F6F7] active:scale-[0.98]"
                >
                  Sandbox
                </Link>
                <button
                  type="button"
                  onClick={scrollToCapabilities}
                  className="text-[13px] font-medium text-[#A1A7B4] transition-[background-color,color,border-color,opacity,transform] duration-150 ease-[var(--ease-out)] hover:text-[#F5F6F7] active:scale-[0.98]"
                >
                  Capabilities
                </button>
              </nav>
            </div>

            <p className="max-w-3xl text-[12px] leading-relaxed text-[#7E8492]">
              {NON_REGULATORY_DISCLAIMER}
            </p>
          </div>
        </footer>
      </div>
    </div>
  );
}

export default LandingPage;
