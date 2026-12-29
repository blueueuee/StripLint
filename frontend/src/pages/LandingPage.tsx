import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import Lenis from "lenis";
import { ArrowUpRight } from "lucide-react";
import { BrandLogo } from "@/components/BrandLogo";
import { SandCanvas } from "@/components/sand/SandCanvas";
import {
  LEGAL_DISCLAIMER,
  STRIP_2X5_TOTALS,
  VERIFIED_DESIGNS,
} from "@/lib/benchmarks";
import { cn } from "@/lib/utils";

gsap.registerPlugin(ScrollTrigger);

interface StageMeta {
  index: number;
  code: string;
  label: string;
  targetProgress: number;
}

const STAGES: readonly StageMeta[] = [
  { index: 0, code: "01", label: "Full strip", targetProgress: 0 },
  { index: 1, code: "02", label: "After a cut", targetProgress: 0.34 },
  { index: 2, code: "03", label: "Better placement", targetProgress: 0.66 },
  { index: 3, code: "04", label: "Half a strip. Whole identity.", targetProgress: 1 },
] as const;

const CG = VERIFIED_DESIGNS.CG;
const CGJ = VERIFIED_DESIGNS.CGJ;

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
      ? ["72% 46%", "66% 58%"]
      : stage === 1
        ? ["28% 48%", "34% 52%"]
        : stage === 2
          ? ["68% 48%", "62% 54%"]
          : ["50% 42%", "50% 48%"];

  const [primaryPos, accentPos] = anchors;
  const secondaryTint =
    stage >= 2
      ? "rgba(212, 180, 117, 0.08)"
      : "rgba(217, 56, 58, 0.075)";

  return [
    `radial-gradient(ellipse 52% 48% at ${primaryPos}, rgba(200, 207, 216, 0.06) 0%, rgba(143, 152, 166, 0.02) 40%, transparent 70%)`,
    `radial-gradient(ellipse 38% 34% at ${accentPos}, ${secondaryTint} 0%, transparent 62%)`,
    "linear-gradient(180deg, #090A0D 0%, #08090C 55%, #090A0D 100%)",
  ].join(", ");
}

export function LandingPage() {
  const trackRef = useRef<HTMLDivElement | null>(null);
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

  // Pure continuous scrub via Lenis + GSAP ScrollTrigger (0.0 to 1.0, no snap, exact rewind)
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

  const getMaxScroll = useCallback((): number => {
    const trackEl = trackRef.current;
    if (trackEl) {
      return Math.max(0, trackEl.scrollHeight - window.innerHeight);
    }
    return Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
  }, []);

  const handleStageJump = useCallback(
    (stageIndex: number) => {
      const stage = STAGES[stageIndex];
      if (!stage) return;

      const clamped = Math.min(1, Math.max(0, stage.targetProgress));
      const targetY = clamped * getMaxScroll();

      if (reducedMotion || !lenisRef.current) {
        window.scrollTo({ top: targetY, behavior: "auto" });
        progressRef.current = clamped;
        if (progressBarRef.current) {
          progressBarRef.current.style.transform = `scaleX(${clamped})`;
        }
        const nextStage = resolveStageFromProgress(clamped);
        activeStageRef.current = nextStage;
        setActiveStage(nextStage);
        return;
      }

      lenisRef.current.scrollTo(targetY, { duration: 1.15 });
    },
    [getMaxScroll, reducedMotion]
  );

  return (
    <div className="relative min-h-screen w-full bg-[#090A0D] text-[#F5F6F7] overflow-x-clip">
      {/* Layer 0: Stage-reactive Obsidian studio spotlight */}
      <div
        aria-hidden="true"
        className="fixed inset-0 z-0 pointer-events-none"
        style={{
          background: getObsidianSpotlightBackground(activeStage),
        }}
      />

      {/* Layer 1: Quiet surgical radial-masked grid */}
      <div
        aria-hidden="true"
        className="fixed inset-0 z-[1] surgical-grid opacity-45"
      />

      {/* Layer 2: Fixed fullscreen 3D SandCanvas */}
      <div className="fixed inset-0 z-10">
        <SandCanvas
          progressRef={progressRef}
          reducedMotion={reducedMotion}
          grainCount={grainCount}
          lightingPreset="obsidian"
        />
      </div>

      {/* Layer 3: Subtle tactile studio grain */}
      <div aria-hidden="true" className="fixed inset-0 z-[15] studio-grain" />

      {/* Quiet flat top navigation */}
      <header className="fixed top-0 inset-x-0 z-40 bg-[#090A0D]/90 border-b border-[#232730]/70">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between gap-2 sm:gap-4 px-3 sm:px-6 lg:px-8">
          <button
            type="button"
            onClick={() => handleStageJump(0)}
            className="inline-flex min-h-[44px] shrink-0 items-center text-left focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#F5F6F7]"
            aria-label="StripLint home, jump to stage 01"
          >
            <BrandLogo size="sm" className="sm:hidden" />
            <BrandLogo size="md" className="hidden sm:inline-flex" />
          </button>

          <nav
            aria-label="Story stages"
            className="flex items-center gap-0.5 sm:gap-1"
          >
            {STAGES.map((stage) => {
              const isActive = activeStage === stage.index;
              return (
                <button
                  key={stage.code}
                  type="button"
                  onClick={() => handleStageJump(stage.index)}
                  aria-current={isActive ? "step" : undefined}
                  aria-label={`Stage ${stage.code}: ${stage.label}`}
                  className={cn(
                    "relative inline-flex min-h-[44px] min-w-[28px] sm:min-w-[44px] items-center justify-center px-1 sm:px-3 font-mono-tech text-[11px] sm:text-xs transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#F5F6F7]",
                    isActive
                      ? "text-[#F5F6F7]"
                      : "text-[#8F98A6] hover:text-[#C8CFD8]"
                  )}
                >
                  <span>{stage.code}</span>
                  <span
                    aria-hidden="true"
                    className={cn(
                      "absolute bottom-2 left-1 right-1 sm:left-2 sm:right-2 h-[2px] bg-[#D4B475] transition-opacity duration-200",
                      isActive ? "opacity-100" : "opacity-0"
                    )}
                  />
                </button>
              );
            })}
          </nav>

          <Link
            to="/engine"
            data-cta="nav-launch-engine"
            className="inline-flex h-10 sm:h-9 shrink-0 items-center gap-1.5 sm:gap-2 rounded-lg border border-[#232730] bg-[#111318] px-3 sm:px-4 text-xs sm:text-sm font-medium text-[#F5F6F7] transition-colors duration-150 hover:border-[#D4B475]/70 hover:bg-[#191C24] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#F5F6F7]"
          >
            <span>Launch engine</span>
            <ArrowUpRight className="h-4 w-4 shrink-0" strokeWidth={1.5} aria-hidden="true" />
          </Link>
        </div>

        {/* Continuous scroll hairline scrubbed via direct DOM ref */}
        <div aria-hidden="true" className="h-[1px] w-full bg-[#232730]/40 overflow-hidden">
          <div
            ref={progressBarRef}
            className="h-full w-full origin-left bg-[#D4B475]/80"
            style={{ transform: "scaleX(0)" }}
          />
        </div>
      </header>

      {/* Main continuous scroll track (120vh + 140vh + 140vh + 120vh = 520vh) */}
      <main ref={trackRef} className="relative z-20 pointer-events-none">
        {/* Stage 01: Full strip (left copy, capsule right) */}
        <section
          id="stage-01"
          aria-labelledby="stage-01-heading"
          className="relative h-[120vh] w-full"
        >
          <div className="sticky top-0 flex h-screen w-full items-end lg:items-center">
            <div
              aria-hidden="true"
              className="absolute inset-x-0 bottom-0 h-[56vh] bg-gradient-to-t from-[#090A0D]/92 via-[#090A0D]/55 to-transparent lg:hidden"
            />
            <div className="relative mx-auto flex w-full max-w-7xl flex-col px-6 pb-20 lg:px-8 lg:pb-0">
              <div className="w-full max-w-xl lg:w-[46%]">
                <p className="mb-4 font-mono-tech text-xs text-[#8F98A6]">
                  <span className="text-[#C8CFD8]">01</span> · Full strip
                </p>

                <h1
                  id="stage-01-heading"
                  className="font-display text-[2.75rem] sm:text-6xl lg:text-[4.5rem] leading-[1.0] tracking-[-0.02em] font-normal text-[#F5F6F7]"
                >
                  Every pill pack starts with a label
                </h1>

                <p className="mt-6 max-w-[44ch] text-base lg:text-[1.125rem] leading-7 text-[#C8CFD8]">
                  When someone cuts a blister strip into smaller pieces, StripLint checks whether the drug name, strength, batch, and expiry date stay readable on every piece.
                </p>

                <div className="mt-8 flex flex-wrap items-center gap-4">
                  <Link
                    to="/engine"
                    data-cta="hero-launch-engine"
                    className="pointer-events-auto inline-flex h-12 items-center gap-2 rounded-lg bg-[#F5F6F7] px-5 text-sm font-medium text-[#090A0D] transition-colors duration-150 hover:bg-[#C8CFD8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#F5F6F7]"
                  >
                    <span>Launch engine</span>
                    <ArrowUpRight className="h-4 w-4 shrink-0" strokeWidth={1.5} aria-hidden="true" />
                  </Link>

                  <button
                    type="button"
                    onClick={() => handleStageJump(1)}
                    className="pointer-events-auto inline-flex h-12 items-center gap-2 px-2 text-sm text-[#8F98A6] transition-colors duration-150 hover:text-[#F5F6F7] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#F5F6F7]"
                  >
                    <span aria-hidden="true" className="h-4 w-[1px] bg-[#8F98A6]/60" />
                    <span>See what happens on a cut</span>
                  </button>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Stage 02: After a cut (right copy, severed pocket left) */}
        <section
          id="stage-02"
          aria-labelledby="stage-02-heading"
          className="relative h-[140vh] w-full"
        >
          <div className="sticky top-0 flex h-screen w-full items-end lg:items-center">
            <div
              aria-hidden="true"
              className="absolute inset-x-0 bottom-0 h-[60vh] bg-gradient-to-t from-[#090A0D]/92 via-[#090A0D]/60 to-transparent lg:hidden"
            />
            <div className="relative mx-auto flex w-full max-w-7xl flex-col px-6 pb-20 lg:px-8 lg:pb-0">
              <div className="w-full max-w-xl lg:ml-auto lg:w-[46%]">
                <p className="mb-4 font-mono-tech text-xs text-[#8F98A6]">
                  <span className="text-[#F28B8D]">02</span> · After a cut
                </p>

                <h2
                  id="stage-02-heading"
                  className="font-display text-[2.5rem] sm:text-[3.5rem] lg:text-[4.125rem] leading-[1.02] tracking-[-0.02em] font-normal text-[#F5F6F7]"
                >
                  One cut can leave pills with no name or expiry
                </h2>

                <p className="mt-6 max-w-[44ch] text-base lg:text-[1.125rem] leading-7 text-[#C8CFD8]">
                  A standard 10-pill strip carries two printed labels. Cutting off a few tablets often leaves the rest of the strip unlabeled.
                </p>

                {/* Clean quiet typographic mono proof rows separating static cut count and step-by-step replay */}
                <div
                  role="group"
                  aria-label="Baseline cut count and step-by-step test results"
                  className="mt-8 space-y-3 border-l border-[#232730] pl-4 font-mono-tech text-xs leading-5"
                >
                  <p className="text-[#C8CFD8]">
                    {STRIP_2X5_TOTALS.cells}-pill strip ({STRIP_2X5_TOTALS.rows}×
                    {STRIP_2X5_TOTALS.cols}) · {STRIP_2X5_TOTALS.allConnectedEvents}{" "}
                    possible cuts ·{" "}
                    <span className="font-medium text-[#F5F6F7]">
                      {CG.connectedJoint} keep both sides labeled ({CG.connectedJointPct})
                    </span>
                  </p>

                  <p className="flex items-center gap-2 text-[#F28B8D]">
                    <span
                      aria-hidden="true"
                      className="h-1.5 w-1.5 shrink-0 rounded-full bg-[#D9383A]"
                    />
                    <span>
                      Step-by-step test: up to{" "}
                      {STRIP_2X5_TOTALS.replayBaselinePeakIncompleteUnits} pills left
                      unlabeled
                    </span>
                  </p>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Stage 03: Better placement (left copy, 2x5 strip right) */}
        <section
          id="stage-03"
          aria-labelledby="stage-03-heading"
          className="relative h-[140vh] w-full"
        >
          <div className="sticky top-0 flex h-screen w-full items-end lg:items-center">
            <div
              aria-hidden="true"
              className="absolute inset-x-0 bottom-0 h-[60vh] bg-gradient-to-t from-[#090A0D]/92 via-[#090A0D]/60 to-transparent lg:hidden"
            />
            <div className="relative mx-auto flex w-full max-w-7xl flex-col px-6 pb-20 lg:px-8 lg:pb-0">
              <div className="w-full max-w-xl lg:w-[46%]">
                <p className="mb-4 font-mono-tech text-xs text-[#8F98A6]">
                  <span className="text-[#D4B475]">03</span> · Better placement
                </p>

                <h2
                  id="stage-03-heading"
                  className="font-display text-[2.5rem] sm:text-[3.5rem] lg:text-[4.125rem] leading-[1.02] tracking-[-0.02em] font-normal text-[#F5F6F7]"
                >
                  One extra label in the right pocket doubles safety
                </h2>

                <p className="mt-6 max-w-[44ch] text-base lg:text-[1.125rem] leading-7 text-[#C8CFD8]">
                  Adding a single label on pocket J gives pockets C, G, and J full coverage. Safe cuts more than double, and every cut that worked before still works.
                </p>

                {/* Quiet mono proof row with Brushed Champagne Gold highlight on the safe-cut gain */}
                <div
                  role="group"
                  aria-label="Label placement CG to CGJ benchmark"
                  className="mt-8 border-l border-[#D4B475] pl-4 font-mono-tech text-xs leading-5 text-[#C8CFD8]"
                >
                  <p>
                    CG to CGJ ·{" "}
                    <span className="font-medium text-[#D4B475]">
                      {CGJ.connectedJoint} of {STRIP_2X5_TOTALS.allConnectedEvents} safe
                      cuts ({CGJ.connectedJointPct})
                    </span>{" "}
                    ·{" "}
                    <span className="font-medium text-[#F5E6C4]">
                      {CGJ.jointGainedVsCg} gained, {CGJ.jointLostVsCg} lost
                    </span>{" "}
                    · {CGJ.connectedOutgoing} of {STRIP_2X5_TOTALS.allConnectedEvents}{" "}
                    cut pieces labeled
                  </p>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Stage 04: Finale beneath crystallized wordmark and AncientRings */}
        <section
          id="stage-04"
          aria-labelledby="stage-04-heading"
          className="relative h-[120vh] w-full"
        >
          <div className="sticky top-0 flex h-screen w-full items-end justify-center">
            <div className="relative mx-auto flex w-full max-w-3xl flex-col items-center px-6 pb-20 sm:pb-24 text-center">
              <h2
                id="stage-04-heading"
                className="font-display text-3xl sm:text-5xl lg:text-[3.5rem] leading-[1.06] tracking-[-0.015em] font-normal text-[#F5F6F7]"
              >
                Half a strip. Whole identity.
              </h2>

              <div className="mt-8">
                <Link
                  to="/engine"
                  data-cta="finale-launch-engine"
                  className="pointer-events-auto inline-flex h-12 items-center gap-2 rounded-lg bg-[#F5F6F7] px-6 text-sm font-medium text-[#090A0D] transition-colors duration-150 hover:bg-[#C8CFD8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#F5F6F7]"
                >
                  <span>Launch engine</span>
                  <ArrowUpRight className="h-4 w-4 shrink-0" strokeWidth={1.5} aria-hidden="true" />
                </Link>
              </div>
            </div>
          </div>
        </section>
      </main>

      {/* Fixed pointer-events-none engineering disclaimer */}
      <footer
        aria-label="Engineering disclaimer"
        className="fixed bottom-2 inset-x-4 z-30 pointer-events-none text-center"
      >
        <p className="mx-auto max-w-5xl font-mono-tech text-[11px] leading-4 text-[#8F98A6]/75">
          {LEGAL_DISCLAIMER}
        </p>
      </footer>
    </div>
  );
}

export default LandingPage;
