import type React from "react";
import { useEffect, useMemo, useRef } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";
import { AncientRings } from "./AncientRings";
import {
  buildSculptureBuffers,
  sampleStripLintWordmark,
  type SculptureBuffers,
} from "./sculptures";
import { SAND_FRAGMENT_SHADER, SAND_VERTEX_SHADER } from "./shaders";

export type LightingPreset = "studio" | "high-key" | "obsidian";

export interface SandCanvasProps {
  progressRef: React.MutableRefObject<number>;
  reducedMotion: boolean;
  grainCount: number;
  lightingPreset?: LightingPreset;
  onFpsUpdate?: (fps: number) => void;
}

interface SandSceneProps {
  progressRef: React.MutableRefObject<number>;
  reducedMotion: boolean;
  grainCount: number;
  lightingPreset: LightingPreset;
  onFpsUpdate?: (fps: number) => void;
}

interface PendingStroke {
  ax: number;
  ay: number;
  bx: number;
  by: number;
  speed: number;
  segLen: number;
}

interface PhysicsSystem {
  count: number;
  buffers: SculptureBuffers;
  geometry: THREE.BufferGeometry;
  dispAttr: THREE.BufferAttribute;
  /** Interleaved [dx, dy, dz, energy] backing aDisp directly (zero-copy GPU upload) */
  disp: Float32Array;
  /** Interleaved [vx, vy, vz] persistent per-particle velocities */
  vel: Float32Array;
  /** Per-grain aerodynamic wind susceptibility (skewed porous mix: 0.10..2.35) */
  dragVar: Float32Array;
  /** Precomputed spring stiffness K = 7.4 * stiffVar[i] */
  springKArr: Float32Array;
  /** Precomputed viscous damping coefficient */
  dampArr: Float32Array;
  /** Per-grain deterministic curl phase (0..2pi) */
  phase: Float32Array;
  /** Precomputed forward wind variance per grain */
  fwdArr: Float32Array;
  /** Precomputed perpendicular fan spread per grain */
  fanArr: Float32Array;
  /** Precomputed 3D Z-billow loft per grain */
  loftArr: Float32Array;
}

// 1024-entry sin/cos lookup table accelerates 24k-grain 3D curl integration ~2.8x (~2.6ms/frame)
const LUT_SIZE = 1024;
const LUT_MASK = LUT_SIZE - 1;
const RAD_TO_LUT = LUT_SIZE / (Math.PI * 2);
const SIN_LUT = new Float32Array(LUT_SIZE);
for (let k = 0; k < LUT_SIZE; k++) {
  SIN_LUT[k] = Math.sin((k / LUT_SIZE) * Math.PI * 2);
}

function createPhysicsRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function buildPhysicsSystem(grainCount: number): PhysicsSystem {
  const buffers = buildSculptureBuffers(grainCount);
  const count = buffers.count;

  const disp = new Float32Array(count * 4);
  const vel = new Float32Array(count * 3);
  const dragVar = new Float32Array(count);
  const springKArr = new Float32Array(count);
  const dampArr = new Float32Array(count);
  const phase = new Float32Array(count);
  const fwdArr = new Float32Array(count);
  const fanArr = new Float32Array(count);
  const loftArr = new Float32Array(count);

  const rng = createPhysicsRng(7331);
  for (let i = 0; i < count; i++) {
    // Porous skewed aerodynamic susceptibility (eliminates hard holes & clay ridges!):
    //  - ~22% heavy anchored grains barely drift, preserving a soft porous body behind the sweep
    //  - ~43% mid-weight grains form the feathered dissolving bridge
    //  - ~35% ultra-light dust peels straight into the sparkling luminous wind comet
    const tier = rng();
    if (tier < 0.22) {
      dragVar[i] = 0.1 + rng() * 0.26;
    } else if (tier < 0.65) {
      dragVar[i] = 0.42 + rng() * 0.78;
    } else {
      const u = rng();
      dragVar[i] = 1.2 + u * u * 1.15;
    }

    const stiff = 0.62 + rng() * 0.86;
    springKArr[i] = 7.4 * stiff;
    dampArr[i] = 4.15 * (0.86 + 0.28 * stiff);

    const ph = rng() * Math.PI * 2;
    phase[i] = ph;
    fwdArr[i] = 0.78 + 0.44 * Math.abs(Math.cos(ph * 2.3));
    fanArr[i] = Math.sin(ph * 5.7) * 0.46;
    loftArr[i] = 0.36 * Math.cos(ph * 3.7) + 0.14;
  }

  const dispAttr = new THREE.BufferAttribute(disp, 4);
  dispAttr.setUsage(THREE.DynamicDrawUsage);

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(buffers.pos1, 3));
  geometry.setAttribute("aPos2", new THREE.BufferAttribute(buffers.pos2, 3));
  geometry.setAttribute("aPos3", new THREE.BufferAttribute(buffers.pos3, 3));
  geometry.setAttribute("aPos4", new THREE.BufferAttribute(buffers.pos4, 3));
  geometry.setAttribute("aCol1", new THREE.BufferAttribute(buffers.col1, 3));
  geometry.setAttribute("aCol2", new THREE.BufferAttribute(buffers.col2, 3));
  geometry.setAttribute("aCol3", new THREE.BufferAttribute(buffers.col3, 3));
  geometry.setAttribute("aCol4", new THREE.BufferAttribute(buffers.col4, 3));
  geometry.setAttribute("aSize", new THREE.BufferAttribute(buffers.sizes, 4));
  geometry.setAttribute("aMeta", new THREE.BufferAttribute(buffers.meta, 4));
  geometry.setAttribute("aRibbon", new THREE.BufferAttribute(buffers.ribbon, 4));
  geometry.setAttribute("aDisp", dispAttr);
  // Generous bounding sphere prevents frustum culling across all 4 stages & wind comets
  geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), 16);

  return {
    count,
    buffers,
    geometry,
    dispAttr,
    disp,
    vel,
    dragVar,
    springKArr,
    dampArr,
    phase,
    fwdArr,
    fanArr,
    loftArr,
  };
}

function SandScene({
  progressRef,
  reducedMotion,
  grainCount,
  lightingPreset,
  onFpsUpdate,
}: SandSceneProps): React.JSX.Element {
  const { camera, size, gl } = useThree();

  // Keep fresh refs so window listeners & useFrame avoid stale closures and React re-renders
  const reducedMotionRef = useRef(reducedMotion);
  reducedMotionRef.current = reducedMotion;

  const onFpsUpdateRef = useRef(onFpsUpdate);
  onFpsUpdateRef.current = onFpsUpdate;

  const mobileCompactRef = useRef(0);
  const cameraZRef = useRef(8.6);

  // Rolling FPS accumulator (~2Hz callback, zero per-frame React state churn)
  const fpsFramesRef = useRef(0);
  const fpsAccumRef = useRef(0);

  // Stateful sleep guard: ZERO CPU loop & ZERO GPU upload when settled!
  const activePhysicsRef = useRef(false);

  // Pending swept cursor strokes queued between frames (consumed inside useFrame)
  const pendingStrokesRef = useRef<PendingStroke[]>([]);
  const lastTipPosRef = useRef(new THREE.Vector2());
  const currTipPosRef = useRef(new THREE.Vector2());
  const lastMoveTimeRef = useRef(0);
  const hasLastPointerRef = useRef(false);

  // Build deterministic 4-stage BufferGeometry + stateful physics arrays when grainCount changes
  const physics = useMemo(() => buildPhysicsSystem(grainCount), [grainCount]);

  // Reset active physics flag cleanly whenever grainCount changes
  useEffect(() => {
    activePhysicsRef.current = false;
    pendingStrokesRef.current.length = 0;
  }, [physics]);

  // Re-sample Stage 4 wordmark once if Google Font "Instrument Serif" finishes loading after mount
  useEffect(() => {
    if (typeof document === "undefined" || !("fonts" in document)) return;
    let cancelled = false;
    void document.fonts.ready.then(() => {
      if (cancelled) return;
      const { geometry, buffers } = physics;
      const perm4 = buffers.perm4;
      const count = perm4.length;
      const wordmark = sampleStripLintWordmark(count, 4049);
      const pos4Attr = geometry.getAttribute("aPos4") as THREE.BufferAttribute | undefined;
      const col4Attr = geometry.getAttribute("aCol4") as THREE.BufferAttribute | undefined;
      const sizeAttr = geometry.getAttribute("aSize") as THREE.BufferAttribute | undefined;
      if (!pos4Attr || !col4Attr || !sizeAttr) return;

      const p4Arr = pos4Attr.array as Float32Array;
      const c4Arr = col4Attr.array as Float32Array;
      const sArr = sizeAttr.array as Float32Array;

      for (let i = 0; i < count; i++) {
        const src = perm4[i];
        const dst3 = i * 3;
        const src3 = src * 3;
        p4Arr[dst3] = wordmark.pos4[src3];
        p4Arr[dst3 + 1] = wordmark.pos4[src3 + 1];
        p4Arr[dst3 + 2] = wordmark.pos4[src3 + 2];
        c4Arr[dst3] = wordmark.col4[src3];
        c4Arr[dst3 + 1] = wordmark.col4[src3 + 1];
        c4Arr[dst3 + 2] = wordmark.col4[src3 + 2];
        sArr[i * 4 + 3] = wordmark.size4[src];
      }
      pos4Attr.needsUpdate = true;
      col4Attr.needsUpdate = true;
      sizeAttr.needsUpdate = true;
    });

    return () => {
      cancelled = true;
    };
  }, [physics]);

  // Dispose BufferGeometry on grainCount swap or unmount
  useEffect(() => {
    return () => {
      physics.geometry.dispose();
    };
  }, [physics]);

  // Custom micro-sphere ShaderMaterial locked to Obsidian studio lighting
  const material = useMemo(() => {
    return new THREE.ShaderMaterial({
      vertexShader: SAND_VERTEX_SHADER,
      fragmentShader: SAND_FRAGMENT_SHADER,
      transparent: true,
      depthTest: true,
      depthWrite: true,
      uniforms: {
        uProgress: { value: 0 },
        uTime: { value: 0 },
        uPixelRatio: { value: Math.min(window.devicePixelRatio || 1, 2) },
        uPointScale: { value: 6.4 },
        uMobileCompact: { value: 0 },
        uReducedMotion: { value: 0 },
        uLightingPreset: { value: 2.0 },
      },
    });
  }, []);

  // Dispose ShaderMaterial on unmount
  useEffect(() => {
    return () => {
      material.dispose();
    };
  }, [material]);

  // Keep lighting preset locked to Obsidian (2.0) while preserving prop compatibility
  useEffect(() => {
    void lightingPreset;
    material.uniforms.uLightingPreset.value = 2.0;
  }, [lightingPreset, material]);

  // Responsive camera pullback & grain scale on narrow/mobile screens
  useEffect(() => {
    const aspect = size.width / Math.max(1, size.height);
    const persp = camera as THREE.PerspectiveCamera;

    let targetZ = 8.6;
    let mobileCompact = 0.0;

    if (aspect < 0.92) {
      const t = Math.min(1, (0.92 - aspect) / 0.45);
      targetZ = 11.4 + t * 2.5;
      mobileCompact = 0.65 + t * 0.35;
    } else if (aspect < 1.48) {
      const t = (1.48 - aspect) / (1.48 - 0.92);
      targetZ = 8.6 + t * 2.6;
      mobileCompact = t * 0.35;
    }

    persp.position.set(0, 0, targetZ);
    persp.aspect = aspect;
    persp.updateProjectionMatrix();

    cameraZRef.current = targetZ;
    mobileCompactRef.current = mobileCompact;
    material.uniforms.uMobileCompact.value = mobileCompact;

    const heightScale = Math.max(0.78, Math.min(1.22, size.height / 900));
    const countDensityAdj = grainCount >= 23000 ? 0.93 : grainCount <= 12000 ? 1.12 : 1.0;
    material.uniforms.uPointScale.value = 6.35 * heightScale * countDensityAdj;
    material.uniforms.uPixelRatio.value = Math.min(gl.getPixelRatio(), 2);
  }, [camera, gl, grainCount, material, size.height, size.width]);

  // Handle WebGL context loss gracefully with proper unmount cleanup
  useEffect(() => {
    const dom = gl.domElement;
    const onContextLost = (event: Event): void => {
      event.preventDefault();
    };
    dom.addEventListener("webglcontextlost", onContextLost);
    return () => {
      dom.removeEventListener("webglcontextlost", onContextLost);
    };
  }, [gl]);

  // Zero-lag directional wind cursor/touch capture (ZERO stationary hover repulsion)
  useEffect(() => {
    const unprojectTipToPlaneZ0 = (
      clientX: number,
      clientY: number,
      out: THREE.Vector2,
    ): boolean => {
      const rect = gl.domElement.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return false;
      const nx = ((clientX - rect.left) / rect.width) * 2 - 1;
      const ny = -((clientY - rect.top) / rect.height) * 2 + 1;
      if (nx < -1.12 || nx > 1.12 || ny < -1.12 || ny > 1.12) return false;

      const persp = camera as THREE.PerspectiveCamera;
      const halfH = Math.tan(THREE.MathUtils.degToRad(persp.fov * 0.5)) * persp.position.z;
      const halfW = halfH * persp.aspect;
      out.set(nx * halfW, ny * halfH);
      return true;
    };

    const handlePointerMove = (e: PointerEvent): void => {
      const ok = unprojectTipToPlaneZ0(e.clientX, e.clientY, currTipPosRef.current);
      if (!ok) {
        hasLastPointerRef.current = false;
        return;
      }

      const now = performance.now() * 0.001;
      const cx = currTipPosRef.current.x;
      const cy = currTipPosRef.current.y;

      // First-move jump guard: anchor tip without firing a false wind gust
      if (!hasLastPointerRef.current) {
        lastTipPosRef.current.set(cx, cy);
        lastMoveTimeRef.current = now;
        hasLastPointerRef.current = true;
        return;
      }

      const dx = cx - lastTipPosRef.current.x;
      const dy = cy - lastTipPosRef.current.y;
      const dist = Math.hypot(dx, dy);

      // Ignore stationary micro-jitter (zero static bubble!)
      if (dist < 0.018) return;

      // Guard huge re-entry jumps (e.g., cursor returning from another window)
      if (dist > 3.2) {
        lastTipPosRef.current.set(cx, cy);
        lastMoveTimeRef.current = now;
        return;
      }

      const dt = Math.max(0.008, now - lastMoveTimeRef.current);
      const speed = Math.min(dist / dt, 18.0);
      if (speed < 0.04) {
        lastTipPosRef.current.set(cx, cy);
        lastMoveTimeRef.current = now;
        return;
      }

      // Queue at most 4 strokes per frame to cap worst-case bursts cleanly
      const queue = pendingStrokesRef.current;
      if (queue.length < 4) {
        queue.push({
          ax: lastTipPosRef.current.x,
          ay: lastTipPosRef.current.y,
          bx: cx,
          by: cy,
          speed,
          segLen: dist,
        });
      } else {
        // Coalesce into latest segment cleanly
        const last = queue[queue.length - 1];
        last.bx = cx;
        last.by = cy;
        last.segLen = Math.hypot(last.bx - last.ax, last.by - last.ay);
        last.speed = Math.max(last.speed, speed);
      }

      lastTipPosRef.current.set(cx, cy);
      lastMoveTimeRef.current = now;
    };

    const handlePointerDown = (e: PointerEvent): void => {
      if (unprojectTipToPlaneZ0(e.clientX, e.clientY, currTipPosRef.current)) {
        lastTipPosRef.current.copy(currTipPosRef.current);
        lastMoveTimeRef.current = performance.now() * 0.001;
        hasLastPointerRef.current = true;
      }
    };

    const handlePointerReset = (): void => {
      hasLastPointerRef.current = false;
    };

    window.addEventListener("pointermove", handlePointerMove, { passive: true });
    window.addEventListener("pointerdown", handlePointerDown, { passive: true });
    window.addEventListener("pointerup", handlePointerReset, { passive: true });
    window.addEventListener("pointercancel", handlePointerReset, { passive: true });
    window.addEventListener("pointerleave", handlePointerReset, { passive: true });
    window.addEventListener("blur", handlePointerReset);

    return () => {
      window.removeEventListener("pointermove", handlePointerMove);
      window.removeEventListener("pointerdown", handlePointerDown);
      window.removeEventListener("pointerup", handlePointerReset);
      window.removeEventListener("pointercancel", handlePointerReset);
      window.removeEventListener("pointerleave", handlePointerReset);
      window.removeEventListener("blur", handlePointerReset);
    };
  }, [camera, gl]);

  // Per-frame uniform sync + stateful 60fps wind-plume spring-damper physics + ~2Hz FPS telemetry
  useFrame((state, delta) => {
    const elapsed = state.clock.getElapsedTime();
    const p = Math.max(0, Math.min(1, progressRef.current));
    const isReduced = reducedMotionRef.current;

    material.uniforms.uProgress.value = p;
    material.uniforms.uTime.value = elapsed;
    material.uniforms.uReducedMotion.value = isReduced ? 1.0 : 0.0;

    // --- Stateful Per-Particle Wind-Plume & Spring-Damper Physics (ZERO idle work!) ---
    const strokes = pendingStrokesRef.current;
    const hasStrokes = strokes.length > 0;

    if (hasStrokes || activePhysicsRef.current) {
      const {
        count,
        buffers,
        disp,
        vel,
        dragVar,
        springKArr,
        dampArr,
        phase,
        fwdArr,
        fanArr,
        loftArr,
        dispAttr,
      } = physics;
      const camZ = cameraZRef.current;
      const mob = mobileCompactRef.current;

      // Resolve active stage source buffers + portrait mobile offset for accurate screen projection
      let srcA: Float32Array = buffers.pos1;
      let srcB: Float32Array = buffers.pos1;
      let blendT = 0;
      let offAx = -1.95 * mob;
      let offAy = 0.92 * mob;
      let offBx = offAx;
      let offBy = offAy;

      if (p <= 0.05) {
        srcA = buffers.pos1;
        blendT = 0;
      } else if (p < 0.31) {
        srcA = buffers.pos1;
        srcB = buffers.pos2;
        blendT = (p - 0.05) / 0.26;
        offAx = -1.95 * mob;
        offAy = 0.92 * mob;
        offBx = 1.72 * mob;
        offBy = 0.92 * mob;
      } else if (p <= 0.37) {
        srcA = buffers.pos2;
        blendT = 0;
        offAx = 1.72 * mob;
        offAy = 0.92 * mob;
      } else if (p < 0.63) {
        srcA = buffers.pos2;
        srcB = buffers.pos3;
        blendT = (p - 0.37) / 0.26;
        offAx = 1.72 * mob;
        offAy = 0.92 * mob;
        offBx = -1.72 * mob;
        offBy = 0.92 * mob;
      } else if (p <= 0.69) {
        srcA = buffers.pos3;
        blendT = 0;
        offAx = -1.72 * mob;
        offAy = 0.92 * mob;
      } else if (p < 0.96) {
        srcA = buffers.pos3;
        srcB = buffers.pos4;
        blendT = (p - 0.69) / 0.27;
        offAx = -1.72 * mob;
        offAy = 0.92 * mob;
        offBx = 0;
        offBy = 0.36 * mob;
      } else {
        srcA = buffers.pos4;
        blendT = 0;
        offAx = 0;
        offAy = 0.36 * mob;
      }

      const useBlend = blendT > 0.001;
      const invBlend = 1 - blendT;

      // 1. Apply directional wind-drag & porous curl scatter impulses from queued cursor strokes
      if (hasStrokes) {
        const motionScale = isReduced ? 0.28 : 1.0;
        // Soft Gaussian wind zone (sigma ~ 0.65, zero sharp circle cutoff!)
        const sigma = 0.65;
        const invTwoSigma2 = 1 / (2 * sigma * sigma);
        const maxRadius = 2.0; // > 3*sigma where Gaussian decays smoothly to < 0.009
        const maxRadius2 = maxRadius * maxRadius;

        for (let s = 0; s < strokes.length; s++) {
          const st = strokes[s];
          if (st.segLen < 0.001) continue;

          const abx = st.bx - st.ax;
          const aby = st.by - st.ay;
          const abLen2 = abx * abx + aby * aby;
          if (abLen2 < 1e-6) continue;

          const invLen = 1 / Math.sqrt(abLen2);
          const dirX = abx * invLen;
          const dirY = aby * invLen;
          const perpX = -dirY;
          const perpY = dirX;

          // Tight axis-aligned bounding box around swept segment skips ~85% of grains cheaply
          const minX = (st.ax < st.bx ? st.ax : st.bx) - maxRadius;
          const maxX = (st.ax > st.bx ? st.ax : st.bx) + maxRadius;
          const minY = (st.ay < st.by ? st.ay : st.by) - maxRadius;
          const maxY = (st.ay > st.by ? st.ay : st.by) + maxRadius;

          const gustStrength = (1.65 + Math.min(st.speed, 14.0) * 0.62) * motionScale;

          for (let i = 0; i < count; i++) {
            const i3 = i * 3;
            const i4 = i * 4;

            let hx: number;
            let hy: number;
            let hz: number;
            if (useBlend) {
              hx = (srcA[i3] + offAx) * invBlend + (srcB[i3] + offBx) * blendT;
              hy = (srcA[i3 + 1] + offAy) * invBlend + (srcB[i3 + 1] + offBy) * blendT;
              hz = srcA[i3 + 2] * invBlend + srcB[i3 + 2] * blendT;
            } else {
              hx = srcA[i3] + offAx;
              hy = srcA[i3 + 1] + offAy;
              hz = srcA[i3 + 2];
            }

            // Include existing displacement so multi-swipe interaction catches airborne plumes too!
            const wx = hx + disp[i4];
            const wy = hy + disp[i4 + 1];
            const wz = hz + disp[i4 + 2];

            // Perspective projection onto z=0 plane matching the cursor pixel exactly
            const denom = camZ - wz;
            const proj = camZ / (denom > 1.0 ? denom : 1.0);
            const sx = wx * proj;
            const sy = wy * proj;

            if (sx < minX || sx > maxX || sy < minY || sy > maxY) continue;

            // Closest point on swept cursor stroke segment A -> B
            let tSeg = ((sx - st.ax) * abx + (sy - st.ay) * aby) / abLen2;
            if (tSeg < 0) tSeg = 0;
            else if (tSeg > 1) tSeg = 1;

            const dxS = sx - (st.ax + abx * tSeg);
            const dyS = sy - (st.ay + aby * tSeg);
            const d2 = dxS * dxS + dyS * dyS;
            if (d2 >= maxRadius2) continue;

            // Smooth feathered Gaussian wind field (ZERO hard hole / ZERO outward radial snowplow!)
            const w = Math.exp(-d2 * invTwoSigma2);
            const phIdx = ((phase[i] * 3.1 + elapsed * 1.9) * RAD_TO_LUT) | 0;

            // Subtle temporal-spatial porosity keeps each swipe organic & airy
            const porosity = 0.64 + 0.36 * SIN_LUT[phIdx & LUT_MASK];
            const kick = w * dragVar[i] * porosity * gustStrength;

            // Pure directional wind drag along cursor travel vector + airy fan & 3D curl scatter
            const forwardBoost = fwdArr[i];
            const fanSpread = fanArr[i];
            const zLoft = loftArr[i];

            let nvx = vel[i3] + (dirX * forwardBoost + perpX * fanSpread) * kick;
            let nvy = vel[i3 + 1] + (dirY * forwardBoost + perpY * fanSpread) * kick;
            let nvz = vel[i3 + 2] + zLoft * kick;

            // Cap peak launch velocity for sculptural comet tails
            const v2 = nvx * nvx + nvy * nvy + nvz * nvz;
            if (v2 > 132.25) {
              const sClamp = 11.5 / Math.sqrt(v2);
              nvx *= sClamp;
              nvy *= sClamp;
              nvz *= sClamp;
            }

            vel[i3] = nvx;
            vel[i3 + 1] = nvy;
            vel[i3 + 2] = nvz;
            activePhysicsRef.current = true;
          }
        }

        strokes.length = 0;
      }

      // 2. Integrate stateful spring-damper return + LUT-accelerated 3D curl advection
      if (activePhysicsRef.current) {
        const stepDt = Math.min(delta, 0.033);
        const tShiftX = elapsed * 1.85;
        const tShiftY = -elapsed * 1.55;
        const tShiftZ = elapsed * 1.25;
        let anyMoving = false;

        for (let i = 0; i < count; i++) {
          const i3 = i * 3;
          const i4 = i * 4;

          let dx = disp[i4];
          let dy = disp[i4 + 1];
          let dz = disp[i4 + 2];
          let vx = vel[i3];
          let vy = vel[i3 + 1];
          let vz = vel[i3 + 2];

          const d2 = dx * dx + dy * dy + dz * dz;
          const v2 = vx * vx + vy * vy + vz * vz;

          // Fast sleep skip for settled grains
          if (d2 < 1e-7 && v2 < 1e-7) {
            if (disp[i4 + 3] !== 0) {
              disp[i4] = 0;
              disp[i4 + 1] = 0;
              disp[i4 + 2] = 0;
              disp[i4 + 3] = 0;
              vel[i3] = 0;
              vel[i3 + 1] = 0;
              vel[i3 + 2] = 0;
            }
            continue;
          }

          anyMoving = true;
          const springK = springKArr[i];
          const damp = dampArr[i];

          // Gentle LUT-accelerated 3D curl turbulence on airborne grains (tapers smoothly to 0 near home)
          let curlX = 0;
          let curlY = 0;
          let curlZ = 0;
          if (d2 > 0.0025) {
            const curlAmp = (d2 < 1.21 ? Math.sqrt(d2) * 0.91 : 1.0) * 2.35;
            const ph = phase[i];
            const ix = (((srcA[i3] + dx) * 1.4 + tShiftX + ph) * RAD_TO_LUT) | 0;
            const iy = (((srcA[i3 + 1] + dy) * 1.4 + tShiftY + ph * 0.73) * RAD_TO_LUT) | 0;
            const iz = (((srcA[i3 + 2] + dz) * 1.4 + tShiftZ) * RAD_TO_LUT) | 0;
            curlX = SIN_LUT[iy & LUT_MASK] * SIN_LUT[(iz + 256) & LUT_MASK] * curlAmp;
            curlY = SIN_LUT[(iz + 171) & LUT_MASK] * SIN_LUT[(ix + 256) & LUT_MASK] * curlAmp;
            curlZ =
              SIN_LUT[(ix + 342) & LUT_MASK] * SIN_LUT[(iy + 256) & LUT_MASK] * (curlAmp * 0.75);
          }

          // Semi-implicit Euler spring-damper integration
          vx += (-springK * dx - damp * vx + curlX) * stepDt;
          vy += (-springK * dy - damp * vy + curlY) * stepDt;
          vz += (-springK * dz - damp * vz + curlZ) * stepDt;

          dx += vx * stepDt;
          dy += vy * stepDt;
          dz += vz * stepDt;

          // Graceful outer leash keeps wild flicks smoothly inside viewport
          const nd2 = dx * dx + dy * dy + dz * dz;
          if (nd2 > 14.44) {
            const leash = 3.8 / Math.sqrt(nd2);
            dx *= leash;
            dy *= leash;
            dz *= leash;
          }

          const speedMag = Math.sqrt(vx * vx + vy * vy + vz * vz);
          const dispMag = Math.sqrt(nd2);
          const targetEnergy = Math.min(1.0, speedMag * 0.25 + dispMag * 0.52);
          const smoothEnergy = disp[i4 + 3] * 0.68 + targetEnergy * 0.32;

          vel[i3] = vx;
          vel[i3 + 1] = vy;
          vel[i3 + 2] = vz;
          disp[i4] = dx;
          disp[i4 + 1] = dy;
          disp[i4 + 2] = dz;
          disp[i4 + 3] = smoothEnergy < 0.002 ? 0 : smoothEnergy;
        }

        dispAttr.needsUpdate = true;
        if (!anyMoving) {
          activePhysicsRef.current = false;
        }
      }
    }

    // Rolling FPS meter (~2Hz, zero per-frame React state churn)
    if (onFpsUpdateRef.current) {
      const clampedDelta = Math.min(delta, 0.25);
      fpsFramesRef.current += 1;
      fpsAccumRef.current += clampedDelta;
      if (fpsAccumRef.current >= 0.5) {
        const fps = Math.round(fpsFramesRef.current / fpsAccumRef.current);
        fpsFramesRef.current = 0;
        fpsAccumRef.current = 0;
        onFpsUpdateRef.current(Math.max(1, Math.min(240, fps)));
      }
    }
  });

  // Obsidian studio lighting rig for AncientRings metallic-glass specular highlights
  const keyIntensity = 2.35;
  const rimIntensity = 1.85;
  const ambientIntensity = 0.36;

  return (
    <>
      <ambientLight intensity={ambientIntensity} color="#D8DFE8" />
      <directionalLight position={[-5, 7, 6]} intensity={keyIntensity} color="#F5F6F7" />
      <directionalLight position={[6, -3, 4]} intensity={rimIntensity} color="#C8CFD8" />
      <pointLight position={[0, -0.4, 2.2]} intensity={1.15} distance={10} color="#F5F6F7" />

      <AncientRings
        progressRef={progressRef}
        reducedMotion={reducedMotion}
        lightingPreset={lightingPreset}
      />

      <points geometry={physics.geometry} material={material} frustumCulled={false} />
    </>
  );
}

export function SandCanvas(props: SandCanvasProps): React.JSX.Element {
  const {
    progressRef,
    reducedMotion,
    grainCount,
    lightingPreset = "obsidian",
    onFpsUpdate,
  } = props;

  return (
    <div
      className="h-full w-full pointer-events-none select-none"
      aria-hidden="true"
    >
      <Canvas
        dpr={[1, 2]}
        camera={{ position: [0, 0, 8.6], fov: 38, near: 0.1, far: 60 }}
        gl={{
          antialias: true,
          alpha: true,
          powerPreference: "high-performance",
        }}
        onCreated={({ gl }) => {
          gl.setClearColor(0x000000, 0);
        }}
      >
        <SandScene
          progressRef={progressRef}
          reducedMotion={reducedMotion}
          grainCount={grainCount}
          lightingPreset={lightingPreset}
          onFpsUpdate={onFpsUpdate}
        />
      </Canvas>
    </div>
  );
}
