/**
 * Procedural 3D sand sculpture geometry builders for StripLint UI-V3.
 *
 * Pure Monochrome Surgical palette basis:
 *  - Capsule Crimson (#D9383A) & ruby/blush shades
 *  - Ceramic White (#F5F6F7) & cool porcelain shading
 *  - Silver / Titanium / Smoked Graphite foil tones
 *  - ZERO gold, ZERO petrol teal.
 *
 * Stages:
 *  1. Hero tilted two-tone pharmaceutical capsule (right half, 1ST.png)
 *  2. Severed silver-graphite foil pocket + 3D domed white pill + severed high-contrast
 *     metadata band + jagged crimson tear + multi-strand blush-to-crimson sand wave (left half, 2ND.png)
 *  3. Tilted 2x5 A-J dark-graphite foil grid, ONLY C/G/J blazing in high-density Ceramic White
 *     & Specular Titanium with domed pills, 4 horizontal metadata bands, dashed crimson perforations,
 *     and orbital base ring hints (right half, 3RD.png Option A left panel)
 *  4. Crystallized monumental "StripLint" serif wordmark ("Strip" in 100% Capsule Crimson,
 *     "Lint" in 100% Ceramic White, floating cleanly above AncientRings)
 */

export interface SculptureBuffers {
  count: number;
  pos1: Float32Array;
  pos2: Float32Array;
  pos3: Float32Array;
  pos4: Float32Array;
  col1: Float32Array;
  col2: Float32Array;
  col3: Float32Array;
  col4: Float32Array;
  /** Packed [size1, size2, size3, size4] per grain */
  sizes: Float32Array;
  /** Packed [seed, delay12, delay23, delay34] per grain */
  meta: Float32Array;
  /** Packed [ribbonU, ribbonV, ribbonR, cloudAngle] per grain */
  ribbon: Float32Array;
  /** Deterministic permutation mapping raw Stage 4 wordmark indices into buffer slots */
  perm4: Uint32Array;
}

export interface WordmarkSampleResult {
  pos4: Float32Array;
  col4: Float32Array;
  size4: Float32Array;
}

type RGB = readonly [number, number, number];

// Pure Monochrome Surgical palette (normalized 0..1 RGB, ZERO gold, ZERO teal)
const CRIMSON: RGB = [0.851, 0.22, 0.227]; // #D9383A
const CRIMSON_BRIGHT: RGB = [0.945, 0.298, 0.31]; // #F14C4F
const CRIMSON_DEEP: RGB = [0.64, 0.115, 0.14]; // #A31D24
const CRIMSON_SHADOW: RGB = [0.42, 0.068, 0.088]; // #6B1116
const ROSE_MID: RGB = [0.9, 0.38, 0.4]; // #E66166
const BLUSH_CREST: RGB = [0.955, 0.82, 0.83]; // #F4D1D4
const BLUSH_WHITE: RGB = [0.975, 0.93, 0.935]; // #F9EDEE

const CERAMIC_PURE: RGB = [1.0, 1.0, 1.0]; // #FFFFFF
const CERAMIC_WHITE: RGB = [0.961, 0.965, 0.969]; // #F5F6F7
const CERAMIC_MID: RGB = [0.885, 0.9, 0.922]; // #E2E6EB
const CERAMIC_SHADOW: RGB = [0.715, 0.742, 0.785]; // #B6BDC8
const CERAMIC_CREVICE: RGB = [0.6, 0.63, 0.678]; // #99A1AD

const TITANIUM_SPEC: RGB = [0.91, 0.928, 0.95]; // #E8EDF2
const TITANIUM_POLISHED: RGB = [0.784, 0.812, 0.847]; // #C8CFD8
const TITANIUM_BRUSHED: RGB = [0.585, 0.62, 0.672]; // #959EAB
const STEEL_SMOKED: RGB = [0.365, 0.4, 0.455]; // #5D6674
const GRAPHITE_FOIL: RGB = [0.165, 0.188, 0.228]; // #2A303A
const GRAPHITE_DARK: RGB = [0.105, 0.12, 0.152]; // #1B1F27

// Rich Brushed Champagne Gold (#D4B475) palette reserved exclusively for Stage 3 C, G, J & orbital base hint
const CHAMPAGNE_GOLD: RGB = [0.831, 0.706, 0.459]; // #D4B475 primary brushed champagne gold
const CHAMPAGNE_IVORY: RGB = [0.961, 0.902, 0.769]; // #F5E6C4 specular champagne ivory highlight
const CHAMPAGNE_MID: RGB = [0.894, 0.792, 0.557]; // #E4CA8E warm champagne mid
const CHAMPAGNE_BRONZE: RGB = [0.478, 0.38, 0.196]; // #7A6132 deep brushed bronze

function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function mixRgb(a: RGB, b: RGB, t: number): [number, number, number] {
  const k = clamp01(t);
  return [
    a[0] + (b[0] - a[0]) * k,
    a[1] + (b[1] - a[1]) * k,
    a[2] + (b[2] - a[2]) * k,
  ];
}

function rotateXYZ(
  x: number,
  y: number,
  z: number,
  rx: number,
  ry: number,
  rz: number,
): [number, number, number] {
  // Z -> X -> Y intrinsic-style clean Euler rotation
  const cz = Math.cos(rz);
  const sz = Math.sin(rz);
  const x1 = x * cz - y * sz;
  const y1 = x * sz + y * cz;

  const cx = Math.cos(rx);
  const sx = Math.sin(rx);
  const y2 = y1 * cx - z * sx;
  const z2 = y1 * sx + z * cx;

  const cy = Math.cos(ry);
  const sy = Math.sin(ry);
  const x3 = x1 * cy + z2 * sy;
  const z3 = -x1 * sy + z2 * cy;

  return [x3, y2, z3];
}

function setVec3(arr: Float32Array, idx: number, x: number, y: number, z: number): void {
  const o = idx * 3;
  arr[o] = x;
  arr[o + 1] = y;
  arr[o + 2] = z;
}

/**
 * Stage 1: Dense tilted two-tone pharmaceutical capsule (1ST.png).
 * Top-left Capsule Crimson cap overlapping bottom-right Ceramic White body,
 * positioned on the right half of the viewport.
 */
function generateStage1Capsule(
  count: number,
  pos: Float32Array,
  col: Float32Array,
  sizes: Float32Array,
  meta: Float32Array,
  rng: () => number,
): void {
  const centerX = 2.18;
  const centerY = 0.14;
  const centerZ = 0.0;

  // Hard-gelatin outer cap slides over inner white body
  const rBody = 0.82;
  const rCap = 0.878;
  const halfCyl = 0.94;
  const seamY = -0.02;
  const creviceGap = 0.044;

  // Tilt so +Y maps to top-left (red cap) and -Y maps to bottom-right (white body)
  const rx = 0.16;
  const ry = -0.2;
  const rz = 0.77; // ~44 deg CCW

  // Studio upper-left key direction in world space for subtle base shading reinforcement
  const keyX = -0.48;
  const keyY = 0.62;
  const keyZ = 0.62;

  const redShellEnd = Math.floor(count * 0.465);
  const lipEnd = Math.floor(count * 0.502);
  const whiteShellEnd = Math.floor(count * 0.982);

  for (let i = 0; i < count; i++) {
    let lx = 0;
    let ly = 0;
    let lz = 0;
    let nx = 0;
    let ny = 0;
    let nz = 1;
    let grainSize = 0.95 + rng() * 0.24;
    let rgb: RGB;

    if (i < redShellEnd) {
      // Top-left Capsule Crimson outer cap (hemisphere + cylindrical sleeve)
      const isOuter = rng() < 0.915;
      const radialScale = isOuter
        ? 0.968 + 0.032 * rng()
        : 0.72 + 0.245 * Math.sqrt(rng());

      // Surface area weighting: hemisphere = 2*pi*R^2, cyl = 2*pi*R*(halfCyl - seamY)
      const cylLen = halfCyl - seamY;
      const hemiProb = rCap / (rCap + cylLen);
      const theta = rng() * Math.PI * 2;

      if (rng() < hemiProb) {
        // Upper hemisphere (u = sin(phi) uniform on [0, 1] -> uniform area on cap!)
        const u = rng();
        const ringR = Math.sqrt(Math.max(0, 1 - u * u));
        nx = ringR * Math.cos(theta);
        ny = u;
        nz = ringR * Math.sin(theta);
        lx = nx * rCap * radialScale;
        ly = halfCyl + ny * rCap * radialScale;
        lz = nz * rCap * radialScale;
      } else {
        // Upper cylinder sleeve down to overlap seam
        nx = Math.cos(theta);
        ny = 0;
        nz = Math.sin(theta);
        lx = nx * rCap * radialScale;
        ly = seamY + rng() * cylLen;
        lz = nz * rCap * radialScale;
      }

      const [wnx, wny, wnz] = rotateXYZ(nx, ny, nz, rx, ry, rz);
      const lit = clamp01((wnx * keyX + wny * keyY + wnz * keyZ) * 0.5 + 0.52);
      rgb =
        lit > 0.55
          ? mixRgb(CRIMSON, CRIMSON_BRIGHT, (lit - 0.55) / 0.45)
          : mixRgb(CRIMSON_DEEP, CRIMSON, lit / 0.55);

      // Subtle bevel darkening at exact overlap lip underside
      if (ly < seamY + 0.06) {
        rgb = mixRgb(rgb, CRIMSON_SHADOW, 0.28 * (1 - (ly - seamY) / 0.06));
      }
      if (!isOuter) {
        rgb = mixRgb(rgb, CRIMSON_DEEP, 0.45);
        grainSize *= 0.84;
      }
    } else if (i < lipEnd) {
      // Crisp hard-gelatin overlap shoulder lip ring at seamY
      const theta = rng() * Math.PI * 2;
      const radialT = rng();
      const rad = rBody + 0.012 + radialT * (rCap - rBody - 0.004);
      const lipY = seamY - 0.012 + rng() * 0.056;
      nx = Math.cos(theta);
      ny = -0.35;
      nz = Math.sin(theta);
      lx = nx * rad;
      ly = lipY;
      lz = nz * rad;

      const [wnx, wny, wnz] = rotateXYZ(nx, ny, nz, rx, ry, rz);
      const lit = clamp01((wnx * keyX + wny * keyY + wnz * keyZ) * 0.5 + 0.48);
      rgb = mixRgb(CRIMSON_SHADOW, CRIMSON, lit * 0.85 + radialT * 0.25);
      grainSize = 0.86 + rng() * 0.16;
    } else if (i < whiteShellEnd) {
      // Bottom-right Ceramic White body (cylinder below crevice + lower hemisphere)
      const isOuter = rng() < 0.915;
      const radialScale = isOuter
        ? 0.968 + 0.032 * rng()
        : 0.72 + 0.245 * Math.sqrt(rng());

      const topY = seamY - creviceGap;
      const cylLen = topY - -halfCyl;
      const hemiProb = rBody / (rBody + cylLen);
      const theta = rng() * Math.PI * 2;

      if (rng() < hemiProb) {
        const u = rng();
        const ringR = Math.sqrt(Math.max(0, 1 - u * u));
        nx = ringR * Math.cos(theta);
        ny = -u;
        nz = ringR * Math.sin(theta);
        lx = nx * rBody * radialScale;
        ly = -halfCyl + ny * rBody * radialScale;
        lz = nz * rBody * radialScale;
      } else {
        nx = Math.cos(theta);
        ny = 0;
        nz = Math.sin(theta);
        lx = nx * rBody * radialScale;
        ly = -halfCyl + rng() * cylLen;
        lz = nz * rBody * radialScale;
      }

      const [wnx, wny, wnz] = rotateXYZ(nx, ny, nz, rx, ry, rz);
      const lit = clamp01((wnx * keyX + wny * keyY + wnz * keyZ) * 0.5 + 0.52);
      rgb =
        lit > 0.55
          ? mixRgb(CERAMIC_WHITE, CERAMIC_PURE, (lit - 0.55) / 0.45)
          : mixRgb(CERAMIC_SHADOW, CERAMIC_WHITE, lit / 0.55);

      // Subtle contact ambient occlusion shadow directly beneath the red overlap lip
      const distBelowSeam = topY - ly;
      if (distBelowSeam < 0.14) {
        const ao = 1 - clamp01(distBelowSeam / 0.14);
        rgb = mixRgb(rgb, CERAMIC_CREVICE, ao * 0.62);
      }
      if (!isOuter) {
        rgb = mixRgb(rgb, CERAMIC_SHADOW, 0.42);
        grainSize *= 0.84;
      }
    } else {
      // Delicate floating micro-dust hugging the silhouette
      const theta = rng() * Math.PI * 2;
      const along = (rng() * 2 - 1) * (halfCyl + rCap * 0.9);
      const rad = rCap * (1.08 + rng() * 0.36);
      lx = Math.cos(theta) * rad;
      ly = along;
      lz = Math.sin(theta) * rad * 0.85;
      rgb = along > seamY ? mixRgb(CRIMSON, ROSE_MID, rng() * 0.4) : mixRgb(CERAMIC_MID, CERAMIC_WHITE, rng());
      grainSize = 0.46 + rng() * 0.24;
    }

    const [wx, wy, wz] = rotateXYZ(lx, ly, lz, rx, ry, rz);
    setVec3(pos, i, centerX + wx, centerY + wy, centerZ + wz);
    setVec3(col, i, rgb[0], rgb[1], rgb[2]);
    sizes[i * 4] = grainSize;

    // Smooth axial stagger for Transition 1 -> 2 (top-left cap leads organically)
    const axialNorm = clamp01(1 - (ly + 1.85) / 3.7);
    meta[i * 4 + 1] = clamp01(axialNorm * 0.72 + rng() * 0.28);
  }
}

/** Deterministic jagged foil tear X-profile for Stage 2 */
function stage2TearX(y: number): number {
  return (
    0.26 +
    0.13 * Math.sin(y * 3.15 + 0.45) +
    0.085 * Math.cos(y * 7.6 - 0.75) +
    0.055 * Math.sin(y * 15.1 + 1.1) -
    0.055 * y
  );
}

/**
 * Stage 2: Severed silver-graphite foil pocket (left-to-right orientation, 2ND.png).
 * Pure Monochrome Surgical: beveled titanium/graphite foil, raised 3D domed Ceramic White pill,
 * unmistakable severed high-contrast white/silver metadata band at the jagged Capsule Crimson
 * tear seam, and dramatic multi-strand blush-to-crimson sand wave peeling rightward.
 */
function generateStage2SeveredPocket(
  count: number,
  pos: Float32Array,
  col: Float32Array,
  sizes: Float32Array,
  meta: Float32Array,
  rng: () => number,
): void {
  const centerX = -2.35;
  const centerY = 0.06;
  const centerZ = 0.0;

  const rx = 0.075;
  const ry = 0.17;
  const rz = -0.025;

  const minX = -1.78;
  const halfH = 1.26;
  const cornerR = 0.22;

  // Pill dome geometry inside foil pocket
  const pillCx = -0.82;
  const pillCy = 0.18;
  const pillRx = 0.49;
  const pillRy = 0.71;
  const pillDepth = 0.56;

  // Severed horizontal metadata band below pill
  const bandYMin = -0.9;
  const bandYMax = -0.56;
  const bandXMin = -1.58;

  const frameEnd = Math.floor(count * 0.11);
  const foilEnd = Math.floor(count * 0.26);
  const pillEnd = Math.floor(count * 0.47);
  const bandEnd = Math.floor(count * 0.585);
  const tearEnd = Math.floor(count * 0.685);

  for (let i = 0; i < count; i++) {
    let lx = 0;
    let ly = 0;
    let lz = 0;
    let grainSize = 0.92 + rng() * 0.2;
    let rgb: RGB;
    let flowOrder = 0.5;

    if (i < frameEnd) {
      // Beveled metallic silver-titanium pocket frame (left, top, bottom edges + rounded left corners)
      const seg = rng();
      const bevelInset = rng() * 0.1;
      if (seg < 0.34) {
        // Left vertical beveled edge
        const y = (rng() * 2 - 1) * (halfH - cornerR);
        lx = minX + bevelInset;
        ly = y;
        lz = 0.055 * (1 - bevelInset / 0.1);
        rgb = mixRgb(TITANIUM_SPEC, TITANIUM_BRUSHED, bevelInset / 0.1);
      } else if (seg < 0.62) {
        // Top horizontal beveled edge up to tear
        const yEdge = halfH - bevelInset;
        const maxX = stage2TearX(yEdge) - 0.03;
        lx = minX + cornerR + rng() * Math.max(0.1, maxX - (minX + cornerR));
        ly = yEdge;
        lz = 0.058 * (1 - bevelInset / 0.1);
        rgb = mixRgb(TITANIUM_SPEC, TITANIUM_POLISHED, bevelInset / 0.1);
      } else if (seg < 0.9) {
        // Bottom horizontal beveled edge up to tear
        const yEdge = -halfH + bevelInset;
        const maxX = stage2TearX(yEdge) - 0.03;
        lx = minX + cornerR + rng() * Math.max(0.1, maxX - (minX + cornerR));
        ly = yEdge;
        lz = 0.045 * (1 - bevelInset / 0.1);
        rgb = mixRgb(STEEL_SMOKED, TITANIUM_BRUSHED, 1 - bevelInset / 0.1);
      } else {
        // Beveled rounded left corners (top-left and bottom-left)
        const isTop = rng() < 0.5;
        const ang = isTop
          ? Math.PI * 0.5 + rng() * Math.PI * 0.5
          : Math.PI + rng() * Math.PI * 0.5;
        const rad = cornerR - bevelInset;
        lx = minX + cornerR + Math.cos(ang) * rad;
        ly = (isTop ? halfH - cornerR : -halfH + cornerR) + Math.sin(ang) * rad;
        lz = 0.055 * (1 - bevelInset / 0.1);
        rgb = isTop ? TITANIUM_SPEC : TITANIUM_POLISHED;
      }
      grainSize = 0.84 + rng() * 0.16;
      flowOrder = 0.68 + rng() * 0.25;
    } else if (i < foilEnd) {
      // Embossed dark silver-graphite foil backing + stippled upper/lower rows
      const isStipple = rng() < 0.36;
      if (isStipple) {
        // Crisp horizontal embossed knurling rows across top & bottom foil margin (2ND.png)
        const topStrip = rng() < 0.62;
        const rowIdx = Math.floor(rng() * (topStrip ? 4 : 3));
        const y = topStrip
          ? halfH - 0.13 - rowIdx * 0.068
          : -halfH + 0.13 + rowIdx * 0.065;
        const maxX = stage2TearX(y) - 0.09;
        const colCount = 24;
        const colIdx = Math.floor(rng() * colCount);
        const uCol = (colIdx + 0.5) / colCount;
        lx = minX + 0.14 + uCol * Math.max(0.1, maxX - (minX + 0.14)) + (rng() - 0.5) * 0.015;
        ly = y + (rng() - 0.5) * 0.014;
        lz = 0.032 + rng() * 0.012;
        rgb = mixRgb(STEEL_SMOKED, TITANIUM_POLISHED, topStrip ? 0.58 + rng() * 0.25 : 0.38 + rng() * 0.2);
        grainSize = 0.72 + rng() * 0.16;
      } else {
        // Uniform recessed foil substrate avoiding pill cavity and metadata band
        let found = false;
        for (let attempt = 0; attempt < 8; attempt++) {
          const y = (rng() * 2 - 1) * (halfH - 0.1);
          const maxX = stage2TearX(y) - 0.05;
          const x = minX + 0.1 + rng() * Math.max(0.05, maxX - (minX + 0.1));
          const pdx = (x - pillCx) / (pillRx * 1.13);
          const pdy = (y - pillCy) / (pillRy * 1.1);
          const inPill = pdx * pdx + pdy * pdy < 1.0;
          const inBand = y >= bandYMin - 0.03 && y <= bandYMax + 0.03 && x >= bandXMin - 0.04;
          if (!inPill && !inBand) {
            lx = x;
            ly = y;
            found = true;
            break;
          }
        }
        if (!found) {
          ly = (rng() * 2 - 1) * (halfH - 0.12);
          lx = minX + 0.12 + rng() * 0.22;
        }
        lz = (rng() - 0.5) * 0.025;
        const sheen = clamp01((ly / halfH) * 0.4 + 0.5 - (lx - minX) * 0.12);
        rgb = mixRgb(GRAPHITE_FOIL, STEEL_SMOKED, sheen * 0.55 + rng() * 0.15);
        grainSize = 0.8 + rng() * 0.18;
      }
      flowOrder = 0.55 + rng() * 0.32;
    } else if (i < pillEnd) {
      // Raised 3D domed Ceramic White pill + crisp thermoform cavity flange
      const pType = rng();
      if (pType < 0.16) {
        // Thermoform cavity metallic ring & dark recessed shadow moat
        const ang = rng() * Math.PI * 2;
        const isRim = rng() < 0.65;
        const radMult = isRim ? 1.05 + rng() * 0.07 : 0.99 + rng() * 0.05;
        lx = pillCx + Math.cos(ang) * pillRx * radMult;
        ly = pillCy + Math.sin(ang) * pillRy * radMult;
        lz = isRim ? 0.05 + rng() * 0.02 : -0.04;
        rgb = isRim
          ? mixRgb(STEEL_SMOKED, TITANIUM_SPEC, clamp01(-Math.cos(ang) * 0.4 + Math.sin(ang) * 0.4 + 0.55))
          : GRAPHITE_DARK;
        grainSize = 0.78 + rng() * 0.14;
      } else {
        // Lush 3D domed Ceramic White pill bulge
        const ang = rng() * Math.PI * 2;
        // Area-biased towards full convex dome curvature
        const r = Math.sqrt(rng());
        // Rounded oblong/superellipse-like pill profile
        const ux = Math.cos(ang) * r;
        const uy = Math.sin(ang) * r;
        const rSq = Math.min(0.998, ux * ux + uy * uy);
        const domeZ = Math.sqrt(1 - rSq) * pillDepth;

        lx = pillCx + ux * pillRx;
        ly = pillCy + uy * pillRy;
        lz = 0.04 + domeZ + (rng() - 0.5) * 0.018;

        // Crisp 3D pill shading matching upper-left studio light
        const lit = clamp01(-ux * 0.45 + uy * 0.5 + Math.sqrt(1 - rSq) * 0.65);
        rgb =
          lit > 0.6
            ? mixRgb(CERAMIC_WHITE, CERAMIC_PURE, (lit - 0.6) / 0.4)
            : mixRgb(CERAMIC_SHADOW, CERAMIC_WHITE, lit / 0.6);
        grainSize = 0.94 + rng() * 0.22;
      }
      flowOrder = 0.62 + rng() * 0.28;
    } else if (i < bandEnd) {
      // Unmistakable severed high-contrast metadata band cut cleanly at the crimson tear edge
      const part = rng();
      if (part < 0.16) {
        // Torn-off floating micro-stub of metadata band just right of the tear fracture!
        const y = bandYMin + 0.05 + rng() * (bandYMax - bandYMin - 0.1);
        const tx = stage2TearX(y);
        const stubU = rng();
        lx = tx + 0.13 + stubU * 0.24;
        ly = y - stubU * 0.07 + (rng() - 0.5) * 0.015;
        lz = 0.07 + stubU * 0.12;
        const isTopLine = y > (bandYMin + bandYMax) * 0.5;
        rgb =
          stubU > 0.72
            ? mixRgb(BLUSH_CREST, CRIMSON_BRIGHT, (stubU - 0.72) / 0.28)
            : isTopLine
              ? CERAMIC_PURE
              : TITANIUM_SPEC;
        grainSize = 0.68 + rng() * 0.16;
        flowOrder = 0.28 + rng() * 0.18;
      } else if (part < 0.34) {
        // Dark contrasting recessed backing strip behind the severed printed text
        const y = bandYMin + rng() * (bandYMax - bandYMin);
        const maxX = stage2TearX(y) - 0.03;
        lx = bandXMin + rng() * Math.max(0.05, maxX - bandXMin);
        ly = y;
        lz = 0.018;
        rgb = GRAPHITE_DARK;
        grainSize = 0.78 + rng() * 0.14;
        flowOrder = 0.45 + rng() * 0.2;
      } else {
        // High-contrast printed white/titanium metadata lines cleanly truncated at tearX(y)
        const lineIdx = Math.floor(rng() * 3); // 3 crisp horizontal printed data tracks
        const trackY =
          lineIdx === 0
            ? bandYMax - 0.065
            : lineIdx === 1
              ? (bandYMin + bandYMax) * 0.5
              : bandYMin + 0.065;
        const lyBand = trackY + (rng() - 0.5) * (lineIdx === 0 ? 0.052 : 0.036);
        const maxX = stage2TearX(lyBand) - 0.02;
        const span = Math.max(0.05, maxX - (bandXMin + 0.04));

        // Segmented print blocks mimicking real lot/expiry foil printing
        const rawU = rng();
        const segMask = Math.sin(rawU * 26.0 + lineIdx * 2.1);
        const u = segMask < -0.58 ? rawU * 0.96 : rawU;
        lx = bandXMin + 0.04 + u * span;
        ly = lyBand;
        lz = 0.055 + (rng() - 0.5) * 0.01;

        // Sharp crimson cut-edge warning flash right where the tear severs the print band
        const distToTear = maxX - lx;
        if (distToTear < 0.085) {
          rgb = mixRgb(CRIMSON_BRIGHT, CERAMIC_PURE, distToTear / 0.085);
        } else {
          rgb = lineIdx === 0 ? CERAMIC_PURE : mixRgb(TITANIUM_SPEC, CERAMIC_WHITE, rng());
        }
        grainSize = 0.74 + rng() * 0.16;
        flowOrder = 0.42 + rng() * 0.2;
      }
    } else if (i < tearEnd) {
      // Jagged Capsule Crimson tear seam running cleanly down the right foil edge
      const y = (rng() * 2 - 1) * halfH;
      const tx = stage2TearX(y);
      const jitterX = (rng() - 0.42) * 0.11;
      lx = tx + jitterX;
      ly = y + (rng() - 0.5) * 0.03;
      lz = 0.045 + Math.sin(y * 9.0) * 0.03 + (rng() - 0.5) * 0.04;

      const hot = clamp01(1 - Math.abs(jitterX) / 0.08);
      rgb = mixRgb(CRIMSON_DEEP, CRIMSON_BRIGHT, hot * 0.8 + rng() * 0.2);
      grainSize = 0.86 + rng() * 0.22;
      flowOrder = 0.32 + rng() * 0.18;
    } else {
      // Dramatic 11-strand stratified blush-to-crimson unraveling sand wave peeling rightward (2ND.png)
      const strandCount = 11;
      const strandIdx = i % strandCount;
      const sNorm = strandIdx / (strandCount - 1); // 0 (bottom) .. 1 (top)
      const yStart = -halfH * 0.94 + sNorm * (halfH * 1.88);
      const xStart = stage2TearX(yStart);

      // u = 0 at tear edge -> 1 at peeling rightward wave tips (slightly denser near body, airy tips)
      const u = Math.pow(rng(), 0.82);
      const reach = 1.25 + 0.42 * Math.sin(sNorm * Math.PI) + 0.22 * Math.cos(strandIdx * 2.1);

      const wavePhase = strandIdx * 0.78;
      const waveY =
        Math.sin(u * 4.6 + wavePhase) * (0.14 + 0.36 * u) +
        Math.cos(u * 2.4 - sNorm * 3.1) * 0.24 * u;
      const waveZ =
        Math.sin(u * 3.9 + wavePhase * 1.2) * (0.16 + 0.38 * u) - 0.14 * u;

      // Cross-sectional ribbon spread widens gently as strands peel into spray
      const spread = (0.045 + 0.19 * u * u) * (rng() < 0.18 ? 2.1 : 1.0);
      const ang = rng() * Math.PI * 2;
      const rad = Math.sqrt(rng()) * spread;

      lx = xStart + 0.04 + u * reach + (rng() - 0.5) * 0.06 * u;
      ly = yStart + waveY + Math.cos(ang) * rad;
      lz = 0.04 + waveZ + Math.sin(ang) * rad;

      // Stratified blush-white crests -> rose -> rich Capsule Crimson troughs
      const crestSignal = clamp01(
        0.5 +
          0.45 * Math.cos(u * 4.6 + wavePhase) +
          (strandIdx % 3 === 0 ? 0.26 : -0.1) +
          (sNorm - 0.45) * 0.22,
      );

      if (crestSignal > 0.74) {
        rgb = mixRgb(BLUSH_CREST, BLUSH_WHITE, (crestSignal - 0.74) / 0.26);
      } else if (crestSignal > 0.46) {
        rgb = mixRgb(ROSE_MID, BLUSH_CREST, (crestSignal - 0.46) / 0.28);
      } else if (crestSignal > 0.22) {
        rgb = mixRgb(CRIMSON, ROSE_MID, (crestSignal - 0.22) / 0.24);
      } else {
        rgb = mixRgb(CRIMSON_DEEP, CRIMSON, crestSignal / 0.22);
      }

      grainSize = (0.98 - 0.36 * u) * (0.85 + rng() * 0.32);
      // Rightmost wave tips lead naturally into Transition 2 -> 3!
      flowOrder = clamp01((1 - u) * 0.36 + rng() * 0.14);
    }

    const [wx, wy, wz] = rotateXYZ(lx, ly, lz, rx, ry, rz);
    setVec3(pos, i, centerX + wx, centerY + wy, centerZ + wz);
    setVec3(col, i, rgb[0], rgb[1], rgb[2]);
    sizes[i * 4 + 1] = grainSize;
    meta[i * 4 + 2] = clamp01(flowOrder);
  }
}

/**
 * Stage 3: Tilted 2x5 A-J dark-graphite foil grid (3RD.png Option A left panel, Pure Monochrome Surgical).
 * 7 understated recessed circular cavities (A,B,D,E,F,H,I); ONLY C, G, J blazing in high-density
 * Ceramic White & Specular Silver/Titanium bordered pockets with lush 3D domed white pills,
 * 4 crisp horizontal metadata bands, floating silver micro-dust, dashed Capsule Crimson
 * perforation seams, and subtle orbital base ring hints below.
 */
function generateStage3OptimalGrid(
  count: number,
  pos: Float32Array,
  col: Float32Array,
  sizes: Float32Array,
  meta: Float32Array,
  rng: () => number,
): void {
  const centerX = 2.25;
  const centerY = 0.12;
  const centerZ = 0.0;

  // Architectural 3D card tilt matching 3RD.png Option A
  const rx = 0.21;
  const ry = -0.25;
  const rz = -0.04;

  const cols = 5;
  const rows = 2;
  const cellW = 0.8;
  const cellH = 1.06;
  const cardW = cols * cellW; // 4.00
  const cardH = rows * cellH; // 2.12
  const halfW = cardW * 0.5;
  const halfH = cardH * 0.5;

  // Cell indices: Top row A(0), B(1), C(2), D(3), E(4); Bottom row F(5), G(6), H(7), I(8), J(9)
  // ONLY C(2), G(6), J(9) blaze as optimal pockets
  const optimalList: readonly number[] = [2, 6, 9];
  const inactiveList: readonly number[] = [0, 1, 3, 4, 5, 7, 8];

  const cardFrameEnd = Math.floor(count * 0.11);
  const inactiveEnd = Math.floor(count * 0.285);
  const optimalEnd = Math.floor(count * 0.785); // 50% of all grains focused on hero C, G, J pockets!
  const seamEnd = Math.floor(count * 0.92);

  const cellCenter = (idx: number): [number, number] => {
    const r = Math.floor(idx / cols);
    const c = idx % cols;
    const cx = -halfW + (c + 0.5) * cellW;
    const cy = r === 0 ? cellH * 0.5 : -cellH * 0.5;
    return [cx, cy];
  };

  for (let i = 0; i < count; i++) {
    let lx = 0;
    let ly = 0;
    let lz = 0;
    let grainSize = 0.88 + rng() * 0.18;
    let rgb: RGB;
    let useCardTransform = true;

    if (i < cardFrameEnd) {
      // Crisp dark smoked-graphite outer perimeter + subtle foil base
      const isPerimeter = rng() < 0.58;
      if (isPerimeter) {
        const edge = rng();
        if (edge < 0.5) {
          const top = edge < 0.25;
          lx = (rng() * 2 - 1) * halfW;
          ly = (top ? halfH : -halfH) + (rng() - 0.5) * 0.032;
          rgb = top ? TITANIUM_BRUSHED : STEEL_SMOKED;
        } else {
          const left = edge < 0.75;
          lx = (left ? -halfW : halfW) + (rng() - 0.5) * 0.032;
          ly = (rng() * 2 - 1) * halfH;
          rgb = left ? TITANIUM_BRUSHED : STEEL_SMOKED;
        }
        lz = 0.015;
        grainSize = 0.76 + rng() * 0.14;
      } else {
        // Subtle dark foil field across inactive cells
        const idx = inactiveList[Math.floor(rng() * inactiveList.length)];
        const [cx, cy] = cellCenter(idx);
        lx = cx + (rng() - 0.5) * (cellW - 0.08);
        ly = cy + (rng() - 0.5) * (cellH - 0.08);
        lz = -0.015;
        rgb = mixRgb(GRAPHITE_DARK, GRAPHITE_FOIL, rng() * 0.85);
        grainSize = 0.74 + rng() * 0.16;
      }
    } else if (i < inactiveEnd) {
      // 7 understated recessed circular blister cavities (A, B, D, E, F, H, I)
      const cellIdx = inactiveList[i % inactiveList.length];
      const [cx, cy] = cellCenter(cellIdx);
      const cavCy = cy + 0.06;
      const cavR = 0.235;
      const part = rng();

      if (part < 0.54) {
        // Crisp thin recessed circular rim outline
        const ang = rng() * Math.PI * 2;
        const rad = cavR + (rng() - 0.5) * 0.022;
        lx = cx + Math.cos(ang) * rad;
        ly = cavCy + Math.sin(ang) * rad;
        lz = -0.012;
        const rimLit = clamp01(-Math.cos(ang) * 0.35 + Math.sin(ang) * 0.35 + 0.5);
        rgb = mixRgb(GRAPHITE_FOIL, STEEL_SMOKED, rimLit * 0.88);
        grainSize = 0.72 + rng() * 0.14;
      } else if (part < 0.84) {
        // Quiet recessed concave circular well interior
        const ang = rng() * Math.PI * 2;
        const r = Math.sqrt(rng()) * (cavR - 0.018);
        lx = cx + Math.cos(ang) * r;
        ly = cavCy + Math.sin(ang) * r;
        lz = -0.065 * Math.sqrt(Math.max(0, 1 - (r / cavR) * (r / cavR)));
        rgb = mixRgb(GRAPHITE_DARK, GRAPHITE_FOIL, 0.35 + rng() * 0.45);
        grainSize = 0.7 + rng() * 0.16;
      } else {
        // Subtle understated cell corner outline hint
        const halfInnerW = cellW * 0.5 - 0.065;
        const halfInnerH = cellH * 0.5 - 0.065;
        const horiz = rng() < 0.5;
        if (horiz) {
          lx = cx + (rng() * 2 - 1) * halfInnerW;
          ly = cy + (rng() < 0.5 ? halfInnerH : -halfInnerH);
        } else {
          lx = cx + (rng() < 0.5 ? halfInnerW : -halfInnerW);
          ly = cy + (rng() * 2 - 1) * halfInnerH;
        }
        lz = -0.01;
        rgb = mixRgb(GRAPHITE_FOIL, STEEL_SMOKED, 0.45);
        grainSize = 0.62 + rng() * 0.12;
      }
    } else if (i < optimalEnd) {
      // ONLY C, G, J highlighted in rich, unmistakable Brushed Champagne Gold (#D4B475 / #F5E6C4 / #7A6132)
      const cellIdx = optimalList[i % optimalList.length];
      const [cx, cy] = cellCenter(cellIdx);
      const halfInnerW = cellW * 0.5 - 0.052;
      const halfInnerH = cellH * 0.5 - 0.052;

      const sub = rng();
      if (sub < 0.32) {
        // Rich double-beveled Brushed Champagne Gold (#D4B475) pocket border with #F5E6C4 upper highlights
        const horiz = rng() < 0.48;
        const innerRing = rng() < 0.35;
        const inset = innerRing ? 0.032 : 0.0;
        const w = halfInnerW - inset;
        const h = halfInnerH - inset;
        if (horiz) {
          const isTop = rng() < 0.5;
          lx = cx + (rng() * 2 - 1) * w;
          ly = cy + (isTop ? h : -h) + (rng() - 0.5) * 0.022;
          rgb = innerRing
            ? mixRgb(CHAMPAGNE_BRONZE, CHAMPAGNE_GOLD, 0.68 + rng() * 0.32)
            : isTop
              ? mixRgb(CHAMPAGNE_GOLD, CHAMPAGNE_IVORY, 0.52 + rng() * 0.48)
              : mixRgb(CHAMPAGNE_GOLD, CHAMPAGNE_MID, 0.25 + rng() * 0.45);
        } else {
          const isLeft = rng() < 0.5;
          lx = cx + (isLeft ? -w : w) + (rng() - 0.5) * 0.022;
          ly = cy + (rng() * 2 - 1) * h;
          rgb = innerRing
            ? mixRgb(CHAMPAGNE_BRONZE, CHAMPAGNE_GOLD, 0.62 + rng() * 0.38)
            : isLeft
              ? mixRgb(CHAMPAGNE_GOLD, CHAMPAGNE_IVORY, 0.45 + rng() * 0.5)
              : CHAMPAGNE_GOLD;
        }
        lz = innerRing ? 0.036 : 0.052;
        grainSize = 0.88 + rng() * 0.18;
      } else if (sub < 0.65) {
        // Lush 3D domed Ceramic White pill inside C / G / J (kept crisp pure Ceramic White)
        const pillCy = cy + 0.165;
        const pillR = 0.228;
        const pillZ = 0.32;
        const ang = rng() * Math.PI * 2;
        const r = Math.sqrt(rng());
        const ux = Math.cos(ang) * r;
        const uy = Math.sin(ang) * r;
        const dome = Math.sqrt(Math.max(0.001, 1 - ux * ux - uy * uy));

        lx = cx + ux * pillR;
        ly = pillCy + uy * pillR * 1.06;
        lz = 0.045 + dome * pillZ;

        const lit = clamp01(-ux * 0.45 + uy * 0.48 + dome * 0.68);
        rgb =
          lit > 0.55
            ? mixRgb(CERAMIC_WHITE, CERAMIC_PURE, (lit - 0.55) / 0.45)
            : mixRgb(CERAMIC_SHADOW, CERAMIC_WHITE, lit / 0.55);
        grainSize = 0.92 + rng() * 0.2;
      } else if (sub < 0.9) {
        // 4 crisp horizontal metadata bands (Product Name, Strength, Batch, Expiry) in #F5E6C4 / #E4CA8E / #D4B475
        const bandIdx = Math.floor(rng() * 4);
        const bandYs = [-0.145, -0.23, -0.315, -0.4];
        const bandWidths = [0.56, 0.41, 0.49, 0.38]; // Distinct realistic 4-line cadence
        const bw = bandWidths[bandIdx];
        const xLeft = cx - 0.28;
        const u = rng();

        lx = xLeft + u * bw;
        ly = cy + bandYs[bandIdx] + (rng() - 0.5) * 0.022;
        lz = 0.056 + (rng() - 0.5) * 0.008;

        rgb =
          bandIdx === 0
            ? CHAMPAGNE_IVORY
            : bandIdx === 1
              ? CHAMPAGNE_MID
              : mixRgb(CHAMPAGNE_GOLD, CHAMPAGNE_MID, 0.35 + rng() * 0.65);
        grainSize = 0.68 + rng() * 0.14;
      } else {
        // Warm #D4B475 / #F5E6C4 floating champagne gold micro-dust motes above C, G, J pockets
        const spreadX = (rng() * 2 - 1) * (cellW * 0.56);
        const spreadY = (rng() * 2 - 1) * (cellH * 0.56);
        lx = cx + spreadX;
        ly = cy + spreadY;
        lz = 0.1 + rng() * 0.36;
        rgb = mixRgb(CHAMPAGNE_GOLD, CHAMPAGNE_IVORY, rng());
        grainSize = 0.5 + rng() * 0.22;
      }
    } else if (i < seamEnd) {
      // Crisp dashed hairline Capsule Crimson (#D9383A) internal perforation seams!
      // 4 vertical seams + 1 horizontal seam
      const seamSel = rng();
      if (seamSel < 0.62) {
        // 4 vertical internal perforation lines
        const colDiv = Math.floor(rng() * 4) + 1; // 1..4
        const sx = -halfW + colDiv * cellW;
        const dashes = 15;
        const dashIdx = Math.floor(rng() * dashes);
        const dashSpan = (cardH - 0.08) / dashes;
        const y0 = -halfH + 0.04 + dashIdx * dashSpan;
        lx = sx + (rng() - 0.5) * 0.016;
        ly = y0 + rng() * (dashSpan * 0.56); // 56% crisp dash, 44% clean gap
        lz = 0.026;
      } else {
        // 1 horizontal internal perforation line (between A-E and F-J)
        const dashes = 26;
        const dashIdx = Math.floor(rng() * dashes);
        const dashSpan = (cardW - 0.08) / dashes;
        const x0 = -halfW + 0.04 + dashIdx * dashSpan;
        lx = x0 + rng() * (dashSpan * 0.56);
        ly = (rng() - 0.5) * 0.016;
        lz = 0.026;
      }
      rgb = mixRgb(CRIMSON, CRIMSON_BRIGHT, 0.35 + rng() * 0.65);
      grainSize = 0.72 + rng() * 0.14;
    } else {
      // Subtle concentric orbital base rings hinting below the 2x5 grid (3RD.png Option A)
      useCardTransform = false;
      const ringTier = rng() < 0.55 ? 0 : 1;
      const ringR = ringTier === 0 ? 1.95 + (rng() - 0.5) * 0.06 : 2.55 + (rng() - 0.5) * 0.08;
      const ang = rng() * Math.PI * 2;
      // Shallow horizontal pedestal ellipse directly beneath the tilted card
      const wx = centerX + Math.cos(ang) * ringR;
      const wy = -1.32 + Math.sin(ang) * ringR * 0.23;
      const wz = -0.35 + Math.sin(ang) * ringR * 0.52;
      setVec3(pos, i, wx, wy, wz);
      // Clearly visible Brushed Champagne Gold (#D4B475 / #7A6132) orbital base ring hint beneath the strip
      const frontFade = clamp01(0.45 + 0.55 * Math.sin(ang));
      rgb = mixRgb(CHAMPAGNE_BRONZE, CHAMPAGNE_GOLD, 0.25 + frontFade * 0.75);
      setVec3(col, i, rgb[0], rgb[1], rgb[2]);
      sizes[i * 4 + 2] = 0.52 + rng() * 0.2;
      meta[i * 4 + 3] = clamp01(((wx - (centerX - 2.4)) / 4.8) * 0.75 + rng() * 0.25);
      continue;
    }

    if (useCardTransform) {
      const [wx, wy, wz] = rotateXYZ(lx, ly, lz, rx, ry, rz);
      setVec3(pos, i, centerX + wx, centerY + wy, centerZ + wz);
      setVec3(col, i, rgb[0], rgb[1], rgb[2]);
      sizes[i * 4 + 2] = grainSize;
      // Sweep stagger smoothly left-to-right across the 2x5 grid
      const colNorm = clamp01((lx + halfW) / cardW);
      meta[i * 4 + 3] = clamp01(colNorm * 0.7 + rng() * 0.3);
    }
  }
}

/**
 * Sample the monumental Stage 4 "StripLint" editorial serif wordmark via offscreen Canvas 2D.
 * Split monochrome surgical coloring:
 *  - "Strip" (S, t, r, i, p — including its 'i' dot): 100% Capsule Crimson (#D9383A) glossy red beads
 *  - "Lint"  (L, i, n, t — including its 'i' dot):    100% Ceramic White (#F5F6F7) glossy white beads
 * Uses dual-channel additive offscreen rasterization (R = "Strip", G = "Lint") at exact kerning
 * offsets for zero color bleed between 'p' and 'L'.
 * Can be re-invoked cleanly once web fonts ("Instrument Serif") finish loading.
 */
export function sampleStripLintWordmark(count: number, seed = 4049): WordmarkSampleResult {
  const pos4 = new Float32Array(count * 3);
  const col4 = new Float32Array(count * 3);
  const size4 = new Float32Array(count);
  const rng = createRng(seed);

  // Lifted slightly (+0.19) so 'p' descender floats crisply above AncientRings
  const wordY = 1.05;
  const wordZ = 0.14;
  const worldW = 6.95;
  const worldH = 1.92;

  const haloCount = Math.floor(count * 0.045);
  const textCount = count - haloCount;

  // Offscreen Canvas 2D serif rasterization with exact R/G channel split for "Strip" vs "Lint"
  let sampledOk = false;

  if (typeof document !== "undefined") {
    const cw = 1280;
    const ch = 360;
    const canvas = document.createElement("canvas");
    canvas.width = cw;
    canvas.height = ch;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });

    if (ctx) {
      ctx.clearRect(0, 0, cw, ch);
      const fontSpec = '400 232px "Instrument Serif", Georgia, "Times New Roman", serif';
      ctx.font = fontSpec;
      ctx.textBaseline = "middle";
      ctx.textAlign = "left";
      ctx.lineWidth = 4.2;
      ctx.lineJoin = "round";

      const fullWord = "StripLint";
      const leftWord = "Strip";
      const rightWord = "Lint";
      const totalWidth = ctx.measureText(fullWord).width;
      const rightWidth = ctx.measureText(rightWord).width;
      const startX = (cw - totalWidth) * 0.5;
      // Align "Lint" flush to the exact right extent of "StripLint" to preserve full-word kerning
      const lintStartX = startX + totalWidth - rightWidth;
      const baselineY = ch * 0.52;

      // Render "Strip" into pure red channel (R) and "Lint" into pure green channel (G)
      ctx.globalCompositeOperation = "lighter";

      ctx.fillStyle = "#ff0000";
      ctx.strokeStyle = "#ff0000";
      ctx.strokeText(leftWord, startX, baselineY);
      ctx.fillText(leftWord, startX, baselineY);

      ctx.fillStyle = "#00ff00";
      ctx.strokeStyle = "#00ff00";
      ctx.strokeText(rightWord, lintStartX, baselineY);
      ctx.fillText(rightWord, lintStartX, baselineY);

      ctx.globalCompositeOperation = "source-over";

      const img = ctx.getImageData(0, 0, cw, ch).data;
      const isFilled = (x: number, y: number): boolean => {
        if (x < 0 || x >= cw || y < 0 || y >= ch) return false;
        return img[(y * cw + x) * 4 + 3] > 105;
      };

      // Compute tight ink bounding box & classify pixels into edge / interior with exact Strip vs Lint tag
      let minInkX = cw;
      let maxInkX = 0;
      let minInkY = ch;
      let maxInkY = 0;

      // Triples: [x, y, isStrip (1 = Strip crimson, 0 = Lint ceramic white)]
      const edgePts: number[] = [];
      const fillPts: number[] = [];

      for (let y = 1; y < ch - 1; y++) {
        for (let x = 1; x < cw - 1; x++) {
          const offset = (y * cw + x) * 4;
          if (img[offset + 3] <= 105) continue;

          if (x < minInkX) minInkX = x;
          if (x > maxInkX) maxInkX = x;
          if (y < minInkY) minInkY = y;
          if (y > maxInkY) maxInkY = y;

          const rCh = img[offset];
          const gCh = img[offset + 1];
          const isStrip = rCh >= gCh ? 1 : 0;

          const isEdge =
            !isFilled(x - 1, y) ||
            !isFilled(x + 1, y) ||
            !isFilled(x, y - 1) ||
            !isFilled(x, y + 1);

          if (isEdge) {
            edgePts.push(x, y, isStrip);
          } else {
            fillPts.push(x, y, isStrip);
          }
        }
      }

      const inkW = Math.max(1, maxInkX - minInkX);
      const inkH = Math.max(1, maxInkY - minInkY);
      const aspectScale = Math.min(worldW / inkW, worldH / inkH);
      const midInkX = (minInkX + maxInkX) * 0.5;
      const midInkY = (minInkY + maxInkY) * 0.5;

      const totalEdgeCount = edgePts.length / 3;
      const totalFillCount = fillPts.length / 3;

      if (totalEdgeCount + totalFillCount > 100) {
        sampledOk = true;
        const edgeGrainTarget = Math.floor(textCount * 0.36);

        for (let i = 0; i < textCount; i++) {
          let px = midInkX;
          let py = midInkY;
          let isEdgeSample = false;
          let isStripSample = false;

          if (i < edgeGrainTarget && totalEdgeCount > 0) {
            const pick = Math.floor(rng() * totalEdgeCount) * 3;
            px = edgePts[pick] + (rng() - 0.5) * 0.65;
            py = edgePts[pick + 1] + (rng() - 0.5) * 0.65;
            isStripSample = edgePts[pick + 2] === 1;
            isEdgeSample = true;
          } else if (totalFillCount > 0) {
            const pick = Math.floor(rng() * totalFillCount) * 3;
            px = fillPts[pick] + (rng() - 0.5) * 0.95;
            py = fillPts[pick + 1] + (rng() - 0.5) * 0.95;
            isStripSample = fillPts[pick + 2] === 1;
          } else {
            const pick = Math.floor(rng() * totalEdgeCount) * 3;
            px = edgePts[pick];
            py = edgePts[pick + 1];
            isStripSample = edgePts[pick + 2] === 1;
            isEdgeSample = true;
          }

          const wx = (px - midInkX) * aspectScale;
          const wy = wordY - (py - midInkY) * aspectScale;
          // Chiseled 3D typographic bevel: interiors slightly proud, edges razor-sharp
          const wz =
            wordZ +
            (isEdgeSample ? (rng() - 0.5) * 0.055 : 0.055 + (rng() - 0.5) * 0.095);

          setVec3(pos4, i, wx, wy, wz);

          // Sculptural upper-left studio tonal gradient matching RedGrain.jpeg & WhiteGrain.jpeg
          const vShade = clamp01(0.55 + (wy - wordY) * 0.26 + (isEdgeSample ? 0.16 : 0.0));
          if (isStripSample) {
            const rgb =
              vShade > 0.55
                ? mixRgb(CRIMSON, CRIMSON_BRIGHT, ((vShade - 0.55) / 0.45) * 0.8 + rng() * 0.2)
                : mixRgb(CRIMSON_DEEP, CRIMSON, (vShade / 0.55) * 0.85 + rng() * 0.15);
            setVec3(col4, i, rgb[0], rgb[1], rgb[2]);
          } else {
            const rgb = mixRgb(CERAMIC_MID, CERAMIC_PURE, vShade * 0.8 + rng() * 0.2);
            setVec3(col4, i, rgb[0], rgb[1], rgb[2]);
          }
          size4[i] = isEdgeSample ? 0.78 + rng() * 0.14 : 0.88 + rng() * 0.18;
        }
      }
    }
  }

  // Fallback parametric lettering bar if document/canvas unavailable
  if (!sampledOk) {
    for (let i = 0; i < textCount; i++) {
      const u = (i / Math.max(1, textCount)) * 2 - 1;
      setVec3(pos4, i, u * 3.1, wordY + (rng() - 0.5) * 0.7, wordZ + (rng() - 0.5) * 0.12);
      const rgb = u < 0 ? CRIMSON : CERAMIC_WHITE;
      setVec3(col4, i, rgb[0], rgb[1], rgb[2]);
      size4[i] = 0.86 + rng() * 0.16;
    }
  }

  // Subtle cool-silver floating micro-dust linking the monumental wordmark to AncientRings below
  for (let i = textCount; i < count; i++) {
    const ang = rng() * Math.PI * 2;
    const rad = 1.15 + rng() * 2.45;
    const wx = Math.cos(ang) * rad;
    const wy = -0.22 + (rng() - 0.5) * 0.76 + Math.sin(ang) * 0.14;
    const wz = Math.sin(ang) * rad * 0.48;
    setVec3(pos4, i, wx, wy, wz);
    const rgb = mixRgb(STEEL_SMOKED, TITANIUM_SPEC, 0.35 + rng() * 0.65);
    setVec3(col4, i, rgb[0], rgb[1], rgb[2]);
    size4[i] = 0.44 + rng() * 0.22;
  }

  return { pos4, col4, size4 };
}

/**
 * Build complete deterministic GPU buffers for all 4 stages + figure-8 ribbon attributes.
 * Shuffles Stage 2/3/4 assignments smoothly so morphing feels organic and volumetric.
 */
export function buildSculptureBuffers(grainCount: number): SculptureBuffers {
  const count = Math.max(2000, Math.floor(grainCount));

  const pos1 = new Float32Array(count * 3);
  const pos2 = new Float32Array(count * 3);
  const pos3 = new Float32Array(count * 3);
  const col1 = new Float32Array(count * 3);
  const col2 = new Float32Array(count * 3);
  const col3 = new Float32Array(count * 3);
  const sizes = new Float32Array(count * 4);
  const meta = new Float32Array(count * 4);
  const ribbon = new Float32Array(count * 4);

  const rngSeed = createRng(1337);
  for (let i = 0; i < count; i++) {
    const m = i * 4;
    meta[m] = rngSeed(); // per-grain random seed 0..1

    // Deterministic 3D figure-8 Möbius ribbon coordinates & bloom angle
    ribbon[m] = (i + rngSeed() * 0.9) / count; // u in [0, 1) along lemniscate
    ribbon[m + 1] = (rngSeed() * 2 - 1) * Math.pow(rngSeed(), 0.35); // cross-section width v
    ribbon[m + 2] = rngSeed() * 2 - 1; // cross-section thickness r
    ribbon[m + 3] = rngSeed() * Math.PI * 2; // bloom cloud angle
  }

  generateStage1Capsule(count, pos1, col1, sizes, meta, createRng(1001));
  generateStage2SeveredPocket(count, pos2, col2, sizes, meta, createRng(2002));
  generateStage3OptimalGrid(count, pos3, col3, sizes, meta, createRng(3003));

  const wordmark = sampleStripLintWordmark(count, 4049);
  for (let i = 0; i < count; i++) {
    sizes[i * 4 + 3] = wordmark.size4[i];
  }

  // Deterministic permutation of Stage 2 & Stage 3 indices relative to Stage 1
  // so red & white grains interweave naturally into a cohesive volumetric river
  // instead of rigidly mapping contiguous index blocks.
  const perm2 = new Uint32Array(count);
  const perm3 = new Uint32Array(count);
  const perm4 = new Uint32Array(count);
  for (let i = 0; i < count; i++) {
    perm2[i] = i;
    perm3[i] = i;
    perm4[i] = i;
  }

  const shuffleRng = createRng(9001);
  const shuffle = (arr: Uint32Array): void => {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(shuffleRng() * (i + 1));
      const tmp = arr[i];
      arr[i] = arr[j];
      arr[j] = tmp;
    }
  };
  shuffle(perm2);
  shuffle(perm3);
  shuffle(perm4);

  const p2Out = new Float32Array(count * 3);
  const c2Out = new Float32Array(count * 3);
  const p3Out = new Float32Array(count * 3);
  const c3Out = new Float32Array(count * 3);
  const p4Out = new Float32Array(count * 3);
  const c4Out = new Float32Array(count * 3);

  const s2Copy = new Float32Array(count);
  const s3Copy = new Float32Array(count);
  const s4Copy = new Float32Array(count);
  const d23Copy = new Float32Array(count);
  const d34Copy = new Float32Array(count);

  for (let i = 0; i < count; i++) {
    s2Copy[i] = sizes[i * 4 + 1];
    s3Copy[i] = sizes[i * 4 + 2];
    s4Copy[i] = sizes[i * 4 + 3];
    d23Copy[i] = meta[i * 4 + 2];
    d34Copy[i] = meta[i * 4 + 3];
  }

  for (let i = 0; i < count; i++) {
    const i2 = perm2[i];
    const i3 = perm3[i];
    const i4 = perm4[i];
    const dst = i * 3;
    const src2 = i2 * 3;
    const src3 = i3 * 3;
    const src4 = i4 * 3;

    p2Out[dst] = pos2[src2];
    p2Out[dst + 1] = pos2[src2 + 1];
    p2Out[dst + 2] = pos2[src2 + 2];
    c2Out[dst] = col2[src2];
    c2Out[dst + 1] = col2[src2 + 1];
    c2Out[dst + 2] = col2[src2 + 2];
    sizes[i * 4 + 1] = s2Copy[i2];
    meta[i * 4 + 2] = d23Copy[i2];

    p3Out[dst] = pos3[src3];
    p3Out[dst + 1] = pos3[src3 + 1];
    p3Out[dst + 2] = pos3[src3 + 2];
    c3Out[dst] = col3[src3];
    c3Out[dst + 1] = col3[src3 + 1];
    c3Out[dst + 2] = col3[src3 + 2];
    sizes[i * 4 + 2] = s3Copy[i3];
    meta[i * 4 + 3] = d34Copy[i3];

    p4Out[dst] = wordmark.pos4[src4];
    p4Out[dst + 1] = wordmark.pos4[src4 + 1];
    p4Out[dst + 2] = wordmark.pos4[src4 + 2];
    c4Out[dst] = wordmark.col4[src4];
    c4Out[dst + 1] = wordmark.col4[src4 + 1];
    c4Out[dst + 2] = wordmark.col4[src4 + 2];
    sizes[i * 4 + 3] = s4Copy[i4];
  }

  return {
    count,
    pos1,
    pos2: p2Out,
    pos3: p3Out,
    pos4: p4Out,
    col1,
    col2: c2Out,
    col3: c3Out,
    col4: c4Out,
    sizes,
    meta,
    ribbon,
    perm4,
  };
}
