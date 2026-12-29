/**
 * Custom GLSL shaders for StripLint UI-V3 3D micro-sphere sand choreography.
 *
 * Key engineering invariants:
 *  - Exact deterministic rewind: every home coordinate is a pure C2-continuous function of
 *    uProgress (0..1) with smooth staggered windows (zero snaps, zero path swaps on upward scroll).
 *  - Smooth cubic Bezier S-curves for PATH 1 (R->L, Path 1 (2).jpeg) and PATH 2 (L->R, Path 2.jpeg).
 *  - Stage 3 -> Figure-8 3D Möbius ribbon -> volumetric cloud bloom -> Stage 4 StripLint wordmark.
 *  - Stateful per-particle aerodynamic wind-plume displacement (`aDisp`: dx, dy, dz, energy)
 *    driven by a spring-damper + 3D curl physics engine in SandCanvas.tsx matching SANDINTERACTION.mp4:
 *    feathered directional wind comet breaking into sparkling luminous white-silver mist, zero
 *    black-hole punch-outs, zero clay ridges, smooth staggered return home.
 *  - Ray-shaded lacquered ceramic micro-spheres locked to Obsidian studio lighting
 *    (mimicking RedGrain.jpeg & WhiteGrain.jpeg): procedural micro-pitting normal perturbation,
 *    upper-left studio key + crisp glossy specular, subsurface crimson backscatter/core depth,
 *    porcelain ambient bounce, cool-silver rim, depth attenuation, and anti-aliased edges.
 */

export const SAND_VERTEX_SHADER = /* glsl */ `
  precision highp float;

  attribute vec3 aPos2;
  attribute vec3 aPos3;
  attribute vec3 aPos4;
  attribute vec3 aCol1;
  attribute vec3 aCol2;
  attribute vec3 aCol3;
  attribute vec3 aCol4;
  attribute vec4 aSize;   // [s1, s2, s3, s4]
  attribute vec4 aMeta;   // [seed, delay12, delay23, delay34]
  attribute vec4 aRibbon; // [u, v, r, cloudAngle]
  attribute vec4 aDisp;   // [dx, dy, dz, energy] from stateful spring-damper physics

  uniform float uProgress;
  uniform float uTime;
  uniform float uPixelRatio;
  uniform float uPointScale;
  uniform float uMobileCompact;
  uniform float uReducedMotion;

  varying vec3 vColor;
  varying float vSeed;
  varying float vWakeGlow;
  varying float vDepthAtten;

  float smootherstep(float edge0, float edge1, float x) {
    float t = clamp((x - edge0) / max(edge1 - edge0, 0.0001), 0.0, 1.0);
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
  }

  float staggeredWindow(float p, float pStart, float pEnd, float delay, float spread) {
    float span = pEnd - pStart;
    float winLen = span * (1.0 - spread);
    float localStart = pStart + delay * span * spread;
    return smootherstep(localStart, localStart + winLen, p);
  }

  vec3 cubicBezier(vec3 p0, vec3 p1, vec3 p2, vec3 p3, float t) {
    float u = 1.0 - t;
    float uu = u * u;
    float tt = t * t;
    return (uu * u) * p0
         + (3.0 * uu * t) * p1
         + (3.0 * u * tt) * p2
         + (tt * t) * p3;
  }

  void main() {
    float p = clamp(uProgress, 0.0, 1.0);
    float seed = aMeta.x;
    float motionGain = mix(1.0, 0.16, uReducedMotion);

    // Responsive portrait mobile framing: pulls asymmetric stages inward & above bottom copy
    vec3 p1 = position + vec3(-1.95 * uMobileCompact, 0.92 * uMobileCompact, 0.0);
    vec3 p2 = aPos2    + vec3( 1.72 * uMobileCompact, 0.92 * uMobileCompact, 0.0);
    vec3 p3 = aPos3    + vec3(-1.72 * uMobileCompact, 0.92 * uMobileCompact, 0.0);
    vec3 p4 = aPos4    + vec3(0.0, 0.36 * uMobileCompact, 0.0);

    // Pure deterministic staggered transition curves (exact C2 continuity & rewind)
    float t12 = staggeredWindow(p, 0.05, 0.31, aMeta.y, 0.34);
    float t23 = staggeredWindow(p, 0.37, 0.63, aMeta.z, 0.34);
    float t3R = staggeredWindow(p, 0.69, 0.82, aMeta.w, 0.32);
    float tR4 = staggeredWindow(p, 0.81, 0.96, aMeta.w * 0.62 + seed * 0.38, 0.30);

    vec3 basePos = p1;
    vec3 baseCol = aCol1;
    float baseSize = aSize.x;

    // --- Transition 1 -> 2: PATH 1 (smooth cubic Bezier S-curve, R -> L, zero 90-deg turns) ---
    if (p > 0.05 && p <= 0.37) {
      float arc = sin(t12 * 3.14159265);
      float ang = seed * 6.2831853 + t12 * 4.4;
      vec3 riverCross = vec3(
        0.18 * sin(ang + aRibbon.w),
        0.34 * aRibbon.y + 0.14 * cos(ang),
        0.30 * aRibbon.z + 0.16 * sin(ang * 1.3)
      );
      vec3 c1 = vec3(0.72 * (1.0 - 0.65 * uMobileCompact), -1.78, 1.05) + riverCross * 1.15;
      vec3 c2 = vec3(-0.76 * (1.0 - 0.65 * uMobileCompact), 1.68, -0.78) + riverCross * 1.15;

      basePos = cubicBezier(p1, c1, c2, p2, t12);
      basePos.z += 0.24 * arc * sin(seed * 9.4 + t12 * 5.0);
      baseCol = mix(aCol1, aCol2, smootherstep(0.18, 0.84, t12));
      baseSize = mix(aSize.x, aSize.y, t12) * (1.0 - 0.10 * arc);
    }
    // --- Transition 2 -> 3: PATH 2 (smooth cubic Bezier S-curve, L -> R, zero 90-deg turns) ---
    else if (p > 0.37 && p <= 0.69) {
      float arc = sin(t23 * 3.14159265);
      float ang = seed * 6.2831853 + t23 * 4.6;
      vec3 riverCross = vec3(
        0.18 * cos(ang + aRibbon.w),
        0.34 * aRibbon.y + 0.14 * sin(ang),
        0.30 * aRibbon.z + 0.16 * cos(ang * 1.25)
      );
      vec3 c1 = vec3(-0.62 * (1.0 - 0.65 * uMobileCompact), 1.72, 0.96) + riverCross * 1.15;
      vec3 c2 = vec3(0.68 * (1.0 - 0.65 * uMobileCompact), -1.66, -0.76) + riverCross * 1.15;

      basePos = cubicBezier(p2, c1, c2, p3, t23);
      basePos.z += 0.22 * arc * cos(seed * 8.7 + t23 * 5.2);
      baseCol = mix(aCol2, aCol3, smootherstep(0.18, 0.84, t23));
      baseSize = mix(aSize.y, aSize.z, t23) * (1.0 - 0.10 * arc);
    }
    // --- Transition 3 -> Figure-8 3D Möbius Ribbon -> Cloud Bloom -> Stage 4 StripLint ---
    else if (p > 0.69) {
      // Deterministic 3D figure-8 / infinity Möbius ribbon driven purely by uProgress
      float scrollSpin = (p - 0.69) * 5.4;
      float theta = aRibbon.x * 6.2831853 + scrollSpin;
      float sinT = sin(theta);
      float cosT = cos(theta);

      vec3 ribCenter = vec3(
        2.78 * sinT * (1.0 - 0.22 * uMobileCompact),
        0.26 + 1.04 * sin(2.0 * theta),
        0.64 * cosT
      );
      vec3 ribTan = normalize(vec3(
        2.78 * cosT,
        2.08 * cos(2.0 * theta),
        -0.64 * sinT
      ));
      vec3 ribUp = vec3(0.0, 0.0, 1.0);
      vec3 ribSide = normalize(cross(ribTan, ribUp));
      vec3 ribNorm = normalize(cross(ribSide, ribTan));

      float twist = theta * 1.5;
      float cTw = cos(twist);
      float sTw = sin(twist);
      vec3 twU = ribSide * cTw + ribNorm * sTw;
      vec3 twV = -ribSide * sTw + ribNorm * cTw;

      vec3 ribbonPos = ribCenter
                     + twU * (aRibbon.y * 0.37)
                     + twV * (aRibbon.z * 0.14);

      // Lift smoothly from tilted 2x5 grid into the center infinity ribbon
      vec3 liftC1 = mix(p3, ribCenter, 0.35) + vec3(-0.35, 0.95, 0.78);
      vec3 liftC2 = mix(p3, ribbonPos, 0.72) + vec3(0.22, -0.55, 0.45);
      vec3 pToRibbon = cubicBezier(p3, liftC1, liftC2, ribbonPos, t3R);

      // Volumetric 3D cloud bloom between figure-8 ribbon and crystallized wordmark
      float bloomSine = sin(tR4 * 3.14159265);
      float bloomEnv = bloomSine * bloomSine;
      float cloudAng = aRibbon.w + tR4 * 2.5;
      float cloudRad = 0.85 + 1.65 * fract(seed * 17.31);
      vec3 cloudOffset = vec3(
        cos(cloudAng) * cloudRad * 1.55 * (1.0 - 0.25 * uMobileCompact),
        sin(cloudAng * 1.27 + aRibbon.y * 2.1) * cloudRad * 0.78 + 0.12,
        sin(cloudAng * 0.91 + aRibbon.z * 2.4) * cloudRad * 1.08
      );

      basePos = mix(pToRibbon, p4, tR4) + cloudOffset * (bloomEnv * 0.82);

      // Pure Monochrome Surgical ribbon color weave (Ceramic White + Titanium + subtle Crimson filament)
      float isCrimsonFilament = smoothstep(0.76, 0.96, abs(sin(aRibbon.x * 12.56637 + seed * 1.5)));
      vec3 ribbonTint = mix(
        mix(vec3(0.78, 0.81, 0.85), vec3(0.96, 0.965, 0.97), 0.5 + 0.5 * aRibbon.y),
        vec3(0.851, 0.22, 0.227),
        isCrimsonFilament * 0.52
      );
      vec3 colToRib = mix(aCol3, ribbonTint, smootherstep(0.15, 0.85, t3R));
      baseCol = mix(colToRib, aCol4, smootherstep(0.28, 0.92, tR4));

      float sizeToRib = mix(aSize.z, 0.86 + 0.14 * seed, t3R);
      baseSize = mix(sizeToRib, aSize.w, tR4) * (1.0 - 0.12 * bloomEnv);
    }

    // --- Subtle continuous idle breathing (quietest on Stage 4 typography for razor legibility) ---
    float stage4Quiet = smootherstep(0.92, 0.98, p);
    float breathAmp = mix(0.022, 0.010, stage4Quiet) * motionGain;
    float bt = uTime * 1.05 + seed * 6.2831853;
    basePos += vec3(
      sin(bt + basePos.y * 0.85) * breathAmp,
      cos(bt * 0.88 + basePos.x * 0.72) * breathAmp,
      sin(bt * 0.74 + basePos.x * 0.65) * breathAmp * 0.8
    );

    // --- Stateful Per-Particle Aerodynamic Wind-Plume Displacement (SANDINTERACTION.mp4) ---
    vec3 finalPos = basePos + aDisp.xyz;
    float wakeGlow = clamp(aDisp.w, 0.0, 1.0);

    vec4 mvPosition = modelViewMatrix * vec4(finalPos, 1.0);
    gl_Position = projectionMatrix * mvPosition;

    float viewDist = max(-mvPosition.z, 1.2);
    float perspectiveSize = baseSize * uPointScale * uPixelRatio * (8.6 / viewDist);
    // Slightly refine point size at high scatter distance so the wind comet reads as fine shimmering mist
    perspectiveSize *= mix(1.0, 0.78, smoothstep(0.18, 0.92, wakeGlow));

    gl_PointSize = clamp(perspectiveSize, 1.35 * uPixelRatio, 30.0 * uPixelRatio);

    vColor = baseCol;
    vSeed = seed;
    vWakeGlow = wakeGlow;
    vDepthAtten = clamp(1.16 - (viewDist - 5.2) * 0.055, 0.62, 1.08);
  }
`;

export const SAND_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  uniform float uLightingPreset; // Locked to Obsidian (2.0)

  varying vec3 vColor;
  varying float vSeed;
  varying float vWakeGlow;
  varying float vDepthAtten;

  void main() {
    vec2 uv = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(uv, uv);
    if (r2 > 1.0) discard;

    // Exact ray-shaded hemisphere normal (WebGL PointCoord Y goes top->bottom, so -uv.y is UP)
    float nz = sqrt(max(1.0 - r2, 0.0001));
    vec3 N = vec3(uv.x, -uv.y, nz);

    // Lightweight procedural micro-pitting / dimpled ceramic bump perturbation (RedGrain & WhiteGrain)
    float ang = vSeed * 6.2831853;
    float ca = cos(ang);
    float sa = sin(ang);
    mat2 rot = mat2(ca, -sa, sa, ca);
    vec2 puv = rot * uv * 5.4 + vec2(vSeed * 19.7, vSeed * 31.3);
    float g1x = cos(puv.x) * sin(puv.y);
    float g1y = sin(puv.x) * cos(puv.y);

    vec2 puv2 = puv * 1.91 + vec2(3.7, 2.3);
    float g2x = cos(puv2.x) * cos(puv2.y) * 0.52;
    float g2y = -sin(puv2.x) * sin(puv2.y) * 0.52;

    float pitWeight = nz * 0.072;
    N = normalize(N + vec3((g1x + g2x) * pitWeight, (g1y + g2y) * pitWeight, 0.0));

    // Obsidian studio lighting profile (dramatic obsidian depth, crisp upper-left ceramic
    // specular, rich crimson core, clean cool-silver rim)
    const float ambientGain = 0.17;
    const float keyGain = 1.16;
    const float specGain = 1.32;
    const float rimGain = 0.70;
    const float wObsidian = 1.0;

    // Material cues from Pure Monochrome Surgical base color
    float redness = clamp((vColor.r - max(vColor.g, vColor.b)) * 2.15, 0.0, 1.0);
    float luma = dot(vColor, vec3(0.299, 0.587, 0.114));
    float isWhiteCeramic = (1.0 - redness) * smoothstep(0.62, 0.88, luma);
    float isMetalFoil = (1.0 - redness) * (1.0 - isWhiteCeramic);

    // Directional upper-left studio key light matching RedGrain.jpeg & WhiteGrain.jpeg
    vec3 L = normalize(vec3(-0.48, 0.62, 0.62));
    vec3 V = vec3(0.0, 0.0, 1.0);
    vec3 H = normalize(L + V);

    float ndl = max(dot(N, L), 0.0);
    float wrapDiff = max((dot(N, L) + 0.34) / 1.34, 0.0);

    // Base diffuse illumination
    vec3 lit = vColor * (ambientGain + wrapDiff * 0.82 * keyGain);

    // Subsurface crimson backscatter / deep ruby core glow on red grains (RedGrain.jpeg)
    float backScatter = pow(clamp(dot(N, -L) * 0.55 + 0.45, 0.0, 1.0), 2.0);
    float coreTrans = (1.0 - nz * 0.42) * backScatter;
    vec3 crimsonCore = vec3(0.76, 0.06, 0.09) * coreTrans * 0.58 * redness;
    lit += crimsonCore * mix(1.0, 1.22, wObsidian);

    // Subtle warm-grey / cool-porcelain ambient bounce on lower-right hemisphere of white grains (WhiteGrain.jpeg)
    float bounce = clamp(dot(N, normalize(vec3(0.52, -0.58, 0.42))) * 0.5 + 0.5, 0.0, 1.0);
    lit += vec3(0.74, 0.76, 0.80) * bounce * 0.20 * isWhiteCeramic * mix(1.0, 0.65, wObsidian);

    // Dual-lobe crisp glossy specular spot (tight lacquered pinpoint + soft studio satin lobe)
    float ndh = max(dot(N, H), 0.0);
    float shininess = mix(46.0, 74.0, redness + isMetalFoil * 0.35);
    float specPinpoint = pow(ndh, shininess);
    float specSatin = pow(ndh, 13.0);

    vec3 specTint = mix(vec3(0.97, 0.985, 1.0), vec3(1.0, 0.88, 0.89), redness * 0.26);
    specTint = mix(specTint, vColor * 1.35 + vec3(0.18), isMetalFoil * 0.42);
    lit += specTint * (specPinpoint * 0.94 + specSatin * 0.16) * specGain * (0.45 + 0.55 * ndl);

    // Soft cool-silver Fresnel rim highlight separating every sphere from #090A0D obsidian
    float fresnel = pow(1.0 - clamp(N.z, 0.0, 1.0), 2.75);
    vec3 Lrim = normalize(vec3(0.58, -0.44, 0.28));
    float rimDir = 0.42 + 0.58 * max(dot(N, Lrim), 0.0);
    vec3 rimTint = mix(vec3(0.84, 0.89, 0.96), vec3(0.96, 0.62, 0.64), redness * 0.38);
    lit += rimTint * fresnel * rimDir * rimGain;

    // Depth attenuation & subtle obsidian contrast curve on resting ceramic beads
    lit *= vDepthAtten;
    lit = mix(lit, pow(max(lit, vec3(0.0)), vec3(1.08)), wObsidian * 0.65);

    // Iconic SANDINTERACTION.mp4 luminous white-silver sparkling wind-comet plume on airborne grains
    float plumeMix = smoothstep(0.16, 0.84, vWakeGlow);
    float sparkle = 0.88 + 0.24 * sin(vSeed * 91.7 + vWakeGlow * 14.0);
    vec3 cometSilverWhite = vec3(0.975, 0.988, 1.0) * sparkle;
    lit = mix(lit, cometSilverWhite, plumeMix * 0.88);
    lit += vec3(0.92, 0.96, 1.0) * plumeMix * (0.26 * nz + 0.36 * fresnel);

    // Razor-clean anti-aliased sphere edge (soft airy halo on fast-flying mist grains)
    float r = sqrt(r2);
    float edgeStart = mix(0.84, 0.62, plumeMix * 0.75);
    float alpha = 1.0 - smoothstep(edgeStart, 1.0, r);
    alpha *= mix(1.0, 0.90, plumeMix * 0.45);
    if (alpha < 0.02) discard;

    gl_FragColor = vec4(clamp(lit, 0.0, 1.0), alpha);
  }
`;
