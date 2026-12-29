import type React from "react";
import { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import type { LightingPreset } from "./SandCanvas";

export interface AncientRingsProps {
  progressRef: React.MutableRefObject<number>;
  reducedMotion: boolean;
  lightingPreset?: LightingPreset;
}

function smootherstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / Math.max(edge1 - edge0, 0.0001)));
  return t * t * t * (t * (t * 6 - 15) + 10);
}

/**
 * Create a real chamfered 3D extruded annular arc segment geometry matching the
 * beveled metallic-glass orbital arcs in References/AncientRings.mp4.
 */
function createChamferedArcGeometry(
  innerR: number,
  outerR: number,
  startAngle: number,
  endAngle: number,
  depth: number,
): THREE.ExtrudeGeometry {
  const shape = new THREE.Shape();
  const segments = Math.max(12, Math.round(Math.abs(endAngle - startAngle) * 18));

  shape.absarc(0, 0, outerR, startAngle, endAngle, false);
  shape.absarc(0, 0, innerR, endAngle, startAngle, true);
  shape.closePath();

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth,
    bevelEnabled: true,
    bevelThickness: 0.016,
    bevelSize: 0.014,
    bevelSegments: 2,
    curveSegments: segments,
  });
  geo.translate(0, 0, -depth * 0.5);
  return geo;
}

/**
 * Build fine triangulated geometric constellation webbing between orbital tiers
 * (matching the white-silver truss lines in References/AncientRings.mp4).
 */
function createConstellationWebGeometry(): {
  lines: THREE.BufferGeometry;
  nodes: THREE.BufferGeometry;
} {
  const rings = [
    { r: 2.86, count: 24, z: 0.015 },
    { r: 2.48, count: 24, z: 0.025 },
    { r: 1.92, count: 18, z: 0.02 },
    { r: 1.38, count: 14, z: 0.015 },
  ];

  const ringPts: THREE.Vector3[][] = rings.map((ring, tierIdx) => {
    const pts: THREE.Vector3[] = [];
    const offset = tierIdx * 0.14;
    for (let i = 0; i < ring.count; i++) {
      const a = (i / ring.count) * Math.PI * 2 + offset;
      pts.push(new THREE.Vector3(Math.cos(a) * ring.r, Math.sin(a) * ring.r, ring.z));
    }
    return pts;
  });

  const lineCoords: number[] = [];
  const nodeCoords: number[] = [];

  const pushSeg = (a: THREE.Vector3, b: THREE.Vector3): void => {
    lineCoords.push(a.x, a.y, a.z, b.x, b.y, b.z);
  };

  for (let tier = 0; tier < ringPts.length; tier++) {
    const pts = ringPts[tier];
    for (let i = 0; i < pts.length; i++) {
      const curr = pts[i];
      const next = pts[(i + 1) % pts.length];
      nodeCoords.push(curr.x, curr.y, curr.z);
      // Circumferential precision chord on outer & mid tiers
      if (tier === 0 || (tier === 2 && i % 2 === 0)) {
        pushSeg(curr, next);
      }
      // Triangulated diagonal cross-struts to adjacent inner tier
      if (tier < ringPts.length - 1) {
        const innerPts = ringPts[tier + 1];
        const ratio = innerPts.length / pts.length;
        const j0 = Math.floor(i * ratio) % innerPts.length;
        const j1 = (j0 + 1) % innerPts.length;
        pushSeg(curr, innerPts[j0]);
        if (i % 2 === 0) {
          pushSeg(curr, innerPts[j1]);
        }
      }
    }
  }

  const lines = new THREE.BufferGeometry();
  lines.setAttribute("position", new THREE.Float32BufferAttribute(lineCoords, 3));

  const nodes = new THREE.BufferGeometry();
  nodes.setAttribute("position", new THREE.Float32BufferAttribute(nodeCoords, 3));

  return { lines, nodes };
}

const PEDESTAL_VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv * 2.0 - 1.0;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

/**
 * Concentric machined Brushed Champagne Gold pedestal floor grooves + refined recessed core pulse.
 * Brushed Champagne Gold (#D4B475), Specular Champagne Ivory (#F5E6C4), and Deep Bronze (#7A6132),
 * kept refined and recessed so the red Strip / white Lint wordmark remains the clear hero.
 */
const PEDESTAL_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  uniform float uOpacity;
  uniform float uTime;
  uniform float uLightingPreset;

  varying vec2 vUv;

  void main() {
    float r = length(vUv);
    if (r > 1.0) discard;

    // 16 fine concentric machined pedestal lathe grooves
    float grooveWave = abs(sin(r * 50.26548));
    float grooveLine = smoothstep(0.92, 0.995, grooveWave);
    float grooveMask = smoothstep(0.14, 0.24, r) * (1.0 - smoothstep(0.76, 0.99, r));

    // Rotating subtle specular sweep across the machined champagne-gold grooves
    float ang = atan(vUv.y, vUv.x);
    float sweep = 0.55 + 0.45 * pow(0.5 + 0.5 * cos(ang * 2.0 - uTime * 0.45), 2.5);

    // Smoked bronze disc base + rich Brushed Champagne Gold (#D4B475 / #F5E6C4 / #7A6132)
    float discMask = 1.0 - smoothstep(0.84, 1.0, r);
    vec3 smokedBronze  = vec3(0.098, 0.082, 0.048); // #2E2411 darkened disc
    vec3 deepBronze    = vec3(0.478, 0.380, 0.196); // #7A6132
    vec3 champagneGold = vec3(0.831, 0.706, 0.459); // #D4B475
    vec3 champagneIvory = vec3(0.961, 0.902, 0.769); // #F5E6C4

    // Refined recessed pulsing champagne-gold core
    float pulse = 0.93 + 0.07 * sin(uTime * 1.9);
    float coreGlow = exp(-r * r * 28.0) * 0.50 * pulse;
    float innerHalo = exp(-pow((r - 0.23) * 14.0, 2.0)) * 0.24;
    float outerHalo = exp(-pow((r - 0.92) * 26.0, 2.0)) * 0.28;

    vec3 grooveTint = mix(champagneGold, champagneIvory, sweep * 0.55);
    vec3 coreTint = mix(champagneGold, champagneIvory, 0.65);

    vec3 col = smokedBronze * discMask * 0.42;
    col += grooveTint * grooveLine * grooveMask * 0.30 * sweep;
    col += coreTint * (coreGlow + innerHalo * 0.68);
    col += mix(deepBronze, champagneGold, 0.55 + 0.45 * sweep) * outerHalo;

    float alpha = clamp(
      discMask * 0.28
      + grooveLine * grooveMask * 0.44
      + coreGlow * 0.74
      + innerHalo * 0.40
      + outerHalo * 0.48,
      0.0,
      1.0
    ) * uOpacity;

    if (alpha < 0.005) discard;
    gl_FragColor = vec4(clamp(col, 0.0, 1.0), alpha);
  }
`;

interface TierBuild {
  meshes: THREE.ExtrudeGeometry[];
  edges: THREE.EdgesGeometry[];
}

function buildSegmentedTier(
  innerR: number,
  outerR: number,
  depth: number,
  arcs: ReadonlyArray<readonly [number, number]>,
): TierBuild {
  const meshes: THREE.ExtrudeGeometry[] = [];
  const edges: THREE.EdgesGeometry[] = [];
  for (const [startDeg, endDeg] of arcs) {
    const geo = createChamferedArcGeometry(
      innerR,
      outerR,
      (startDeg * Math.PI) / 180,
      (endDeg * Math.PI) / 180,
      depth,
    );
    meshes.push(geo);
    edges.push(new THREE.EdgesGeometry(geo, 24));
  }
  return { meshes, edges };
}

/**
 * Counter-rotating cool silver/titanium metallic-glass orbital pedestal (AncientRings.mp4).
 * Pure deterministic uProgress visibility & scale; complete GPU .dispose() on unmount.
 */
export function AncientRings({
  progressRef,
  reducedMotion,
  lightingPreset = "obsidian",
}: AncientRingsProps): React.JSX.Element {
  const rootRef = useRef<THREE.Group>(null);
  const tier1Ref = useRef<THREE.Group>(null);
  const tier2Ref = useRef<THREE.Group>(null);
  const tier3Ref = useRef<THREE.Group>(null);
  const webRef = useRef<THREE.Group>(null);

  // Build all procedural geometries & materials once, and dispose every single GPU resource on unmount
  const resources = useMemo(() => {
    // 3 nested counter-rotating chamfered segmented orbital tiers
    const tier1 = buildSegmentedTier(2.04, 2.46, 0.085, [
      [8, 62],
      [76, 118],
      [134, 198],
      [212, 266],
      [284, 348],
    ]);
    const tier2 = buildSegmentedTier(1.48, 1.88, 0.072, [
      [0, 46],
      [60, 108],
      [122, 166],
      [182, 232],
      [246, 294],
      [308, 346],
    ]);
    const tier3 = buildSegmentedTier(0.94, 1.32, 0.06, [
      [6, 40],
      [54, 88],
      [104, 146],
      [162, 196],
      [212, 254],
      [270, 306],
      [320, 352],
    ]);

    const outerHaloGeo = new THREE.TorusGeometry(2.86, 0.022, 12, 128);
    const midHaloGeo = new THREE.TorusGeometry(1.96, 0.012, 10, 96);
    const innerCoreRingGeo = new THREE.TorusGeometry(0.76, 0.016, 10, 80);
    const pedestalDiscGeo = new THREE.PlaneGeometry(6.5, 6.5);
    const { lines: webLinesGeo, nodes: webNodesGeo } = createConstellationWebGeometry();

    // Genuine Brushed Champagne Gold (#D4B475) metallic-glass orbital tiers (refined behind Stage 4 wordmark)
    const smokedSteelMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color("#5A4928"), // Outer Tier 1: dark smoked bronze
      emissive: new THREE.Color("#2E2411"),
      emissiveIntensity: 0.36,
      metalness: 0.88,
      roughness: 0.24,
      transparent: true,
      opacity: 0,
    });

    const polishedTitaniumMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color("#D4B475"), // Middle Tier 2: true #D4B475 Brushed Champagne Gold
      emissive: new THREE.Color("#7A6132"),
      emissiveIntensity: 0.34,
      metalness: 0.9,
      roughness: 0.2,
      transparent: true,
      opacity: 0,
    });

    const specularSilverMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color("#F5E6C4"), // Inner Tier 3: Specular Champagne Ivory
      emissive: new THREE.Color("#D4B475"),
      emissiveIntensity: 0.36,
      metalness: 0.9,
      roughness: 0.16,
      transparent: true,
      opacity: 0,
    });

    const haloMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color("#D4B475"),
      emissive: new THREE.Color("#7A6132"),
      emissiveIntensity: 0.38,
      metalness: 0.88,
      roughness: 0.2,
      transparent: true,
      opacity: 0,
    });

    const edgeLineMat = new THREE.LineBasicMaterial({
      color: new THREE.Color("#F5E6C4"), // Specular Champagne Ivory chamfer hairline
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });

    const webLineMat = new THREE.LineBasicMaterial({
      color: new THREE.Color("#D4B475"), // Brushed Champagne Gold constellation webbing
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });

    const webNodeMat = new THREE.PointsMaterial({
      color: new THREE.Color("#F5E6C4"),
      size: 0.044,
      sizeAttenuation: true,
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });

    const pedestalShaderMat = new THREE.ShaderMaterial({
      vertexShader: PEDESTAL_VERTEX_SHADER,
      fragmentShader: PEDESTAL_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      uniforms: {
        uOpacity: { value: 0 },
        uTime: { value: 0 },
        uLightingPreset: { value: 0 },
      },
    });

    return {
      tier1,
      tier2,
      tier3,
      outerHaloGeo,
      midHaloGeo,
      innerCoreRingGeo,
      pedestalDiscGeo,
      webLinesGeo,
      webNodesGeo,
      smokedSteelMat,
      polishedTitaniumMat,
      specularSilverMat,
      haloMat,
      edgeLineMat,
      webLineMat,
      webNodeMat,
      pedestalShaderMat,
    };
  }, []);

  // Full deterministic GPU .dispose() cleanup on unmount
  useEffect(() => {
    return () => {
      const disposeTier = (t: TierBuild): void => {
        t.meshes.forEach((g) => g.dispose());
        t.edges.forEach((g) => g.dispose());
      };
      disposeTier(resources.tier1);
      disposeTier(resources.tier2);
      disposeTier(resources.tier3);

      resources.outerHaloGeo.dispose();
      resources.midHaloGeo.dispose();
      resources.innerCoreRingGeo.dispose();
      resources.pedestalDiscGeo.dispose();
      resources.webLinesGeo.dispose();
      resources.webNodesGeo.dispose();

      resources.smokedSteelMat.dispose();
      resources.polishedTitaniumMat.dispose();
      resources.specularSilverMat.dispose();
      resources.haloMat.dispose();
      resources.edgeLineMat.dispose();
      resources.webLineMat.dispose();
      resources.webNodeMat.dispose();
      resources.pedestalShaderMat.dispose();
    };
  }, [resources]);

  useFrame((state) => {
    const root = rootRef.current;
    if (!root) return;

    const p = Math.max(0, Math.min(1, progressRef.current));
    // Pure deterministic visibility/scale/elevation from uProgress (exact rewind!)
    const emerge = smootherstep(0.79, 0.955, p);

    if (emerge <= 0.001) {
      root.visible = false;
      return;
    }

    root.visible = true;
    const t = state.clock.getElapsedTime();
    const spinGain = reducedMotion ? 0.14 : 1.0;

    // Dramatic pedestal tilt below the monumental Stage 4 StripLint wordmark (above bottom quote)
    const scale = 0.64 + 0.34 * emerge;
    root.scale.setScalar(scale);
    root.position.set(0, -0.56 - (1 - emerge) * 0.38, -0.35);
    root.rotation.set(-Math.PI * 0.42, 0, 0);

    // Counter-rotating orbital mechanism + subtle uProgress scroll-coupled phase
    const scrollPhase = (p - 0.79) * 3.2;
    if (tier1Ref.current) {
      tier1Ref.current.rotation.z = -(t * 0.14 * spinGain + scrollPhase * 0.55);
    }
    if (tier2Ref.current) {
      tier2Ref.current.rotation.z = t * 0.24 * spinGain + scrollPhase * 0.85;
    }
    if (tier3Ref.current) {
      tier3Ref.current.rotation.z = -(t * 0.36 * spinGain + scrollPhase * 1.15);
    }
    if (webRef.current) {
      webRef.current.rotation.z = t * 0.06 * spinGain - scrollPhase * 0.22;
    }

    // Unmistakable yet refined Brushed Champagne Gold (#D4B475) metallic pedestal beneath Stage 4 wordmark
    void lightingPreset;
    const presetVal = 2.0;

    resources.smokedSteelMat.opacity = emerge * 0.64;
    resources.smokedSteelMat.emissiveIntensity = 0.36;

    resources.polishedTitaniumMat.opacity = emerge * 0.72;
    resources.polishedTitaniumMat.emissiveIntensity = 0.34;

    resources.specularSilverMat.opacity = emerge * 0.76;
    resources.specularSilverMat.emissiveIntensity = 0.36;

    resources.haloMat.opacity = emerge * 0.62;
    resources.haloMat.emissiveIntensity = 0.38;

    resources.edgeLineMat.opacity = emerge * 0.34;
    resources.webLineMat.opacity = emerge * 0.22;
    resources.webNodeMat.opacity = emerge * 0.52;

    resources.pedestalShaderMat.uniforms.uOpacity.value = emerge * 0.72;
    resources.pedestalShaderMat.uniforms.uTime.value = reducedMotion ? 0 : t;
    resources.pedestalShaderMat.uniforms.uLightingPreset.value = presetVal;
  });

  return (
    <group ref={rootRef} visible={false}>
      {/* Concentric etched titanium pedestal grooves + luminous cool-white pulsing core */}
      <mesh
        geometry={resources.pedestalDiscGeo}
        material={resources.pedestalShaderMat}
        position={[0, 0, -0.05]}
      />

      {/* Precision outer, mid, and core metallic glass halo rings */}
      <mesh geometry={resources.outerHaloGeo} material={resources.haloMat} position={[0, 0, 0.01]} />
      <mesh geometry={resources.midHaloGeo} material={resources.haloMat} position={[0, 0, 0.02]} />
      <mesh
        geometry={resources.innerCoreRingGeo}
        material={resources.specularSilverMat}
        position={[0, 0, 0.03]}
      />

      {/* Fine triangulated geometric constellation webbing */}
      <group ref={webRef}>
        <lineSegments geometry={resources.webLinesGeo} material={resources.webLineMat} />
        <points geometry={resources.webNodesGeo} material={resources.webNodeMat} />
      </group>

      {/* Tier 1: Outer chamfered smoked-steel segmented orbital arcs */}
      <group ref={tier1Ref} position={[0, 0, 0.015]}>
        {resources.tier1.meshes.map((geo, idx) => (
          <group key={`t1-${idx}`}>
            <mesh geometry={geo} material={resources.smokedSteelMat} />
            <lineSegments geometry={resources.tier1.edges[idx]} material={resources.edgeLineMat} />
          </group>
        ))}
      </group>

      {/* Tier 2: Mid counter-rotating polished titanium segmented orbital arcs */}
      <group ref={tier2Ref} position={[0, 0, 0.035]}>
        {resources.tier2.meshes.map((geo, idx) => (
          <group key={`t2-${idx}`}>
            <mesh geometry={geo} material={resources.polishedTitaniumMat} />
            <lineSegments geometry={resources.tier2.edges[idx]} material={resources.edgeLineMat} />
          </group>
        ))}
      </group>

      {/* Tier 3: Inner specular white-silver segmented orbital arcs */}
      <group ref={tier3Ref} position={[0, 0, 0.055]}>
        {resources.tier3.meshes.map((geo, idx) => (
          <group key={`t3-${idx}`}>
            <mesh geometry={geo} material={resources.specularSilverMat} />
            <lineSegments geometry={resources.tier3.edges[idx]} material={resources.edgeLineMat} />
          </group>
        ))}
      </group>
    </group>
  );
}
