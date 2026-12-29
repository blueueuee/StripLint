/**
 * Pure-TypeScript D4 transforms, 3x3 homography, and SHA-256 digest matching
 * backend Python serialization for StripLint Photo Studio.
 */

export const D4_TRANSFORMS = [
  "0deg",
  "90deg",
  "180deg",
  "270deg",
  "h_flip",
  "v_flip",
  "h_flip_90deg",
  "v_flip_90deg",
] as const;

export type D4Transform = (typeof D4_TRANSFORMS)[number];

export type PointTuple = [number, number];
export type QuadCorners = [PointTuple, PointTuple, PointTuple, PointTuple];
export type Matrix3x3 = [
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
];

function formatPyFloat(x: number): string {
  const n = Object.is(Number(x), -0) ? 0 : Number(x);
  const s = String(n);
  return s.includes(".") || s.includes("e") || s.includes("E") ? s : `${s}.0`;
}

export function sha256Hex(ascii: string): string {
  const primes: number[] = [];
  for (let c = 2; primes.length < 64; c++) {
    let ok = true;
    for (let d = 2; d * d <= c; d++) {
      if (c % d === 0) {
        ok = false;
        break;
      }
    }
    if (ok) primes.push(c);
  }
  const maxW = 4294967296;
  const H = primes.slice(0, 8).map((p) => ((Math.sqrt(p) % 1) * maxW) | 0);
  const K = primes.map((p) => ((Math.cbrt(p) % 1) * maxW) | 0);
  const bytes = new TextEncoder().encode(ascii);
  const bitLen = bytes.length * 8;
  const plen = Math.ceil((bytes.length + 9) / 64) * 64;
  const buf = new Uint8Array(plen);
  buf.set(bytes);
  buf[bytes.length] = 128;
  const dv = new DataView(buf.buffer);
  dv.setUint32(plen - 8, Math.floor(bitLen / maxW), false);
  dv.setUint32(plen - 4, bitLen >>> 0, false);
  const rr = (n: number, x: number) => (x >>> n) | (x << (32 - n));
  const w = new Int32Array(64);
  for (let off = 0; off < plen; off += 64) {
    for (let i = 0; i < 16; i++) w[i] = dv.getInt32(off + i * 4, false);
    for (let i = 16; i < 64; i++) {
      const s0 = rr(7, w[i - 15]) ^ rr(18, w[i - 15]) ^ (w[i - 15] >>> 3);
      const s1 = rr(17, w[i - 2]) ^ rr(19, w[i - 2]) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) | 0;
    }
    let [a, b, c, d, e, f, g, h] = H;
    for (let i = 0; i < 64; i++) {
      const S1 = rr(6, e) ^ rr(11, e) ^ rr(25, e);
      const t1 = (h + S1 + ((e & f) ^ (~e & g)) + K[i] + w[i]) | 0;
      const S0 = rr(2, a) ^ rr(13, a) ^ rr(22, a);
      const t2 = (S0 + ((a & b) ^ (a & c) ^ (b & c))) | 0;
      h = g;
      g = f;
      f = e;
      e = (d + t1) | 0;
      d = c;
      c = b;
      b = a;
      a = (t1 + t2) | 0;
    }
    H[0] = (H[0] + a) | 0;
    H[1] = (H[1] + b) | 0;
    H[2] = (H[2] + c) | 0;
    H[3] = (H[3] + d) | 0;
    H[4] = (H[4] + e) | 0;
    H[5] = (H[5] + f) | 0;
    H[6] = (H[6] + g) | 0;
    H[7] = (H[7] + h) | 0;
  }
  return H.map((x) => (x >>> 0).toString(16).padStart(8, "0")).join("");
}

export function foilCornersDigest(corners: PointTuple[]): string {
  if (!Array.isArray(corners) || corners.length !== 4) return "";
  return sha256Hex(
    "[" +
      corners
        .map((p) => `[${formatPyFloat(p[0])},${formatPyFloat(p[1])}]`)
        .join(",") +
      "]",
  );
}

function solveLinear(A: number[][], b: number[]): number[] | null {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    }
    if (Math.abs(M[piv][col]) < 1e-12) return null;
    [M[col], M[piv]] = [M[piv], M[col]];
    const div = M[col][col];
    for (let j = col; j <= n; j++) M[col][j] /= div;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const fac = M[r][col];
      for (let j = col; j <= n; j++) M[r][j] -= fac * M[col][j];
    }
  }
  return M.map((row) => row[n]);
}

export function solveHomography(
  src: readonly PointTuple[],
  dst: readonly PointTuple[],
): Matrix3x3 | null {
  if (src.length !== 4 || dst.length !== 4) return null;
  const A: number[][] = [];
  const b: number[] = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i];
    const [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    b.push(v);
  }
  const s = solveLinear(A, b);
  return s
    ? [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], 1]
    : null;
}

export function applyHomography(H: Matrix3x3, pt: PointTuple): PointTuple {
  const w = H[6] * pt[0] + H[7] * pt[1] + H[8];
  if (!Number.isFinite(w) || Math.abs(w) < 1e-12) return [NaN, NaN];
  return [
    (H[0] * pt[0] + H[1] * pt[1] + H[2]) / w,
    (H[3] * pt[0] + H[4] * pt[1] + H[5]) / w,
  ];
}

export function invert3x3(m: Matrix3x3): Matrix3x3 | null {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const H = -(a * f - c * d);
  const I = a * e - b * d;
  const det = a * A + b * B + c * C;
  if (!Number.isFinite(det) || Math.abs(det) < 1e-14) return null;
  return [
    A / det,
    D / det,
    G / det,
    B / det,
    E / det,
    H / det,
    C / det,
    F / det,
    I / det,
  ];
}
