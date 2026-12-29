import { useCallback, useEffect, useRef, useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  Grid2x2,
  Loader2,
  Plus,
  RotateCcw,
  Trash2,
  Upload,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { cn } from "@/lib/utils";
import {
  D4_TRANSFORMS,
  applyHomography,
  foilCornersDigest,
  invert3x3,
  solveHomography,
  type D4Transform,
  type PointTuple,
  type QuadCorners,
} from "@/lib/photoGeom";
import {
  photoMediaUrl,
  photoRulerOverlayUrl,
  photoWarpUrl,
  type PhotoMediaKind,
  type PhotoPocket,
  type PhotoSessionState,
  type RulerSummary,
} from "@/lib/photoApi";
import { StatusBadge } from "@/components/photo/PhotoPrimitives";

interface PhotoDetectRulerViewProps {
  session: PhotoSessionState;
  mediaVersion: number;
  hasFront: boolean;
  hasRuler: boolean;
  isSyntheticSession?: boolean;
  foilCorners: QuadCorners | null;
  frontCorners: QuadCorners | null;
  pockets: PhotoPocket[];
  selectedTransform: D4Transform;
  partitionMode: string;
  selectedPocketIdx: number;
  selectedInstanceId: string | null;
  rulerSummary: RulerSummary | null;
  busy: {
    projecting: boolean;
    analyzingRuler: boolean;
    uploadingMedia: boolean;
  };
  onSelectPocketIdx: (idx: number) => void;
  onSelectInstanceId: (id: string) => void;
  onUpdateFoilCorners: (corners: QuadCorners, commitProject?: boolean) => void;
  onUpdateFrontCorners: (corners: QuadCorners, commitProject?: boolean) => void;
  onUpdateTransform: (tf: D4Transform) => void;
  onUpdatePockets: (pockets: PhotoPocket[], commitProject?: boolean) => void;
  onReproject: (adjustCavities: boolean) => void;
  onAnalyzeRuler: () => void;
  onApplyTwoPoint: (p1: PointTuple, p2: PointTuple, distMm: number) => void;
  onApplyKnownDimensions: (widthMm: number | null, heightMm: number | null) => void;
  onUploadMedia: (kind: PhotoMediaKind, file: File) => void;
  onApplyQuickGrid?: (rows: number, cols: number) => void;
}

interface ViewState {
  zoom: number;
  panX: number;
  panY: number;
}

interface CanvasTransform {
  scale: number;
  ox: number;
  oy: number;
}

const FOCUS_RING =
  "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709]";

const SECONDARY_BTN =
  `rounded-lg border border-white/[0.08] bg-[#14151B] text-[#D1D5DB] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:border-white/[0.16] hover:bg-[#191B22] hover:text-[#F5F6F7] active:scale-[0.98] disabled:opacity-45 ${FOCUS_RING}`;

const PRIMARY_BTN =
  `rounded-lg bg-[#F5F6F7] font-medium text-[#070709] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:bg-white active:scale-[0.98] disabled:opacity-45 ${FOCUS_RING}`;

const INPUT_CLS =
  `rounded-lg border border-white/[0.08] bg-[#14151B] text-[#F5F6F7] placeholder:text-[#8F939D] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:border-white/[0.14] focus:border-white/30 ${FOCUS_RING}`;

const MAX_MEDIA_BYTES = 10 * 1024 * 1024;
const ALLOWED_MEDIA_TYPES = new Set(["image/png", "image/jpeg"]);

function validateMediaFile(file: File): string | null {
  if (!ALLOWED_MEDIA_TYPES.has(file.type)) {
    return "Please choose a PNG or JPEG image file.";
  }
  if (file.size === 0) {
    return "Selected image file is empty.";
  }
  if (file.size > MAX_MEDIA_BYTES) {
    return "Image exceeds the 10 MiB limit. Choose a smaller PNG or JPEG file.";
  }
  return null;
}

const FIELD_COLORS: Record<string, string> = {
  NAME: "#60A5FA",
  STRENGTH: "#34D399",
  BATCH: "#F5A524",
  EXPIRY: "#FF6369",
};

function fitTransform(
  cv: HTMLCanvasElement,
  iw: number,
  ih: number,
  view: ViewState,
): CanvasTransform {
  const cw = cv.clientWidth || 640;
  const ch = cv.clientHeight || 420;
  if (cv.width !== cw || cv.height !== ch) {
    cv.width = cw;
    cv.height = ch;
  }
  const base = Math.min(cw / Math.max(1, iw), ch / Math.max(1, ih));
  const scale = base * view.zoom;
  const ox = (cw - iw * scale) * 0.5 + view.panX;
  const oy = (ch - ih * scale) * 0.5 + view.panY;
  return { scale, ox, oy };
}

function imgToScreen(tf: CanvasTransform, x: number, y: number): PointTuple {
  return [x * tf.scale + tf.ox, y * tf.scale + tf.oy];
}

function screenToImg(tf: CanvasTransform, sx: number, sy: number): PointTuple {
  return [(sx - tf.ox) / tf.scale, (sy - tf.oy) / tf.scale];
}

function polyPath(
  ctx: CanvasRenderingContext2D,
  tf: CanvasTransform,
  pts: readonly PointTuple[],
) {
  ctx.beginPath();
  pts.forEach((p, i) => {
    const [sx, sy] = imgToScreen(tf, p[0], p[1]);
    if (i === 0) ctx.moveTo(sx, sy);
    else ctx.lineTo(sx, sy);
  });
  ctx.closePath();
}

function drawQuadHandles(
  ctx: CanvasRenderingContext2D,
  tf: CanvasTransform,
  corners: QuadCorners,
  color: string,
) {
  ctx.save();
  polyPath(ctx, tf, corners);
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.5;
  ctx.stroke();
  const labels = ["TL", "TR", "BR", "BL"];
  corners.forEach((pt, i) => {
    const [sx, sy] = imgToScreen(tf, pt[0], pt[1]);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(sx, sy, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#090A0D";
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.fillStyle = "#090A0D";
    ctx.font = "bold 9px Inter, system-ui, sans-serif";
    ctx.fillText(labels[i], sx - 6, sy + 3);
  });
  ctx.restore();
}

export function PhotoDetectRulerView({
  session,
  mediaVersion,
  hasFront,
  hasRuler,
  isSyntheticSession = false,
  foilCorners,
  frontCorners,
  pockets,
  selectedTransform,
  partitionMode,
  selectedPocketIdx,
  selectedInstanceId,
  rulerSummary,
  busy,
  onSelectPocketIdx,
  onSelectInstanceId,
  onUpdateFoilCorners,
  onUpdateFrontCorners,
  onUpdateTransform,
  onUpdatePockets,
  onReproject,
  onAnalyzeRuler,
  onApplyTwoPoint,
  onApplyKnownDimensions,
  onUploadMedia,
  onApplyQuickGrid,
}: PhotoDetectRulerViewProps) {
  const [view, setView] = useState<ViewState>({ zoom: 1, panX: 0, panY: 0 });
  const [frontMode, setFrontMode] = useState<"corners" | "add_pocket">("corners");
  const [layers, setLayers] = useState({
    outline: true,
    cavity: true,
    rawCavity: false,
    centers: true,
    cells: true,
    seams: true,
    text: true,
    warp: true,
  });
  const [warpOpacity, setWarpOpacity] = useState(40);

  const [twoPointMode, setTwoPointMode] = useState(false);
  const [twoPoints, setTwoPoints] = useState<PointTuple[]>([]);
  const [knownSpanMm, setKnownSpanMm] = useState(50);
  const [manualWidthMm, setManualWidthMm] = useState("");
  const [manualHeightMm, setManualHeightMm] = useState("");
  const [gridRows, setGridRows] = useState("2");
  const [gridCols, setGridCols] = useState("5");
  const [gridError, setGridError] = useState<string | null>(null);
  const [mediaUploadError, setMediaUploadError] = useState<string | null>(null);
  const [showGridPanel, setShowGridPanel] = useState(false);
  const [showAdvancedAlign, setShowAdvancedAlign] = useState(() =>
    Boolean(
      session.orientation_ranking?.ambiguous ||
        (session.out_of_quad_instances?.length ?? 0) > 0,
    ),
  );
  const [showManualCalib, setShowManualCalib] = useState(() => {
    const ok =
      rulerSummary?.reliable ||
      rulerSummary?.status === "calibrated_single_axis" ||
      rulerSummary?.status === "calibrated_two_point" ||
      rulerSummary?.status === "calibrated_known_dimension";
    return !ok;
  });
  const [showTechCalib, setShowTechCalib] = useState(false);

  const [imgTick, setImgTick] = useState(0);
  const [resizeTick, setResizeTick] = useState(0);
  const [overlayBust, setOverlayBust] = useState(0);
  const [isCornerDragging, setIsCornerDragging] = useState(false);

  const frontCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const foilCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rulerCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const addFrontInputRef = useRef<HTMLInputElement | null>(null);
  const addRulerInputRef = useRef<HTMLInputElement | null>(null);

  const frontImgRef = useRef<HTMLImageElement | null>(null);
  const foilImgRef = useRef<HTMLImageElement | null>(null);
  const warpImgRef = useRef<HTMLImageElement | null>(null);
  const rulerImgRef = useRef<HTMLImageElement | null>(null);

  const frontTfRef = useRef<CanvasTransform | null>(null);
  const foilTfRef = useRef<CanvasTransform | null>(null);
  const rulerTfRef = useRef<CanvasTransform | null>(null);

  const dragRef = useRef<
    | { kind: "corner"; side: "front" | "foil"; idx: number }
    | { kind: "pan"; startX: number; startY: number; panX: number; panY: number }
    | null
  >(null);

  // Sync manual fallback dimension inputs when rulerSummary changes
  useEffect(() => {
    const w = rulerSummary?.foil_aligned_width_mm ?? rulerSummary?.strip_width_mm;
    const h = rulerSummary?.foil_aligned_height_mm ?? rulerSummary?.strip_height_mm;
    if (w && w > 0) setManualWidthMm(w.toFixed(1));
    if (h && h > 0) setManualHeightMm(h.toFixed(1));
    setOverlayBust((v) => v + 1);
    const ok =
      rulerSummary?.reliable ||
      rulerSummary?.status === "calibrated_single_axis" ||
      rulerSummary?.status === "calibrated_two_point" ||
      rulerSummary?.status === "calibrated_known_dimension";
    setShowManualCalib(!ok);
  }, [rulerSummary]);

  // Auto-open advanced alignment when ambiguous orientation or out-of-quad issues appear
  useEffect(() => {
    if (
      session.orientation_ranking?.ambiguous ||
      (session.out_of_quad_instances?.length ?? 0) > 0
    ) {
      setShowAdvancedAlign(true);
    }
  }, [
    session.orientation_ranking?.ambiguous,
    session.out_of_quad_instances?.length,
    session.session_id,
  ]);

  // Load media images
  useEffect(() => {
    if (session.source_kind === "synthetic") return;
    let alive = true;

    const foilImg = new Image();
    foilImg.onload = () => {
      if (!alive) return;
      foilImgRef.current = foilImg;
      setImgTick((t) => t + 1);
    };
    foilImg.src = photoMediaUrl(session.session_id, "foil", mediaVersion);

    if (hasFront) {
      const frontImg = new Image();
      frontImg.onload = () => {
        if (!alive) return;
        frontImgRef.current = frontImg;
        setImgTick((t) => t + 1);
      };
      frontImg.src = photoMediaUrl(session.session_id, "front", mediaVersion);
    } else {
      frontImgRef.current = null;
    }

    if (hasRuler) {
      const rulerImg = new Image();
      rulerImg.onload = () => {
        if (!alive) return;
        rulerImgRef.current = rulerImg;
        setImgTick((t) => t + 1);
      };
      rulerImg.src = photoMediaUrl(session.session_id, "ruler", mediaVersion);
    } else {
      rulerImgRef.current = null;
    }

    return () => {
      alive = false;
    };
  }, [hasFront, hasRuler, mediaVersion, session.source_kind, session.session_id]);

  // Load warped front overlay image (debounced ~200ms and paused while dragging corners)
  useEffect(() => {
    if (session.source_kind === "synthetic" || !hasFront || !foilCorners || !frontCorners) {
      warpImgRef.current = null;
      return;
    }
    if (isCornerDragging) return;

    let alive = true;
    const timer = window.setTimeout(() => {
      const warp = new Image();
      warp.onload = () => {
        if (!alive) return;
        warpImgRef.current = warp;
        setImgTick((t) => t + 1);
      };
      warp.src = photoWarpUrl(
        session.session_id,
        selectedTransform,
        foilCorners,
        frontCorners,
        `${mediaVersion}-${foilCornersDigest(foilCorners).slice(0, 8)}`,
      );
    }, 200);

    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [
    foilCorners,
    frontCorners,
    hasFront,
    isCornerDragging,
    mediaVersion,
    selectedTransform,
    session.session_id,
    session.source_kind,
  ]);

  // Render front canvas
  const drawFront = useCallback(() => {
    const cv = frontCanvasRef.current;
    if (!cv) return;
    const img = frontImgRef.current;
    if (!hasFront || !frontCorners || !img || !img.complete || !img.naturalWidth) {
      const cw = cv.clientWidth || 640;
      const ch = cv.clientHeight || 360;
      if (cv.width !== cw || cv.height !== ch) {
        cv.width = cw;
        cv.height = ch;
      }
      const ctx = cv.getContext("2d");
      if (!ctx) return;
      ctx.clearRect(0, 0, cv.width, cv.height);
      return;
    }

    const tf = fitTransform(cv, img.naturalWidth, img.naturalHeight, view);
    frontTfRef.current = tf;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.drawImage(img, tf.ox, tf.oy, img.naturalWidth * tf.scale, img.naturalHeight * tf.scale);

    const outline = session.front_quad?.physical_outline_px;
    if (layers.outline && outline && outline.length >= 3) {
      ctx.save();
      polyPath(ctx, tf, outline);
      ctx.strokeStyle = "#E5E7EB";
      ctx.lineWidth = 1.75;
      ctx.setLineDash([5, 3]);
      ctx.stroke();
      ctx.restore();
    }

    drawQuadHandles(ctx, tf, frontCorners, "#60A5FA");

    pockets.forEach((p, idx) => {
      const sel = idx === selectedPocketIdx;
      const flagged =
        p.size_discrepancy_flagged || p.ambiguous || p.glare_protrusion_clipped;
      const col = sel ? "#F5F6F7" : flagged ? "#F5A524" : "#34D399";

      if (
        layers.rawCavity &&
        Array.isArray(p.raw_contour_points_front_px) &&
        p.raw_contour_points_front_px.length >= 3
      ) {
        ctx.save();
        polyPath(ctx, tf, p.raw_contour_points_front_px);
        ctx.strokeStyle = "#E879F9";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.restore();
      }
      if (
        layers.cavity &&
        Array.isArray(p.contour_points_front_px) &&
        p.contour_points_front_px.length >= 3
      ) {
        ctx.save();
        polyPath(ctx, tf, p.contour_points_front_px);
        ctx.fillStyle = flagged ? "rgba(251,191,36,0.20)" : "rgba(52,211,153,0.18)";
        ctx.fill();
        ctx.strokeStyle = col;
        ctx.lineWidth = sel ? 3 : 2;
        ctx.stroke();
        ctx.restore();
      }
      if (layers.centers) {
        const [sx, sy] = imgToScreen(tf, p.x_front_px, p.y_front_px);
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(sx, sy, sel ? 4.5 : 3.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#090A0D";
        ctx.lineWidth = 1.25;
        ctx.stroke();
        ctx.fillStyle = "#F5F6F7";
        ctx.strokeStyle = "#090A0D";
        ctx.lineWidth = 2.5;
        ctx.font = "bold 10px Inter, system-ui, sans-serif";
        ctx.strokeText(p.pocket_id, sx + 5, sy - 4);
        ctx.fillText(p.pocket_id, sx + 5, sy - 4);
      }
    });
  }, [frontCorners, hasFront, layers, pockets, selectedPocketIdx, session.front_quad, view]);

  // Render foil canvas
  const drawFoil = useCallback(() => {
    const cv = foilCanvasRef.current;
    if (!cv) return;
    const img = foilImgRef.current;
    if (!foilCorners || !img || !img.complete || !img.naturalWidth) {
      const cw = cv.clientWidth || 640;
      const ch = cv.clientHeight || 360;
      if (cv.width !== cw || cv.height !== ch) {
        cv.width = cw;
        cv.height = ch;
      }
      const ctx = cv.getContext("2d");
      if (!ctx) return;
      ctx.clearRect(0, 0, cv.width, cv.height);
      ctx.fillStyle = "#9BA1AE";
      ctx.font = "12px Inter, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(
        session.source_kind === "synthetic"
          ? "Synthetic fixture, no real foil photograph."
          : "Loading foil photograph…",
        cv.width / 2,
        cv.height / 2,
      );
      ctx.textAlign = "left";
      return;
    }

    const tf = fitTransform(cv, img.naturalWidth, img.naturalHeight, view);
    foilTfRef.current = tf;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.drawImage(img, tf.ox, tf.oy, img.naturalWidth * tf.scale, img.naturalHeight * tf.scale);

    const warp = warpImgRef.current;
    if (layers.warp && hasFront && warpOpacity > 1 && warp && warp.complete && warp.naturalWidth) {
      ctx.save();
      ctx.globalAlpha = warpOpacity / 100;
      ctx.drawImage(warp, tf.ox, tf.oy, img.naturalWidth * tf.scale, img.naturalHeight * tf.scale);
      ctx.restore();
    }

    const outline = session.foil_quad?.physical_outline_px;
    if (layers.outline && outline && outline.length >= 3) {
      ctx.save();
      polyPath(ctx, tf, outline);
      ctx.strokeStyle = "#E5E7EB";
      ctx.lineWidth = 1.75;
      ctx.setLineDash([5, 3]);
      ctx.stroke();
      ctx.restore();
    }

    const [wr, hr] = session.rectified_size_px ?? [100, 100];
    const H = solveHomography(foilCorners, [
      [0, 0],
      [wr, 0],
      [wr, hr],
      [0, hr],
    ]);
    const HInv = H ? invert3x3(H) : null;

    if (layers.cells && HInv) {
      (session.cells ?? []).forEach((c) => {
        if (!c.polygon?.points || c.polygon.points.length < 3) return;
        const pts = c.polygon.points.map((p) => applyHomography(HInv, [p.x, p.y]));
        ctx.save();
        polyPath(ctx, tf, pts);
        ctx.strokeStyle = "#60A5FA";
        ctx.lineWidth = 1.4;
        ctx.stroke();
        ctx.restore();
      });
    }

    if (layers.seams && HInv) {
      const viols = new Set(session.topology_validation?.cavity_cut_violations ?? []);
      (session.seam_polylines ?? []).forEach((s) => {
        if (!s.points || s.points.length < 2) return;
        const bad = Array.from(viols).some((v) => v.includes(s.seam_id));
        const pts = s.points.map((p) => applyHomography(HInv, [p.x, p.y]));
        ctx.save();
        ctx.beginPath();
        pts.forEach((p, i) => {
          const [sx, sy] = imgToScreen(tf, p[0], p[1]);
          if (i === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        ctx.strokeStyle = bad ? "#FF6369" : "#E5484D";
        ctx.lineWidth = bad ? 3 : 1.75;
        if (!bad) ctx.setLineDash([5, 3]);
        ctx.stroke();
        ctx.restore();
      });
    }

    if (layers.cavity) {
      (session.projected_cavities ?? []).forEach((item) => {
        const pts = item.polygon_foil_image_px ?? [];
        if (pts.length < 3) return;
        ctx.save();
        polyPath(ctx, tf, pts);
        ctx.fillStyle = "rgba(96,165,250,0.16)";
        ctx.fill();
        ctx.strokeStyle = item.size_discrepancy_flagged ? "#F5A524" : "#60A5FA";
        ctx.lineWidth = 1.8;
        ctx.stroke();
        ctx.restore();
      });
    }

    if (layers.centers) {
      (session.projected_cavities ?? []).forEach((item) => {
        if (!item.center_foil_image_px || item.center_foil_image_px.length < 2) return;
        const [sx, sy] = imgToScreen(
          tf,
          item.center_foil_image_px[0],
          item.center_foil_image_px[1],
        );
        ctx.fillStyle = "#60A5FA";
        ctx.beginPath();
        ctx.arc(sx, sy, 3.0, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#090A0D";
        ctx.lineWidth = 1.25;
        ctx.stroke();
      });
    }

    if (layers.text && session.extraction?.instances) {
      session.extraction.instances.forEach((inst) => {
        if (!inst.polygon?.points || inst.polygon.points.length < 3) return;
        const sel = inst.instance_id === selectedInstanceId;
        const pts: PointTuple[] = inst.polygon.points.map((p) => [p.x, p.y]);
        ctx.save();
        polyPath(ctx, tf, pts);
        ctx.strokeStyle = sel ? "#F5F6F7" : FIELD_COLORS[inst.type] ?? "#8F98A6";
        ctx.lineWidth = sel ? 3 : 1.75;
        if (inst.observation_state !== "visible") ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.restore();
      });
    }

    drawQuadHandles(ctx, tf, foilCorners, "#34D399");
  }, [
    foilCorners,
    hasFront,
    layers,
    selectedInstanceId,
    session.cells,
    session.extraction,
    session.foil_quad,
    session.source_kind,
    session.projected_cavities,
    session.rectified_size_px,
    session.seam_polylines,
    session.topology_validation,
    view,
    warpOpacity,
  ]);

  // Render ruler 2-point canvas
  const drawRuler = useCallback(() => {
    const cv = rulerCanvasRef.current;
    if (!cv) return;
    const img = rulerImgRef.current;
    if (!hasRuler || !img || !img.complete || !img.naturalWidth) {
      const cw = cv.clientWidth || 640;
      const ch = cv.clientHeight || 280;
      if (cv.width !== cw || cv.height !== ch) {
        cv.width = cw;
        cv.height = ch;
      }
      const ctx = cv.getContext("2d");
      if (!ctx) return;
      ctx.clearRect(0, 0, cv.width, cv.height);
      return;
    }

    const tf = fitTransform(cv, img.naturalWidth, img.naturalHeight, {
      zoom: 1,
      panX: 0,
      panY: 0,
    });
    rulerTfRef.current = tf;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.drawImage(img, tf.ox, tf.oy, img.naturalWidth * tf.scale, img.naturalHeight * tf.scale);

    if (twoPoints.length === 2) {
      const [x1, y1] = imgToScreen(tf, twoPoints[0][0], twoPoints[0][1]);
      const [x2, y2] = imgToScreen(tf, twoPoints[1][0], twoPoints[1][1]);
      ctx.save();
      ctx.strokeStyle = "#34D399";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.restore();
    }

    twoPoints.forEach((p, idx) => {
      const [sx, sy] = imgToScreen(tf, p[0], p[1]);
      ctx.fillStyle = "#F5F6F7";
      ctx.beginPath();
      ctx.arc(sx, sy, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#090A0D";
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.fillStyle = "#090A0D";
      ctx.font = "bold 9px Inter, system-ui, sans-serif";
      ctx.fillText(String(idx + 1), sx - 3, sy + 3);
    });
  }, [hasRuler, twoPoints]);

  useEffect(() => {
    if (typeof ResizeObserver === "undefined") return;
    const targets = [
      frontCanvasRef.current?.parentElement,
      foilCanvasRef.current?.parentElement,
      rulerCanvasRef.current?.parentElement,
    ].filter((el): el is HTMLElement => Boolean(el));
    if (targets.length === 0) return;

    const ro = new ResizeObserver(() => {
      setResizeTick((t) => t + 1);
    });
    targets.forEach((el) => ro.observe(el));
    return () => {
      ro.disconnect();
    };
  }, [hasFront, hasRuler, showManualCalib]);

  useEffect(() => {
    drawFront();
    drawFoil();
    drawRuler();
  }, [drawFoil, drawFront, drawRuler, imgTick, resizeTick, showManualCalib]);

  // Attach non-passive wheel listeners so canvas zoom prevents page scroll cleanly.
  useEffect(() => {
    const front = frontCanvasRef.current;
    const foil = foilCanvasRef.current;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.15 : 0.87;
      setView((prev) => ({
        ...prev,
        zoom: Math.max(0.4, Math.min(6, prev.zoom * factor)),
      }));
    };
    front?.addEventListener("wheel", onWheel, { passive: false });
    foil?.addEventListener("wheel", onWheel, { passive: false });
    return () => {
      front?.removeEventListener("wheel", onWheel);
      foil?.removeEventListener("wheel", onWheel);
    };
  }, [hasFront, isSyntheticSession, session.session_id]);

  // Pointer handlers for Front/Foil canvases
  const handleMediaFileSelect = (kind: PhotoMediaKind, file: File | undefined) => {
    if (!file) return;
    const error = validateMediaFile(file);
    if (error) {
      setMediaUploadError(error);
      return;
    }
    setMediaUploadError(null);
    onUploadMedia(kind, file);
  };

  const handleCanvasPointerCancel = () => {
    dragRef.current = null;
    setIsCornerDragging(false);
  };

  const handleCanvasPointerDown = (
    e: React.PointerEvent<HTMLCanvasElement>,
    side: "front" | "foil",
  ) => {
    const tf = side === "front" ? frontTfRef.current : foilTfRef.current;
    const corners = side === "front" ? frontCorners : foilCorners;
    if (!tf || !corners) return;

    const r = e.currentTarget.getBoundingClientRect();
    const [ix, iy] = screenToImg(tf, e.clientX - r.left, e.clientY - r.top);

    const cHit = corners.findIndex(
      (pt) => Math.hypot(pt[0] - ix, pt[1] - iy) * tf.scale < 14,
    );
    if (cHit >= 0) {
      dragRef.current = { kind: "corner", side, idx: cHit };
      setIsCornerDragging(true);
      e.currentTarget.setPointerCapture(e.pointerId);
      return;
    }

    if (side === "front" && frontMode === "add_pocket") {
      const fh = solveHomography(corners, [
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 1],
      ]);
      const [u, v] = fh ? applyHomography(fh, [ix, iy]) : [0.5, 0.5];
      const nextPockets: PhotoPocket[] = [
        ...pockets,
        {
          pocket_id: `P${String(pockets.length + 1).padStart(2, "0")}_R`,
          x_front_px: Math.round(ix * 100) / 100,
          y_front_px: Math.round(iy * 100) / 100,
          u_norm: Math.max(0, Math.min(1, Math.round(u * 1e5) / 1e5)),
          v_norm: Math.max(0, Math.min(1, Math.round(v * 1e5) / 1e5)),
          rx_norm: 0.06,
          ry_norm: 0.06,
          angle_deg: 0,
          confidence: 0.5,
          source: "lattice_gap_proposal",
          ambiguous: true,
          confirmed: false,
          shape_kind: "ellipse",
          contour_points_front_px: [],
          contour_points_norm: [],
          size_discrepancy_flagged: false,
        },
      ];
      onSelectPocketIdx(nextPockets.length - 1);
      onUpdatePockets(nextPockets, true);
      return;
    }

    if (side === "front") {
      const pHit = pockets.findIndex(
        (p) => Math.hypot(p.x_front_px - ix, p.y_front_px - iy) * tf.scale < 16,
      );
      if (pHit >= 0) {
        onSelectPocketIdx(pHit);
        return;
      }
    }

    if (side === "foil" && session.extraction?.instances) {
      const hitInst = session.extraction.instances.find((inst) => {
        if (!inst.polygon?.points || inst.polygon.points.length < 3) return false;
        const xs = inst.polygon.points.map((p) => p.x);
        const ys = inst.polygon.points.map((p) => p.y);
        return (
          ix >= Math.min(...xs) - 5 &&
          ix <= Math.max(...xs) + 5 &&
          iy >= Math.min(...ys) - 5 &&
          iy <= Math.max(...ys) + 5
        );
      });
      if (hitInst) {
        onSelectInstanceId(hitInst.instance_id);
        return;
      }
    }

    dragRef.current = {
      kind: "pan",
      startX: e.clientX,
      startY: e.clientY,
      panX: view.panX,
      panY: view.panY,
    };
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handleCanvasPointerMove = (
    e: React.PointerEvent<HTMLCanvasElement>,
    side: "front" | "foil",
  ) => {
    const drag = dragRef.current;
    if (!drag) return;
    if (drag.kind === "pan") {
      setView((prev) => ({
        ...prev,
        panX: drag.panX + (e.clientX - drag.startX),
        panY: drag.panY + (e.clientY - drag.startY),
      }));
      return;
    }
    const tf = drag.side === "front" ? frontTfRef.current : foilTfRef.current;
    const img = drag.side === "front" ? frontImgRef.current : foilImgRef.current;
    if (!tf || !img) return;

    const r = e.currentTarget.getBoundingClientRect();
    const [ix, iy] = screenToImg(tf, e.clientX - r.left, e.clientY - r.top);
    const cx = Math.max(0, Math.min(img.naturalWidth - 1, Math.round(ix * 100) / 100));
    const cy = Math.max(0, Math.min(img.naturalHeight - 1, Math.round(iy * 100) / 100));

    if (drag.side === "front" && frontCorners) {
      const next: QuadCorners = [
        [...frontCorners[0]] as PointTuple,
        [...frontCorners[1]] as PointTuple,
        [...frontCorners[2]] as PointTuple,
        [...frontCorners[3]] as PointTuple,
      ];
      next[drag.idx] = [cx, cy];
      onUpdateFrontCorners(next, false);
    } else if (drag.side === "foil" && foilCorners) {
      const next: QuadCorners = [
        [...foilCorners[0]] as PointTuple,
        [...foilCorners[1]] as PointTuple,
        [...foilCorners[2]] as PointTuple,
        [...foilCorners[3]] as PointTuple,
      ];
      next[drag.idx] = [cx, cy];
      onUpdateFoilCorners(next, false);
    }
  };

  const handleCanvasPointerUp = () => {
    const drag = dragRef.current;
    dragRef.current = null;
    if (!drag || drag.kind !== "corner") return;
    setIsCornerDragging(false);

    if (drag.side === "front" && frontCorners) {
      const fh = solveHomography(frontCorners, [
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 1],
      ]);
      if (fh) {
        const reNormed = pockets.map((p) => {
          const [u, v] = applyHomography(fh, [p.x_front_px, p.y_front_px]);
          return {
            ...p,
            u_norm: Math.max(0, Math.min(1, Math.round(u * 1e5) / 1e5)),
            v_norm: Math.max(0, Math.min(1, Math.round(v * 1e5) / 1e5)),
            contour_points_norm:
              p.contour_points_front_px && p.contour_points_front_px.length >= 3
                ? p.contour_points_front_px.map((pt) => {
                    const [cu, cv2] = applyHomography(fh, pt);
                    return [Math.round(cu * 1e5) / 1e5, Math.round(cv2 * 1e5) / 1e5] as PointTuple;
                  })
                : p.contour_points_norm,
          };
        });
        onUpdatePockets(reNormed, true);
      } else {
        onUpdateFrontCorners(frontCorners, true);
      }
    } else if (drag.side === "foil" && foilCorners) {
      onUpdateFoilCorners(foilCorners, true);
    }
  };

  const handleRulerPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!twoPointMode || !hasRuler || !rulerTfRef.current || !rulerImgRef.current) return;
    const r = e.currentTarget.getBoundingClientRect();
    const [ix, iy] = screenToImg(rulerTfRef.current, e.clientX - r.left, e.clientY - r.top);
    const img = rulerImgRef.current;
    const cx = Math.max(0, Math.min(img.naturalWidth - 1, Math.round(ix * 100) / 100));
    const cy = Math.max(0, Math.min(img.naturalHeight - 1, Math.round(iy * 100) / 100));
    setTwoPoints((prev) => (prev.length >= 2 ? [[cx, cy]] : [...prev, [cx, cy]]));
  };

  const ranking = session.orientation_ranking;
  const recTransform = ranking?.recommended_transform ?? ranking?.top_transform;
  const scoreMap = new Map(
    (ranking?.candidates ?? []).map((c) => [c.transform, c.total_score ?? 0]),
  );

  const ooq = session.out_of_quad_instances ?? [];
  const regValid = session.registration_validation;
  const topoValid = session.topology_validation;
  const rulerOk =
    rulerSummary?.reliable ||
    rulerSummary?.status === "calibrated_single_axis" ||
    rulerSummary?.status === "calibrated_two_point" ||
    rulerSummary?.status === "calibrated_known_dimension";

  const spanPx =
    twoPoints.length === 2
      ? Math.hypot(twoPoints[1][0] - twoPoints[0][0], twoPoints[1][1] - twoPoints[0][1])
      : 0;

  const handleApplyQuickGrid = (rowsInput: number | string, colsInput: number | string) => {
    if (!onApplyQuickGrid) return;
    const rowsStr = String(rowsInput).trim();
    const colsStr = String(colsInput).trim();
    const rows = rowsStr === "" ? NaN : Number(rowsStr);
    const cols = colsStr === "" ? NaN : Number(colsStr);
    if (
      !Number.isInteger(rows) ||
      !Number.isInteger(cols) ||
      rows < 1 ||
      rows > 12 ||
      cols < 1 ||
      cols > 12 ||
      rows * cols > 60
    ) {
      setGridError("Enter integers between 1 and 12 with at most 60 total pockets.");
      return;
    }
    setGridError(null);
    setGridRows(String(rows));
    setGridCols(String(cols));
    onApplyQuickGrid(rows, cols);
  };

  const rulerWidthMm = rulerSummary?.foil_aligned_width_mm ?? rulerSummary?.strip_width_mm;
  const rulerHeightMm = rulerSummary?.foil_aligned_height_mm ?? rulerSummary?.strip_height_mm;

  return (
    <div className="space-y-6">
      {/* Dual canvas card */}
      <section className="space-y-4 rounded-2xl border border-white/[0.08] bg-[#0F1014] p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-sm font-medium text-[#F5F6F7]">
            Strip boundary, pockets &amp; alignment
          </h2>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <button
              type="button"
              onClick={() => setView((v) => ({ ...v, zoom: Math.min(6, v.zoom * 1.2) }))}
              className={cn(SECONDARY_BTN, "inline-flex items-center gap-1 px-2.5 py-1")}
            >
              <ZoomIn className="h-3.5 w-3.5" /> Zoom +
            </button>
            <button
              type="button"
              onClick={() => setView((v) => ({ ...v, zoom: Math.max(0.4, v.zoom / 1.2) }))}
              className={cn(SECONDARY_BTN, "inline-flex items-center gap-1 px-2.5 py-1")}
            >
              <ZoomOut className="h-3.5 w-3.5" /> Zoom −
            </button>
            <button
              type="button"
              onClick={() => setView({ zoom: 1, panX: 0, panY: 0 })}
              className={cn(SECONDARY_BTN, "inline-flex items-center gap-1 px-2.5 py-1")}
            >
              <RotateCcw className="h-3.5 w-3.5" /> Reset
            </button>

            <button
              type="button"
              aria-pressed={frontMode === "corners"}
              onClick={() => setFrontMode("corners")}
              className={cn(
                "rounded-lg border px-2.5 py-1 font-medium transition-[background-color,color,border-color,opacity,transform] duration-150 active:scale-[0.98]",
                FOCUS_RING,
                frontMode === "corners"
                  ? "border-white/25 bg-white/[0.10] text-[#F5F6F7]"
                  : "border-white/[0.08] bg-[#14151B] text-[#9BA1AE] hover:text-[#F5F6F7]",
              )}
            >
              Drag corners
            </button>
            <button
              type="button"
              aria-pressed={frontMode === "add_pocket"}
              onClick={() => setFrontMode("add_pocket")}
              disabled={!hasFront}
              className={cn(
                "inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 font-medium transition-[background-color,color,border-color,opacity,transform] duration-150 active:scale-[0.98] disabled:opacity-40",
                FOCUS_RING,
                frontMode === "add_pocket"
                  ? "border-white/25 bg-white/[0.10] text-[#F5F6F7]"
                  : "border-white/[0.08] bg-[#14151B] text-[#9BA1AE] hover:text-[#F5F6F7]",
              )}
            >
              <Plus className="h-3 w-3" /> Add pocket
            </button>
            <button
              type="button"
              disabled={selectedPocketIdx < 0}
              onClick={() => {
                if (selectedPocketIdx < 0) return;
                const next = pockets.filter((_, i) => i !== selectedPocketIdx);
                onSelectPocketIdx(-1);
                onUpdatePockets(next, true);
              }}
              className={cn(
                "inline-flex items-center gap-1 rounded-lg border border-[#FF6369]/30 bg-[#FF6369]/10 px-2.5 py-1 font-medium text-[#FF6369] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:bg-[#FF6369]/20 active:scale-[0.98] disabled:opacity-35",
                FOCUS_RING,
              )}
            >
              <Trash2 className="h-3 w-3" /> Delete pocket
            </button>

            {!isSyntheticSession && onApplyQuickGrid && (
              <button
                type="button"
                aria-expanded={showGridPanel}
                onClick={() => setShowGridPanel((v) => !v)}
                className={cn(
                  "inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 font-medium transition-[background-color,color,border-color,opacity,transform] duration-150 active:scale-[0.98]",
                  FOCUS_RING,
                  showGridPanel
                    ? "border-white/25 bg-white/[0.10] text-[#F5F6F7]"
                    : "border-white/[0.08] bg-[#14151B] text-[#D1D5DB] hover:text-[#F5F6F7]",
                )}
              >
                <Grid2x2 className="h-3.5 w-3.5" /> Set regular grid
              </button>
            )}

            <button
              type="button"
              onClick={() => onReproject(false)}
              disabled={busy.projecting}
              className={cn(
                SECONDARY_BTN,
                "inline-flex min-w-[180px] items-center justify-center gap-1.5 border-white/[0.16] px-3 py-1 font-medium text-[#F5F6F7]",
              )}
            >
              {busy.projecting && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              <span>Reproject &amp; validate cuts</span>
            </button>
          </div>
        </div>

        {/* Inline regular grid panel (always available via Set regular grid toggle) */}
        {!isSyntheticSession && onApplyQuickGrid && (showGridPanel || (!hasFront && pockets.length === 0)) && (
          <div className="space-y-3 rounded-xl border border-white/[0.08] bg-[#090A0D] p-3.5 text-xs">
            <div className="text-[11px] text-[#D1D5DB]">
              Choose a regular pocket grid for this strip, or upload a front pocket photo for automatic detection.
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {(
                [
                  [2, 5],
                  [3, 5],
                  [2, 4],
                  [2, 6],
                ] as const
              ).map(([r, c]) => (
                <button
                  key={`${r}x${c}`}
                  type="button"
                  onClick={() => {
                    handleApplyQuickGrid(r, c);
                    setShowGridPanel(false);
                  }}
                  disabled={busy.projecting}
                  className={cn(SECONDARY_BTN, "px-3 py-1.5 font-mono-tech tabular-nums")}
                >
                  {r} × {c}
                </button>
              ))}

              <span className="mx-1 hidden h-5 w-px bg-white/[0.10] sm:inline-block" aria-hidden="true" />

              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  handleApplyQuickGrid(gridRows, gridCols);
                }}
                className="flex flex-wrap items-center gap-2"
              >
                <label htmlFor="quick-grid-rows" className="sr-only">
                  Grid rows
                </label>
                <input
                  id="quick-grid-rows"
                  name="quick_grid_rows"
                  autoComplete="off"
                  type="number"
                  min={1}
                  max={12}
                  value={gridRows}
                  onChange={(e) => setGridRows(e.target.value)}
                  className={cn(INPUT_CLS, "w-16 px-2 py-1.5 font-mono-tech tabular-nums")}
                />
                <span className="text-[#9BA1AE]" aria-hidden="true">
                  ×
                </span>
                <label htmlFor="quick-grid-cols" className="sr-only">
                  Grid columns
                </label>
                <input
                  id="quick-grid-cols"
                  name="quick_grid_cols"
                  autoComplete="off"
                  type="number"
                  min={1}
                  max={12}
                  value={gridCols}
                  onChange={(e) => setGridCols(e.target.value)}
                  className={cn(INPUT_CLS, "w-16 px-2 py-1.5 font-mono-tech tabular-nums")}
                />
                <button
                  type="submit"
                  disabled={busy.projecting}
                  className={cn(
                    PRIMARY_BTN,
                    "inline-flex min-w-[104px] items-center justify-center gap-1.5 px-3 py-1.5",
                  )}
                >
                  {busy.projecting && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                  <span>Apply grid</span>
                </button>
              </form>

              {!hasFront && (
                <button
                  type="button"
                  onClick={() => addFrontInputRef.current?.click()}
                  disabled={busy.uploadingMedia}
                  className={cn(
                    SECONDARY_BTN,
                    "inline-flex items-center gap-1.5 border-white/[0.16] px-3 py-1.5 font-medium text-[#F5F6F7]",
                  )}
                >
                  <Upload className="h-3.5 w-3.5" strokeWidth={1.6} />
                  <span>Upload front photo</span>
                </button>
              )}
            </div>
            {gridError && (
              <p role="alert" className="text-xs text-[#FF6369]">
                {gridError}
              </p>
            )}
          </div>
        )}

        {/* Auto-ranking alert if ambiguous */}
        {recTransform && ranking?.ambiguous && !showAdvancedAlign && (
          <div className="rounded-xl border border-[#F5A524]/30 bg-[#F5A524]/[0.08] px-3 py-2 text-xs text-[#F5A524]">
            Orientation needs confirmation ({recTransform}). Open Advanced alignment &amp; layers below to inspect options.
          </div>
        )}

        {/* Dual canvases */}
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-[#D1D5DB]">Front photo (quad &amp; cavities)</span>
              {hasFront && (
                <button
                  type="button"
                  onClick={() => addFrontInputRef.current?.click()}
                  className={cn(
                    "rounded text-[11px] font-medium text-[#D1D5DB] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:text-[#F5F6F7]",
                    FOCUS_RING,
                  )}
                >
                  Replace front
                </button>
              )}
            </div>
            <input
              ref={addFrontInputRef}
              type="file"
              accept="image/jpeg,image/png"
              className="hidden"
              onChange={(e) => {
                handleMediaFileSelect("front", e.target.files?.[0]);
                e.target.value = "";
              }}
            />

            {hasFront ? (
              <div className="overflow-hidden rounded-xl border border-white/[0.06] bg-[#090A0D]">
                <canvas
                  ref={frontCanvasRef}
                  role="img"
                  aria-label="Front blister photo with draggable strip corners and tablet pocket markers"
                  onPointerDown={(e) => handleCanvasPointerDown(e, "front")}
                  onPointerMove={(e) => handleCanvasPointerMove(e, "front")}
                  onPointerUp={handleCanvasPointerUp}
                  onPointerCancel={handleCanvasPointerCancel}
                  className="h-[360px] w-full cursor-crosshair touch-none"
                />
              </div>
            ) : (
              <div className="flex h-[360px] flex-col items-center justify-center gap-3 rounded-xl border border-dashed border-white/[0.12] bg-[#090A0D] p-6 text-center">
                <p className="text-xs font-medium text-[#D1D5DB]">
                  Foil-only session, no front photo attached.
                </p>
                <p className="max-w-xs text-[11px] text-[#9BA1AE]">
                  Add a front blister photo for automatic cavity detection and D4 alignment, or keep
                  working directly from the foil image.
                </p>
                <button
                  type="button"
                  onClick={() => addFrontInputRef.current?.click()}
                  disabled={busy.uploadingMedia}
                  className={cn(
                    SECONDARY_BTN,
                    "inline-flex items-center gap-1.5 border-white/[0.16] px-3 py-1.5 text-xs font-medium text-[#F5F6F7]",
                  )}
                >
                  <Upload className="h-3.5 w-3.5" />
                  <span>Add front photo</span>
                </button>
              </div>
            )}
          </div>

          <div className="space-y-2">
            <div className="text-xs font-medium text-[#D1D5DB]">
              Foil photo (quad, warped front, projected cavities, seams &amp; text)
            </div>
            <div className="overflow-hidden rounded-xl border border-white/[0.06] bg-[#090A0D]">
              <canvas
                ref={foilCanvasRef}
                role="img"
                aria-label="Foil back photo with draggable strip corners, warped front overlay, projected cavities, seams, and text polygons"
                onPointerDown={(e) => handleCanvasPointerDown(e, "foil")}
                onPointerMove={(e) => handleCanvasPointerMove(e, "foil")}
                onPointerUp={handleCanvasPointerUp}
                onPointerCancel={handleCanvasPointerCancel}
                className="h-[360px] w-full cursor-crosshair touch-none"
              />
            </div>
          </div>
        </div>

        {/* Collapsible Advanced alignment & layers */}
        <div className="rounded-xl border border-white/[0.06] bg-[#090A0D]">
          <button
            type="button"
            aria-expanded={showAdvancedAlign}
            onClick={() => setShowAdvancedAlign((v) => !v)}
            className={cn(
              "flex w-full items-center justify-between gap-2 rounded-xl px-3.5 py-2.5 text-xs font-medium text-[#D1D5DB] transition-[background-color,color] duration-150 hover:bg-white/[0.03] hover:text-[#F5F6F7]",
              FOCUS_RING,
            )}
          >
            <span className="flex items-center gap-2">
              {showAdvancedAlign ? (
                <ChevronUp className="h-3.5 w-3.5 text-[#9BA1AE]" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-3.5 w-3.5 text-[#9BA1AE]" aria-hidden="true" />
              )}
              <span>Advanced alignment &amp; layers</span>
            </span>
            {ranking?.ambiguous && (
              <StatusBadge tone="amber">Check orientation</StatusBadge>
            )}
          </button>

          {showAdvancedAlign && (
            <div className="space-y-4 border-t border-white/[0.06] p-3.5">
              {/* Layer toggles */}
              <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-xs text-[#D1D5DB]">
                {(
                  [
                    ["outline", "Physical outline"],
                    ["cavity", "Refined cavities"],
                    ["rawCavity", "Raw cavities"],
                    ["centers", "Centers"],
                    ["cells", "Cells"],
                    ["seams", "Seams"],
                    ["text", "Text polygons"],
                    ["warp", "Warped front"],
                  ] as const
                ).map(([key, label]) => (
                  <label key={key} className="inline-flex cursor-pointer items-center gap-1.5">
                    <input
                      type="checkbox"
                      checked={layers[key]}
                      onChange={(e) =>
                        setLayers((prev) => ({ ...prev, [key]: e.target.checked }))
                      }
                      className={cn("accent-[#F5F6F7]", FOCUS_RING)}
                    />
                    <span>{label}</span>
                  </label>
                ))}
                <label className="inline-flex items-center gap-2 text-[#9BA1AE]">
                  <span>Warp opacity</span>
                  <input
                    type="range"
                    min={0}
                    max={100}
                    value={warpOpacity}
                    onChange={(e) => setWarpOpacity(Number(e.target.value))}
                    className={cn("w-20 accent-[#F5F6F7]", FOCUS_RING)}
                  />
                  <span className="font-mono-tech tabular-nums text-[#D1D5DB]">{warpOpacity}%</span>
                </label>
              </div>

              {/* D4 orientation selector + seam adjustment */}
              <div className="flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.06] pt-3">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="mr-1 text-[11px] text-[#9BA1AE]">D4 (front → foil):</span>
                  {D4_TRANSFORMS.map((tf) => {
                    const score = scoreMap.get(tf);
                    const isActive = selectedTransform === tf;
                    const isTop = recTransform === tf;
                    return (
                      <button
                        key={tf}
                        type="button"
                        aria-pressed={isActive}
                        onClick={() => onUpdateTransform(tf)}
                        className={cn(
                          "rounded-md border px-2 py-1 font-mono-tech text-[11px] tabular-nums transition-[background-color,color,border-color,opacity,transform] duration-150 active:scale-[0.98]",
                          FOCUS_RING,
                          isActive
                            ? "border-white/30 bg-white/[0.12] font-medium text-[#F5F6F7]"
                            : isTop
                              ? "border-[#34D399]/35 bg-[#34D399]/[0.08] text-[#34D399]"
                              : "border-white/[0.08] bg-[#14151B] text-[#9BA1AE] hover:text-[#F5F6F7]",
                        )}
                      >
                        {tf}
                        {score !== undefined ? ` ${Math.round(score * 100)}%` : ""}
                      </button>
                    );
                  })}
                </div>

                <button
                  type="button"
                  onClick={() => onReproject(true)}
                  disabled={busy.projecting}
                  className={cn(SECONDARY_BTN, "px-3 py-1.5 text-xs font-medium")}
                >
                  Adjust seams away from cavities
                </button>
              </div>

              {recTransform && (
                <div
                  className={cn(
                    "rounded-lg border px-3 py-2 text-xs",
                    ranking?.ambiguous
                      ? "border-[#F5A524]/30 bg-[#F5A524]/[0.08] text-[#F5A524]"
                      : "border-white/[0.06] bg-[#14151B] text-[#D1D5DB]",
                  )}
                >
                  Auto-ranked top D4:{" "}
                  <span className="font-mono-tech font-medium text-[#F5F6F7]">{recTransform}</span> (
                  {Math.round((scoreMap.get(recTransform) ?? 0) * 100)}%, gap{" "}
                  <span className="font-mono-tech tabular-nums">
                    {Number(ranking?.score_gap_top2 ?? 0).toFixed(3)}
                  </span>
                  ){ranking?.symmetry_explanation ? ` · ${ranking.symmetry_explanation}` : ""}
                  {ranking?.ambiguous
                    ? " · Ambiguous: confirm orientation physically before formal audit."
                    : ""}
                </div>
              )}

              {/* Geometry debug footer */}
              <div className="flex flex-wrap gap-x-4 gap-y-1 border-t border-white/[0.06] pt-3 font-mono-tech text-[11px] tabular-nums text-[#9BA1AE]">
                <span>source: {(session.foil_quad?.boundary_source ?? "—").replace(/_/g, " ")}</span>
                <span>
                  pockets: {pockets.length || session.snapshot?.geometry?.cells?.length || 0}
                </span>
                <span>
                  rect:{" "}
                  {session.rectified_size_px && session.rectified_size_px.length === 2
                    ? `${session.rectified_size_px.join("×")} px`
                    : "—"}
                </span>
                <span>partition: {partitionMode.replace(/_/g, " ")}</span>
                {regValid && (
                  <span className={regValid.valid ? "text-[#34D399]" : "text-[#FF6369]"}>
                    reg: {regValid.valid ? "valid" : "invalid"} (rt{" "}
                    {Number.isFinite(regValid.round_trip_max_error_px)
                      ? regValid.round_trip_max_error_px.toFixed(3)
                      : "—"}{" "}
                    px)
                  </span>
                )}
                {topoValid && (
                  <span className={topoValid.valid ? "text-[#34D399]" : "text-[#FF6369]"}>
                    topo: {topoValid.valid ? "valid" : "invalid"} · cavity violations:{" "}
                    {topoValid.cavity_cut_violations?.length ?? 0}
                  </span>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Out-of-quad warnings */}
        {mediaUploadError && (
          <p
            role="alert"
            className="rounded-xl border border-[#FF6369]/30 bg-[#FF6369]/[0.08] px-3 py-2 text-xs text-[#FF6369]"
          >
            {mediaUploadError}
          </p>
        )}

        {ooq.length > 0 && (
          <div
            role="alert"
            className="rounded-xl border border-[#FF6369]/30 bg-[#FF6369]/[0.08] p-3.5 text-xs text-[#FF6369]"
          >
            <div className="font-medium">
              {ooq.length === 1
                ? "1 text instance extends outside the foil quad boundary:"
                : `${ooq.length} text instances extend outside the foil quad boundary:`}
            </div>
            <ul className="mt-1.5 space-y-1 text-[#D1D5DB]">
              {ooq.map((item) => (
                <li key={item.instance_id} className="flex items-start gap-2">
                  <span className="mt-0.5 shrink-0 text-[#FF6369]" aria-hidden="true">•</span>
                  <span className="min-w-0 flex-1 break-words">
                    <span className="font-mono-tech">{item.instance_id}</span> ({item.type}). Drag
                    foil corners outward or edit polygon before formal audit.
                  </span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </section>

      {/* Ruler & scale calibration section */}
      <section className="space-y-4 rounded-2xl border border-white/[0.08] bg-[#0F1014] p-5">
        {/* Summary card header */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3">
            <h2 className="text-sm font-medium text-[#F5F6F7]">
              Measured strip size:{" "}
              <span className="font-mono-tech tabular-nums">
                {rulerWidthMm != null && rulerHeightMm != null
                  ? `${Number(rulerWidthMm).toFixed(1)} × ${Number(rulerHeightMm).toFixed(1)} mm`
                  : "Not calibrated yet"}
              </span>
            </h2>
            <StatusBadge tone={rulerOk ? "emerald" : "muted"}>
              {rulerSummary
                ? `${
                    rulerSummary.status === "calibrated_single_axis"
                      ? "Auto ruler"
                      : rulerSummary.status === "calibrated_two_point"
                        ? "Two-point scale"
                        : rulerSummary.status === "calibrated_known_dimension"
                          ? "Entered dimensions"
                          : rulerSummary.status.replace(/_/g, " ")
                  } (${Math.round((rulerSummary.confidence ?? 0) * 100)}%)`
                : "Not calibrated"}
            </StatusBadge>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <input
              ref={addRulerInputRef}
              type="file"
              accept="image/jpeg,image/png"
              className="hidden"
              onChange={(e) => {
                handleMediaFileSelect("ruler", e.target.files?.[0]);
                e.target.value = "";
              }}
            />
            <button
              type="button"
              onClick={() => addRulerInputRef.current?.click()}
              disabled={busy.uploadingMedia}
              className={cn(SECONDARY_BTN, "px-2.5 py-1.5 font-medium")}
            >
              {hasRuler ? "Replace ruler photo" : "Add ruler photo"}
            </button>
            {hasRuler && (
              <button
                type="button"
                onClick={onAnalyzeRuler}
                disabled={busy.analyzingRuler}
                className={cn(
                  SECONDARY_BTN,
                  "inline-flex min-w-[162px] items-center justify-center gap-1.5 border-white/[0.16] px-3 py-1.5 font-medium text-[#F5F6F7]",
                )}
              >
                {busy.analyzingRuler && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                <span>Analyze ruler photo</span>
              </button>
            )}
          </div>
        </div>

        {/* Ruler warnings */}
        {((rulerSummary?.warnings?.length ?? 0) > 0 ||
          (rulerSummary?.retake_guidance?.length ?? 0) > 0) && (
          <div
            role="status"
            aria-live="polite"
            className="rounded-xl border border-[#F5A524]/30 bg-[#F5A524]/[0.08] px-3 py-2 text-xs text-[#F5A524]"
          >
            {[
              ...(rulerSummary?.warnings ?? []),
              ...(rulerSummary?.retake_guidance ?? []).map((g) => `Retake: ${g}`),
            ].join(" · ")}
          </div>
        )}

        {/* Single ruler overlay image + 1-line legend */}
        {hasRuler && (
          <div className="space-y-2">
            <div className="flex h-[280px] items-center justify-center overflow-hidden rounded-xl border border-white/[0.06] bg-[#090A0D]">
              {rulerSummary ? (
                <img
                  src={photoRulerOverlayUrl(session.session_id, `${mediaVersion}-${overlayBust}`)}
                  alt="Detected ruler calibration overlay"
                  width={640}
                  height={280}
                  className="h-full w-full object-contain"
                />
              ) : (
                <span className="text-xs text-[#9BA1AE]">
                  Click Analyze ruler photo to generate tick overlay.
                </span>
              )}
            </div>
            <p className="text-[11px] text-[#9BA1AE]">
              Cyan = strip outline · Green = ruler marks · Pink = measured width
            </p>
          </div>
        )}

        {/* Collapsible technical calibration metrics */}
        {rulerSummary && (
          <div className="rounded-xl border border-white/[0.06] bg-[#090A0D]">
            <button
              type="button"
              aria-expanded={showTechCalib}
              onClick={() => setShowTechCalib((v) => !v)}
              className={cn(
                "flex w-full items-center justify-between gap-2 rounded-xl px-3.5 py-2 text-xs font-medium text-[#9BA1AE] transition-[background-color,color] duration-150 hover:bg-white/[0.03] hover:text-[#F5F6F7]",
                FOCUS_RING,
              )}
            >
              <span className="flex items-center gap-1.5">
                {showTechCalib ? (
                  <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
                ) : (
                  <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                )}
                <span>Technical calibration metrics</span>
              </span>
              <span className="font-mono-tech text-[11px] tabular-nums">
                {rulerSummary.pixels_per_mm
                  ? `${Number(rulerSummary.pixels_per_mm).toFixed(2)} px/mm`
                  : "—"}
              </span>
            </button>

            {showTechCalib && (
              <div className="grid grid-cols-2 divide-y divide-white/[0.06] border-t border-white/[0.06] sm:grid-cols-5 sm:divide-x sm:divide-y-0">
                {[
                  [
                    "Scale",
                    rulerSummary.pixels_per_mm
                      ? `${Number(rulerSummary.pixels_per_mm).toFixed(2)} px/mm`
                      : "—",
                    rulerSummary.pixels_per_mm_uncertainty != null
                      ? `±${Number(rulerSummary.pixels_per_mm_uncertainty).toFixed(2)}`
                      : "—",
                  ],
                  [
                    "Width (foil)",
                    rulerWidthMm != null ? `${Number(rulerWidthMm).toFixed(1)} mm` : "—",
                    rulerSummary.axes_swapped_for_foil ? "rotated to foil" : "aligned",
                  ],
                  [
                    "Height (foil)",
                    rulerHeightMm != null ? `${Number(rulerHeightMm).toFixed(1)} mm` : "—",
                    rulerSummary.ruler_orientation ?? "—",
                  ],
                  [
                    "RMSE",
                    rulerSummary.tick_residual_rmse_px != null
                      ? `${Number(rulerSummary.tick_residual_rmse_px).toFixed(2)} px`
                      : "manual",
                    rulerSummary.tick_count != null ? `${rulerSummary.tick_count} ticks` : "—",
                  ],
                  [
                    "Perspective",
                    rulerSummary.perspective_slope_pct_per_100mm != null
                      ? `${Number(rulerSummary.perspective_slope_pct_per_100mm).toFixed(1)}%/100mm`
                      : "—",
                    rulerSummary.measurement_summary ?? "—",
                  ],
                ].map(([label, val, sub]) => (
                  <div key={label} className="px-3.5 py-3">
                    <div className="text-[11px] text-[#9BA1AE]">{label}</div>
                    <div className="mt-0.5 font-mono-tech text-sm font-medium tabular-nums text-[#F5F6F7]">
                      {val}
                    </div>
                    <div className="truncate text-[10px] tabular-nums text-[#9BA1AE]" title={sub}>
                      {sub}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Single collapsible manual calibration accordion (auto-open ONLY when !rulerOk) */}
        <div className="rounded-xl border border-white/[0.06] bg-[#090A0D]">
          <button
            type="button"
            aria-expanded={showManualCalib}
            onClick={() => setShowManualCalib((v) => !v)}
            className={cn(
              "flex w-full items-center justify-between gap-2 rounded-xl px-3.5 py-2.5 text-xs font-medium text-[#D1D5DB] transition-[background-color,color] duration-150 hover:bg-white/[0.03] hover:text-[#F5F6F7]",
              FOCUS_RING,
            )}
          >
            <span className="flex items-center gap-2">
              {showManualCalib ? (
                <ChevronUp className="h-3.5 w-3.5 text-[#9BA1AE]" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-3.5 w-3.5 text-[#9BA1AE]" aria-hidden="true" />
              )}
              <span>Wrong size? Calibrate manually</span>
            </span>
            {!rulerOk && <StatusBadge tone="amber">Needs size</StatusBadge>}
          </button>

          {showManualCalib && (
            <div className="space-y-4 border-t border-white/[0.06] p-4">
              {/* Known dimension W x H mm fallback form */}
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  const w = Number(manualWidthMm);
                  const h = Number(manualHeightMm);
                  onApplyKnownDimensions(
                    Number.isFinite(w) && w > 0 ? w : null,
                    Number.isFinite(h) && h > 0 ? h : null,
                  );
                }}
                className="space-y-2 text-xs"
              >
                <div className="text-[11px] font-medium text-[#D1D5DB]">
                  Enter known strip dimensions (mm), works without a ruler photo
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <label className="inline-flex items-center gap-1.5 text-[#9BA1AE]">
                    <span>Width</span>
                    <input
                      type="number"
                      name="manual_width_mm"
                      autoComplete="off"
                      step="0.1"
                      min="1"
                      value={manualWidthMm}
                      onChange={(e) => setManualWidthMm(e.target.value)}
                      placeholder="e.g. 100"
                      className={cn(INPUT_CLS, "w-24 px-2 py-1 font-mono-tech tabular-nums")}
                    />
                  </label>
                  <span className="text-[#8F939D]" aria-hidden="true">×</span>
                  <label className="inline-flex items-center gap-1.5 text-[#9BA1AE]">
                    <span>Height</span>
                    <input
                      type="number"
                      name="manual_height_mm"
                      autoComplete="off"
                      step="0.1"
                      min="1"
                      value={manualHeightMm}
                      onChange={(e) => setManualHeightMm(e.target.value)}
                      placeholder="e.g. 40"
                      className={cn(INPUT_CLS, "w-24 px-2 py-1 font-mono-tech tabular-nums")}
                    />
                  </label>
                  <button
                    type="submit"
                    disabled={busy.analyzingRuler}
                    className={cn(
                      SECONDARY_BTN,
                      "border-white/[0.16] px-3 py-1 font-medium text-[#F5F6F7]",
                    )}
                  >
                    Apply W × H
                  </button>
                </div>
              </form>

              {/* 2-point click calibration canvas */}
              {hasRuler && (
                <div className="space-y-2 border-t border-white/[0.06] pt-4">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="font-medium text-[#D1D5DB]">2-point fallback calibration</span>
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        aria-pressed={twoPointMode}
                        onClick={() => setTwoPointMode((v) => !v)}
                        className={cn(
                          "rounded-md border px-2 py-0.5 text-[11px] font-medium transition-[background-color,color,border-color,opacity,transform] duration-150 active:scale-[0.98]",
                          FOCUS_RING,
                          twoPointMode
                            ? "border-white/25 bg-white/[0.10] text-[#F5F6F7]"
                            : "border-white/[0.08] bg-[#14151B] text-[#9BA1AE] hover:text-[#F5F6F7]",
                        )}
                      >
                        {twoPointMode ? "Clicking enabled" : "Enable click mode"}
                      </button>
                      <input
                        type="number"
                        name="known_span_mm"
                        autoComplete="off"
                        min="1"
                        max="300"
                        step="0.5"
                        aria-label="Known span in millimeters"
                        value={knownSpanMm}
                        onChange={(e) => setKnownSpanMm(Number(e.target.value))}
                        className={cn(INPUT_CLS, "w-16 px-1.5 py-0.5 font-mono-tech text-[11px] tabular-nums")}
                      />
                      <span className="text-[11px] text-[#9BA1AE]">mm</span>
                      <button
                        type="button"
                        disabled={twoPoints.length !== 2 || busy.analyzingRuler}
                        onClick={() => onApplyTwoPoint(twoPoints[0], twoPoints[1], knownSpanMm)}
                        className={cn(
                          SECONDARY_BTN,
                          "border-white/[0.16] px-2 py-0.5 text-[11px] font-medium text-[#F5F6F7]",
                        )}
                      >
                        Apply
                      </button>
                      <button
                        type="button"
                        onClick={() => setTwoPoints([])}
                        className={cn(
                          "rounded px-1.5 py-0.5 text-[11px] text-[#9BA1AE] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:text-[#F5F6F7] active:scale-[0.98]",
                          FOCUS_RING,
                        )}
                      >
                        Clear
                      </button>
                    </div>
                  </div>
                  <div className="overflow-hidden rounded-xl border border-white/[0.06] bg-[#070709]">
                    <canvas
                      ref={rulerCanvasRef}
                      role="img"
                      aria-label="Ruler photo for two-point physical scale calibration"
                      onPointerDown={handleRulerPointerDown}
                      className={cn(
                        "h-[280px] w-full touch-none",
                        twoPointMode ? "cursor-crosshair" : "cursor-default",
                      )}
                    />
                  </div>
                  <div className="font-mono-tech text-[11px] tabular-nums text-[#9BA1AE]">
                    {twoPoints.length === 2
                      ? `P1=(${twoPoints[0][0]}, ${twoPoints[0][1]}) · P2=(${twoPoints[1][0]}, ${twoPoints[1][1]}) · span=${spanPx.toFixed(1)} px`
                      : `Points selected: ${twoPoints.length} / 2`}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
