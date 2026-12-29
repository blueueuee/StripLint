import { useEffect, useId, useRef, useState } from "react";
import { ImagePlus, Layers, Loader2, Plus, Ruler, UploadCloud, X } from "lucide-react";
import { cn } from "@/lib/utils";
import type { DemoItem } from "@/lib/photoApi";

interface PhotoUploadStageProps {
  syntheticDemos: DemoItem[];
  localDemos: DemoItem[];
  geminiConfigured: boolean;
  cloudExtractionEnabled?: boolean;
  geminiReady?: boolean;
  uploadPhase: "uploading" | "extracting" | "analyzing" | null;
  busy: {
    creatingSession: boolean;
    loadingDemos: boolean;
  };
  onUploadAndStart: (opts: {
    foil: File;
    front?: File | null;
    ruler?: File | null;
    label?: string;
    runGeminiOcr: boolean;
    sourceAuthorized: boolean;
  }) => void;
  onLoadDemo: (demoId: string) => void;
  onSwitchToBenchmarks: () => void;
}

const ACCEPTED_MIME = new Set(["image/jpeg", "image/png"]);
const MAX_FILE_BYTES = 10 * 1024 * 1024;
const MAX_TOTAL_BYTES = 32 * 1024 * 1024;

function isAcceptedImage(file: File): boolean {
  if (file.type && ACCEPTED_MIME.has(file.type)) return true;
  if (file.type && !ACCEPTED_MIME.has(file.type)) return false;
  const lower = file.name.toLowerCase();
  return lower.endsWith(".jpg") || lower.endsWith(".jpeg") || lower.endsWith(".png");
}

function validateFileEntry(file: File, label: string): string | null {
  if (!isAcceptedImage(file)) {
    return `${label}: please choose a JPEG or PNG image.`;
  }
  if (file.size > MAX_FILE_BYTES) {
    return `${label}: ${file.name} is ${formatFileSize(file.size)}. Maximum per file is 10 MiB.`;
  }
  return null;
}

function validateTotalSize(files: Array<File | null | undefined>): string | null {
  const total = files.reduce((sum, f) => sum + (f ? f.size : 0), 0);
  if (total > MAX_TOTAL_BYTES) {
    return `Combined upload size is ${formatFileSize(total)}. Maximum total upload is 32 MiB.`;
  }
  return null;
}

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function useObjectUrl(file: File | null): string | null {
  const [url, setUrl] = useState<string | null>(null);
  useEffect(() => {
    if (!file) {
      setUrl(null);
      return;
    }
    const next = URL.createObjectURL(file);
    setUrl(next);
    return () => URL.revokeObjectURL(next);
  }, [file]);
  return url;
}

interface CompactSlotProps {
  id: string;
  title: string;
  hint: string;
  file: File | null;
  alt: string;
  icon: React.ReactNode;
  disabled: boolean;
  onSelect: (file: File) => void;
  onRemove: () => void;
  onError: (msg: string | null) => void;
}

function OptionalPhotoSlot({
  id,
  title,
  hint,
  file,
  alt,
  icon,
  disabled,
  onSelect,
  onRemove,
  onError,
}: CompactSlotProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const previewUrl = useObjectUrl(file);

  const handleFile = (candidate: File | undefined | null) => {
    if (!candidate) return;
    const err = validateFileEntry(candidate, title);
    if (err) {
      onError(err);
      return;
    }
    onError(null);
    onSelect(candidate);
  };

  return (
    <div
      onDragOver={(e) => {
        if (disabled) return;
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragOver(false);
        if (disabled) return;
        handleFile(e.dataTransfer.files?.[0]);
      }}
      className={cn(
        "flex items-center gap-3 rounded-xl border px-3.5 py-3 transition-[border-color,background-color] duration-150",
        dragOver
          ? "border-white/40 bg-white/[0.06]"
          : "border-white/[0.08] bg-[#090A0D] hover:border-white/[0.16] hover:bg-[#14151B]/60",
      )}
    >
      <input
        id={id}
        ref={inputRef}
        type="file"
        accept="image/jpeg,image/png"
        tabIndex={-1}
        className="sr-only"
        disabled={disabled}
        onChange={(e) => {
          handleFile(e.target.files?.[0]);
          e.target.value = "";
        }}
      />

      {previewUrl && file ? (
        <>
          <img
            src={previewUrl}
            alt={alt}
            width={44}
            height={44}
            className="h-11 w-11 aspect-square shrink-0 rounded-lg border border-white/[0.08] bg-[#070709] object-cover"
          />
          <div className="min-w-0 flex-1">
            <div className="truncate text-xs font-medium text-[#F5F6F7]">{title}</div>
            <div
              title={file.name}
              className="truncate font-mono-tech text-[11px] tabular-nums text-[#8F939D]"
            >
              {file.name} · {formatFileSize(file.size)}
            </div>
          </div>
          <button
            type="button"
            onClick={onRemove}
            disabled={disabled}
            aria-label={`Remove ${title.toLowerCase()} photo`}
            className="rounded-lg p-1.5 text-[#8F939D] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:bg-[#1C1E26] hover:text-[#F5F6F7] active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709] disabled:opacity-40"
          >
            <X className="h-3.5 w-3.5" strokeWidth={1.75} />
          </button>
        </>
      ) : (
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          disabled={disabled}
          className="flex w-full items-center gap-3 rounded-lg text-left transition-[background-color,color,border-color,opacity,transform] duration-150 active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709] disabled:opacity-45"
        >
          <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-white/[0.08] bg-[#14151B] text-[#C8CCD4]">
            {icon}
          </span>
          <span className="min-w-0 flex-1">
            <span className="block text-xs font-medium text-[#F5F6F7]">{title}</span>
            <span className="block text-[11px] text-[#8F939D]">{hint}</span>
          </span>
          <ImagePlus className="h-4 w-4 shrink-0 text-[#8F939D]" strokeWidth={1.6} />
        </button>
      )}
    </div>
  );
}

export function PhotoUploadStage({
  syntheticDemos,
  localDemos,
  geminiConfigured,
  cloudExtractionEnabled,
  geminiReady,
  uploadPhase,
  busy,
  onUploadAndStart,
  onLoadDemo,
  onSwitchToBenchmarks,
}: PhotoUploadStageProps) {
  const [foilFile, setFoilFile] = useState<File | null>(null);
  const [frontFile, setFrontFile] = useState<File | null>(null);
  const [rulerFile, setRulerFile] = useState<File | null>(null);
  const [label, setLabel] = useState("");
  const [runGeminiOcr, setRunGeminiOcr] = useState(false);
  const [userDisabledOcr, setUserDisabledOcr] = useState(false);
  const [showOptional, setShowOptional] = useState(false);
  const [foilDragOver, setFoilDragOver] = useState(false);
  const [fileError, setFileError] = useState<string | null>(null);

  const foilInputRef = useRef<HTMLInputElement | null>(null);
  const foilPreviewUrl = useObjectUrl(foilFile);

  const foilInputId = useId();
  const frontInputId = useId();
  const rulerInputId = useId();
  const labelInputId = useId();
  const skipOcrToggleId = useId();

  const effectiveCloudEnabled = cloudExtractionEnabled ?? geminiConfigured;
  const effectiveGeminiReady =
    geminiReady ?? Boolean(geminiConfigured && effectiveCloudEnabled);

  useEffect(() => {
    if (frontFile || rulerFile) {
      setShowOptional(true);
    }
  }, [frontFile, rulerFile]);

  useEffect(() => {
    if (effectiveGeminiReady && !userDisabledOcr) {
      setRunGeminiOcr(true);
    } else if (!effectiveGeminiReady) {
      setRunGeminiOcr(false);
    }
  }, [effectiveGeminiReady, userDisabledOcr]);

  const isBusy = busy.creatingSession || uploadPhase !== null;
  const effectiveRunOcr = Boolean(effectiveGeminiReady && runGeminiOcr);

  const handleFoilCandidate = (candidate: File | undefined | null) => {
    if (!candidate) return;
    const entryErr = validateFileEntry(candidate, "Foil back photo");
    if (entryErr) {
      setFileError(entryErr);
      return;
    }
    const totalErr = validateTotalSize([candidate, frontFile, rulerFile]);
    if (totalErr) {
      setFileError(totalErr);
      return;
    }
    setFileError(null);
    setFoilFile(candidate);
  };

  const handleFrontSelect = (candidate: File) => {
    const totalErr = validateTotalSize([foilFile, candidate, rulerFile]);
    if (totalErr) {
      setFileError(totalErr);
      return;
    }
    setFileError(null);
    setFrontFile(candidate);
  };

  const handleRulerSelect = (candidate: File) => {
    const totalErr = validateTotalSize([foilFile, frontFile, candidate]);
    if (totalErr) {
      setFileError(totalErr);
      return;
    }
    setFileError(null);
    setRulerFile(candidate);
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!foilFile || isBusy) return;
    const checks = [
      validateFileEntry(foilFile, "Foil back photo"),
      frontFile ? validateFileEntry(frontFile, "Front pocket photo") : null,
      rulerFile ? validateFileEntry(rulerFile, "Ruler photo") : null,
      validateTotalSize([foilFile, frontFile, rulerFile]),
    ].filter(Boolean);
    if (checks.length > 0) {
      setFileError(checks[0] as string);
      return;
    }
    setFileError(null);
    onUploadAndStart({
      foil: foilFile,
      front: frontFile,
      ruler: rulerFile,
      label: label.trim() || undefined,
      runGeminiOcr: effectiveRunOcr,
      sourceAuthorized: effectiveRunOcr,
    });
  };

  const synthCg =
    syntheticDemos.find((d) => d.demo_id === "synth_cg") ??
    syntheticDemos.find((d) => d.label.toLowerCase().includes("cg"));
  const synthAb =
    syntheticDemos.find((d) => d.demo_id === "synth_ab") ??
    syntheticDemos.find((d) => d.label.toLowerCase().includes("ab"));

  const ctaLabel =
    uploadPhase === "uploading"
      ? "Detecting strip…"
      : uploadPhase === "extracting"
        ? "Reading labels…"
        : uploadPhase === "analyzing"
          ? "Calculating layout…"
          : effectiveRunOcr
            ? "Analyze strip"
            : "Upload strip";

  return (
    <div className="mx-auto max-w-3xl py-8 sm:py-12">
      <div className="rounded-2xl border border-white/[0.08] bg-[#0F1014] p-6 sm:p-8">
        <div className="space-y-2">
          <h1 className="font-sans text-3xl font-semibold tracking-[-0.03em] text-balance text-[#F5F6F7] sm:text-4xl">
            Audit a blister strip
          </h1>
          <p className="text-sm text-[#989CA6]">
            Upload a clear photo of the printed foil back to check which required fields survive
            when the strip is cut.
          </p>
        </div>

        <form onSubmit={handleSubmit} className="mt-7 space-y-5">
          {/* Primary dropzone */}
          <div className="space-y-2">
            <div
              onDragOver={(e) => {
                if (isBusy) return;
                e.preventDefault();
                setFoilDragOver(true);
              }}
              onDragLeave={() => setFoilDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setFoilDragOver(false);
                if (isBusy) return;
                handleFoilCandidate(e.dataTransfer.files?.[0]);
              }}
              className={cn(
                "rounded-2xl border border-dashed transition-[background-color,color,border-color,opacity,transform] duration-150",
                foilDragOver
                  ? "border-white/50 bg-white/[0.06]"
                  : foilFile
                    ? "border-white/[0.12] bg-[#090A0D]"
                    : "border-white/[0.16] bg-[#090A0D] hover:border-white/[0.3] hover:bg-[#14151B]/50",
              )}
            >
              <input
                id={foilInputId}
                ref={foilInputRef}
                type="file"
                accept="image/jpeg,image/png"
                className="peer sr-only"
                disabled={isBusy}
                onChange={(e) => {
                  handleFoilCandidate(e.target.files?.[0]);
                  e.target.value = "";
                }}
              />

              {foilFile && foilPreviewUrl ? (
                <div className="flex flex-col gap-4 p-4 sm:flex-row sm:items-center">
                  <img
                    src={foilPreviewUrl}
                    alt="Foil back photo preview"
                    width={176}
                    height={112}
                    className="h-32 w-full shrink-0 rounded-xl border border-white/[0.08] bg-[#070709] object-contain sm:h-28 sm:w-44"
                  />
                  <div className="min-w-0 flex-1 space-y-2.5">
                    <div className="space-y-0.5">
                      <div className="text-xs font-medium text-[#34D399]">
                        Foil back photo ready
                      </div>
                      <div
                        title={foilFile.name}
                        className="truncate text-sm font-medium text-[#F5F6F7]"
                      >
                        {foilFile.name}
                      </div>
                      <div className="font-mono-tech text-xs tabular-nums text-[#8F939D]">
                        {formatFileSize(foilFile.size)}
                      </div>
                    </div>
                    <div className="flex flex-wrap items-center gap-3 text-xs">
                      <button
                        type="button"
                        onClick={() => foilInputRef.current?.click()}
                        disabled={isBusy}
                        className="rounded-lg border border-white/[0.1] bg-[#14151B] px-3 py-1 font-medium text-[#E4E6EB] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:bg-[#1C1E26] active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709] disabled:opacity-40"
                      >
                        Replace
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setFoilFile(null);
                          setFileError(null);
                        }}
                        disabled={isBusy}
                        className="rounded-lg px-2 py-1 text-[#8F939D] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:bg-[#14151B] hover:text-[#F5F6F7] active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709] disabled:opacity-40"
                      >
                        Remove
                      </button>
                    </div>
                  </div>
                </div>
              ) : (
                <label
                  htmlFor={foilInputId}
                  className="flex cursor-pointer flex-col items-center justify-center gap-3 rounded-2xl px-6 py-11 text-center peer-focus-visible:outline-none peer-focus-visible:ring-2 peer-focus-visible:ring-white/40 peer-focus-visible:ring-offset-2 peer-focus-visible:ring-offset-[#070709]"
                >
                  <span className="flex h-11 w-11 items-center justify-center rounded-xl border border-white/[0.1] bg-[#14151B] text-[#E4E6EB]">
                    <UploadCloud className="h-5 w-5" strokeWidth={1.75} />
                  </span>
                  <div className="space-y-1">
                    <div className="text-sm font-medium text-[#F5F6F7]">
                      Drop the foil back photo here, or{" "}
                      <span className="underline decoration-white/35 underline-offset-4 hover:decoration-white">
                        browse files
                      </span>
                    </div>
                    <div className="text-xs text-[#8F939D]">
                      Required: JPEG or PNG (max 10 MiB per file, 32 MiB total)
                    </div>
                  </div>
                </label>
              )}
            </div>

            {fileError && (
              <p role="alert" className="text-xs font-medium text-[#FF6369]">
                {fileError}
              </p>
            )}
          </div>

          {/* Expandable optional front/ruler/label inputs */}
          <div className="space-y-3">
            <button
              type="button"
              aria-expanded={showOptional}
              onClick={() => setShowOptional((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg px-1 py-0.5 text-xs font-medium text-[#C8CCD4] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:text-[#F5F6F7] active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709]"
            >
              <Plus
                className={cn(
                  "h-3.5 w-3.5 transition-transform duration-150",
                  showOptional && "rotate-45",
                )}
                strokeWidth={2}
                aria-hidden="true"
              />
              <span>Add front pocket photo, ruler photo, or label (optional)</span>
            </button>

            {showOptional && (
              <div className="space-y-3 pt-1">
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <OptionalPhotoSlot
                    id={frontInputId}
                    title="Front pocket photo"
                    hint="Detects pockets and cut lines"
                    file={frontFile}
                    alt="Front pocket photo preview"
                    icon={<Layers className="h-4 w-4" strokeWidth={1.6} />}
                    disabled={isBusy}
                    onSelect={handleFrontSelect}
                    onRemove={() => {
                      setFrontFile(null);
                      setFileError(null);
                    }}
                    onError={setFileError}
                  />
                  <OptionalPhotoSlot
                    id={rulerInputId}
                    title="Ruler photo"
                    hint="Measures mm scale automatically"
                    file={rulerFile}
                    alt="Ruler reference photo preview"
                    icon={<Ruler className="h-4 w-4" strokeWidth={1.6} />}
                    disabled={isBusy}
                    onSelect={handleRulerSelect}
                    onRemove={() => {
                      setRulerFile(null);
                      setFileError(null);
                    }}
                    onError={setFileError}
                  />
                </div>

                <div>
                  <label htmlFor={labelInputId} className="sr-only">
                    Optional strip label
                  </label>
                  <input
                    id={labelInputId}
                    name="strip_label"
                    autoComplete="off"
                    type="text"
                    value={label}
                    onChange={(e) => setLabel(e.target.value)}
                    disabled={isBusy}
                    placeholder="Optional strip label (for example: Lot A test)"
                    className="h-10 w-full rounded-xl border border-white/[0.08] bg-[#090A0D] px-3.5 text-xs text-[#F5F6F7] placeholder:text-[#8F939D] transition-[background-color,color,border-color,opacity,transform] duration-150 focus:border-white/30 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709] disabled:opacity-45"
                  />
                </div>
              </div>
            )}
          </div>

          {/* Authorization & primary pure-white CTA */}
          <div className="space-y-4 border-t border-white/[0.06] pt-5">
            {effectiveGeminiReady ? (
              <div className="space-y-2.5">
                <div
                  className={cn(
                    "rounded-xl border px-3.5 py-2.5 text-xs leading-relaxed",
                    effectiveRunOcr
                      ? "border-[#34D399]/25 bg-[#34D399]/[0.07] text-[#E4E6EB]"
                      : "border-white/[0.08] bg-[#090A0D] text-[#989CA6]",
                  )}
                >
                  {effectiveRunOcr ? (
                    <span>
                      <span className="font-medium text-[#34D399]">Gemini OCR active.</span> By
                      analyzing, you confirm this photo is synthetic or authorized artwork with no
                      patient PII.
                    </span>
                  ) : (
                    <span>
                      Geometry only mode. Cloud label reading is skipped for this upload.
                    </span>
                  )}
                </div>

                <label
                  htmlFor={skipOcrToggleId}
                  className="inline-flex cursor-pointer items-center gap-2 text-xs text-[#8F939D] transition-colors duration-150 hover:text-[#C8CCD4]"
                >
                  <input
                    id={skipOcrToggleId}
                    type="checkbox"
                    checked={!effectiveRunOcr}
                    onChange={(e) => {
                      const skip = e.target.checked;
                      setUserDisabledOcr(skip);
                      setRunGeminiOcr(!skip);
                    }}
                    disabled={isBusy}
                    className="rounded border-white/[0.18] bg-[#090A0D] accent-[#F5F6F7] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709]"
                  />
                  <span>Geometry only (skip cloud OCR)</span>
                </label>
              </div>
            ) : geminiConfigured && !effectiveCloudEnabled ? (
              <div className="rounded-xl border border-[#F5A524]/25 bg-[#F5A524]/[0.07] px-3.5 py-2.5 text-xs text-[#E4E6EB]">
                Gemini key found, but{" "}
                <code className="rounded border border-white/[0.08] bg-[#090A0D] px-1 py-0.5 font-mono-tech text-[#F5F6F7]">
                  STRIPLINT_ALLOW_CLOUD_EXTRACTION=false
                </code>{" "}
                in{" "}
                <code className="rounded border border-white/[0.08] bg-[#090A0D] px-1 py-0.5 font-mono-tech text-[#C8CCD4]">
                  .env
                </code>
                .
              </div>
            ) : (
              <div className="rounded-xl border border-white/[0.08] bg-[#090A0D] px-3.5 py-2.5 text-xs text-[#989CA6]">
                Add{" "}
                <code className="rounded border border-white/[0.08] bg-[#14151B] px-1 py-0.5 font-mono-tech text-[#C8CCD4]">
                  GEMINI_API_KEY
                </code>{" "}
                (or{" "}
                <code className="rounded border border-white/[0.08] bg-[#14151B] px-1 py-0.5 font-mono-tech text-[#C8CCD4]">
                  GOOGLE_API_KEY
                </code>
                ) to{" "}
                <code className="rounded border border-white/[0.08] bg-[#14151B] px-1 py-0.5 font-mono-tech text-[#C8CCD4]">
                  .env
                </code>{" "}
                for automatic label reading.
              </div>
            )}

            <button
              type="submit"
              disabled={!foilFile || isBusy}
              className="inline-flex h-11 w-full min-w-[180px] items-center justify-center gap-2 rounded-full bg-[#F5F6F7] px-6 text-sm font-medium text-[#070709] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:bg-white active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709] disabled:cursor-not-allowed disabled:opacity-40"
            >
              {isBusy && <Loader2 className="h-4 w-4 animate-spin" strokeWidth={2} />}
              <span>{ctaLabel}</span>
            </button>
          </div>
        </form>

        {/* Demo fixture chips */}
        <div className="mt-6 border-t border-white/[0.06] pt-5">
          <div className="flex flex-wrap items-center gap-2">
            <span className="mr-1 text-xs text-[#8F939D]">Try a sample:</span>

            {synthCg && (
              <button
                type="button"
                onClick={() => onLoadDemo(synthCg.demo_id)}
                disabled={isBusy || busy.loadingDemos}
                className="rounded-xl border border-white/[0.1] bg-[#14151B] px-3 py-1.5 text-xs font-medium text-[#E4E6EB] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:bg-[#1C1E26] active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709] disabled:opacity-45"
              >
                2×5 Baseline (CG)
              </button>
            )}

            {synthAb && (
              <button
                type="button"
                onClick={() => onLoadDemo(synthAb.demo_id)}
                disabled={isBusy || busy.loadingDemos}
                className="rounded-xl border border-white/[0.1] bg-[#14151B] px-3 py-1.5 text-xs font-medium text-[#E4E6EB] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:bg-[#1C1E26] active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709] disabled:opacity-45"
              >
                2×5 Suboptimal (AB)
              </button>
            )}

            {localDemos.map((demo) => (
              <button
                key={demo.demo_id}
                type="button"
                onClick={() => onLoadDemo(demo.demo_id)}
                disabled={isBusy || busy.loadingDemos}
                className="max-w-full truncate rounded-xl border border-white/[0.1] bg-[#14151B] px-3 py-1.5 text-xs font-medium text-[#E4E6EB] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:bg-[#1C1E26] active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709] disabled:opacity-45"
                title={demo.label}
              >
                {demo.label}
                {demo.pii_hold ? " (PII hold)" : ""}
              </button>
            ))}

            <button
              type="button"
              onClick={onSwitchToBenchmarks}
              className="rounded-xl border border-white/[0.08] bg-transparent px-3 py-1.5 text-xs font-medium text-[#C8CCD4] transition-[background-color,color,border-color,opacity,transform] duration-150 hover:bg-[#14151B] hover:text-[#F5F6F7] active:scale-[0.98] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 focus-visible:ring-offset-2 focus-visible:ring-offset-[#070709]"
            >
              Open 2×5 sandbox
            </button>
          </div>
        </div>
      </div>

      <p className="mt-4 text-center text-[11px] text-[#8F939D]">
        Engineering audit decision support only. Not regulatory approval, clinical advice, or pack
        release clearance.
      </p>
    </div>
  );
}
