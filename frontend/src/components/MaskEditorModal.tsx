import { Brush, Check, Eraser, Trash2, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";

interface MaskEditorModalProps {
  imageUrl: string;
  onCancel: () => void;
  onApplyMask: (maskFile: File) => void;
}

export function MaskEditorModal({
  imageUrl,
  onCancel,
  onApplyMask,
}: MaskEditorModalProps) {
  const imgRef = useRef<HTMLImageElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const isDrawingRef = useRef(false);
  const lastPtRef = useRef<{ x: number; y: number } | null>(null);

  const [tool, setTool] = useState<"brush" | "eraser">("brush");
  const [brushSize, setBrushSize] = useState(56);
  const [imgSize, setImgSize] = useState<{ w: number; h: number } | null>(null);
  const [hasStrokes, setHasStrokes] = useState(false);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onCancel();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onCancel]);

  const handleImageLoad = () => {
    const img = imgRef.current;
    const canvas = canvasRef.current;
    if (!img || !canvas) return;
    const w = img.naturalWidth || 1024;
    const h = img.naturalHeight || 1024;
    canvas.width = w;
    canvas.height = h;
    setImgSize({ w, h });
  };

  const getCanvasPoint = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    return {
      x: ((e.clientX - rect.left) / rect.width) * canvas.width,
      y: ((e.clientY - rect.top) / rect.height) * canvas.height,
    };
  };

  const drawSegment = (from: { x: number; y: number }, to: { x: number; y: number }) => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;

    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    // Scale brush relative to image width so slider feels natural on 768px and 1600px images alike
    const scaledRadius = Math.max(8, (brushSize / 1024) * Math.max(canvas.width, canvas.height));
    ctx.lineWidth = scaledRadius;

    if (tool === "eraser") {
      ctx.globalCompositeOperation = "destination-out";
      ctx.strokeStyle = "rgba(0,0,0,1)";
    } else {
      ctx.globalCompositeOperation = "source-over";
      ctx.strokeStyle = "rgba(244, 63, 94, 0.9)";
    }

    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
    ctx.restore();
    if (tool === "brush") setHasStrokes(true);
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    const pt = getCanvasPoint(e);
    if (!pt) return;
    isDrawingRef.current = true;
    lastPtRef.current = pt;
    drawSegment(pt, { x: pt.x + 0.1, y: pt.y + 0.1 });
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!isDrawingRef.current) return;
    const pt = getCanvasPoint(e);
    if (!pt || !lastPtRef.current) return;
    drawSegment(lastPtRef.current, pt);
    lastPtRef.current = pt;
  };

  const handlePointerUp = () => {
    isDrawingRef.current = false;
    lastPtRef.current = null;
  };

  const handleClear = () => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    setHasStrokes(false);
  };

  const handleApply = () => {
    const srcCanvas = canvasRef.current;
    if (!srcCanvas || !imgSize) return;
    const srcCtx = srcCanvas.getContext("2d");
    if (!srcCtx) return;

    // Export binary white (#FFFFFF) on black (#000000) mask matching original image dimensions
    const srcData = srcCtx.getImageData(0, 0, srcCanvas.width, srcCanvas.height);
    const outCanvas = document.createElement("canvas");
    outCanvas.width = srcCanvas.width;
    outCanvas.height = srcCanvas.height;
    const outCtx = outCanvas.getContext("2d");
    if (!outCtx) return;

    const outImg = outCtx.createImageData(outCanvas.width, outCanvas.height);
    let paintedPixels = 0;
    for (let i = 0; i < srcData.data.length; i += 4) {
      const alpha = srcData.data[i + 3];
      const v = alpha > 16 ? 255 : 0;
      if (v === 255) paintedPixels++;
      outImg.data[i] = v;
      outImg.data[i + 1] = v;
      outImg.data[i + 2] = v;
      outImg.data[i + 3] = 255;
    }
    if (paintedPixels === 0) return;

    outCtx.putImageData(outImg, 0, 0);
    outCanvas.toBlob((blob) => {
      if (!blob) return;
      const maskFile = new File([blob], "kronos_mask.png", { type: "image/png" });
      onApplyMask(maskFile);
    }, "image/png");
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 p-4 backdrop-blur-sm">
      <div className="flex max-h-[92vh] w-full max-w-4xl flex-col overflow-hidden rounded-2xl border border-slate-700/80 bg-[#0d1017] shadow-2xl">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-slate-800 px-4 py-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">
              Máscara de edición local (Inpainting quirúrgico)
            </h2>
            <p className="text-[11px] text-slate-400">
              Pinta únicamente la zona a cambiar (pies, manos, ropa u objeto). Todo lo demás
              (rostro, cuerpo y fondo) queda 100% intacto.
            </p>
          </div>
          <button
            type="button"
            onClick={onCancel}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
            aria-label="Cerrar editor de máscara"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 bg-[#090b10] px-4 py-2 text-xs">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setTool("brush")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 font-medium transition ${
                tool === "brush"
                  ? "bg-rose-500/20 text-rose-200 ring-1 ring-rose-500/50"
                  : "bg-slate-800/70 text-slate-400 hover:text-slate-200"
              }`}
            >
              <Brush className="h-3.5 w-3.5" />
              Pincel
            </button>
            <button
              type="button"
              onClick={() => setTool("eraser")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 font-medium transition ${
                tool === "eraser"
                  ? "bg-sky-500/20 text-sky-200 ring-1 ring-sky-500/50"
                  : "bg-slate-800/70 text-slate-400 hover:text-slate-200"
              }`}
            >
              <Eraser className="h-3.5 w-3.5" />
              Borrador
            </button>

            <div className="ml-3 flex items-center gap-2 text-[11px] text-slate-400">
              <span>Tamaño:</span>
              <input
                type="range"
                min={14}
                max={160}
                value={brushSize}
                onChange={(e) => setBrushSize(Number(e.target.value))}
                className="w-28 accent-rose-500"
              />
              <span className="w-8 font-mono text-slate-300">{brushSize}</span>
            </div>
          </div>

          <button
            type="button"
            onClick={handleClear}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700/80 bg-slate-800/60 px-2.5 py-1 text-[11px] text-slate-300 hover:bg-slate-800"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Limpiar
          </button>
        </div>

        {/* Canvas Workspace */}
        <div className="flex flex-1 items-center justify-center overflow-auto bg-[#07090e] p-4">
          <div className="relative inline-block select-none">
            <img
              ref={imgRef}
              src={imageUrl}
              alt="Imagen base para máscara"
              onLoad={handleImageLoad}
              draggable={false}
              className="block max-h-[62vh] max-w-full rounded-lg border border-slate-800 object-contain"
            />
            <canvas
              ref={canvasRef}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
              onPointerLeave={handlePointerUp}
              className="absolute inset-0 h-full w-full cursor-crosshair touch-none rounded-lg opacity-65"
            />
          </div>
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between border-t border-slate-800 px-4 py-3 text-xs">
          <span className="text-[11px] text-slate-400">
            {imgSize ? `Resolución exacta: ${imgSize.w}×${imgSize.h} px` : "Cargando imagen..."}
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onCancel}
              className="rounded-lg border border-slate-700 px-3 py-1.5 text-slate-300 hover:bg-slate-800"
            >
              Cancelar
            </button>
            <button
              type="button"
              disabled={!hasStrokes}
              onClick={handleApply}
              className="inline-flex items-center gap-1.5 rounded-lg bg-rose-500 px-3.5 py-1.5 font-semibold text-white transition hover:bg-rose-400 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <Check className="h-3.5 w-3.5" />
              Aplicar máscara
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
