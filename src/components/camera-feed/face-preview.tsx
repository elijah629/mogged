import Image from "next/image";

import { cn } from "@/lib/utils";

import type { FaceAnalysisController } from "./use-face-analysis";

export function FacePreview({
  analysis,
}: {
  analysis: FaceAnalysisController;
}) {
  const { cameraState, canvasRef, imageUrl, mode, videoRef } = analysis;

  return (
    <div className="relative aspect-square overflow-hidden rounded-xl border bg-muted">
      <video
        ref={videoRef}
        playsInline
        muted
        className={cn(
          "absolute inset-0 size-full object-cover -scale-x-100",
          mode !== "camera" && "hidden",
        )}
      />
      {mode === "image" && imageUrl && (
        <Image
          src={imageUrl}
          alt="Selected face"
          fill
          unoptimized
          sizes="(min-width: 1024px) 700px, 100vw"
          className="object-contain"
        />
      )}
      <canvas
        ref={canvasRef}
        className={cn(
          "pointer-events-none absolute inset-0 size-full object-cover",
          mode === "image" && "object-contain",
          mode === "camera" && "-scale-x-100",
        )}
      />
      {((mode === "camera" && cameraState !== "live") ||
        (mode === "image" && !imageUrl)) && (
        <p className="absolute inset-0 flex items-center justify-center p-6 text-center text-sm text-muted-foreground">
          {mode === "camera"
            ? "Start camera to begin analysis."
            : "Select an image to begin analysis."}
        </p>
      )}
    </div>
  );
}
