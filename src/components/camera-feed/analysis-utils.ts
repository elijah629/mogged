import { drawFaceLandmarks, type FaceLandmarkerResult } from "@/lib/landmarker";
import type { ScorePayload } from "@/lib/scoring/common";

import type {
  Backend,
  CameraState,
  InputMode,
  ModelState,
  ScoreBadgeVariant,
} from "./types";

export function drawResult(
  canvas: HTMLCanvasElement,
  result: FaceLandmarkerResult,
  width: number,
  height: number,
) {
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  if (!context) return;
  context.clearRect(0, 0, width, height);

  const styles = getComputedStyle(document.documentElement);
  const primary = styles.getPropertyValue("--primary").trim();
  const muted = styles.getPropertyValue("--muted-foreground").trim();
  drawFaceLandmarks(context, result, {
    tessellation: { color: muted, lineWidth: 1 },
    rightEye: { color: primary },
    rightEyebrow: { color: primary },
    rightIris: { color: primary },
    leftEye: { color: primary },
    leftEyebrow: { color: primary },
    leftIris: { color: primary },
    faceOval: { color: primary },
    lips: { color: primary },
  });
}

export function backendName(backend: Backend) {
  return backend === "omoggle" ? "Omoggle" : "Mogwars";
}

export function scoreStatus(
  score: ScorePayload | null,
  error: string | null,
  modelState: ModelState,
  cameraState: CameraState,
  mode: InputMode,
  imageUrl: string | null,
  inferenceTime: number | null,
): { label: string; variant: ScoreBadgeVariant } {
  if (error) return { label: "Error", variant: "destructive" };
  if (modelState === "loading")
    return { label: "Loading model", variant: "secondary" };
  if (score?.faceStatus === "perfect")
    return { label: "Ready", variant: "default" };
  if (score?.faceStatus === "warning")
    return { label: "Adjust framing", variant: "secondary" };
  if (score?.faceStatus === "lost")
    return { label: "Face lost", variant: "destructive" };
  if (mode === "image" && imageUrl && inferenceTime !== null)
    return { label: "No face detected", variant: "secondary" };
  if (cameraState === "live" || imageUrl)
    return { label: "Looking for face", variant: "outline" };
  return { label: "Waiting for input", variant: "outline" };
}

export function cameraErrorMessage(reason: unknown) {
  if (reason instanceof DOMException) {
    if (reason.name === "NotAllowedError") return "Camera access was denied.";
    if (reason.name === "NotFoundError") return "No camera was found.";
    if (reason.name === "NotReadableError")
      return "Camera is already in use by another application.";
    if (reason.name === "OverconstrainedError")
      return "Selected camera is no longer available.";
  }
  return errorMessage(reason, "Unable to start camera.");
}

export function errorMessage(reason: unknown, fallback: string) {
  return reason instanceof Error && reason.message ? reason.message : fallback;
}
