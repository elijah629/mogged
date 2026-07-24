import type { FaceLandmarkerResult } from "@mediapipe/tasks-vision";
import { drawFaceLandmarks } from "@/lib/landmarker";
import type {
  AnalysisScore,
  Backend,
  CameraState,
  InputMode,
  ModelState,
  ScoreBadgeVariant,
} from "./types";

export function drawResult(
  canvas: HTMLCanvasElement,
  result: FaceLandmarkerResult,
  sourceWidth: number,
  sourceHeight: number,
  fit: "contain" | "cover",
) {
  resizeCanvasToDisplaySize(canvas);
  const context = canvas.getContext("2d");
  if (!context) return;
  context.clearRect(0, 0, canvas.width, canvas.height);

  const scale =
    fit === "contain"
      ? Math.min(canvas.width / sourceWidth, canvas.height / sourceHeight)
      : Math.max(canvas.width / sourceWidth, canvas.height / sourceHeight);
  const renderedWidth = sourceWidth * scale;
  const renderedHeight = sourceHeight * scale;
  const offsetX = (canvas.width - renderedWidth) / 2;
  const offsetY = (canvas.height - renderedHeight) / 2;
  const displayedResult: FaceLandmarkerResult = {
    ...result,
    faceLandmarks: result.faceLandmarks.map((landmarks) =>
      landmarks.map((landmark) => ({
        ...landmark,
        x: (offsetX + landmark.x * renderedWidth) / canvas.width,
        y: (offsetY + landmark.y * renderedHeight) / canvas.height,
      })),
    ),
  };

  const styles = getComputedStyle(document.documentElement);
  const primary = styles.getPropertyValue("--primary").trim();
  const muted = styles.getPropertyValue("--muted-foreground").trim();
  drawFaceLandmarks(context, displayedResult, {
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

export function resizeCanvasToDisplaySize(canvas: HTMLCanvasElement) {
  const bounds = canvas.getBoundingClientRect();
  const width = Math.round(bounds.width);
  const height = Math.round(bounds.height);
  if (canvas.width === width && canvas.height === height) return false;
  canvas.width = width;
  canvas.height = height;
  return true;
}

export function backendName(backend: Backend) {
  switch (backend) {
    case "omoggle":
      return "Omoggle";
    case "mogwars":
      return "Mogwars";
    case "eli":
      return "Eli";
  }
}

export function scoreStatus(
  score: AnalysisScore | null,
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
