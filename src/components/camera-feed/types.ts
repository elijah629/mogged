import type { AnalysisScore } from "@/lib/scoring/common";

export type InputMode = "camera" | "image";
export type Backend = "omoggle" | "mogwars" | "eli";
export type { AnalysisScore };
export type CameraState = "idle" | "requesting" | "live";
export type ModelState = "idle" | "loading" | "ready";

export type ScoreBadgeVariant =
  | "default"
  | "secondary"
  | "destructive"
  | "outline";
