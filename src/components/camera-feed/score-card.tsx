import { TriangleAlertIcon } from "lucide-react";

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import {
  Card,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Separator } from "@/components/ui/separator";

import { backendName, scoreStatus } from "./analysis-utils";
import type { FaceAnalysisController } from "./use-face-analysis";

const SUB_SCORE_LABELS = [
  ["symmetry", "Symmetry"],
  ["harmony", "Harmony"],
  ["jaw", "Jawline"],
  ["midface", "Midface"],
  ["eyes", "Canthal Tilt"],
  ["cheekbone", "Cheekbones"],
  ["eyeAspect", "Eye Shape"],
  ["spacing", "Eye Spacing"],
] as const;

const ELI_SCORE_LABELS = [
  ["symmetry3d", "3D Symmetry"],
  ["verticalBalance", "Vertical Balance"],
  ["widthHarmony", "Width Harmony"],
  ["jawStructure", "Jaw Structure"],
  ["profileBalance", "Profile Balance"],
  ["skinClarity", "Visible Skin Clarity"],
  ["skinEvenness", "Skin Evenness"],
  ["skinTexture", "Skin Texture"],
] as const;

export function ScoreCard({ analysis }: { analysis: FaceAnalysisController }) {
  const {
    backend,
    cameraState,
    eliScan,
    error,
    imageUrl,
    inferenceTime,
    mode,
    modelState,
    score,
  } = analysis;
  const status =
    backend === "eli" && !score && !error
      ? {
          label:
            eliScan.phase === "checking"
              ? "Checking device"
              : eliScan.phase === "ready"
                ? "Ready to scan"
                : eliScan.phase === "processing"
                  ? "Reconstructing"
                  : "Scanning",
          variant: "secondary" as const,
        }
      : scoreStatus(
          score,
          error,
          modelState,
          cameraState,
          mode,
          imageUrl,
          inferenceTime,
        );
  const warningText = score?.scoringWarnings.join(" · ");
  const scoreLabels =
    score?.method === "eli" ? ELI_SCORE_LABELS : SUB_SCORE_LABELS;
  const eliScore = score?.method === "eli" ? score : null;

  return (
    <Card aria-live="polite">
      <CardHeader>
        <CardTitle>Score</CardTitle>
        <CardDescription>Overall result from 0 to 10.</CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-6">
        <div className="flex flex-col items-center gap-2 py-2 text-center">
          <div className="font-mono text-6xl font-semibold tabular-nums tracking-tight">
            {score?.overall.toFixed(1) ?? "0.0"}
          </div>
          <Badge variant={status.variant}>{status.label}</Badge>
          {eliScore && (
            <span className="font-mono text-xs text-muted-foreground">
              90% interval {eliScore.interval90[0].toFixed(1)}–
              {eliScore.interval90[1].toFixed(1)}
            </span>
          )}
        </div>

        <Separator />

        <div className="flex flex-col gap-4">
          {eliScore && (
            <div className="grid grid-cols-2 gap-3 text-sm">
              <div className="rounded-lg border p-3">
                <div className="text-muted-foreground">3D Structure</div>
                <div className="mt-1 font-mono text-xl">
                  {eliScore.structureScore.toFixed(1)}
                </div>
              </div>
              <div className="rounded-lg border p-3">
                <div className="text-muted-foreground">Skin Presentation</div>
                <div className="mt-1 font-mono text-xl">
                  {eliScore.skinPresentationScore.toFixed(1)}
                </div>
              </div>
            </div>
          )}
          {scoreLabels.map(([key, label]) => {
            const values = score?.subScores as
              | Record<string, number>
              | undefined;
            const value = values?.[key] ?? 0;
            return (
              <div key={key} className="flex flex-col gap-2">
                <div className="flex items-center justify-between gap-4 text-sm">
                  <span>{label}</span>
                  <span className="font-mono text-muted-foreground tabular-nums">
                    {value.toFixed(1)}
                  </span>
                </div>
                <Progress value={value * 10} aria-label={`${label} score`} />
              </div>
            );
          })}
        </div>

        {warningText && (
          <Alert>
            <TriangleAlertIcon />
            <AlertTitle>Adjust input</AlertTitle>
            <AlertDescription>{warningText}</AlertDescription>
          </Alert>
        )}

        {eliScore && (
          <p className="text-xs text-muted-foreground">
            Browser-only 3DDFA research estimate, not an objective fact or
            medical skin diagnosis. Absolute skin color is not scored.
          </p>
        )}
      </CardContent>
      <CardFooter className="justify-between gap-4 border-t text-xs text-muted-foreground">
        <span>
          {backendName(backend)}
          {eliScore && ` · ${eliScore.modelVersion}`}
        </span>
        <span className="font-mono tabular-nums">
          Confidence {Math.round((score?.scoringConfidence ?? 0) * 100)}%
        </span>
      </CardFooter>
    </Card>
  );
}
