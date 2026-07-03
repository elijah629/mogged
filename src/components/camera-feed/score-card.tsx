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

export function ScoreCard({ analysis }: { analysis: FaceAnalysisController }) {
  const {
    backend,
    cameraState,
    error,
    imageUrl,
    inferenceTime,
    mode,
    modelState,
    score,
  } = analysis;
  const status = scoreStatus(
    score,
    error,
    modelState,
    cameraState,
    mode,
    imageUrl,
    inferenceTime,
  );
  const warningText = score?.scoringWarnings.join(" · ");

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
        </div>

        <Separator />

        <div className="flex flex-col gap-4">
          {SUB_SCORE_LABELS.map(([key, label]) => {
            const value = score?.subScores[key] ?? 0;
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
      </CardContent>
      <CardFooter className="justify-between gap-4 border-t text-xs text-muted-foreground">
        <span>{backendName(backend)}</span>
        <span className="font-mono tabular-nums">
          Confidence {Math.round((score?.scoringConfidence ?? 0) * 100)}%
        </span>
      </CardFooter>
    </Card>
  );
}
