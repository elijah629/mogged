import { PlayIcon, SquareIcon, TriangleAlertIcon } from "lucide-react";

import { FacePreview } from "@/components/camera-feed/face-preview";
import { InputControls } from "@/components/camera-feed/input-controls";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Field, FieldLabel } from "@/components/ui/field";
import { Progress } from "@/components/ui/progress";

import { backendName } from "./analysis-utils";
import type { FaceAnalysisController } from "./use-face-analysis";

export function FaceInputCard({
  analysis,
}: {
  analysis: FaceAnalysisController;
}) {
  const {
    activeDelegate,
    backend,
    cameraAvailable,
    cameraState,
    eliScan,
    error,
    handleStopCamera,
    inferenceTime,
    mode,
    modelProgress,
    modelState,
    resetEliScan,
    selectedDelegate,
    startCamera,
  } = analysis;

  return (
    <Card>
      <CardHeader>
        <CardTitle>Face input</CardTitle>
        <CardDescription>
          {backend === "eli"
            ? "Complete a guided seven-pose scan. MediaPipe and 3DDFA run only in this browser."
            : "Use a live camera or select one image to analyze."}
        </CardDescription>
        <CardAction>
          <Badge variant="outline">{backendName(backend)}</Badge>
        </CardAction>
      </CardHeader>

      <CardContent className="flex flex-col gap-6">
        <InputControls analysis={analysis} />

        {modelState === "loading" && (
          <Field>
            <div className="flex items-center justify-between gap-4 text-sm">
              <FieldLabel>Loading face model</FieldLabel>
              <span className="font-mono text-muted-foreground">
                {modelProgress}%
              </span>
            </div>
            <Progress value={modelProgress} aria-label="Model loading" />
          </Field>
        )}

        {backend === "eli" && eliScan.phase !== "unavailable" && (
          <Field>
            <div className="flex items-center justify-between gap-4 text-sm">
              <FieldLabel>Eli guided scan</FieldLabel>
              <span className="font-mono text-muted-foreground">
                {eliScan.progress}%
              </span>
            </div>
            <Progress value={eliScan.progress} aria-label="Eli scan progress" />
            <p className="text-xs text-muted-foreground">{eliScan.guide}</p>
          </Field>
        )}

        <FacePreview analysis={analysis} />

        {error && (
          <Alert variant="destructive">
            <TriangleAlertIcon />
            <AlertTitle>Analysis unavailable</AlertTitle>
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}
      </CardContent>

      <CardFooter className="justify-between gap-4 border-t">
        {backend === "eli" &&
        (eliScan.phase === "complete" || eliScan.phase === "failed") ? (
          <div className="flex gap-2">
            <Button variant="outline" onClick={resetEliScan}>
              Rescan
            </Button>
            <Button variant="outline" onClick={handleStopCamera}>
              <SquareIcon data-icon="inline-start" />
              Stop camera
            </Button>
          </div>
        ) : (
          mode === "camera" &&
          (cameraState === "live" ? (
            <Button variant="outline" onClick={handleStopCamera}>
              <SquareIcon data-icon="inline-start" />
              Stop camera
            </Button>
          ) : (
            <Button
              onClick={() => void startCamera()}
              disabled={
                cameraAvailable === false ||
                cameraState === "requesting" ||
                (backend === "eli" &&
                  (eliScan.phase === "checking" ||
                    eliScan.phase === "unavailable"))
              }
            >
              <PlayIcon data-icon="inline-start" />
              {cameraState === "requesting"
                ? "Requesting access"
                : "Start camera"}
            </Button>
          ))
        )}
        {(selectedDelegate || inferenceTime !== null) && (
          <span className="font-mono text-xs text-muted-foreground">
            {activeDelegate ?? selectedDelegate}
            {inferenceTime !== null && ` · ${inferenceTime.toFixed(1)} ms`}
          </span>
        )}
      </CardFooter>
    </Card>
  );
}
