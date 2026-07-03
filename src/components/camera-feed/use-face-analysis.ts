import {
  type ChangeEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import type { FaceLandmarkerResult } from "@/lib/landmarker";
import type { ScorePayload } from "@/lib/scoring/common";
import { createMogwarsScorer } from "@/lib/scoring/mogwars";
import { createOmoggleScorer } from "@/lib/scoring/omoggle";

import { drawResult, errorMessage } from "./analysis-utils";
import type { Backend, InputMode } from "./types";
import { useCameraDevices } from "./use-camera-devices";
import { useLandmarker } from "./use-landmarker";

const CAMERA_FRAME_INTERVAL_MS = 1000 / 30;

export function useFaceAnalysis() {
  const [mode, setMode] = useState<InputMode>("camera");
  const [backend, setBackend] = useState<Backend>("omoggle");
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [score, setScore] = useState<ScorePayload | null>(null);
  const [inferenceTime, setInferenceTime] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imageUrlRef = useRef<string | null>(null);

  const scorer = useMemo(
    () =>
      backend === "omoggle" ? createOmoggleScorer() : createMogwarsScorer(),
    [backend],
  );
  const clearCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    canvas?.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
  }, []);

  const beforeCameraStart = useCallback(() => {
    clearCanvas();
    setError(null);
    setScore(null);
    setInferenceTime(null);
  }, [clearCanvas]);

  const handleCameraUnavailable = useCallback(() => {
    setMode("image");
  }, []);

  const {
    cameraAvailable,
    cameraId,
    cameraState,
    handleCameraChange,
    selectableCameras,
    startCamera,
    stopCamera,
  } = useCameraDevices({
    videoRef,
    beforeStart: beforeCameraStart,
    onUnavailable: handleCameraUnavailable,
    setError,
  });
  const {
    activeDelegate,
    ensureLandmarker,
    fallBackToCpu,
    modelProgress,
    modelState,
  } = useLandmarker();

  const applyResult = useCallback(
    (
      result: FaceLandmarkerResult,
      width: number,
      height: number,
      elapsed: number,
    ) => {
      if (canvasRef.current)
        drawResult(canvasRef.current, result, width, height);
      const nextScore = scorer.compute(
        result.faceLandmarks[0],
        width,
        height,
        result.faceLandmarks.length,
      );
      setError(null);
      setScore(nextScore);
      setInferenceTime(elapsed);
    },
    [scorer],
  );

  const handleStopCamera = useCallback(() => {
    stopCamera();
    scorer.reset();
    clearCanvas();
    setScore(null);
    setInferenceTime(null);
  }, [clearCanvas, scorer, stopCamera]);

  const handleModeChange = useCallback(
    (value: string) => {
      if (value !== "camera" && value !== "image") return;
      if (value === "camera" && cameraAvailable === false) return;
      stopCamera();
      scorer.reset();
      clearCanvas();
      setScore(null);
      setInferenceTime(null);
      setError(null);
      setMode(value);
    },
    [cameraAvailable, clearCanvas, scorer, stopCamera],
  );

  const handleImage = useCallback(
    async (event: ChangeEvent<HTMLInputElement>) => {
      const file = event.currentTarget.files?.[0];
      event.currentTarget.value = "";
      if (!file) return;
      if (!file.type.startsWith("image/")) {
        setError("Choose an image file.");
        return;
      }

      stopCamera();
      scorer.reset();
      setMode("image");
      setError(null);
      setScore(null);
      setInferenceTime(null);
      if (imageUrlRef.current) URL.revokeObjectURL(imageUrlRef.current);
      const nextUrl = URL.createObjectURL(file);
      imageUrlRef.current = nextUrl;
      setImageUrl(nextUrl);

      try {
        for (let attempt = 0; attempt < 2; attempt++) {
          let bitmap: ImageBitmap | null = await createImageBitmap(file);
          const width = bitmap.width;
          const height = bitmap.height;
          try {
            const landmarker = await ensureLandmarker();
            const { result, inferenceTimeMs } =
              await landmarker.detectImage(bitmap);
            bitmap = null;
            applyResult(result, width, height, inferenceTimeMs);
            break;
          } catch (reason) {
            bitmap?.close();
            if (attempt === 0 && fallBackToCpu()) continue;
            throw reason;
          }
        }
      } catch (reason) {
        setError(errorMessage(reason, "Unable to analyze this image."));
      }
    },
    [applyResult, ensureLandmarker, fallBackToCpu, scorer, stopCamera],
  );

  useEffect(() => {
    scorer.reset();
    setScore(null);
    clearCanvas();
  }, [clearCanvas, scorer]);

  useEffect(() => {
    if (cameraState !== "live" || mode !== "camera") return;
    let cancelled = false;
    let frameId = 0;
    let lastDetectionTime = -CAMERA_FRAME_INTERVAL_MS;

    const detectFrame = async (frameTime: number) => {
      if (cancelled) return;
      if (frameTime - lastDetectionTime < CAMERA_FRAME_INTERVAL_MS) {
        frameId = requestAnimationFrame(detectFrame);
        return;
      }
      lastDetectionTime = frameTime;
      const video = videoRef.current;
      if (video && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
        try {
          const landmarker = await ensureLandmarker();
          const bitmap = await createImageBitmap(video);
          const { result, inferenceTimeMs } = await landmarker.detectVideo(
            bitmap,
            performance.now(),
          );
          if (!cancelled) {
            applyResult(
              result,
              video.videoWidth,
              video.videoHeight,
              inferenceTimeMs,
            );
          }
        } catch (reason) {
          if (!cancelled) {
            if (fallBackToCpu()) {
              frameId = requestAnimationFrame(detectFrame);
              return;
            }
            setError(errorMessage(reason, "Face analysis stopped."));
            return;
          }
        }
      }
      frameId = requestAnimationFrame(detectFrame);
    };

    frameId = requestAnimationFrame(detectFrame);
    return () => {
      cancelled = true;
      cancelAnimationFrame(frameId);
    };
  }, [applyResult, cameraState, ensureLandmarker, fallBackToCpu, mode]);

  useEffect(
    () => () => {
      if (imageUrlRef.current) URL.revokeObjectURL(imageUrlRef.current);
    },
    [],
  );

  return {
    activeDelegate,
    backend,
    cameraAvailable,
    cameraId,
    cameraState,
    canvasRef,
    error,
    handleCameraChange,
    handleImage,
    handleModeChange,
    handleStopCamera,
    imageUrl,
    inferenceTime,
    mode,
    modelProgress,
    modelState,
    score,
    selectableCameras,
    setBackend,
    startCamera,
    videoRef,
  };
}

export type FaceAnalysisController = ReturnType<typeof useFaceAnalysis>;
