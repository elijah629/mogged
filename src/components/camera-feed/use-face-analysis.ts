import type { FaceLandmarkerResult } from "@mediapipe/tasks-vision";
import {
  type ChangeEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import type { Delegate } from "@/lib/landmarker/types";
import { createScoringPipeline, type ScorePayload } from "@/lib/scoring/common";
import {
  createMogwarsScorer,
  VALIDATION as MOGWARS_VALIDATION,
} from "@/lib/scoring/mogwars";
import {
  createOmoggleScorer,
  VALIDATION as OMOGGLE_VALIDATION,
} from "@/lib/scoring/omoggle";

import {
  drawResult,
  errorMessage,
  resizeCanvasToDisplaySize,
} from "./analysis-utils";
import type { Backend, InputMode } from "./types";
import { useCameraDevices } from "./use-camera-devices";
import { useLandmarker } from "./use-landmarker";

const CAMERA_FRAME_INTERVAL_MS = 1000 / 30;
const MAX_IMAGE_DIMENSION = 2048;

type AnalyzedFrame = {
  result: FaceLandmarkerResult;
  width: number;
  height: number;
  elapsed: number;
  fit: "contain" | "cover";
};

export function useFaceAnalysis() {
  const [mode, setMode] = useState<InputMode>("camera");
  const [backend, setBackend] = useState<Backend>("omoggle");
  const [skipValidation, setSkipValidation] = useState(false);
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [score, setScore] = useState<ScorePayload | null>(null);
  const [inferenceTime, setInferenceTime] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imageUrlRef = useRef<string | null>(null);
  const latestResultRef = useRef<AnalyzedFrame | null>(null);
  const imageAnalysisIdRef = useRef(0);

  const scorer = useMemo(
    () =>
      backend === "omoggle" ? createOmoggleScorer() : createMogwarsScorer(),
    [backend],
  );
  const scoring = useMemo(
    () =>
      createScoringPipeline(
        scorer,
        backend === "omoggle" ? OMOGGLE_VALIDATION : MOGWARS_VALIDATION,
      ),
    [backend, scorer],
  );
  const clearCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    canvas?.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
  }, []);

  const applyResult = useCallback(
    (frame: AnalyzedFrame) => {
      latestResultRef.current = frame;
      if (canvasRef.current) {
        drawResult(
          canvasRef.current,
          frame.result,
          frame.width,
          frame.height,
          frame.fit,
        );
      }

      setScore(
        scoring.compute(
          frame.result.faceLandmarks[0],
          frame.width,
          frame.height,
          {
            skipValidation,
          },
        ),
      );
      setError(null);
      setInferenceTime(frame.elapsed);
    },
    [scoring, skipValidation],
  );

  const beforeCameraStart = useCallback(() => {
    imageAnalysisIdRef.current += 1;
    latestResultRef.current = null;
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
    modelProgress,
    modelState,
    selectDelegate,
    selectedDelegate,
  } = useLandmarker();

  const analyzeImage = useCallback(
    async (file: File, analysisId: number) => {
      scoring.reset();
      clearCanvas();
      setError(null);
      setScore(null);
      setInferenceTime(null);

      let bitmap: ImageBitmap | null = null;
      try {
        bitmap = await createAnalysisBitmap(file);
        const width = bitmap.width;
        const height = bitmap.height;
        const landmarker = await ensureLandmarker(selectedDelegate);
        if (analysisId !== imageAnalysisIdRef.current) {
          bitmap.close();
          return;
        }
        const { result, inferenceTimeMs } =
          await landmarker.detectImage(bitmap);
        bitmap = null;
        if (analysisId !== imageAnalysisIdRef.current) return;
        const frame = {
          result,
          width,
          height,
          elapsed: inferenceTimeMs,
          fit: "contain" as const,
        };
        applyResult(frame);
      } catch (reason) {
        bitmap?.close();
        if (analysisId === imageAnalysisIdRef.current) {
          setError(errorMessage(reason, "Unable to analyze this image."));
        }
      }
    },
    [applyResult, clearCanvas, ensureLandmarker, scoring, selectedDelegate],
  );

  const handleStopCamera = useCallback(() => {
    stopCamera();
    scoring.reset();
    latestResultRef.current = null;
    clearCanvas();
    setScore(null);
    setInferenceTime(null);
  }, [clearCanvas, scoring, stopCamera]);

  const handleModeChange = useCallback(
    (value: string) => {
      if (value !== "camera" && value !== "image") return;
      if (value === "camera" && cameraAvailable === false) return;
      imageAnalysisIdRef.current += 1;
      stopCamera();
      scoring.reset();
      latestResultRef.current = null;
      clearCanvas();
      setScore(null);
      setInferenceTime(null);
      setError(null);
      setMode(value);
    },
    [cameraAvailable, clearCanvas, scoring, stopCamera],
  );

  const handleImage = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => {
      const file = event.currentTarget.files?.[0];
      event.currentTarget.value = "";
      if (!file) return;
      if (!file.type.startsWith("image/")) {
        setError("Choose an image file.");
        return;
      }

      stopCamera();
      imageAnalysisIdRef.current += 1;
      setImageFile(file);
      if (imageUrlRef.current) URL.revokeObjectURL(imageUrlRef.current);
      const nextUrl = URL.createObjectURL(file);
      imageUrlRef.current = nextUrl;
      setImageUrl(nextUrl);
      setMode("image");
    },
    [stopCamera],
  );

  const handleDelegateChange = useCallback(
    (delegate: Delegate) => {
      imageAnalysisIdRef.current += 1;
      selectDelegate(delegate);
    },
    [selectDelegate],
  );

  useEffect(() => {
    if (mode !== "image" || !imageFile) return;
    const analysisId = ++imageAnalysisIdRef.current;
    void analyzeImage(imageFile, analysisId);
    return () => {
      if (imageAnalysisIdRef.current === analysisId) {
        imageAnalysisIdRef.current += 1;
      }
    };
  }, [analyzeImage, imageFile, mode]);

  useEffect(() => {
    scoring.reset();
    const frame = latestResultRef.current;
    if (frame) applyResult(frame);
  }, [applyResult, scoring]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const handleResize = () => {
      if (!resizeCanvasToDisplaySize(canvas)) return;
      const frame = latestResultRef.current;
      if (frame) {
        drawResult(canvas, frame.result, frame.width, frame.height, frame.fit);
      }
    };

    handleResize();
    const observer = new ResizeObserver(handleResize);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, []);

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
          const landmarker = await ensureLandmarker(selectedDelegate);
          const bitmap = await createImageBitmap(video);
          const { result, inferenceTimeMs } = await landmarker.detectVideo(
            bitmap,
            performance.now(),
          );
          if (!cancelled) {
            applyResult({
              result,
              width: video.videoWidth,
              height: video.videoHeight,
              elapsed: inferenceTimeMs,
              fit: "cover",
            });
          }
        } catch (reason) {
          if (!cancelled) {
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
  }, [applyResult, cameraState, ensureLandmarker, mode, selectedDelegate]);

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
    skipValidation,
    handleCameraChange,
    handleDelegateChange,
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
    selectedDelegate,
    setBackend,
    setSkipValidation,
    startCamera,
    videoRef,
  };
}

async function createAnalysisBitmap(file: File): Promise<ImageBitmap> {
  const source = await createImageBitmap(file, {
    imageOrientation: "from-image",
  });
  const largestDimension = Math.max(source.width, source.height);
  if (largestDimension <= MAX_IMAGE_DIMENSION) return source;

  const scale = MAX_IMAGE_DIMENSION / largestDimension;
  const resizeWidth = Math.max(1, Math.round(source.width * scale));
  const resizeHeight = Math.max(1, Math.round(source.height * scale));
  try {
    return await createImageBitmap(source, {
      resizeWidth,
      resizeHeight,
      resizeQuality: "high",
    });
  } finally {
    source.close();
  }
}

export type FaceAnalysisController = ReturnType<typeof useFaceAnalysis>;
