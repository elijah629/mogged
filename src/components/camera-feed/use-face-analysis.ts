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
import { createScoringPipeline } from "@/lib/scoring/common";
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
import type { AnalysisScore, Backend, InputMode } from "./types";
import { useCameraDevices } from "./use-camera-devices";
import { useLandmarker } from "./use-landmarker";

const CAMERA_FRAME_INTERVAL_MS = 1000 / 30;
const MAX_IMAGE_DIMENSION = 2048;

type EliModule = typeof import("@/lib/eli");
type EliSession = InstanceType<EliModule["EliSession"]>;
type EliScanState = import("@/lib/eli").EliScanState;

const INITIAL_ELI_STATE: EliScanState = {
  phase: "ready",
  guide: "Start camera to begin the guided scan",
  progress: 0,
  capturedPoses: 0,
  requiredPoses: 7,
};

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
  const [score, setScore] = useState<AnalysisScore | null>(null);
  const [inferenceTime, setInferenceTime] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [eliScan, setEliScan] = useState<EliScanState>(INITIAL_ELI_STATE);

  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imageUrlRef = useRef<string | null>(null);
  const latestResultRef = useRef<AnalyzedFrame | null>(null);
  const imageAnalysisIdRef = useRef(0);
  const eliSessionRef = useRef<EliSession | null>(null);
  const eliRequestIdRef = useRef(0);

  const scorer = useMemo(
    () =>
      backend === "mogwars" ? createMogwarsScorer() : createOmoggleScorer(),
    [backend],
  );
  const scoring = useMemo(
    () =>
      createScoringPipeline(
        scorer,
        backend === "mogwars" ? MOGWARS_VALIDATION : OMOGGLE_VALIDATION,
      ),
    [backend, scorer],
  );
  const clearCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    canvas?.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
  }, []);

  const applyResult = useCallback(
    (frame: AnalyzedFrame, source?: CanvasImageSource) => {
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

      const faceLandmarks = frame.result.faceLandmarks[0];
      if (backend === "eli") {
        const session = eliSessionRef.current;
        if (!session || !source) return;
        const result = session.consume({
          result: frame.result,
          source,
          width: frame.width,
          height: frame.height,
        });
        setEliScan(result.state);
        if (result.score) setScore(result.score);
        if (result.modelInputs) {
          const activeSession = session;
          const reconstructionId = ++eliRequestIdRef.current;
          const startedAt = performance.now();
          void import("@/lib/eli")
            .then((eli) => eli.reconstructThreeDdfa(result.modelInputs ?? []))
            .then((reconstruction) => {
              if (
                eliSessionRef.current !== activeSession ||
                eliRequestIdRef.current !== reconstructionId
              )
                return;
              const completed =
                activeSession.applyReconstruction(reconstruction);
              setEliScan(completed.state);
              setScore(completed.score);
              setInferenceTime(performance.now() - startedAt);
            })
            .catch((reason) => {
              if (
                eliSessionRef.current !== activeSession ||
                eliRequestIdRef.current !== reconstructionId
              )
                return;
              const message = errorMessage(
                reason,
                "Browser 3D reconstruction failed.",
              );
              const failed = activeSession.failReconstruction(message);
              setEliScan(failed.state);
              setError(message);
            });
        }
        if (result.state.phase !== "failed") setError(null);
        setInferenceTime(frame.elapsed);
        return;
      }

      if (!faceLandmarks) {
        setScore(null);
        setError(
          "No face detected. Use a clear, well-lit image with the face fully visible.",
        );
        setInferenceTime(frame.elapsed);
        return;
      }

      setScore(
        scoring.compute(faceLandmarks, frame.width, frame.height, {
          skipValidation,
        }),
      );
      setError(null);
      setInferenceTime(frame.elapsed);
    },
    [backend, scoring, skipValidation],
  );

  const beforeCameraStart = useCallback(() => {
    imageAnalysisIdRef.current += 1;
    eliRequestIdRef.current += 1;
    latestResultRef.current = null;
    clearCanvas();
    setError(null);
    setScore(null);
    setInferenceTime(null);
    if (backend === "eli") {
      eliSessionRef.current?.reset();
      setEliScan((current) => ({
        ...INITIAL_ELI_STATE,
        phase: current.phase === "unavailable" ? "unavailable" : "ready",
        capabilityReason: current.capabilityReason,
      }));
    }
  }, [backend, clearCanvas]);

  const handleCameraUnavailable = useCallback(() => {
    if (backend !== "eli") setMode("image");
  }, [backend]);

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

  useEffect(() => {
    if (backend !== "eli") {
      eliSessionRef.current = null;
      return;
    }
    let cancelled = false;
    setEliScan({
      ...INITIAL_ELI_STATE,
      phase: "checking",
      guide: "Checking device capability",
    });
    void import("@/lib/eli")
      .then(async (eli) => {
        const capability = await eli.checkEliCapability();
        if (cancelled) return;
        if (!capability.supported) {
          setEliScan({
            ...INITIAL_ELI_STATE,
            phase: "unavailable",
            guide: "Eli unavailable",
            capabilityReason: capability.reason,
          });
          setError(capability.reason);
          return;
        }
        setEliScan({
          ...INITIAL_ELI_STATE,
          phase: "checking",
          guide: "Loading browser 3D model",
        });
        await eli.prepareThreeDdfa();
        if (cancelled) return;
        eliSessionRef.current = new eli.EliSession();
        setEliScan(INITIAL_ELI_STATE);
        setError(null);
      })
      .catch((reason) => {
        if (cancelled) return;
        const message = errorMessage(reason, "Unable to load Eli.");
        setEliScan({
          ...INITIAL_ELI_STATE,
          phase: "unavailable",
          guide: "Eli unavailable",
          capabilityReason: message,
        });
        setError(message);
      });
    return () => {
      cancelled = true;
      eliRequestIdRef.current += 1;
      eliSessionRef.current = null;
    };
  }, [backend]);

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
    eliRequestIdRef.current += 1;
    stopCamera();
    scoring.reset();
    eliSessionRef.current?.reset();
    latestResultRef.current = null;
    clearCanvas();
    setScore(null);
    setInferenceTime(null);
    setError(null);
    if (backend === "eli") setEliScan(INITIAL_ELI_STATE);
  }, [backend, clearCanvas, scoring, stopCamera]);

  const handleModeChange = useCallback(
    (value: string) => {
      if (value !== "camera" && value !== "image") return;
      if (backend === "eli" && value === "image") return;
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
    [backend, cameraAvailable, clearCanvas, scoring, stopCamera],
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
    if (backend === "eli" || mode !== "image" || !imageFile) return;
    const analysisId = ++imageAnalysisIdRef.current;
    void analyzeImage(imageFile, analysisId);
    return () => {
      if (imageAnalysisIdRef.current === analysisId) {
        imageAnalysisIdRef.current += 1;
      }
    };
  }, [analyzeImage, backend, imageFile, mode]);

  useEffect(() => {
    if (backend === "eli") return;
    scoring.reset();
    const frame = latestResultRef.current;
    if (frame) applyResult(frame);
  }, [applyResult, backend, scoring]);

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
    const interval = backend === "eli" ? 1000 / 12 : CAMERA_FRAME_INTERVAL_MS;
    let lastDetectionTime = -interval;
    let eliFrameCanvas: HTMLCanvasElement | undefined;

    const detectFrame = async (frameTime: number) => {
      if (cancelled) return;
      if (frameTime - lastDetectionTime < interval) {
        frameId = requestAnimationFrame(detectFrame);
        return;
      }
      lastDetectionTime = frameTime;
      const video = videoRef.current;
      if (video && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
        try {
          const landmarker = await ensureLandmarker(
            selectedDelegate,
            backend === "eli",
          );
          let source: CanvasImageSource = video;
          if (backend === "eli") {
            eliFrameCanvas ??= document.createElement("canvas");
            eliFrameCanvas.width = video.videoWidth;
            eliFrameCanvas.height = video.videoHeight;
            const context = eliFrameCanvas.getContext("2d", {
              alpha: false,
            });
            if (!context) {
              throw new Error("Unable to capture synchronized camera frame.");
            }
            context.drawImage(video, 0, 0);
            source = eliFrameCanvas;
          }
          const bitmap = await createImageBitmap(source);
          const { result, inferenceTimeMs } = await landmarker.detectVideo(
            bitmap,
            performance.now(),
          );
          if (!cancelled) {
            applyResult(
              {
                result,
                width: video.videoWidth,
                height: video.videoHeight,
                elapsed: inferenceTimeMs,
                fit: "cover",
              },
              source,
            );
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
  }, [
    applyResult,
    backend,
    cameraState,
    ensureLandmarker,
    mode,
    selectedDelegate,
  ]);

  const handleBackendChange = useCallback(
    (value: Backend) => {
      if (value === backend) return;
      imageAnalysisIdRef.current += 1;
      eliRequestIdRef.current += 1;
      stopCamera();
      scoring.reset();
      latestResultRef.current = null;
      clearCanvas();
      setScore(null);
      setInferenceTime(null);
      setError(null);
      setBackend(value);
      if (value === "eli") {
        selectDelegate("GPU");
        setMode("camera");
      }
    },
    [backend, clearCanvas, scoring, selectDelegate, stopCamera],
  );

  const resetEliScan = useCallback(() => {
    eliRequestIdRef.current += 1;
    eliSessionRef.current?.reset();
    setScore(null);
    setError(null);
    setInferenceTime(null);
    setEliScan(INITIAL_ELI_STATE);
  }, []);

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
    eliScan,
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
    setBackend: handleBackendChange,
    setSkipValidation,
    startCamera,
    resetEliScan,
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
