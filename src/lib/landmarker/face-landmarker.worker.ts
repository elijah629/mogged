import {
  FaceLandmarker,
  type FaceLandmarkerResult,
  FilesetResolver,
} from "@mediapipe/tasks-vision";
import type { DetectionOptions, RunningMode, WorkerRequest } from "./types";

interface WorkerScope {
  onmessage: ((event: MessageEvent<WorkerRequest>) => void) | null;
  postMessage(message: unknown): void;
}

const MEDIAPIPE_WASM_BASE_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/wasm";
const FACE_LANDMARKER_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

const scope = self as unknown as WorkerScope;
let landmarker: FaceLandmarker | undefined;
let options: DetectionOptions | undefined;
let runningMode: RunningMode = "IMAGE";
let queue = Promise.resolve();

scope.onmessage = (event) => {
  const request = event.data;
  queue = queue
    .then(() => handleRequest(request))
    .catch((error: unknown) => {
      scope.postMessage({
        id: request.id,
        type: "ERROR",
        error: `${request.type}: ${error instanceof Error ? error.message : String(error)}`,
      });
    });
};

async function handleRequest(request: WorkerRequest): Promise<void> {
  switch (request.type) {
    case "INITIALIZE":
      await initialize(request);
      scope.postMessage({ id: request.id, type: "INITIALIZED" });
      break;
    case "SET_OPTIONS":
      await setOptions(request.options);
      scope.postMessage({ id: request.id, type: "OPTIONS_UPDATED" });
      break;
    case "DETECT_IMAGE":
    case "DETECT_VIDEO":
      await detect(request);
      break;
  }
}

async function initialize(
  request: Extract<WorkerRequest, { type: "INITIALIZE" }>,
): Promise<void> {
  landmarker?.close();
  landmarker = undefined;
  options = request.options;
  runningMode = "IMAGE";

  const [vision, modelAssetBuffer] = await Promise.all([
    FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_BASE_URL),
    loadModel(),
  ]);

  landmarker = await FaceLandmarker.createFromOptions(vision, {
    baseOptions: {
      delegate: request.delegate,
      modelAssetBuffer,
    },
    ...options,
    runningMode,
  });
}

async function loadModel(): Promise<Uint8Array> {
  const response = await fetch(FACE_LANDMARKER_MODEL_URL, {
    cache: "force-cache",
    credentials: "omit",
    mode: "cors",
  });
  if (!response.ok) {
    throw new Error(`Failed to load face landmarker model: ${response.status}`);
  }

  const totalHeader = response.headers.get("content-length");
  const total = totalHeader ? Number.parseInt(totalHeader, 10) : undefined;
  const reader = response.body?.getReader();
  if (!reader) return new Uint8Array(await response.arrayBuffer());

  const chunks: Uint8Array[] = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    scope.postMessage({ type: "LOAD_PROGRESS", loaded, total });
  }

  const model = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    model.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return model;
}

async function setOptions(update: Partial<DetectionOptions>): Promise<void> {
  if (!landmarker || !options) throw new Error("Landmarker is not initialized");
  options = { ...options, ...update };
  await landmarker.setOptions(update);
}

async function detect(
  request: Extract<WorkerRequest, { type: "DETECT_IMAGE" | "DETECT_VIDEO" }>,
): Promise<void> {
  try {
    if (!landmarker) throw new Error("Landmarker is not initialized");
    if (request.frame.width < 1 || request.frame.height < 1) {
      throw new Error("Frame has no pixels");
    }

    const requiredMode: RunningMode =
      request.type === "DETECT_IMAGE" ? "IMAGE" : "VIDEO";
    if (runningMode !== requiredMode) {
      runningMode = requiredMode;
      await landmarker.setOptions({ runningMode });
    }

    const startedAt = performance.now();
    const result: FaceLandmarkerResult =
      requiredMode === "IMAGE"
        ? landmarker.detect(request.frame)
        : landmarker.detectForVideo(request.frame, request.timestampMs);

    scope.postMessage({
      id: request.id,
      type: "RESULT",
      result,
      inferenceTimeMs: performance.now() - startedAt,
    });
  } finally {
    request.frame.close();
  }
}
