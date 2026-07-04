"use client";

import {
  type DrawingOptions,
  DrawingUtils,
  FaceLandmarker,
  type FaceLandmarkerResult,
} from "@mediapipe/tasks-vision";
import type {
  Delegate,
  DetectionOptions,
  LandmarkerOptions,
  LandmarkingResult,
  ModelLoadProgress,
  PendingRequest,
  WorkerRequest,
  WorkerRequestWithoutId,
  WorkerResponse,
} from "./types";

export interface FaceLandmarkDrawingOptions {
  tessellation: DrawingOptions | false;
  rightEye: DrawingOptions | false;
  rightEyebrow: DrawingOptions | false;
  rightIris: DrawingOptions | false;
  leftEye: DrawingOptions | false;
  leftEyebrow: DrawingOptions | false;
  leftIris: DrawingOptions | false;
  faceOval: DrawingOptions | false;
  lips: DrawingOptions | false;
}

/**
 * Worker-backed face landmarking API.
 *
 * Create and initialize this class in a Client Component effect, then call
 * `close` from the effect cleanup.
 *
 * `detectImage` and `detectVideo` transfer ownership of their ImageBitmap to
 * the worker. Create a fresh bitmap for every call.
 */
export class Landmarker {
  private readonly delegate: Delegate;
  private readonly onLoadProgress?: (progress: ModelLoadProgress) => void;
  private readonly pending = new Map<number, PendingRequest>();

  private worker?: Worker;
  private initialization?: Promise<void>;
  private requestId = 0;
  private closed = false;
  private lastVideoTimestampMs = -1;
  private options: DetectionOptions;

  constructor({
    delegate = "GPU",
    onLoadProgress,
    ...options
  }: LandmarkerOptions) {
    validateOptions(options);
    this.options = options;
    this.delegate = delegate;
    this.onLoadProgress = onLoadProgress;
  }

  initialize(): Promise<void> {
    this.assertOpen();
    if (!this.initialization) {
      this.initialization = this.initializeWorker().catch((error) => {
        this.terminateWorker(error);
        this.initialization = undefined;
        throw error;
      });
    }
    return this.initialization;
  }

  async setOptions(options: DetectionOptions): Promise<void> {
    validateOptions(options);
    await this.initialize();
    await this.request({ type: "SET_OPTIONS", options });
    this.options = { ...this.options, ...options };
  }

  async detectImage(frame: ImageBitmap): Promise<LandmarkingResult> {
    await this.initialize();
    return this.detect("DETECT_IMAGE", frame, 0);
  }

  async detectVideo(
    frame: ImageBitmap,
    timestampMs: number,
  ): Promise<LandmarkingResult> {
    if (!Number.isFinite(timestampMs) || timestampMs < 0) {
      throw new RangeError("timestampMs must be a non-negative finite number");
    }
    if (timestampMs <= this.lastVideoTimestampMs) {
      throw new RangeError("Video timestamps must increase monotonically");
    }

    this.lastVideoTimestampMs = timestampMs;
    await this.initialize();
    return this.detect("DETECT_VIDEO", frame, timestampMs);
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    this.terminateWorker(new Error("Landmarker closed"));
  }

  private async initializeWorker(): Promise<void> {
    const worker = createFaceLandmarkerWorker();
    this.worker = worker;
    worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      this.handleWorkerMessage(event.data);
    };
    worker.onerror = (event) => {
      this.terminateWorker(
        new Error(event.message || "Landmarker worker failed"),
      );
    };
    worker.onmessageerror = () => {
      this.terminateWorker(new Error("Landmarker worker response was invalid"));
    };

    await this.request({
      type: "INITIALIZE",
      delegate: this.delegate,
      options: this.options,
    });
  }

  private async detect(
    type: "DETECT_IMAGE" | "DETECT_VIDEO",
    frame: ImageBitmap,
    timestampMs: number,
  ): Promise<LandmarkingResult> {
    const response = await this.request({ type, frame, timestampMs }, [frame]);
    if (response.type !== "RESULT") {
      throw new Error(`Unexpected worker response: ${response.type}`);
    }
    return {
      result: response.result,
      inferenceTimeMs: response.inferenceTimeMs,
    };
  }

  private request(
    request: WorkerRequestWithoutId,
    transfer: Transferable[] = [],
  ): Promise<WorkerResponse> {
    const worker = this.worker;
    if (!worker)
      return Promise.reject(new Error("Landmarker is not initialized"));

    const id = ++this.requestId;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      try {
        worker.postMessage({ ...request, id } as WorkerRequest, transfer);
      } catch (error) {
        this.pending.delete(id);
        reject(error);
      }
    });
  }

  private handleWorkerMessage(response: WorkerResponse): void {
    if (response.type === "LOAD_PROGRESS") {
      this.onLoadProgress?.({
        loaded: response.loaded,
        total: response.total,
        ratio: response.total ? response.loaded / response.total : undefined,
      });
      return;
    }

    const pending = this.pending.get(response.id);
    if (!pending) return;
    this.pending.delete(response.id);

    if (response.type === "ERROR") {
      pending.reject(new Error(response.error));
    } else {
      pending.resolve(response);
    }
  }

  private terminateWorker(error: Error): void {
    this.worker?.terminate();
    this.worker = undefined;
    this.initialization = undefined;
    for (const request of this.pending.values()) request.reject(error);
    this.pending.clear();
  }

  private assertOpen(): void {
    if (this.closed) throw new Error("Landmarker is closed");
  }
}

function createFaceLandmarkerWorker(): Worker {
  if (typeof Worker === "undefined") {
    throw new Error(
      "Landmarker requires a browser Worker. Initialize it from a Client Component effect.",
    );
  }

  // Static URL expression lets Next.js emit a same-origin worker chunk for
  // both Turbopack and webpack. It also avoids blob URLs and their CSP issues.
  return new Worker(new URL("./face-landmarker.worker.ts", import.meta.url), {
    name: "face-landmarker",
    type: "module",
  });
}

/** Draws a face-landmark result onto a caller-owned 2D rendering context. */
export function drawFaceLandmarks(
  context: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D,
  result: FaceLandmarkerResult,
  styles: FaceLandmarkDrawingOptions,
): void {
  const drawing = new DrawingUtils(context);

  for (const landmarks of result.faceLandmarks) {
    draw(
      drawing,
      landmarks,
      FaceLandmarker.FACE_LANDMARKS_TESSELATION,
      styles.tessellation,
    );
    draw(
      drawing,
      landmarks,
      FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE,
      styles.rightEye,
    );
    draw(
      drawing,
      landmarks,
      FaceLandmarker.FACE_LANDMARKS_RIGHT_EYEBROW,
      styles.rightEyebrow,
    );
    draw(
      drawing,
      landmarks,
      FaceLandmarker.FACE_LANDMARKS_RIGHT_IRIS,
      styles.rightIris,
    );
    draw(
      drawing,
      landmarks,
      FaceLandmarker.FACE_LANDMARKS_LEFT_EYE,
      styles.leftEye,
    );
    draw(
      drawing,
      landmarks,
      FaceLandmarker.FACE_LANDMARKS_LEFT_EYEBROW,
      styles.leftEyebrow,
    );
    draw(
      drawing,
      landmarks,
      FaceLandmarker.FACE_LANDMARKS_LEFT_IRIS,
      styles.leftIris,
    );
    draw(
      drawing,
      landmarks,
      FaceLandmarker.FACE_LANDMARKS_FACE_OVAL,
      styles.faceOval,
    );
    draw(drawing, landmarks, FaceLandmarker.FACE_LANDMARKS_LIPS, styles.lips);
  }
}

function draw(
  drawing: DrawingUtils,
  landmarks: FaceLandmarkerResult["faceLandmarks"][number],
  connections: Parameters<DrawingUtils["drawConnectors"]>[1],
  style: DrawingOptions | false,
): void {
  if (style !== false) drawing.drawConnectors(landmarks, connections, style);
}

function validateOptions(options: DetectionOptions): void {
  if (
    options.numFaces !== undefined &&
    (!Number.isInteger(options.numFaces) || options.numFaces < 1)
  ) {
    throw new RangeError("numFaces must be a positive integer");
  }

  for (const [name, value] of [
    ["minFaceDetectionConfidence", options.minFaceDetectionConfidence],
    ["minFacePresenceConfidence", options.minFacePresenceConfidence],
    ["minTrackingConfidence", options.minTrackingConfidence],
  ] as const) {
    if (
      value !== undefined &&
      (!Number.isFinite(value) || value < 0 || value > 1)
    ) {
      throw new RangeError(`${name} must be between 0 and 1`);
    }
  }
}
