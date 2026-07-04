import type {
  FaceLandmarkerOptions,
  FaceLandmarkerResult,
} from "@mediapipe/tasks-vision";

export type DetectionOptions = Required<
  Omit<FaceLandmarkerOptions, "baseOptions" | "canvas" | "runningMode">
>;

export interface LandmarkerOptions extends DetectionOptions {
  delegate?: Delegate;
  onLoadProgress?: (progress: ModelLoadProgress) => void;
}

export interface ModelLoadProgress {
  loaded: number;
  total?: number;
  ratio?: number;
}

export interface LandmarkingResult {
  result: FaceLandmarkerResult;
  inferenceTimeMs: number;
}

export type Delegate = "CPU" | "GPU";
export type RunningMode = "IMAGE" | "VIDEO";

export type WorkerRequest =
  | {
      id: number;
      type: "INITIALIZE";
      delegate: Delegate;
      options: DetectionOptions;
    }
  | {
      id: number;
      type: "SET_OPTIONS";
      options: DetectionOptions;
    }
  | {
      id: number;
      type: "DETECT_IMAGE" | "DETECT_VIDEO";
      frame: ImageBitmap;
      timestampMs: number;
    };

export type WorkerRequestWithoutId = WorkerRequest extends infer Request
  ? Request extends { id: number }
    ? Omit<Request, "id">
    : never
  : never;

export type WorkerResponse =
  | { type: "LOAD_PROGRESS"; loaded: number; total?: number }
  | { id: number; type: "INITIALIZED" | "OPTIONS_UPDATED" }
  | {
      id: number;
      type: "RESULT";
      result: FaceLandmarkerResult;
      inferenceTimeMs: number;
    }
  | { id: number; type: "ERROR"; error: string };

export type PendingRequest = {
  resolve: (response: WorkerResponse) => void;
  reject: (error: Error) => void;
};
