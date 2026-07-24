import type {
  FaceLandmarkerResult,
  Matrix,
  NormalizedLandmark,
} from "@mediapipe/tasks-vision";

import type { EliMetricKey, EliScorePayload } from "@/lib/scoring/common";
import { SYMMETRY_PAIRS } from "@/lib/scoring/constants";
import {
  bandScore,
  calibrateEliScore,
  clamp,
  mean,
  median,
  round,
  standardDeviation,
} from "@/lib/scoring/math";
import type { ThreeDdfaReconstruction } from "./three-ddfa";

const SAMPLE_SIZE = 128;
const MODEL_INPUT_SIZE = 120;
const HOLD_FRAMES = 3;
const HOLD_FRAME_DECAY = 1;

export type EliScanPhase =
  | "checking"
  | "unavailable"
  | "ready"
  | "scanning"
  | "processing"
  | "failed"
  | "complete";

export type EliScanState = {
  phase: EliScanPhase;
  guide: string;
  progress: number;
  capturedPoses: number;
  requiredPoses: number;
  capabilityReason?: string;
};

export type EliFrame = {
  result: FaceLandmarkerResult;
  source: CanvasImageSource;
  width: number;
  height: number;
};

export type EliFrameResult = {
  state: EliScanState;
  score: EliScorePayload | null;
  modelInputs?: readonly Float32Array[];
};

type PoseTarget = {
  key: string;
  guide: string;
  yaw: number;
  pitch: number;
  yawTolerance: number;
  pitchTolerance: number;
};

const POSES: readonly PoseTarget[] = [
  {
    key: "center",
    guide: "Look straight ahead",
    yaw: 0,
    pitch: 0,
    yawTolerance: 7,
    pitchTolerance: 7,
  },
  {
    key: "left-soft",
    guide: "Turn slightly to your left",
    yaw: 12,
    pitch: 0,
    yawTolerance: 7,
    pitchTolerance: 9,
  },
  {
    key: "left",
    guide: "Turn farther to your left",
    yaw: 24,
    pitch: 0,
    yawTolerance: 8,
    pitchTolerance: 10,
  },
  {
    key: "right-soft",
    guide: "Turn slightly to your right",
    yaw: -12,
    pitch: 0,
    yawTolerance: 7,
    pitchTolerance: 9,
  },
  {
    key: "right",
    guide: "Turn farther to your right",
    yaw: -24,
    pitch: 0,
    yawTolerance: 8,
    pitchTolerance: 10,
  },
  {
    key: "up",
    guide: "Face forward and tilt slightly up",
    yaw: 0,
    pitch: -11,
    yawTolerance: 8,
    pitchTolerance: 7,
  },
  {
    key: "down",
    guide: "Face forward and lower your chin slightly",
    yaw: 0,
    pitch: 11,
    yawTolerance: 8,
    pitchTolerance: 7,
  },
] as const;

type StructureMetrics = Record<
  | "symmetry3d"
  | "verticalBalance"
  | "widthHarmony"
  | "jawStructure"
  | "profileBalance",
  number
>;

type SkinMetrics = {
  skinClarity: number;
  skinEvenness: number;
  skinTexture: number;
  exposureQuality: number;
  sharpnessQuality: number;
};

type CapturedPose = {
  structure: StructureMetrics;
  skin: SkinMetrics;
  yaw: number;
  pitch: number;
  modelInput: Float32Array;
};

export class EliSession {
  private readonly captures: CapturedPose[] = [];
  private readonly poseCandidates: CapturedPose[] = [];
  private canvas?: HTMLCanvasElement;
  private context?: CanvasRenderingContext2D;
  private modelCanvas?: HTMLCanvasElement;
  private modelContext?: CanvasRenderingContext2D;
  private holdFrames = 0;
  private poseIndex = 0;
  private neutralYaw = 0;
  private neutralPitch = 0;
  private processing = false;
  private failureReason?: string;
  private score: EliScorePayload | null = null;

  get state(): EliScanState {
    if (this.score) {
      return {
        phase: "complete",
        guide: "Scan complete",
        progress: 100,
        capturedPoses: this.captures.length,
        requiredPoses: POSES.length,
      };
    }
    if (this.failureReason) {
      return {
        phase: "failed",
        guide: "Scan processing failed. Rescan to try again",
        progress: 100,
        capturedPoses: this.captures.length,
        requiredPoses: POSES.length,
      };
    }
    if (this.processing) {
      return {
        phase: "processing",
        guide: "Reconstructing 3D face on this device",
        progress: 100,
        capturedPoses: this.captures.length,
        requiredPoses: POSES.length,
      };
    }
    return {
      phase: "scanning",
      guide: POSES[this.poseIndex]?.guide ?? "Processing scan",
      progress: Math.round((this.poseIndex / POSES.length) * 100),
      capturedPoses: this.captures.length,
      requiredPoses: POSES.length,
    };
  }

  reset() {
    this.captures.length = 0;
    this.holdFrames = 0;
    this.poseCandidates.length = 0;
    this.poseIndex = 0;
    this.neutralYaw = 0;
    this.neutralPitch = 0;
    this.processing = false;
    this.failureReason = undefined;
    this.score = null;
  }

  applyReconstruction(reconstruction: ThreeDdfaReconstruction): EliFrameResult {
    if (!this.processing || this.captures.length !== POSES.length) {
      throw new Error("3D reconstruction arrived outside an active scan.");
    }
    this.score = buildScore(this.captures, reconstruction);
    this.processing = false;
    return { state: this.state, score: this.score };
  }

  failReconstruction(reason: string): EliFrameResult {
    if (!this.processing) {
      return { state: this.state, score: this.score };
    }
    this.processing = false;
    this.failureReason = reason;
    return { state: this.state, score: null };
  }

  consume(frame: EliFrame): EliFrameResult {
    if (this.score || this.processing || this.failureReason) {
      return { state: this.state, score: this.score };
    }
    const landmarks = frame.result.faceLandmarks[0];
    if (!landmarks || landmarks.length < 468) {
      this.decayHold();
      return {
        state: { ...this.state, guide: "Center one unobstructed face" },
        score: null,
      };
    }

    const framingGuide = validateFraming(landmarks);
    if (framingGuide) {
      this.decayHold();
      return {
        state: { ...this.state, guide: framingGuide },
        score: null,
      };
    }

    const estimatedPose = estimatePose(
      landmarks,
      frame.result.facialTransformationMatrixes[0],
    );
    const pose =
      this.poseIndex === 0
        ? estimatedPose
        : {
            yaw: estimatedPose.yaw - this.neutralYaw,
            pitch: estimatedPose.pitch - this.neutralPitch,
          };
    const target = POSES[this.poseIndex];
    if (!target || !matchesPose(pose, target)) {
      this.decayHold();
      return { state: this.state, score: null };
    }

    if (
      !expressionIsNeutral(
        frame.result.faceBlendshapes[0]?.categories,
        this.poseIndex !== 0,
      )
    ) {
      this.decayHold();
      return {
        state: {
          ...this.state,
          guide: "Keep a natural expression with your mouth closed",
        },
        score: null,
      };
    }

    const skin = this.measureSkin(frame, landmarks);
    if (skin.exposureQuality < 0.55) {
      this.decayHold();
      return {
        state: { ...this.state, guide: "Use even, brighter front lighting" },
        score: null,
      };
    }
    if (skin.sharpnessQuality < 0.22) {
      this.decayHold();
      return {
        state: { ...this.state, guide: "Hold still and improve camera focus" },
        score: null,
      };
    }

    this.poseCandidates.push({
      structure: measureStructure(landmarks, frame.width / frame.height),
      skin,
      ...pose,
      modelInput: this.createModelInput(frame, landmarks),
    });
    this.holdFrames++;
    if (this.holdFrames < HOLD_FRAMES) {
      return {
        state: { ...this.state, guide: `Hold still: ${target.guide}` },
        score: null,
      };
    }

    const best = this.poseCandidates.reduce((current, candidate) =>
      candidate.skin.exposureQuality + candidate.skin.sharpnessQuality >
      current.skin.exposureQuality + current.skin.sharpnessQuality
        ? candidate
        : current,
    );
    if (this.poseIndex === 0) {
      this.neutralYaw = best.yaw;
      this.neutralPitch = best.pitch;
      best.yaw = 0;
      best.pitch = 0;
    }
    this.captures.push(best);
    this.poseCandidates.length = 0;
    this.poseIndex++;
    this.holdFrames = 0;
    if (this.poseIndex < POSES.length) {
      return { state: this.state, score: null };
    }
    this.processing = true;
    return {
      state: this.state,
      score: null,
      modelInputs: this.captures.map((capture) => capture.modelInput),
    };
  }

  private decayHold() {
    this.holdFrames = Math.max(0, this.holdFrames - HOLD_FRAME_DECAY);
    this.poseCandidates.splice(0, HOLD_FRAME_DECAY);
  }

  private createModelInput(frame: EliFrame, landmarks: NormalizedLandmark[]) {
    if (!this.modelCanvas) {
      this.modelCanvas = document.createElement("canvas");
      this.modelCanvas.width = MODEL_INPUT_SIZE;
      this.modelCanvas.height = MODEL_INPUT_SIZE;
      this.modelContext =
        this.modelCanvas.getContext("2d", { willReadFrequently: true }) ??
        undefined;
    }
    const context = this.modelContext;
    if (!context) throw new Error("Unable to prepare 3D model input.");

    let minX = 1;
    let minY = 1;
    let maxX = 0;
    let maxY = 0;
    for (const landmark of landmarks) {
      minX = Math.min(minX, landmark.x);
      minY = Math.min(minY, landmark.y);
      maxX = Math.max(maxX, landmark.x);
      maxY = Math.max(maxY, landmark.y);
    }
    const centerX = ((minX + maxX) / 2) * frame.width;
    const centerY = ((minY + maxY) / 2) * frame.height;
    const faceSize = Math.max(
      (maxX - minX) * frame.width,
      (maxY - minY) * frame.height,
    );
    const cropSize = faceSize * Math.SQRT2;
    const cropX = centerX - cropSize / 2;
    const cropY = centerY - cropSize / 2;
    const sourceX = clamp(cropX, 0, frame.width);
    const sourceY = clamp(cropY, 0, frame.height);
    const sourceRight = clamp(cropX + cropSize, 0, frame.width);
    const sourceBottom = clamp(cropY + cropSize, 0, frame.height);
    const sourceWidth = sourceRight - sourceX;
    const sourceHeight = sourceBottom - sourceY;
    const scale = MODEL_INPUT_SIZE / cropSize;

    context.fillStyle = "black";
    context.fillRect(0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
    context.drawImage(
      frame.source,
      sourceX,
      sourceY,
      sourceWidth,
      sourceHeight,
      (sourceX - cropX) * scale,
      (sourceY - cropY) * scale,
      sourceWidth * scale,
      sourceHeight * scale,
    );
    const pixels = context.getImageData(
      0,
      0,
      MODEL_INPUT_SIZE,
      MODEL_INPUT_SIZE,
    ).data;
    const plane = MODEL_INPUT_SIZE * MODEL_INPUT_SIZE;
    const input = new Float32Array(plane * 3);
    for (let pixel = 0; pixel < plane; pixel++) {
      const rgba = pixel * 4;
      input[pixel] = (pixels[rgba + 2] - 127.5) / 128;
      input[plane + pixel] = (pixels[rgba + 1] - 127.5) / 128;
      input[plane * 2 + pixel] = (pixels[rgba] - 127.5) / 128;
    }
    return input;
  }

  private measureSkin(
    frame: EliFrame,
    landmarks: NormalizedLandmark[],
  ): SkinMetrics {
    if (!this.canvas) {
      this.canvas = document.createElement("canvas");
      this.canvas.width = SAMPLE_SIZE;
      this.canvas.height = SAMPLE_SIZE;
      this.context =
        this.canvas.getContext("2d", { willReadFrequently: true }) ?? undefined;
    }
    const context = this.context;
    if (!context) {
      return {
        skinClarity: 0,
        skinEvenness: 0,
        skinTexture: 0,
        exposureQuality: 0,
        sharpnessQuality: 0,
      };
    }

    context.drawImage(frame.source, 0, 0, SAMPLE_SIZE, SAMPLE_SIZE);
    const pixels = context.getImageData(0, 0, SAMPLE_SIZE, SAMPLE_SIZE).data;
    return analyzeSkinPixels(pixels, landmarks);
  }
}

function validateFraming(landmarks: NormalizedLandmark[]) {
  const width = Math.abs(landmarks[454].x - landmarks[234].x);
  const height = Math.abs(landmarks[152].y - landmarks[10].y);
  if (Math.max(width, height) < 0.24) return "Move closer";
  if (Math.max(width, height) > 0.78) return "Move farther away";
  let minX = 1;
  let minY = 1;
  let maxX = 0;
  let maxY = 0;
  for (const point of landmarks) {
    minX = Math.min(minX, point.x);
    minY = Math.min(minY, point.y);
    maxX = Math.max(maxX, point.x);
    maxY = Math.max(maxY, point.y);
  }
  if (Math.min(minX, minY, 1 - maxX, 1 - maxY) < 0.015) {
    return "Center your full face in frame";
  }
  const rightEye = landmarks[33];
  const leftEye = landmarks[263];
  const roll =
    Math.abs(Math.atan2(leftEye.y - rightEye.y, leftEye.x - rightEye.x)) *
    (180 / Math.PI);
  return roll > 9 ? "Keep your eyes level" : null;
}

function expressionIsNeutral(
  categories: readonly { categoryName?: string; score?: number }[] | undefined,
  isTurned: boolean,
) {
  if (!categories?.length) return true;
  const active = new Map(
    categories.map((category) => [category.categoryName, category.score ?? 0]),
  );
  const jawOpenLimit = isTurned ? 0.3 : 0.2;
  const smileLimit = isTurned ? 0.4 : 0.25;
  const squintLimit = isTurned ? 0.65 : 0.35;
  return (
    (active.get("jawOpen") ?? 0) < jawOpenLimit &&
    (active.get("mouthSmileLeft") ?? 0) < smileLimit &&
    (active.get("mouthSmileRight") ?? 0) < smileLimit &&
    (active.get("eyeSquintLeft") ?? 0) < squintLimit &&
    (active.get("eyeSquintRight") ?? 0) < squintLimit
  );
}

export function estimatePose(
  landmarks: NormalizedLandmark[],
  transformation?: Matrix,
) {
  if (
    transformation?.rows === 4 &&
    transformation.columns === 4 &&
    transformation.data.length === 16 &&
    transformation.data.every(Number.isFinite)
  ) {
    const matrix = transformation.data;
    const radiansToDegrees = 180 / Math.PI;
    return {
      yaw:
        Math.atan2(-matrix[2], Math.hypot(matrix[0], matrix[1])) *
        radiansToDegrees,
      pitch: Math.atan2(matrix[6], matrix[10]) * radiansToDegrees,
    };
  }

  const nose = landmarks[1];
  const forehead = landmarks[10];
  const chin = landmarks[152];
  const right = landmarks[234];
  const left = landmarks[454];
  const width = Math.max(0.0001, Math.abs(left.x - right.x));
  const height = Math.max(0.0001, Math.abs(chin.y - forehead.y));
  const yawOffset = (nose.x - (right.x + left.x) / 2) / width;
  const pitchOffset = (nose.y - forehead.y) / height - 0.5;
  return {
    yaw: (Math.asin(clamp(yawOffset * 2, -0.95, 0.95)) * 180) / Math.PI,
    pitch: (Math.asin(clamp(pitchOffset * 2, -0.95, 0.95)) * 180) / Math.PI,
  };
}

function matchesPose(pose: { yaw: number; pitch: number }, target: PoseTarget) {
  return (
    Math.abs(pose.yaw - target.yaw) <= target.yawTolerance &&
    Math.abs(pose.pitch - target.pitch) <= target.pitchTolerance
  );
}

function measureStructure(
  landmarks: NormalizedLandmark[],
  aspect: number,
): StructureMetrics {
  const point = (index: number) => {
    const value = landmarks[index];
    return { x: value.x * aspect, y: value.y, z: value.z ?? 0 };
  };
  const distance = (a: number, b: number) => {
    const first = point(a);
    const second = point(b);
    return Math.hypot(
      first.x - second.x,
      first.y - second.y,
      first.z - second.z,
    );
  };

  const faceWidth = Math.max(0.0001, distance(234, 454));
  const faceHeight = Math.max(0.0001, distance(10, 152));
  const centerX = (point(133).x + point(362).x) / 2;
  let asymmetry = 0;
  for (const [rightIndex, leftIndex] of SYMMETRY_PAIRS) {
    const right = point(rightIndex);
    const left = point(leftIndex);
    asymmetry += Math.abs(
      Math.abs(right.x - centerX) - Math.abs(left.x - centerX),
    );
    asymmetry += Math.abs(right.y - left.y);
    asymmetry += Math.abs(right.z - left.z);
  }
  const symmetry3d = clamp(
    10 * (1 - asymmetry / SYMMETRY_PAIRS.length / faceWidth / 0.24),
    0,
    10,
  );

  const foreheadY = point(10).y;
  const browY = (point(105).y + point(334).y) / 2;
  const noseY = point(2).y;
  const chinY = point(152).y;
  const thirds = [browY - foreheadY, noseY - browY, chinY - noseY].map(
    (value) => Math.abs(value) / faceHeight,
  );
  const verticalBalance = clamp(
    10 * (1 - standardDeviation(thirds) / 0.24),
    0,
    10,
  );

  const eyeSpacing = distance(133, 362) / faceWidth;
  const mouthWidth = distance(61, 291) / faceWidth;
  const noseWidth = distance(98, 327) / faceWidth;
  const widthHarmony = mean([
    bandScore(eyeSpacing, [0.22, 0.31, 0.14, 0.42]),
    bandScore(mouthWidth, [0.34, 0.45, 0.24, 0.58]),
    bandScore(noseWidth, [0.2, 0.29, 0.13, 0.4]),
  ]);

  const jawWidth =
    Math.max(distance(172, 397), distance(150, 379)) / faceHeight;
  const jawToCheek =
    Math.max(distance(172, 397), distance(150, 379)) / faceWidth;
  const jawStructure = mean([
    bandScore(jawWidth, [0.58, 0.78, 0.4, 1]),
    bandScore(jawToCheek, [0.66, 0.84, 0.48, 0.98]),
  ]);

  const nose = point(1);
  const chin = point(152);
  const cheekDepth = (point(234).z + point(454).z) / 2;
  const noseProjection = Math.abs(nose.z - cheekDepth) / faceWidth;
  const chinProjection = Math.abs(chin.z - cheekDepth) / faceWidth;
  const profileBalance = mean([
    bandScore(noseProjection, [0.1, 0.28, 0.03, 0.45]),
    bandScore(chinProjection, [0.02, 0.18, 0, 0.34]),
  ]);

  return {
    symmetry3d,
    verticalBalance,
    widthHarmony,
    jawStructure,
    profileBalance,
  };
}

function analyzeSkinPixels(
  pixels: Uint8ClampedArray,
  landmarks: NormalizedLandmark[],
): SkinMetrics {
  const right = landmarks[234];
  const left = landmarks[454];
  const forehead = landmarks[10];
  const chin = landmarks[152];
  const centerX = ((right.x + left.x) / 2) * SAMPLE_SIZE;
  const centerY = ((forehead.y + chin.y) / 2) * SAMPLE_SIZE;
  const radiusX = Math.abs(left.x - right.x) * SAMPLE_SIZE * 0.42;
  const radiusY = Math.abs(chin.y - forehead.y) * SAMPLE_SIZE * 0.46;
  const luma: number[] = [];
  const chroma: number[] = [];
  const highPass: number[] = [];
  const focusResponse: number[] = [];

  const isExcluded = (x: number, y: number) => {
    const within = (
      indices: readonly number[],
      scaleX: number,
      scaleY: number,
    ) => {
      const points = indices.map((index) => landmarks[index]);
      const minX = Math.min(...points.map((point) => point.x)) * SAMPLE_SIZE;
      const maxX = Math.max(...points.map((point) => point.x)) * SAMPLE_SIZE;
      const minY = Math.min(...points.map((point) => point.y)) * SAMPLE_SIZE;
      const maxY = Math.max(...points.map((point) => point.y)) * SAMPLE_SIZE;
      const cx = (minX + maxX) / 2;
      const cy = (minY + maxY) / 2;
      const rx = Math.max(3, ((maxX - minX) / 2) * scaleX);
      const ry = Math.max(3, ((maxY - minY) / 2) * scaleY);
      return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1;
    };
    return (
      within([33, 133, 159, 145], 1.45, 2.2) ||
      within([263, 362, 386, 374], 1.45, 2.2) ||
      within([61, 291, 0, 17], 1.2, 1.5)
    );
  };

  const getLuma = (x: number, y: number) => {
    const index = (y * SAMPLE_SIZE + x) * 4;
    return (
      (0.2126 * pixels[index] +
        0.7152 * pixels[index + 1] +
        0.0722 * pixels[index + 2]) /
      255
    );
  };

  for (let y = 2; y < SAMPLE_SIZE - 2; y += 2) {
    for (let x = 2; x < SAMPLE_SIZE - 2; x += 2) {
      const oval =
        ((x - centerX) / radiusX) ** 2 + ((y - centerY) / radiusY) ** 2;
      if (oval > 1) continue;
      const center = getLuma(x, y);
      focusResponse.push(
        Math.abs(
          center * 4 -
            getLuma(x - 2, y) -
            getLuma(x + 2, y) -
            getLuma(x, y - 2) -
            getLuma(x, y + 2),
        ),
      );
      if (isExcluded(x, y)) continue;
      const index = (y * SAMPLE_SIZE + x) * 4;
      const value = center;
      luma.push(value);
      chroma.push(
        Math.hypot(
          pixels[index] - pixels[index + 1],
          pixels[index + 2] - pixels[index + 1],
        ) / 255,
      );
      const local = mean([
        getLuma(x - 2, y),
        getLuma(x + 2, y),
        getLuma(x, y - 2),
        getLuma(x, y + 2),
      ]);
      highPass.push(Math.abs(value - local));
    }
  }

  if (luma.length < 100) {
    return {
      skinClarity: 0,
      skinEvenness: 0,
      skinTexture: 0,
      exposureQuality: 0,
      sharpnessQuality: 0,
    };
  }
  const medianLuma = median(luma);
  const medianChroma = median(chroma);
  const lumaResidual = median(
    luma.map((value) => Math.abs(value - medianLuma)),
  );
  const chromaResidual = median(
    chroma.map((value) => Math.abs(value - medianChroma)),
  );
  const textureResidual = median(highPass);
  const blemishRate =
    highPass.filter((value) => value > textureResidual * 3 + 0.035).length /
    highPass.length;
  return {
    skinClarity: clamp(10 * (1 - blemishRate / 0.22), 0, 10),
    skinEvenness: clamp(
      10 * (1 - (lumaResidual / 0.18 + chromaResidual / 0.16) / 2),
      0,
      10,
    ),
    skinTexture: clamp(10 * (1 - textureResidual / 0.09), 0, 10),
    exposureQuality: clamp(1 - Math.abs(medianLuma - 0.55) / 0.5, 0, 1),
    sharpnessQuality: clamp(mean(focusResponse) / 0.08, 0, 1),
  };
}

function buildScore(
  captures: CapturedPose[],
  reconstruction: ThreeDdfaReconstruction,
): EliScorePayload {
  const aggregateSkin = <T extends keyof SkinMetrics>(key: T) =>
    median(captures.map((capture) => capture.skin[key]));
  const subScores: Record<EliMetricKey, number> = {
    ...reconstruction.structure,
    skinClarity: aggregateSkin("skinClarity"),
    skinEvenness: aggregateSkin("skinEvenness"),
    skinTexture: aggregateSkin("skinTexture"),
  };
  const structureScore =
    subScores.symmetry3d * 0.3 +
    subScores.verticalBalance * 0.18 +
    subScores.widthHarmony * 0.2 +
    subScores.jawStructure * 0.18 +
    subScores.profileBalance * 0.14;
  const skinPresentationScore =
    subScores.skinClarity * 0.42 +
    subScores.skinEvenness * 0.36 +
    subScores.skinTexture * 0.22;
  const rawOverall = clamp(
    structureScore * 0.72 + skinPresentationScore * 0.28,
    0,
    10,
  );
  const overall = calibrateEliScore(rawOverall);
  const poseConsistency = clamp(
    1 -
      mean(
        (Object.keys(captures[0].structure) as (keyof StructureMetrics)[]).map(
          (key) =>
            standardDeviation(
              captures.map((capture) => capture.structure[key]),
            ) / 4,
        ),
      ),
    0,
    1,
  );
  const exposure = mean(
    captures.map((capture) => capture.skin.exposureQuality),
  );
  const sharpness = mean(
    captures.map((capture) => capture.skin.sharpnessQuality),
  );
  const confidence = clamp(
    0.28 +
      poseConsistency * 0.18 +
      reconstruction.identityConsistency * 0.28 +
      exposure * 0.16 +
      sharpness * 0.1,
    0,
    1,
  );
  const halfInterval = 0.35 + (1 - confidence) * 2.1;
  const roundedSubScores = Object.fromEntries(
    Object.entries(subScores).map(([key, value]) => [key, round(value)]),
  ) as Record<EliMetricKey, number>;
  return {
    method: "eli",
    overall: round(overall),
    faceStatus: confidence >= 0.8 ? "perfect" : "warning",
    isFaceStraight: true,
    scoringConfidence: round(confidence, 3),
    scoringWarnings:
      confidence >= 0.8
        ? []
        : ["Scan varied across poses; repeat for a tighter interval"],
    qualityMultiplier: 1,
    interval90: [
      round(clamp(overall - halfInterval, 0, 10)),
      round(clamp(overall + halfInterval, 0, 10)),
    ],
    structureScore: round(structureScore),
    skinPresentationScore: round(skinPresentationScore),
    subScores: roundedSubScores,
    metrics: {
      poseConsistency: round(poseConsistency, 3),
      exposureQuality: round(exposure, 3),
      sharpnessQuality: round(sharpness, 3),
      identityConsistency: round(reconstruction.identityConsistency, 3),
      yawCoverage: round(
        Math.max(...captures.map((capture) => capture.yaw)) -
          Math.min(...captures.map((capture) => capture.yaw)),
        1,
      ),
      pitchCoverage: round(
        Math.max(...captures.map((capture) => capture.pitch)) -
          Math.min(...captures.map((capture) => capture.pitch)),
        1,
      ),
    },
    modelVersion: reconstruction.modelVersion,
    capturedPoses: captures.length,
  };
}

export type { EliScorePayload } from "@/lib/scoring/common";
