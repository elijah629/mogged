import type { NormalizedLandmark } from "@mediapipe/tasks-vision";
import {
  BANDS,
  JAW_PAIRS,
  L,
  MOTION_POINTS,
  REQUIRED_MASK,
  SYMMETRY_PAIRS,
  TARGETS,
} from "./constants";
import {
  angle,
  aspectRatio,
  bandScore,
  clamp,
  correct,
  distance,
  imbalance,
  type Point,
  RAD_TO_DEG,
  ramp,
  rotate,
  round,
} from "./math";

export type FaceStatus = "perfect" | "warning" | "lost";
export type Validation = {
  confidence: number;
  reasons: string[];
  status: FaceStatus;
};
export type SubScores = Record<
  | "eyes"
  | "jaw"
  | "symmetry"
  | "midface"
  | "cheekbone"
  | "eyeAspect"
  | "spacing"
  | "harmony",
  number
>;

export type ScorePayload = {
  method: "omoggle" | "mogwars";
  overall: number;
  faceStatus: FaceStatus;
  isFaceStraight: boolean;
  scoringConfidence: number;
  scoringWarnings: string[];
  qualityMultiplier: number;
  metrics: FaceMetrics;
  subScores: SubScores;
  targets: typeof TARGETS;
  [key: string]: unknown;
};

export type EliMetricKey =
  | "symmetry3d"
  | "verticalBalance"
  | "widthHarmony"
  | "jawStructure"
  | "profileBalance"
  | "skinClarity"
  | "skinEvenness"
  | "skinTexture";

export type EliScorePayload = {
  method: "eli";
  overall: number;
  faceStatus: FaceStatus;
  isFaceStraight: boolean;
  scoringConfidence: number;
  scoringWarnings: string[];
  qualityMultiplier: 1;
  interval90: readonly [number, number];
  structureScore: number;
  skinPresentationScore: number;
  subScores: Record<EliMetricKey, number>;
  metrics: Record<string, number>;
  modelVersion: string;
  capturedPoses: number;
};

export type AnalysisScore = ScorePayload | EliScorePayload;

export type Scorer = {
  compute(frame: PreparedFrame, validation: Validation): ScorePayload;
  reset(): void;
};

type Range = readonly [ideal: number, limit: number];

/** Face-position thresholds differ by site, but use the same validation formula. */
export type ValidationConfig = {
  yaw: Range;
  depthYaw: Range;
  pitch: Range;
  roll: Range;
  center: Range;
  faceSize: readonly [min: number, max: number];
  motion: Range;
  confidence: readonly [perfect: number, usable: number];
  minEdgeMargin?: number;
};

export type ValidationOptions = {
  skipValidation?: boolean;
};

type Bounds = {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  width: number;
  height: number;
  centerX: number;
  centerY: number;
};

export interface FaceMetrics {
  canthalTilt: number;
  jawWidth: number;
  symmetry: number;
  midfaceRatio: number;
  cheekboneWidth: number;
  eyeAspectRatio: number;
  eyeSpacing: number;
  faceHeight: number;
  faceWidth: number;
  headRoll: number;
}

export interface PreparedFrame {
  metrics: FaceMetrics;
  bounds: Bounds;
}

/** Owns frame-to-frame state shared by every site-specific scorer. */
export function createScoringPipeline(
  scorer: Scorer,
  config: ValidationConfig,
) {
  let previous: NormalizedLandmark[] | null = null;
  const { process } = createLandmarkProcessor();

  return {
    compute(
      landmarks: NormalizedLandmark[] | undefined,
      width: number,
      height: number,
      options: ValidationOptions = {},
    ): ScorePayload | null {
      if (!landmarks || landmarks.length < 468) {
        reset();
        return null;
      }

      const aspect = aspectRatio(width, height);
      const frame = process(landmarks, aspect);
      if (!frame) return null;

      const validation: Validation = options.skipValidation
        ? { confidence: 1, reasons: [], status: "perfect" }
        : validateLandmarks(landmarks, previous, aspect, frame.bounds, config);
      previous = landmarks;
      return scorer.compute(frame, validation);
    },
    reset,
  };

  function reset() {
    previous = null;
    scorer.reset();
  }
}

export function createLandmarkProcessor(): {
  process(
    landmarks: NormalizedLandmark[],
    aspect: number,
  ): PreparedFrame | null;
} {
  const x = new Float64Array(478);
  const y = new Float64Array(478);
  return { process };

  function process(
    landmarks: NormalizedLandmark[],
    aspect: number,
  ): PreparedFrame | null {
    if (landmarks.length < 468) return null;

    const [forehead, chin, nose] = [
      correct(landmarks[L.FOREHEAD_CENTER], aspect),
      correct(landmarks[L.CHIN_BOTTOM], aspect),
      correct(landmarks[L.NOSE_TIP], aspect),
    ];

    if (!forehead || !chin || !nose) return null;

    const headRoll = Math.PI / 2 - angle(forehead, chin);

    let [minX, minY, maxX, maxY] = [1, 1, 0, 0];

    for (let i = 0; i < landmarks.length; i++) {
      const point = landmarks[i];

      if (!point) continue;

      minX = Math.min(minX, point.x);
      minY = Math.min(minY, point.y);
      maxX = Math.max(maxX, point.x);
      maxY = Math.max(maxY, point.y);

      if (!REQUIRED_MASK[i]) continue;

      const rotated = rotate(correct(point, aspect), nose, headRoll);

      x[i] = rotated.x;
      y[i] = rotated.y;
    }

    const distance = (a: number, b: number) =>
      Math.hypot(x[a] - x[b], y[a] - y[b]);
    const degrees = (a: number, b: number) =>
      (Math.atan2(y[b] - y[a], x[b] - x[a]) * 180) / Math.PI;

    const faceHeight = distance(L.CHIN_BOTTOM, L.FOREHEAD_CENTER);
    const faceWidth = distance(L.RIGHT_FACE_OUTERMOST, L.LEFT_FACE_OUTERMOST);

    const center: Point = {
      x: (x[L.RIGHT_EYE_INNER_CORNER] + x[L.LEFT_EYE_INNER_CORNER]) / 2,
      y: (y[L.FOREHEAD_CENTER] + y[L.CHIN_BOTTOM]) / 2,
    };

    if (!faceWidth || !faceHeight) return null;

    // Average negative tilt of the eyes downwards
    const canthalTilt =
      -(
        degrees(L.RIGHT_EYE_OUTER_CORNER, L.RIGHT_EYE_INNER_CORNER) +
        degrees(L.LEFT_EYE_INNER_CORNER, L.LEFT_EYE_OUTER_CORNER)
      ) / 2;

    // The distance of the jaw pair with the largest distance
    let jawDistance = 0;

    for (let j = 0; j < JAW_PAIRS.length; j++) {
      const [left, right] = JAW_PAIRS[j];

      jawDistance = Math.max(jawDistance, distance(left, right));
    }

    let asymmetry = 0;

    for (let j = 0; j < SYMMETRY_PAIRS.length; j++) {
      const [left, right] = SYMMETRY_PAIRS[j];

      asymmetry += imbalance(center.x, x[left], x[right]) / faceWidth;
      asymmetry += imbalance(center.y, y[left], y[right]) / faceHeight;
    }

    const symmetry = Math.round(
      (1 - clamp(asymmetry / (2 * SYMMETRY_PAIRS.length) / 0.09, 0, 1)) * 100,
    );

    const eyeLineY =
      (y[L.RIGHT_EYE_INNER_CORNER] +
        y[L.RIGHT_EYE_OUTER_CORNER] +
        y[L.LEFT_EYE_INNER_CORNER] +
        y[L.LEFT_EYE_OUTER_CORNER]) /
      4;

    const rightEyeWidth = distance(
      L.RIGHT_EYE_OUTER_CORNER,
      L.RIGHT_EYE_INNER_CORNER,
    );
    const rightEyeHeight = distance(
      L.RIGHT_EYE_UPPER_LID,
      L.RIGHT_EYE_LOWER_LID,
    );
    const rightEyeAspect = rightEyeWidth ? rightEyeHeight / rightEyeWidth : 0;

    const leftEyeWidth = distance(
      L.LEFT_EYE_OUTER_CORNER,
      L.LEFT_EYE_INNER_CORNER,
    );
    const leftEyeHeight = distance(L.LEFT_EYE_UPPER_LID, L.LEFT_EYE_LOWER_LID);
    const leftEyeAspect = leftEyeWidth ? leftEyeHeight / leftEyeWidth : 0;

    const eyeAspectRatio = Math.max(0.2, (rightEyeAspect + leftEyeAspect) / 2);

    return {
      metrics: {
        canthalTilt,
        jawWidth: jawDistance / faceHeight,
        symmetry,
        midfaceRatio: Math.abs(y[L.UPPER_LIP_CENTER] - eyeLineY) / faceHeight,
        cheekboneWidth: jawDistance ? faceWidth / jawDistance : 0,
        eyeAspectRatio,
        eyeSpacing:
          distance(L.RIGHT_EYE_INNER_CORNER, L.LEFT_EYE_INNER_CORNER) /
          faceWidth,
        faceWidth,
        faceHeight,
        headRoll,
      },
      bounds: {
        minX,
        minY,
        maxX,
        maxY,
        width: Math.max(0, maxX - minX),
        height: Math.max(0, maxY - minY),
        centerX: (minX + maxX) / 2,
        centerY: (minY + maxY) / 2,
      },
    };
  }
}

function motionDelta(
  landmarks: NormalizedLandmark[],
  previous: NormalizedLandmark[] | null,
): number | null {
  if (!previous || previous.length <= 454) return null;
  let total = 0,
    count = 0;
  for (const index of MOTION_POINTS) {
    if (!landmarks[index] || !previous[index]) continue;
    total += distance(landmarks[index], previous[index]);
    count++;
  }
  return count ? total / count : null;
}

export function validateLandmarks(
  landmarks: NormalizedLandmark[],
  previous: NormalizedLandmark[] | null,
  aspect: number,
  bounds: Bounds,
  config: ValidationConfig,
): Validation {
  const reasons: string[] = [];
  let confidence = 1;

  const centerOffset = Math.max(
    Math.abs(bounds.centerX - 0.5),
    Math.abs(bounds.centerY - 0.5),
  );
  if (centerOffset > config.center[0]) reasons.push("Center face more");
  confidence -= 0.18 * ramp(centerOffset, ...config.center);

  if (
    config.minEdgeMargin !== undefined &&
    Math.min(bounds.minX, bounds.minY, 1 - bounds.maxX, 1 - bounds.maxY) <
      config.minEdgeMargin
  ) {
    confidence -= 0.18;
    reasons.push("Center face more");
  }

  const boxRatio = Math.max(bounds.width * aspect, bounds.height);
  if (boxRatio < config.faceSize[0] || boxRatio > config.faceSize[1]) {
    confidence -= 0.22;
    reasons.push(
      boxRatio < config.faceSize[0] ? "Move closer" : "Move farther",
    );
  }

  // Pose penalties: 2D yaw, z-depth yaw, pitch, then roll.
  const faceWidth = Math.abs(
    landmarks[L.LEFT_FACE_OUTERMOST].x - landmarks[L.RIGHT_FACE_OUTERMOST].x,
  );
  const faceHeight = Math.abs(
    landmarks[L.CHIN_BOTTOM].y - landmarks[L.FOREHEAD_CENTER].y,
  );
  const penalize = (
    value: number,
    range: Range,
    weight: number,
    warning: string,
  ) => {
    if (value > range[0]) reasons.push(warning);
    confidence -= weight * ramp(value, ...range);
  };
  const yaw = Math.abs(
    faceWidth
      ? (landmarks[L.NOSE_TIP].x -
          (landmarks[L.RIGHT_FACE_OUTERMOST].x +
            landmarks[L.LEFT_FACE_OUTERMOST].x) /
            2) /
          faceWidth
      : 0,
  );
  const depthYaw = Math.abs(
    ((landmarks[L.RIGHT_FACE_OUTERMOST].z ?? 0) -
      (landmarks[L.LEFT_FACE_OUTERMOST].z ?? 0)) *
      1.5,
  );

  const pitch = Math.abs(
    (faceHeight
      ? (landmarks[L.NOSE_TIP].y - landmarks[L.FOREHEAD_CENTER].y) / faceHeight
      : 0.5) - 0.5,
  );
  penalize(yaw, config.yaw, 0.22, "Face camera straight on");
  penalize(depthYaw, config.depthYaw, 0.18, "Face camera straight on");
  penalize(pitch, config.pitch, 0.22, "Face camera straight on");
  penalize(
    Math.abs(
      angle(
        landmarks[L.RIGHT_EYE_OUTER_CORNER],
        landmarks[L.LEFT_EYE_OUTER_CORNER],
      ) * RAD_TO_DEG,
    ),
    config.roll,
    0.14,
    "Hold phone level",
  );

  // Motion compares nine stable landmarks with the previous frame.
  const motion = motionDelta(landmarks, previous);
  if (motion !== null) {
    if (motion > config.motion[0]) reasons.push("Hold still");
    confidence -= 0.2 * ramp(motion, ...config.motion);
  }

  confidence = clamp(confidence, 0, 1);
  const uniqueReasons = [...new Set(reasons)];

  return {
    confidence,
    reasons: uniqueReasons,
    status: validationStatus(confidence, uniqueReasons, config.confidence),
  };
}

function validationStatus(
  confidence: number,
  reasons: string[],
  [perfect, usable]: readonly [perfect: number, usable: number],
) {
  return confidence >= perfect && !reasons.length
    ? "perfect"
    : confidence >= usable
      ? "warning"
      : "lost";
}

/** Converts raw ratios to the seven weighted 0..10 component scores. */
export function scoreComponents(
  metrics: FaceMetrics,
  midfaceBand: readonly [number, number, number, number],
) {
  const subScores: SubScores = {
    eyes: bandScore(metrics.canthalTilt, BANDS.eyes),
    jaw: bandScore(metrics.jawWidth, BANDS.jaw),
    symmetry: clamp(metrics.symmetry, 0, 100) / 10,
    midface: bandScore(metrics.midfaceRatio, midfaceBand),
    cheekbone: bandScore(metrics.cheekboneWidth, BANDS.cheekbone),
    eyeAspect: bandScore(metrics.eyeAspectRatio, BANDS.eyeAspect),
    spacing: bandScore(metrics.eyeSpacing, BANDS.eyeSpacing),
    harmony: 0,
  };
  subScores.harmony = round(
    0.18 * subScores.jaw +
      0.24 * subScores.midface +
      0.18 * subScores.cheekbone +
      0.16 * subScores.eyeAspect +
      0.24 * subScores.spacing,
    1,
  );
  const weighted =
    0.12 * subScores.eyes +
    0.14 * subScores.jaw +
    0.24 * subScores.symmetry +
    0.14 * subScores.midface +
    0.1 * subScores.cheekbone +
    0.08 * subScores.eyeAspect +
    0.18 * subScores.harmony;
  return { subScores, weighted };
}

/** Shapes either site's result into the common UI payload. */
export function makePayload(
  method: ScorePayload["method"],
  overall: number,
  validation: Validation,
  qualityMultiplier: number,
  metrics: FaceMetrics,
  subScores: SubScores,
  extra: Record<string, unknown> = {},
): ScorePayload {
  const rounded = <T extends object>(values: T, places: number) =>
    Object.fromEntries(
      Object.entries(values).map(([key, value]) => [
        key,
        round(value as number, places),
      ]),
    ) as T;
  return {
    method,
    overall,
    faceStatus: validation.status,
    isFaceStraight: validation.status !== "lost",
    scoringConfidence: round(validation.confidence),
    scoringWarnings: validation.reasons,
    qualityMultiplier: round(qualityMultiplier),
    metrics: rounded(metrics, 3),
    subScores: rounded(subScores, 1),
    targets: TARGETS,
    ...extra,
  };
}
