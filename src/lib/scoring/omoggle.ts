import { NormalizedLandmark } from "@mediapipe/tasks-vision";
import {
  createLandmarkProcessor,
  makePayload,
  scoreComponents,
  validateLandmarks,
  type Scorer,
  type ValidationConfig,
} from "./common";

import { clamp } from "./math";

const MIDFACE_BAND = [0.27, 0.34, 0.2, 0.43] as const;
const TOP_END_REMAP = [
  [9.2, 9.2],
  [9.3, 9.4],
  [9.5, 9.6],
  [9.7, 9.7],
  [10, 9.8],
] as const;
const VALIDATION: ValidationConfig = {
  yaw: [0.085, 0.19],
  depthYaw: [0.12, 0.3],
  pitch: [0.1, 0.24],
  roll: [9, 28],
  center: [0.1, 0.24],
  faceSize: [0.16, 0.78],
  motion: [0.026, 0.07],
  confidence: [0.82, 0.38],
};

function multiplier(confidence: number): number {
  // Omoggle smoothly fades confidence from 1.0 to 0.2.
  const [perfect, usable] = VALIDATION.confidence;
  return confidence >= perfect
    ? 1
    : confidence >= usable
      ? 0.6 + ((confidence - usable) / (perfect - usable)) * 0.4
      : 0.2 + 0.4 * (usable > 0 ? confidence / usable : 0);
}
function remap(score: number): number {
  // Omoggle compresses only the very top end of its score range.
  if (score <= TOP_END_REMAP[0][0]) return score;
  for (let index = 1; index < TOP_END_REMAP.length; index++) {
    const [x0, y0] = TOP_END_REMAP[index - 1],
      [x1, y1] = TOP_END_REMAP[index];
    if (score <= x1) return y0 + ((score - x0) * (y1 - y0)) / (x1 - x0);
  }
  return TOP_END_REMAP.at(-1)![1];
}

export function createOmoggleScorer(): Scorer {
  let previous: NormalizedLandmark[] | null = null;
  const { process } = createLandmarkProcessor();
  return {
    compute(landmarks, videoWidth, videoHeight) {
      if (!landmarks || landmarks.length < 468) {
        previous = null;
        return null;
      }
      // Common code extracts all geometry in one pass.
      const frame = process(
        landmarks,
        videoHeight > 0 ? videoWidth / videoHeight : 1,
      );
      if (!frame) return null;
      const validation = validateLandmarks(
        landmarks,
        previous,
        videoWidth,
        videoHeight,
        frame.bounds,
        VALIDATION,
        {
          minEdgeMargin: 0.005,
        },
      );
      previous = landmarks;
      const { subScores, weighted } = scoreComponents(
          frame.metrics,
          MIDFACE_BAND,
        ),
        qualityMultiplier = multiplier(validation.confidence);
      const overall =
        Math.round(clamp(remap(weighted * qualityMultiplier), 3.1, 10) * 10) /
        10;
      return makePayload(
        "omoggle",
        overall,
        validation,
        qualityMultiplier,
        frame.metrics,
        subScores,
      );
    },
    reset() {
      previous = null;
    },
  };
}
