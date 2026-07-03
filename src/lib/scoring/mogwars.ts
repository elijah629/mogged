import { NormalizedLandmark } from "@mediapipe/tasks-vision";
import {
  createLandmarkProcessor,
  makePayload,
  scoreComponents,
  validateLandmarks,
  type FaceMetrics,
  type Scorer,
  type ValidationConfig,
} from "./common";
import { clamp, round } from "./math";

const MIDFACE_BAND = [0.24, 0.37, 0.2, 0.43] as const;
const VALIDATION: ValidationConfig = {
  yaw: [0.06, 0.12],
  depthYaw: [0.09, 0.2],
  pitch: [0.075, 0.15],
  roll: [6, 15],
  center: [0.07, 0.14],
  faceSize: [0.22, 0.68],
  motion: [0.018, 0.04],
  confidence: [0.85, 0.55],
};
const TRAITS = [
  [
    "symmetry",
    "symmetry",
    "Symmetry",
    "Balanced Facial Thirds",
    "Poor Facial Harmony",
  ],
  ["harmony", "harmony", "Harmony", "Forward-Grown Chin", "Recessed Chin"],
  ["jawline", "jaw", "Jawline", "Strong Jawline", "Weak Jawline"],
  ["midface", "midface", "Midface", "Forward Maxilla", "Recessed Maxilla"],
  [
    "canthalTilt",
    "eyes",
    "Canthal Tilt",
    "Positive Canthal Tilt",
    "Negative Canthal Tilt",
  ],
  [
    "cheekbones",
    "cheekbone",
    "Cheekbones",
    "High Cheekbones",
    "Flat Cheekbones",
  ],
  ["eyeAspect", "eyeAspect", "Eye Shape", "Hunter Eyes", "Long Philtrum"],
] as const;

function trimmedMean(values: number[], trim = 0.18): number {
  // Mogwars discards the high and low 18% to damp outlier frames.
  const finite = values.filter(Number.isFinite);
  if (!finite.length) return 0;
  if (finite.length < 5)
    return finite.reduce((a, b) => a + b, 0) / finite.length;
  const sorted = [...finite].sort((a, b) => a - b),
    count = Math.floor(sorted.length * trim),
    kept = sorted.slice(count, sorted.length - count || sorted.length);
  return kept.reduce((a, b) => a + b, 0) / kept.length;
}
class MetricWindow {
  private readonly frames: FaceMetrics[] = [];
  private readonly size: number;
  constructor(size = 30) {
    this.size = size;
  }
  push(metrics: FaceMetrics): void {
    this.frames.push(metrics);
    if (this.frames.length > this.size) this.frames.shift();
  }
  reset(): void {
    this.frames.length = 0;
  }
  get count(): number {
    return this.frames.length;
  }
  aggregate(current: FaceMetrics): FaceMetrics {
    const keys = [
      "canthalTilt",
      "jawWidth",
      "symmetry",
      "midfaceRatio",
      "cheekboneWidth",
      "eyeAspectRatio",
      "eyeSpacing",
    ] as const;
    return {
      ...current,
      ...Object.fromEntries(
        keys.map((key) => [
          key,
          trimmedMean(this.frames.map((frame) => frame[key])),
        ]),
      ),
    } as FaceMetrics;
  }
}

export function createMogwarsScorer(): Scorer {
  let previous: NormalizedLandmark[] | null = null;
  const { process } = createLandmarkProcessor(),
    win = new MetricWindow(30);
  return {
    compute(landmarks, videoWidth, videoHeight, faceCount = landmarks ? 1 : 0) {
      if (!landmarks || landmarks.length < 468) {
        win.reset();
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
          faceCount,
        },
      );
      previous = landmarks;
      const qualityMultiplier =
        // Unlike Omoggle, Mogwars chooses one of three multiplier bands.
        validation.status === "perfect"
          ? 1
          : validation.status === "warning"
            ? clamp(0.45 + 0.35 * validation.confidence, 0.55, 0.78)
            : clamp(0.16 + 0.32 * validation.confidence, 0.16, 0.44);
      win.push(frame.metrics);
      const metrics = win.aggregate(frame.metrics),
        { subScores, weighted } = scoreComponents(metrics, MIDFACE_BAND),
        overall = round(clamp(weighted * qualityMultiplier, 1.1, 10), 1);
      const traits = TRAITS.map(([key, scoreKey, label, strength, flaw]) => ({
        key,
        label,
        strength,
        flaw,
        score: round(subScores[scoreKey], 1),
      }));
      const strongest = traits.reduce((a, b) => (b.score > a.score ? b : a)),
        weakest = traits.reduce((a, b) => (b.score < a.score ? b : a));
      return makePayload(
        "mogwars",
        overall,
        validation,
        qualityMultiplier,
        metrics,
        subScores,
        {
          rollingFrames: win.count,
          wireScore: Math.round(overall * 10),
          traits: traits.map(({ key, label, score }) => ({
            key,
            label,
            score,
          })),
          strength: { key: strongest.key, label: strongest.strength },
          flaw: { key: weakest.key, label: weakest.flaw },
        },
      );
    },
    reset() {
      previous = null;
      win.reset();
    },
  };
}
