export const RAD_TO_DEG = 180 / Math.PI;

export interface Point {
  x: number;
  y: number;
}

export const distance = (a: Point, b: Point) =>
  Math.hypot(a.x - b.x, a.y - b.y);
export const angle = (a: Point, b: Point) => Math.atan2(b.y - a.y, b.x - a.x);
export const clamp = (value: number, min: number, max: number) =>
  Math.min(max, Math.max(min, value));
export const ramp = (value: number, ideal: number, max: number): number =>
  value <= ideal ? 0 : value >= max ? 1 : (value - ideal) / (max - ideal);
export const rotate = (point: Point, center: Point, radians: number): Point => {
  const cos = Math.cos(radians);
  const sin = Math.sin(radians);
  const dx = point.x - center.x;
  const dy = point.y - center.y;
  return {
    x: center.x + dx * cos - dy * sin,
    y: center.y + dx * sin + dy * cos,
  };
};
export const aspectRatio = (width: number, height: number) =>
  height > 0 ? width / height : 1;
export const imbalance = (center: number, left: number, right: number) =>
  Math.abs(Math.abs(left - center) - Math.abs(right - center));
export const correct = (point: Point, aspect: number): Point => ({
  x: point.x * aspect,
  y: point.y,
});
export const round = (value: number, places = 3): number => {
  const scale = 10 ** places;
  return Math.round(value * scale) / scale;
};
export function mean(values: readonly number[]): number {
  return values.length
    ? values.reduce((total, value) => total + value, 0) / values.length
    : 0;
}
export function median(values: readonly number[]): number {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2
    ? sorted[middle]
    : (sorted[middle - 1] + sorted[middle]) / 2;
}
export function standardDeviation(values: readonly number[]): number {
  if (values.length < 2) return 0;
  const average = mean(values);
  return Math.sqrt(mean(values.map((value) => (value - average) ** 2)));
}
export function bandScore(
  value: number,
  [goodMin, goodMax, floorMin, floorMax]: readonly [
    number,
    number,
    number,
    number,
  ],
): number {
  if (!Number.isFinite(value)) return 0;
  if (value >= goodMin && value <= goodMax) return 10;
  return value < goodMin
    ? clamp(((value - floorMin) / (goodMin - floorMin)) * 10, 0, 10)
    : clamp(((floorMax - value) / (floorMax - goodMax)) * 10, 0, 10);
}

export function scoreCanonicalFace68(points: ArrayLike<number>) {
  if (points.length !== 68 * 3) {
    throw new Error("3D face model returned invalid landmarks.");
  }
  const coordinate = (point: number, axis: number) => points[point * 3 + axis];
  const distance3d = (first: number, second: number) =>
    Math.hypot(
      coordinate(first, 0) - coordinate(second, 0),
      coordinate(first, 1) - coordinate(second, 1),
      coordinate(first, 2) - coordinate(second, 2),
    );
  const faceWidth = Math.max(distance3d(0, 16), 1e-6);
  const upperFaceY = (coordinate(19, 1) + coordinate(24, 1)) / 2;
  const faceHeight = Math.max(Math.abs(coordinate(8, 1) - upperFaceY), 1e-6);
  const centerX = median(
    [8, 27, 28, 29, 30, 33, 51, 57].map((point) => coordinate(point, 0)),
  );
  const symmetryPairs = [
    [0, 16],
    [1, 15],
    [2, 14],
    [3, 13],
    [4, 12],
    [5, 11],
    [6, 10],
    [7, 9],
    [17, 26],
    [18, 25],
    [19, 24],
    [20, 23],
    [21, 22],
    [31, 35],
    [32, 34],
    [36, 45],
    [37, 44],
    [38, 43],
    [39, 42],
    [40, 47],
    [41, 46],
    [48, 54],
    [49, 53],
    [50, 52],
    [55, 59],
    [56, 58],
    [60, 64],
    [61, 63],
    [65, 67],
  ] as const;
  const symmetryResiduals: number[] = [];
  for (const [right, left] of symmetryPairs) {
    symmetryResiduals.push(
      Math.abs(
        Math.abs(coordinate(right, 0) - centerX) -
          Math.abs(coordinate(left, 0) - centerX),
      ) / faceWidth,
      Math.abs(coordinate(right, 1) - coordinate(left, 1)) / faceHeight,
      Math.abs(coordinate(right, 2) - coordinate(left, 2)) / faceWidth,
    );
  }
  const symmetry3d = bandScore(mean(symmetryResiduals), [0, 0.003, 0, 0.035]);
  const browY = (coordinate(19, 1) + coordinate(24, 1)) / 2;
  const middleHeight = Math.abs(coordinate(33, 1) - browY);
  const lowerHeight = Math.max(
    Math.abs(coordinate(8, 1) - coordinate(33, 1)),
    1e-6,
  );
  const verticalBalance = bandScore(
    middleHeight / lowerHeight,
    [0.98, 1.03, 0.84, 1.22],
  );

  const jawWidth = distance3d(4, 12);
  const widthHarmony = bandScore(
    jawWidth / faceWidth,
    [0.785, 0.805, 0.69, 0.9],
  );
  const jawTaper = distance3d(6, 10) / Math.max(jawWidth, 1e-6);
  const chinCentering = Math.abs(coordinate(8, 0) - centerX) / faceWidth;
  const jawStructure = clamp(
    bandScore(jawTaper, [0.63, 0.65, 0.55, 0.75]) * 0.72 +
      bandScore(chinCentering, [0, 0.0025, 0, 0.02]) * 0.28,
    0,
    10,
  );

  const cheekDepth = (coordinate(2, 2) + coordinate(14, 2)) / 2;
  const noseProjection = Math.abs(coordinate(30, 2) - cheekDepth) / faceWidth;
  const chinProjection =
    Math.abs(coordinate(8, 2) - coordinate(57, 2)) / faceWidth;
  const profileBalance = clamp(
    bandScore(noseProjection, [0.745, 0.765, 0.66, 0.86]) * 0.65 +
      bandScore(chinProjection, [0.115, 0.135, 0.06, 0.21]) * 0.35,
    0,
    10,
  );
  return {
    symmetry3d,
    verticalBalance,
    widthHarmony,
    jawStructure,
    profileBalance,
  };
}

export function calibrateEliScore(rawScore: number) {
  return clamp(10 * (clamp(rawScore, 0, 10) / 10) ** 2.2, 0, 10);
}
