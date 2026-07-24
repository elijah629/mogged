import assert from "node:assert/strict";
import test from "node:test";

import { scoreCanonicalFace68 } from "./math";

const SYMMETRY_PAIRS = [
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

function symmetricFace() {
  const points = new Float64Array(68 * 3);
  for (const [pairIndex, [right, left]] of SYMMETRY_PAIRS.entries()) {
    const x = 2 + (pairIndex % 7);
    const y = (pairIndex % 11) - 5;
    const z = (pairIndex % 5) - 2;
    setPoint(points, right, -x, y, z);
    setPoint(points, left, x, y, z);
  }
  setPoint(points, 8, 0, -8, 1);
  setPoint(points, 27, 0, 5, 3);
  setPoint(points, 28, 0, 4, 4);
  setPoint(points, 29, 0, 3, 5);
  setPoint(points, 30, 0, 1, 7);
  setPoint(points, 33, 0, -1, 6);
  setPoint(points, 51, 0, -3, 4);
  setPoint(points, 57, 0, -5, 2);
  return points;
}

function setPoint(
  points: Float64Array,
  point: number,
  x: number,
  y: number,
  z: number,
) {
  points[point * 3] = x;
  points[point * 3 + 1] = y;
  points[point * 3 + 2] = z;
}

test("canonical 3D symmetry ignores translation and scale", () => {
  const points = symmetricFace();
  const transformed = Float64Array.from(points, (value, index) => {
    const translation = index % 3 === 0 ? 120 : index % 3 === 1 ? -40 : 9;
    return value * 3.5 + translation;
  });

  assert.equal(scoreCanonicalFace68(points).symmetry3d, 10);
  assert.equal(scoreCanonicalFace68(transformed).symmetry3d, 10);
});

test("canonical 3D symmetry penalizes bilateral residuals", () => {
  const points = symmetricFace();
  for (const [, left] of SYMMETRY_PAIRS) {
    points[left * 3 + 1] += 3;
  }

  assert.ok(scoreCanonicalFace68(points).symmetry3d < 5);
});
