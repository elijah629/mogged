import assert from "node:assert/strict";
import test from "node:test";
import type { Matrix, NormalizedLandmark } from "@mediapipe/tasks-vision";

import { estimatePose } from "./session";

const degreesToRadians = Math.PI / 180;

function rotationMatrix(yaw: number, pitch: number): Matrix {
  const y = yaw * degreesToRadians;
  const x = pitch * degreesToRadians;
  const cosY = Math.cos(y);
  const sinY = Math.sin(y);
  const cosX = Math.cos(x);
  const sinX = Math.sin(x);

  // Column-major R = Ry(yaw) * Rx(pitch), matching MediaPipe MatrixData.
  return {
    rows: 4,
    columns: 4,
    data: [
      cosY,
      0,
      -sinY,
      0,
      sinY * sinX,
      cosX,
      cosY * sinX,
      0,
      sinY * cosX,
      -sinX,
      cosY * cosX,
      0,
      0,
      0,
      0,
      1,
    ],
  };
}

test("estimates yaw and pitch from MediaPipe transformation matrix", () => {
  const pose = estimatePose([], rotationMatrix(-24, 11));

  assert.ok(Math.abs(pose.yaw - -24) < 0.001);
  assert.ok(Math.abs(pose.pitch - 11) < 0.001);
});

test("distinguishes up and down pitch", () => {
  const up = estimatePose([], rotationMatrix(0, -11));
  const down = estimatePose([], rotationMatrix(0, 11));

  assert.ok(up.pitch < 0);
  assert.ok(down.pitch > 0);
});

test("falls back to landmark pose when matrix is unavailable", () => {
  const landmarks = Array.from(
    { length: 468 },
    () => ({ x: 0.5, y: 0.5, z: 0 }) satisfies NormalizedLandmark,
  );
  landmarks[10] = { x: 0.5, y: 0.2, z: 0 };
  landmarks[152] = { x: 0.5, y: 0.8, z: 0 };
  landmarks[234] = { x: 0.3, y: 0.5, z: 0 };
  landmarks[454] = { x: 0.7, y: 0.5, z: 0 };

  const pose = estimatePose(landmarks);
  assert.ok(Math.abs(pose.yaw) < 0.001);
  assert.ok(Math.abs(pose.pitch) < 0.001);
});
