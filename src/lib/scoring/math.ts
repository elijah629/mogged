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
