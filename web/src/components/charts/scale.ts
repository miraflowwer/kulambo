const NICE_STEPS = [1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10];

export function niceMax(value: number): number {
  if (value <= 0) return 100;
  const padded = value * 1.08;
  const magnitude = 10 ** Math.floor(Math.log10(padded));
  const step = NICE_STEPS.find((candidate) => padded / magnitude <= candidate) ?? 10;
  return step * magnitude;
}

export function linePath(coords: ReadonlyArray<readonly [number, number] | null>): string {
  let path = "";
  let penDown = false;
  for (const point of coords) {
    if (!point) {
      penDown = false;
      continue;
    }
    path += `${penDown ? "L" : "M"}${point[0].toFixed(1)} ${point[1].toFixed(1)}`;
    penDown = true;
  }
  return path;
}

/** Pushes labels apart by at least `gap` while keeping them between `min` and `max`. */
export function spreadLabels(positions: readonly number[], gap: number, min: number, max: number): number[] {
  const order = positions.map((y, index) => ({ y, index })).sort((a, b) => a.y - b.y);
  order.forEach((item, i) => {
    item.y = Math.max(item.y, i === 0 ? min : order[i - 1].y + gap);
  });
  for (let i = order.length - 1; i >= 0; i -= 1) {
    const ceiling = i === order.length - 1 ? max : order[i + 1].y - gap;
    order[i].y = Math.min(order[i].y, ceiling);
  }
  const result = new Array<number>(positions.length);
  for (const item of order) result[item.index] = item.y;
  return result;
}
