// Fuzzy C-means membership formula — must match src/aip/fcm.py exactly.
//   u_j = 1 / sum_k (d_j / d_k)^(2/(m-1))
const EPS = 1e-10;

export function sqDist(a: number[], b: number[]): number {
  let s = 0;
  for (let j = 0; j < a.length; j++) s += (a[j] - b[j]) ** 2;
  return s;
}

export function memberships(z: number[], centers: number[][], m: number): number[] {
  const inv = centers.map((c) => Math.max(sqDist(z, c), EPS) ** (-1 / (m - 1)));
  const total = inv.reduce((a, b) => a + b, 0);
  return inv.map((v) => v / total);
}

export function nearestDistance(z: number[], centers: number[][]): number {
  return Math.sqrt(Math.min(...centers.map((c) => sqDist(z, c))));
}
