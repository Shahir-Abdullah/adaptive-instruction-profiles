// log1p -> z-score, using the training statistics exported from Python.
import type { Preproc } from "./types";

export function zscore(value: number, column: string, pre: Preproc): number {
  const j = pre.columns.indexOf(column);
  if (j < 0) throw new Error(`unknown column ${column}`);
  const x = pre.log_columns.includes(column) ? Math.log1p(Math.max(value, 0)) : value;
  return (x - pre.mean[j]) / pre.scale[j];
}

export function unscale(z: number, column: string, pre: Preproc): number {
  const j = pre.columns.indexOf(column);
  const x = z * pre.scale[j] + pre.mean[j];
  return pre.log_columns.includes(column) ? Math.expm1(x) : x;
}
