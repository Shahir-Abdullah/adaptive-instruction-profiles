import { useEffect, useState } from "react";

const cache = new Map<string, Promise<unknown>>();

export function loadJson<T>(path: string): Promise<T> {
  const url = `${import.meta.env.BASE_URL}${path}`;
  if (!cache.has(url)) {
    cache.set(url, fetch(url).then((r) => {
      if (!r.ok) throw new Error(`${r.status} loading ${path}`);
      return r.json();
    }));
  }
  return cache.get(url) as Promise<T>;
}

export function useJson<T>(path: string): { data: T | null; error: string | null } {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    loadJson<T>(path).then((d) => live && setData(d)).catch((e) => live && setError(String(e)));
    return () => { live = false; };
  }, [path]);
  return { data, error };
}

export const fmt = {
  pct: (x: number, d = 0) => `${(x * 100).toFixed(d)}%`,
  num: (x: number, d = 2) => (x === null || x === undefined || Number.isNaN(x) ? "–" : x.toFixed(d)),
  int: (x: number) => Math.round(x).toLocaleString(),
};
