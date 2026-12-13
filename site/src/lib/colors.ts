// Validated categorical palette (fixed order; CVD-checked). Each profile name owns one slot,
// so its colour is the same on every chart and never depends on rank.
import { useEffect, useState } from "react";

export const SERIES_LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];
export const SERIES_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"];

export const PROFILE_ORDER = [
  "Engaged achievers",
  "Steady but late",
  "Low-engagement strugglers",
  "Early drop-off risk",
  "Quiet achievers",
  "Active but struggling",
  "Middle of the pack",
];

export function useDark(): boolean {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains("dark"));
  useEffect(() => {
    const obs = new MutationObserver(() => setDark(document.documentElement.classList.contains("dark")));
    obs.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
    return () => obs.disconnect();
  }, []);
  return dark;
}

export function profileColor(name: string, dark = false): string {
  const i = PROFILE_ORDER.indexOf(name);
  return (dark ? SERIES_DARK : SERIES_LIGHT)[i < 0 ? 7 : i];
}

export function setColor(set: string, dark = false): string {
  return (dark ? SERIES_DARK : SERIES_LIGHT)["ABCD".indexOf(set)];
}

export function chartInk(dark: boolean) {
  return dark
    ? { text: "#efefef", text2: "#9c9c9c", grid: "#303030", axis: "#474747", surface: "#191919" }
    : { text: "#191919", text2: "#666666", grid: "#e7e7e7", axis: "#c2c2c2", surface: "#ffffff" };
}

// Sequential blue ramp for heat maps (light -> dark = low -> high).
const SEQ = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"];
export function seqColor(t: number): string {
  const i = Math.round(Math.min(1, Math.max(0, t)) * (SEQ.length - 1));
  return SEQ[i];
}
export function seqTextColor(t: number): string {
  return t > 0.55 ? "#ffffff" : "#191919";
}

// Diverging blue <-> red with a neutral grey midpoint (t in [-1, 1]).
const DIV_NEG = ["#efefef", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be"];
const DIV_POS = ["#efefef", "#fbd5d5", "#f5a9aa", "#f08a8b", "#ec4647", "#c22f30"];
export function divColor(t: number): string {
  const c = Math.min(1, Math.abs(t));
  const ramp = t < 0 ? DIV_NEG : DIV_POS;
  return ramp[Math.round(c * (ramp.length - 1))];
}
export function divTextColor(t: number): string {
  return Math.abs(t) > 0.7 ? "#ffffff" : "#191919";
}
