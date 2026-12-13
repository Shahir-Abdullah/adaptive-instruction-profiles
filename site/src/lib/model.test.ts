// The key rule: Python and TypeScript must give identical memberships, risk and instruction sheets.
// scripts/export_for_web.py writes synthetic students with the Python outputs; we check them here.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { memberships } from "./fcm";
import { predict, sheetFor } from "./model";
import type { DemoInputs, Model } from "./types";

const model: Model = JSON.parse(readFileSync(new URL("../../public/model/model.json", import.meta.url), "utf8"));
const cases: {
  inputs: DemoInputs;
  assignment: { type: "TMA" | "CMA" | "Exam"; difficulty: "easy" | "medium" | "hard"; due_days: number };
  skill_group: number;
  expected: { z: number[]; memberships: number[]; risk: number; outlier: boolean; top_ids: string[]; scores: number[] };
}[] = JSON.parse(readFileSync(new URL("../../public/model/test_vectors.json", import.meta.url), "utf8"));

describe("browser model matches Python", () => {
  it("has test vectors", () => expect(cases.length).toBeGreaterThan(0));

  cases.forEach((c, i) => {
    it(`case ${i} (week ${c.inputs.week})`, () => {
      const wk = model.weeks[String(c.inputs.week)];
      const p = predict(c.inputs, wk);
      p.z.forEach((v, j) => expect(v).toBeCloseTo(c.expected.z[j], 3));
      p.u.forEach((v, j) => expect(v).toBeCloseTo(c.expected.memberships[j], 3));
      expect(p.risk).toBeCloseTo(c.expected.risk, 3);
      expect(p.outlier).toBe(c.expected.outlier);
      const sheet = sheetFor(model, p, c.assignment, c.skill_group);
      expect(sheet.map((s) => s.id)).toEqual(c.expected.top_ids);
      sheet.forEach((s, j) => expect(s.score).toBeCloseTo(c.expected.scores[j], 3));
    });
  });
});

describe("fcm", () => {
  it("memberships sum to one", () => {
    const u = memberships([0.2, -1], [[0, 0], [1, 1], [-1, -2]], 1.5);
    expect(u.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 10);
  });
  it("a point on a centre belongs to it", () => {
    expect(memberships([1, 1], [[0, 0], [1, 1]], 2)[1]).toBeGreaterThan(0.999);
  });
});
