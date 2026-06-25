import { describe, expect, test } from "bun:test";
import { Model, loadModel, type ModelJSON } from "../src/model.ts";

const ONE_LEAF: ModelJSON = {
  type: "gbm",
  features: ["x"],
  init_score: 0,
  learning_rate: 1,
  trees: [{ feature: [-1], threshold: [0], left: [-1], right: [-1], value: [0] }],
};

describe("Model", () => {
  test("zero weights gives 0.5", () => {
    const m = new Model(ONE_LEAF);
    const p = m.score({ x: 42 });
    expect(Math.abs(p - 0.5)).toBeLessThan(1e-9);
  });

  test("scoreOrdered matches score", () => {
    const m = new Model({
      type: "gbm",
      features: ["b", "a"], // model wants b then a
      init_score: 0.1,
      learning_rate: 1,
      trees: [
        {
          feature: [0, -1, -1], // split on b
          threshold: [0.5, 0, 0],
          left: [1, -1, -1],
          right: [2, -1, -1],
          value: [0, -1, 1],
        },
      ],
    });
    const schema = ["a", "b", "c"];
    const idx = m.newIndexer(schema);
    const raw = [99, 0.8, 7];
    const ordered = m.scoreOrdered(raw, idx);
    const named = m.score({ a: 99, b: 0.8, c: 7 });
    expect(Math.abs(ordered - named)).toBeLessThan(1e-12);
  });

  test("newIndexer throws on missing feature", () => {
    const m = new Model({
      ...ONE_LEAF,
      features: ["missing"],
    });
    expect(() => m.newIndexer(["present"])).toThrow();
  });

  test("constructor throws on empty trees", () => {
    expect(() => new Model({ ...ONE_LEAF, trees: [] })).toThrow();
  });
});

describe("Calibration", () => {
  test("piecewise-linear interpolation + clipping", () => {
    const m = new Model({
      ...ONE_LEAF,
      calibration: { x: [0.1, 0.4, 0.8], y: [0.05, 0.6, 0.9] },
    });
    // ONE_LEAF gives raw=0.5; calibration of 0.5 is midpoint between 0.4 (=>0.6) and 0.8 (=>0.9): 0.6 + 0.25*0.3 = 0.675
    const p = m.score({ x: 0 });
    expect(Math.abs(p - 0.675)).toBeLessThan(1e-9);
  });
});

describe("loadModel", () => {
  test("missing file returns null", async () => {
    const r = await loadModel("/nonexistent/model.json");
    expect(r).toBeNull();
  });
});
