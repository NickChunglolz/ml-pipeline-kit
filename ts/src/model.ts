// Zero-dep LightGBM-JSON inference. Pair with python/train_lgb.py — the JSON
// schema is the contract. Works in Bun, Node 20+, and any modern bundler.
//
// Hot loop:
//   const m = await loadModel("data/model.json");
//   const idx = m!.newIndexer(mySchema);
//   for (const row of rows) {
//     const p = m!.scoreOrdered(row, idx);
//   }
//
// One-off:
//   const p = m!.score({ x1: 0.4, x2: 1.2 });

import { readFile } from "node:fs/promises";

export interface Tree {
  feature: number[];
  threshold: number[];
  left: number[];
  right: number[];
  value: number[];
}

export interface Calibration {
  x: number[];
  y: number[];
}

export interface ModelJSON {
  type: string;
  features: string[];
  init_score: number;
  learning_rate: number;
  trees: Tree[];
  cv_auc_mean?: number;
  cv_auc_folds?: number[];
  n_rows?: number;
  pos_rate?: number;
  calibration?: Calibration;
}

export type Indexer = number[];

export class Model {
  readonly type: string;
  readonly features: string[];
  readonly initScore: number;
  readonly learningRate: number;
  readonly trees: Tree[];
  readonly cvAUCMean: number;
  readonly cvAUCFolds: number[];
  readonly nRows: number;
  readonly posRate: number;
  readonly calibration: Calibration | null;

  constructor(json: ModelJSON) {
    if (!json.trees?.length) throw new Error("model has no trees");
    this.type = json.type;
    this.features = json.features;
    this.initScore = json.init_score;
    this.learningRate = json.learning_rate;
    this.trees = json.trees;
    this.cvAUCMean = json.cv_auc_mean ?? 0;
    this.cvAUCFolds = json.cv_auc_folds ?? [];
    this.nRows = json.n_rows ?? 0;
    this.posRate = json.pos_rate ?? 0;
    this.calibration = json.calibration ?? null;
  }

  // Easy API: pass a map of all available features by name. Missing features
  // default to 0 (matches LightGBM's default direction for NaN).
  score(features: Record<string, number>): number {
    const picked = this.features.map((n) => features[n] ?? 0);
    return this.#scorePicked(picked);
  }

  // Precompute positions of the model's features within a caller-defined
  // schema. Reuse the returned Indexer across many scoreOrdered calls.
  newIndexer(schema: string[]): Indexer {
    const pos = new Map<string, number>();
    schema.forEach((n, i) => pos.set(n, i));
    const idx: Indexer = [];
    for (const n of this.features) {
      const j = pos.get(n);
      if (j === undefined) {
        throw new Error(`model needs feature ${JSON.stringify(n)} which is missing from schema`);
      }
      idx.push(j);
    }
    return idx;
  }

  // Score a feature vector laid out in the caller's schema order. idx must
  // have been built from that same schema via newIndexer.
  scoreOrdered(raw: number[], idx: Indexer): number {
    const picked = idx.map((j) => raw[j]);
    return this.#scorePicked(picked);
  }

  #scorePicked(picked: number[]): number {
    let z = this.initScore;
    for (const t of this.trees) z += this.learningRate * evalTree(t, picked);
    const p = 1 / (1 + Math.exp(-z));
    return this.calibration ? applyCalibration(this.calibration, p) : p;
  }
}

function evalTree(t: Tree, x: number[]): number {
  let i = 0;
  while (t.feature[i] >= 0) {
    const f = t.feature[i];
    i = x[f] <= t.threshold[i] ? t.left[i] : t.right[i];
  }
  return t.value[i];
}

function applyCalibration(c: Calibration, p: number): number {
  if (!c.x.length) return p;
  if (p <= c.x[0]) return c.y[0];
  const n = c.x.length;
  if (p >= c.x[n - 1]) return c.y[n - 1];
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (c.x[mid] <= p) lo = mid;
    else hi = mid;
  }
  const dx = c.x[hi] - c.x[lo];
  if (dx === 0) return c.y[lo];
  const t = (p - c.x[lo]) / dx;
  return c.y[lo] + t * (c.y[hi] - c.y[lo]);
}

// Load a trained model from disk. Returns null if the file doesn't exist —
// callers can treat that as "no model trained yet".
export async function loadModel(path: string): Promise<Model | null> {
  let raw: string;
  try {
    raw = await readFile(path, "utf8");
  } catch (e: unknown) {
    if (e instanceof Error && (e as NodeJS.ErrnoException).code === "ENOENT") return null;
    throw e;
  }
  return new Model(JSON.parse(raw) as ModelJSON);
}
