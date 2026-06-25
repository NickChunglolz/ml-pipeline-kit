# ml-pipeline-kit

Minimum-viable pipeline for training a LightGBM model in Python and scoring it
from Go. Extracted from `stock-advisor`; project-specific feature engineering
intentionally left out.

## What you get

| Piece | What it does |
|---|---|
| `python/train_lgb.py` | Trains LightGBM with time-series CV. Outputs a JSON model + isotonic calibration. |
| `scripts/sweep_lgb.sh` | Runs a hand-picked HP grid over the trainer; prints sorted AUCs. |
| `scripts/train_all.sh` | Trains N variants from one CSV via `--drop` lists. |
| `go/model.go` | Go inference. Zero deps. |
| `rust/src/lib.rs` | Rust inference. `serde` + `serde_json` only. |
| `ts/src/model.ts` | TS/JS inference. Zero deps. Runs under Bun and Node 20+. |

All three ports share the same API surface: `Load`/`Score`/`NewIndexer`/`ScoreOrdered`/`Calibration`.

## CSV schema (your responsibility)

The trainer reads any CSV with these requirements:

- A `date` column (used only for ordering and time-series CV — the trainer takes everything between `date` and `fwd_ret_20d` as feature columns).
- A `label` column with 0/1 binary classification target.
- A `fwd_ret_20d` column that marks the end of the feature region. Doesn't need to be 20-day specifically — any column past the features works as a sentinel.
- Anything between `date` and `fwd_ret_20d` is treated as a feature.

To use a different sentinel, edit `train_lgb.py` lines 60-62.

## JSON model schema (the contract)

What `train_lgb.py` writes and `model.go` reads:

```json
{
  "type": "gbm",
  "features": ["f1", "f2", ...],
  "init_score": -0.97,
  "learning_rate": 1.0,
  "trees": [{"feature": [...], "threshold": [...], "left": [...], "right": [...], "value": [...]}],
  "cv_auc_mean": 0.59,
  "cv_auc_folds": [0.58, 0.61, ...],
  "n_rows": 1465377,
  "pos_rate": 0.27,
  "calibration": {"x": [...], "y": [...]}
}
```

`learning_rate` is `1.0` in the JSON because LightGBM bakes shrinkage into the
leaf values during export. Go just multiplies by 1.

## Typical workflow

```bash
# 1. You produce a training CSV from whatever data sources matter.
# 2. Sweep hyperparameters on the combined feature set:
CSV=data/training.csv bash scripts/sweep_lgb.sh

# 3. Plug winning flags into scripts/train_all.sh and the drop lists, then:
CSV=data/training.csv bash scripts/train_all.sh

# 4. Load + score in Go:
```

**Go:**
```go
m, _ := mlmodel.Load("data/model.json")
p := m.Score(map[string]float64{"f1": 0.4, "f2": 1.2})

idx, _ := m.NewIndexer(mySchema)
for _, row := range rows {
    p := m.ScoreOrdered(row, idx)
}
```

**Rust:**
```rust
use ml_pipeline_kit::Model;
let m = Model::load("data/model.json")?.expect("model not trained");
let p = m.score(&features);

let idx = m.new_indexer(&schema)?;
for row in &rows { let _p = m.score_ordered(row, &idx); }
```

**TS (Bun or Node):**
```ts
import { loadModel } from "ml-pipeline-kit";
const m = await loadModel("data/model.json");
const p = m!.score({ f1: 0.4, f2: 1.2 });

const idx = m!.newIndexer(mySchema);
for (const row of rows) { const p = m!.scoreOrdered(row, idx); }
```

## Variant pattern

`train_all.sh` shows the 3-variant pattern from stock-advisor: same CSV, three
models trained on different feature subsets (via `--drop`). Useful when you
want orthogonal lenses on the same target (e.g., "fundamentals say buy but
technicals say no"). Each variant gets its own `model_*.json`; the application
decides how to combine them.

The single source of truth for "which feature belongs to which variant" is the
bash drop lists. Forgetting to update them = a new feature silently lands in
`combined` only. Either accept that or write a Go-side enum and read it from
both sides.

## What's deliberately NOT included

- **Feature engineering.** Project-specific. Copy stock-advisor's `ml.go` /
  `signal.go` for finance-style examples.
- **CSV assembly.** You decide where features come from.
- **Hex / Fiber / DB layer.** The kit assumes you have an app and just need ML
  scoring inside it.
- **Hyperparameter tuner.** `sweep_lgb.sh` is a grid, not Optuna. If the grid
  isn't enough, swap in your preferred optimizer (it just needs to call the
  trainer with different flags).

## When to extend this kit vs. fork it

Extend if: a second project uses the same JSON schema, same CSV layout, same
trainer flags. Add features additively.

Fork if: you need a different model type (XGBoost, neural net), a different
CSV layout, or per-row weights. The schema isn't versioned — assume the kit
will change shape over time.
