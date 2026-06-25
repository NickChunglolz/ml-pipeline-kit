"""
LightGBM variant of train.py. Same CSV → same model.json schema.
Tries to beat sklearn GBM by ~0.005-0.010 on the same data.

Tree export: LightGBM bakes the shrinkage_rate into leaf values, so we set
learning_rate=1.0 in the output JSON. The Go inference (z += lr * tree_eval)
is then correct as long as it multiplies by 1.0.
"""

import argparse
import json
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit


def convert_tree(node):
    """LightGBM nested tree → parallel arrays matching our Go schema."""
    feat, thr, left, right, value = [], [], [], [], []

    def walk(n):
        idx = len(feat)
        if "leaf_value" in n:
            feat.append(-1); thr.append(0.0); left.append(-1); right.append(-1)
            value.append(float(n["leaf_value"]))
            return idx
        feat.append(int(n["split_feature"])); thr.append(float(n["threshold"]))
        left.append(-1); right.append(-1); value.append(0.0)  # placeholders
        l = walk(n["left_child"]); r = walk(n["right_child"])
        left[idx] = l; right[idx] = r
        return idx

    walk(node)
    return {"feature": feat, "threshold": thr, "left": left, "right": right, "value": value}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/training.csv")
    ap.add_argument("--out", default="data/model.json")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--max-depth", type=int, default=4)
    ap.add_argument("--num-leaves", type=int, default=31)
    ap.add_argument("--learning-rate", type=float, default=0.05)
    ap.add_argument("--bagging-fraction", type=float, default=0.7)
    ap.add_argument("--feature-fraction", type=float, default=1.0)
    ap.add_argument("--min-data-in-leaf", type=int, default=50)
    ap.add_argument("--reg-alpha", type=float, default=0.0)
    ap.add_argument("--reg-lambda", type=float, default=0.0)
    ap.add_argument("--drop", default="", help="comma-separated feature names to exclude")
    args = ap.parse_args()

    df = pd.read_csv(args.csv).sort_values(["date", "symbol"]).reset_index(drop=True)
    cols = df.columns.tolist()
    start, end = cols.index("date") + 1, cols.index("fwd_ret_20d")
    all_features = cols[start:end]
    drop = {s.strip() for s in args.drop.split(",") if s.strip()}
    FEATURES = [f for f in all_features if f not in drop]
    print(f"using {len(FEATURES)} features: {FEATURES}", file=sys.stderr)
    X = df[FEATURES].astype(float).values
    y = df["label"].astype(int).values
    print(f"loaded {len(df):,} rows, {y.mean()*100:.1f}% positive class", file=sys.stderr)

    params = dict(
        objective="binary",
        metric="auc",
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        max_depth=args.max_depth,
        min_data_in_leaf=args.min_data_in_leaf,
        bagging_fraction=args.bagging_fraction,
        bagging_freq=1 if args.bagging_fraction < 1.0 else 0,
        feature_fraction=args.feature_fraction,
        reg_alpha=args.reg_alpha,
        reg_lambda=args.reg_lambda,
        seed=0,
        verbose=-1,
    )

    cv = TimeSeriesSplit(n_splits=args.folds)
    aucs = []
    oof_prob, oof_y = [], []  # accumulate out-of-fold predictions for calibration
    for k, (tr, te) in enumerate(cv.split(X), 1):
        ds_tr = lgb.Dataset(X[tr], y[tr])
        m = lgb.train(params, ds_tr, num_boost_round=args.n_estimators)
        prob = m.predict(X[te])
        auc = roc_auc_score(y[te], prob)
        aucs.append(auc)
        oof_prob.append(prob)
        oof_y.append(y[te])
        print(f"fold {k}: train={len(tr):>6}  test={len(te):>6}  AUC={auc:.3f}", file=sys.stderr)
    print(f"mean AUC: {np.mean(aucs):.3f}  (std {np.std(aucs):.3f})", file=sys.stderr)

    # Isotonic calibration on out-of-fold preds. These are honest because each
    # row's score came from a model that didn't see it. The fitted map then
    # gets serialized as breakpoints; Go does piecewise-linear interp.
    oof_prob = np.concatenate(oof_prob)
    oof_y = np.concatenate(oof_y)
    iso = IsotonicRegression(out_of_bounds="clip").fit(oof_prob, oof_y)
    cal_x = iso.X_thresholds_.tolist()
    cal_y = iso.y_thresholds_.tolist()
    # Calibration sanity: report mean raw vs mean observed across deciles.
    raw_mean = float(oof_prob.mean())
    obs_mean = float(oof_y.mean())
    cal_mean = float(iso.predict(oof_prob).mean())
    print(f"calibration: raw_mean={raw_mean:.3f}  obs_mean={obs_mean:.3f}  cal_mean={cal_mean:.3f}  ({len(cal_x)} knots)",
          file=sys.stderr)

    # Train final model on full data.
    ds_full = lgb.Dataset(X, y)
    booster = lgb.train(params, ds_full, num_boost_round=args.n_estimators)
    dump = booster.dump_model()
    init_score = float(dump.get("init_score", 0.0)) if isinstance(dump.get("init_score"), (int, float)) else 0.0
    # Fall back: re-derive from data prior if init_score isn't on the dump.
    if init_score == 0.0:
        p = float(y.mean())
        init_score = float(np.log(p / (1 - p)))

    trees = [convert_tree(t["tree_structure"]) for t in dump["tree_info"]]
    print(f"\ntrees: {len(trees)}  init_score: {init_score:+.4f}", file=sys.stderr)

    # Feature importance.
    imp = booster.feature_importance(importance_type="gain")
    importances = dict(zip(FEATURES, imp.tolist()))
    total = sum(importances.values()) or 1
    importances = {k: round(v / total, 4) for k, v in importances.items()}
    print("feature importances (normalized gain):", file=sys.stderr)
    for f, v in sorted(importances.items(), key=lambda kv: -kv[1]):
        print(f"  {f:<16} {v:.4f}", file=sys.stderr)

    out = {
        "type": "gbm",
        "features": FEATURES,
        "init_score": round(init_score, 6),
        "learning_rate": 1.0,  # LightGBM bakes shrinkage into leaf values
        "trees": trees,
        "cv_auc_mean": float(round(np.mean(aucs), 4)),
        "cv_auc_folds": [float(round(a, 4)) for a in aucs],
        "n_rows": int(len(df)),
        "pos_rate": float(round(y.mean(), 4)),
        "calibration": {
            "x": [round(v, 6) for v in cal_x],
            "y": [round(v, 6) for v in cal_y],
        },
    }
    with open(args.out, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"\nsaved → {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
