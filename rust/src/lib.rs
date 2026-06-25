//! Zero-overhead LightGBM-JSON inference. Pair with python/train_lgb.py — the
//! JSON schema is the contract.
//!
//! # Hot loop
//! ```no_run
//! use ml_pipeline_kit::Model;
//! let m = Model::load("data/model.json").unwrap().unwrap();
//! let schema = vec!["x1".to_string(), "x2".to_string(), "x3".to_string()];
//! let idx = m.new_indexer(&schema).unwrap();
//! for row in &[[0.4, 1.2, 0.7]] {
//!     let _p = m.score_ordered(row, &idx);
//! }
//! ```
//!
//! # One-off
//! ```no_run
//! use std::collections::HashMap;
//! use ml_pipeline_kit::Model;
//! let m = Model::load("data/model.json").unwrap().unwrap();
//! let mut feats = HashMap::new();
//! feats.insert("x1".to_string(), 0.4);
//! let _p = m.score(&feats);
//! ```

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader};
use std::path::Path;

/// One decision tree as parallel arrays. `feature[i] == -1` marks a leaf.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tree {
    pub feature: Vec<i32>,
    pub threshold: Vec<f64>,
    pub left: Vec<i32>,
    pub right: Vec<i32>,
    pub value: Vec<f64>,
}

impl Tree {
    fn eval(&self, x: &[f64]) -> f64 {
        let mut i = 0usize;
        while self.feature[i] >= 0 {
            let f = self.feature[i] as usize;
            i = if x[f] <= self.threshold[i] {
                self.left[i] as usize
            } else {
                self.right[i] as usize
            };
        }
        self.value[i]
    }
}

/// Isotonic-regression map fit on out-of-fold CV predictions. Piecewise-linear
/// interpolation between sorted knots; clipped outside `[x[0], x[-1]]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Calibration {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
}

impl Calibration {
    fn apply(&self, p: f64) -> f64 {
        if self.x.is_empty() {
            return p;
        }
        if p <= self.x[0] {
            return self.y[0];
        }
        let n = self.x.len();
        if p >= self.x[n - 1] {
            return self.y[n - 1];
        }
        let (mut lo, mut hi) = (0usize, n - 1);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if self.x[mid] <= p {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let dx = self.x[hi] - self.x[lo];
        if dx == 0.0 {
            return self.y[lo];
        }
        let t = (p - self.x[lo]) / dx;
        self.y[lo] + t * (self.y[hi] - self.y[lo])
    }
}

/// JSON shape written by train_lgb.py.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Model {
    #[serde(rename = "type")]
    pub model_type: String,
    pub features: Vec<String>,
    pub init_score: f64,
    pub learning_rate: f64,
    pub trees: Vec<Tree>,
    #[serde(default)]
    pub cv_auc_mean: f64,
    #[serde(default)]
    pub cv_auc_folds: Vec<f64>,
    #[serde(default)]
    pub n_rows: usize,
    #[serde(default)]
    pub pos_rate: f64,
    #[serde(default)]
    pub calibration: Option<Calibration>,
}

#[derive(Debug)]
pub enum LoadError {
    Io(io::Error),
    Json(serde_json::Error),
    Empty,
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Io(e) => write!(f, "io: {e}"),
            LoadError::Json(e) => write!(f, "json: {e}"),
            LoadError::Empty => write!(f, "model has no trees"),
        }
    }
}

impl std::error::Error for LoadError {}

/// Precomputed positions of model features within a caller-supplied schema.
/// Build once with `Model::new_indexer`, reuse across calls.
pub type Indexer = Vec<usize>;

impl Model {
    /// Load a trained model from disk. Returns `Ok(None)` if the file doesn't
    /// exist — callers can treat that as "no model trained yet".
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Option<Self>, LoadError> {
        let f = match File::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(LoadError::Io(e)),
        };
        let m: Model = serde_json::from_reader(BufReader::new(f)).map_err(LoadError::Json)?;
        if m.trees.is_empty() {
            return Err(LoadError::Empty);
        }
        Ok(Some(m))
    }

    /// Easy API: pass a map of all available features by name. Missing
    /// features default to 0 (matches LightGBM's default direction for NaN).
    pub fn score(&self, features: &HashMap<String, f64>) -> f64 {
        let picked: Vec<f64> = self
            .features
            .iter()
            .map(|n| *features.get(n).unwrap_or(&0.0))
            .collect();
        self.score_picked(&picked)
    }

    /// Build an `Indexer` for a caller-defined schema (the full ordered
    /// feature list the caller assembles each row in). Errors if any of the
    /// model's required features are missing from the schema.
    pub fn new_indexer(&self, schema: &[String]) -> Result<Indexer, String> {
        let pos: HashMap<&str, usize> = schema
            .iter()
            .enumerate()
            .map(|(i, n)| (n.as_str(), i))
            .collect();
        self.features
            .iter()
            .map(|n| {
                pos.get(n.as_str())
                    .copied()
                    .ok_or_else(|| format!("model needs feature {n:?} which is missing from schema"))
            })
            .collect()
    }

    /// Score a feature vector laid out in the caller's schema order. `idx`
    /// must have been built from that same schema via `new_indexer`.
    pub fn score_ordered(&self, raw: &[f64], idx: &Indexer) -> f64 {
        let picked: Vec<f64> = idx.iter().map(|&j| raw[j]).collect();
        self.score_picked(&picked)
    }

    fn score_picked(&self, picked: &[f64]) -> f64 {
        let mut z = self.init_score;
        for t in &self.trees {
            z += self.learning_rate * t.eval(picked);
        }
        let p = 1.0 / (1.0 + (-z).exp());
        match &self.calibration {
            Some(c) => c.apply(p),
            None => p,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_leaf_model() -> Model {
        Model {
            model_type: "gbm".into(),
            features: vec!["x".into()],
            init_score: 0.0,
            learning_rate: 1.0,
            trees: vec![Tree {
                feature: vec![-1],
                threshold: vec![0.0],
                left: vec![-1],
                right: vec![-1],
                value: vec![0.0],
            }],
            cv_auc_mean: 0.0,
            cv_auc_folds: vec![],
            n_rows: 0,
            pos_rate: 0.0,
            calibration: None,
        }
    }

    #[test]
    fn score_zero_weights_gives_half() {
        let m = one_leaf_model();
        let mut f = HashMap::new();
        f.insert("x".into(), 42.0);
        let p = m.score(&f);
        assert!((p - 0.5).abs() < 1e-9, "got {p}");
    }

    #[test]
    fn score_ordered_matches_score() {
        let m = Model {
            model_type: "gbm".into(),
            features: vec!["b".into(), "a".into()], // model wants b then a
            init_score: 0.1,
            learning_rate: 1.0,
            trees: vec![Tree {
                feature: vec![0, -1, -1], // split on b
                threshold: vec![0.5, 0.0, 0.0],
                left: vec![1, -1, -1],
                right: vec![2, -1, -1],
                value: vec![0.0, -1.0, 1.0],
            }],
            cv_auc_mean: 0.0,
            cv_auc_folds: vec![],
            n_rows: 0,
            pos_rate: 0.0,
            calibration: None,
        };
        let schema = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let idx = m.new_indexer(&schema).unwrap();
        let raw = [99.0, 0.8, 7.0];
        let ordered = m.score_ordered(&raw, &idx);

        let mut named = HashMap::new();
        named.insert("a".into(), 99.0);
        named.insert("b".into(), 0.8);
        named.insert("c".into(), 7.0);
        let named = m.score(&named);

        assert!((ordered - named).abs() < 1e-12, "{ordered} vs {named}");
    }

    #[test]
    fn new_indexer_missing_feature_errors() {
        let m = Model {
            model_type: "gbm".into(),
            features: vec!["missing".into()],
            init_score: 0.0,
            learning_rate: 1.0,
            trees: vec![Tree {
                feature: vec![-1],
                threshold: vec![0.0],
                left: vec![-1],
                right: vec![-1],
                value: vec![0.0],
            }],
            cv_auc_mean: 0.0,
            cv_auc_folds: vec![],
            n_rows: 0,
            pos_rate: 0.0,
            calibration: None,
        };
        let schema = vec!["present".to_string()];
        assert!(m.new_indexer(&schema).is_err());
    }

    #[test]
    fn calibration_apply() {
        let c = Calibration {
            x: vec![0.1, 0.4, 0.8],
            y: vec![0.05, 0.6, 0.9],
        };
        let cases = [
            (0.0, 0.05),
            (0.1, 0.05),
            (0.25, 0.325),
            (0.4, 0.6),
            (0.6, 0.75),
            (1.0, 0.9),
        ];
        for (input, want) in cases {
            let got = c.apply(input);
            assert!((got - want).abs() < 1e-9, "apply({input})={got} want {want}");
        }
    }

    #[test]
    fn load_missing_file_returns_none() {
        let r = Model::load("/nonexistent/model.json").expect("should not error");
        assert!(r.is_none());
    }
}
