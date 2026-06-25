// Package mlmodel is a tiny zero-dependency LightGBM-JSON inference reader.
// Pair with python/train_lgb.py — the JSON schema is the contract.
//
// Hot loop:
//
//	m, _ := mlmodel.Load("data/model.json")
//	idx, _ := m.NewIndexer(mySchema)         // mySchema is the caller's full feature order
//	for _, row := range rows {
//	    p := m.ScoreOrdered(row, idx)
//	}
//
// One-off:
//
//	p := m.Score(map[string]float64{"x1": 0.4, "x2": 1.2, ...})
package mlmodel

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
)

// Tree is one decision tree as parallel arrays (sklearn shape).
// feature=-1 means leaf; otherwise compare x[feature] ≤ threshold → left else right.
type Tree struct {
	Feature   []int     `json:"feature"`
	Threshold []float64 `json:"threshold"`
	Left      []int     `json:"left"`
	Right     []int     `json:"right"`
	Value     []float64 `json:"value"`
}

func (t *Tree) eval(x []float64) float64 {
	i := 0
	for t.Feature[i] >= 0 {
		if x[t.Feature[i]] <= t.Threshold[i] {
			i = t.Left[i]
		} else {
			i = t.Right[i]
		}
	}
	return t.Value[i]
}

// Calibration is the isotonic-regression map fit on out-of-fold CV
// predictions. Inputs (X) and outputs (Y) are sorted-ascending knots; apply()
// is piecewise-linear interpolation with clipping outside [X[0], X[-1]].
type Calibration struct {
	X []float64 `json:"x"`
	Y []float64 `json:"y"`
}

func (c *Calibration) apply(p float64) float64 {
	if c == nil || len(c.X) == 0 {
		return p
	}
	if p <= c.X[0] {
		return c.Y[0]
	}
	if p >= c.X[len(c.X)-1] {
		return c.Y[len(c.X)-1]
	}
	lo, hi := 0, len(c.X)-1
	for hi-lo > 1 {
		mid := (lo + hi) / 2
		if c.X[mid] <= p {
			lo = mid
		} else {
			hi = mid
		}
	}
	dx := c.X[hi] - c.X[lo]
	if dx == 0 {
		return c.Y[lo]
	}
	t := (p - c.X[lo]) / dx
	return c.Y[lo] + t*(c.Y[hi]-c.Y[lo])
}

// Model is the JSON shape written by train_lgb.py.
type Model struct {
	Type         string       `json:"type"`
	Features     []string     `json:"features"`
	InitScore    float64      `json:"init_score"`
	LearningRate float64      `json:"learning_rate"`
	Trees        []Tree       `json:"trees"`
	CVAUCMean    float64      `json:"cv_auc_mean"`
	CVAUCFolds   []float64    `json:"cv_auc_folds"`
	NRows        int          `json:"n_rows"`
	PosRate      float64      `json:"pos_rate"`
	Calibration  *Calibration `json:"calibration,omitempty"`
}

// Load reads a trained model from disk. Returns (nil, nil) if the file
// doesn't exist — callers can treat that as "no model trained yet".
func Load(path string) (*Model, error) {
	f, err := os.Open(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, fmt.Errorf("open model: %w", err)
	}
	defer f.Close()
	var m Model
	if err := json.NewDecoder(f).Decode(&m); err != nil {
		return nil, fmt.Errorf("decode model: %w", err)
	}
	if len(m.Trees) == 0 {
		return nil, fmt.Errorf("model has no trees")
	}
	return &m, nil
}

// Score is the easy API: pass a map of all available features by name; the
// model picks the ones it was trained on. Missing features default to 0
// (matches LightGBM's default direction for unseen NaNs).
func (m *Model) Score(features map[string]float64) float64 {
	if m == nil {
		return 0
	}
	picked := make([]float64, len(m.Features))
	for i, name := range m.Features {
		picked[i] = features[name]
	}
	z := m.InitScore
	for i := range m.Trees {
		z += m.LearningRate * m.Trees[i].eval(picked)
	}
	return m.Calibration.apply(1.0 / (1.0 + math.Exp(-z)))
}

// Indexer is precomputed positions of m.Features within a caller-supplied
// schema. Use for hot loops where map lookups are too slow.
type Indexer []int

// NewIndexer returns an Indexer for a caller-defined schema (the full ordered
// feature list the caller assembles each row in). Errors if any of the
// model's required features are missing from the schema.
func (m *Model) NewIndexer(schema []string) (Indexer, error) {
	pos := make(map[string]int, len(schema))
	for i, n := range schema {
		pos[n] = i
	}
	idx := make(Indexer, len(m.Features))
	for i, n := range m.Features {
		j, ok := pos[n]
		if !ok {
			return nil, fmt.Errorf("model needs feature %q which is missing from schema", n)
		}
		idx[i] = j
	}
	return idx, nil
}

// ScoreOrdered scores a feature vector laid out in the caller's schema order.
// Idx must have been built from that same schema via NewIndexer.
func (m *Model) ScoreOrdered(raw []float64, idx Indexer) float64 {
	if m == nil {
		return 0
	}
	picked := make([]float64, len(idx))
	for i, j := range idx {
		picked[i] = raw[j]
	}
	z := m.InitScore
	for i := range m.Trees {
		z += m.LearningRate * m.Trees[i].eval(picked)
	}
	return m.Calibration.apply(1.0 / (1.0 + math.Exp(-z)))
}
