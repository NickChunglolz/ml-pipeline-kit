package mlmodel

import (
	"math"
	"testing"
)

func TestScore_zeroWeightsGivesHalf(t *testing.T) {
	// One leaf, value=0 → sigmoid(InitScore=0) = 0.5.
	m := &Model{
		Type:         "gbm",
		Features:     []string{"x"},
		InitScore:    0,
		LearningRate: 1.0,
		Trees: []Tree{{
			Feature:   []int{-1},
			Threshold: []float64{0},
			Left:      []int{-1},
			Right:     []int{-1},
			Value:     []float64{0},
		}},
	}
	p := m.Score(map[string]float64{"x": 42})
	if math.Abs(p-0.5) > 1e-9 {
		t.Errorf("zero weights should give 0.5, got %f", p)
	}
}

func TestScoreOrdered_matchesScore(t *testing.T) {
	m := &Model{
		Features:     []string{"b", "a"}, // model wants b then a
		InitScore:    0.1,
		LearningRate: 1.0,
		Trees: []Tree{{
			Feature:   []int{0, -1, -1}, // split on b ≤ 0.5
			Threshold: []float64{0.5, 0, 0},
			Left:      []int{1, -1, -1},
			Right:     []int{2, -1, -1},
			Value:     []float64{0, -1, 1},
		}},
	}
	schema := []string{"a", "b", "c"} // caller's order
	idx, err := m.NewIndexer(schema)
	if err != nil {
		t.Fatal(err)
	}
	raw := []float64{99, 0.8, 7} // a=99, b=0.8>0.5, c=7
	pOrdered := m.ScoreOrdered(raw, idx)
	pNamed := m.Score(map[string]float64{"a": 99, "b": 0.8, "c": 7})
	if math.Abs(pOrdered-pNamed) > 1e-12 {
		t.Errorf("ScoreOrdered=%v ScoreNamed=%v should match", pOrdered, pNamed)
	}
}

func TestNewIndexer_missingFeatureErrors(t *testing.T) {
	m := &Model{Features: []string{"missing"}}
	if _, err := m.NewIndexer([]string{"present"}); err == nil {
		t.Error("expected error for missing feature")
	}
}

func TestCalibration_apply(t *testing.T) {
	c := &Calibration{X: []float64{0.1, 0.4, 0.8}, Y: []float64{0.05, 0.6, 0.9}}
	cases := []struct{ in, want float64 }{
		{0.0, 0.05},   // clip low
		{0.1, 0.05},   // knot
		{0.25, 0.325}, // midpoint [0.1,0.4]
		{0.4, 0.6},    // knot
		{0.6, 0.75},   // midpoint [0.4,0.8]
		{1.0, 0.9},    // clip high
	}
	for _, k := range cases {
		got := c.apply(k.in)
		if math.Abs(got-k.want) > 1e-9 {
			t.Errorf("apply(%v)=%v want %v", k.in, got, k.want)
		}
	}
	var nilC *Calibration
	if g := nilC.apply(0.42); g != 0.42 {
		t.Errorf("nil calibration should be identity; got %v", g)
	}
}

func TestLoad_missingFileReturnsNil(t *testing.T) {
	m, err := Load("/nonexistent/model.json")
	if err != nil {
		t.Fatalf("missing file should not error: %v", err)
	}
	if m != nil {
		t.Error("missing file should return nil model")
	}
}
