package ensemble

import (
	"encoding/json"
	"errors"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

func makeIrisLike() (*numgo.NDArray, *numgo.NDArray) {
	xd := []float64{
		1, 1, 1.5, 1.2, 0.8, 0.9, 1.2, 1.1, 0.9, 1.3,
		3, 3, 3.5, 3.2, 2.8, 2.9, 3.2, 3.1, 2.9, 3.3,
		5, 5, 5.5, 5.2, 4.8, 4.9, 5.2, 5.1, 4.9, 5.3,
	}
	yd := []float64{0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2}
	return numgo.NewNDArray([]int{15, 2}, xd), numgo.NewNDArray([]int{15}, yd)
}

func makeLinear() (*numgo.NDArray, *numgo.NDArray) {
	n := 30
	xd := make([]float64, n*2)
	yd := make([]float64, n)
	for i := 0; i < n; i++ {
		xd[i*2] = float64(i)
		xd[i*2+1] = float64(i * 2)
		yd[i] = float64(i)*2 + 1
	}
	return numgo.NewNDArray([]int{n, 2}, xd), numgo.NewNDArray([]int{n}, yd)
}

// === RandomForestClassifier ===

func TestClassifierIris(t *testing.T) {
	X, y := makeIrisLike()
	rf := NewRandomForestClassifier().WithNEstimators(50).WithRandomState(42)
	if err := rf.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	score, _ := rf.Score(X, y)
	if score < 0.9 {
		t.Errorf("RF classifier: expected ≥0.9, got %f", score)
	}
}

func TestClassifierOOBScore(t *testing.T) {
	X, y := makeIrisLike()
	rf := NewRandomForestClassifier().WithNEstimators(50).WithOOBScore(true).WithRandomState(42)
	rf.Fit(X, y)
	oob := rf.OOBScore()
	if oob < 0.3 || oob > 1.0 {
		t.Errorf("OOB score: expected in [0.3, 1.0], got %f", oob)
	}
}

func TestClassifierFeatureImportances(t *testing.T) {
	X, y := makeIrisLike()
	rf := NewRandomForestClassifier().WithNEstimators(20).WithRandomState(42)
	rf.Fit(X, y)
	imp := rf.FeatureImportances()
	if len(imp) != 2 {
		t.Fatalf("expected 2 importances, got %d", len(imp))
	}
	sum := 0.0
	for _, v := range imp {
		sum += v
	}
	if math.Abs(sum-1.0) > 0.01 {
		t.Errorf("importances should sum to 1.0, got %f", sum)
	}
}

func TestClassifierNEstimators(t *testing.T) {
	X, y := makeIrisLike()
	rf10 := NewRandomForestClassifier().WithNEstimators(10).WithRandomState(42)
	rf10.Fit(X, y)
	rf50 := NewRandomForestClassifier().WithNEstimators(50).WithRandomState(42)
	rf50.Fit(X, y)
	// Both should produce valid predictions
	p10, _ := rf10.Predict(X)
	p50, _ := rf50.Predict(X)
	if p10.Shape()[0] != 15 || p50.Shape()[0] != 15 {
		t.Error("both should predict 15 samples")
	}
}

func TestClassifierMaxFeatures(t *testing.T) {
	X, y := makeIrisLike()
	rf := NewRandomForestClassifier().WithNEstimators(20).WithMaxFeatures(1).WithRandomState(42)
	rf.Fit(X, y)
	score, _ := rf.Score(X, y)
	if score < 0.5 {
		t.Errorf("max_features=1: expected ≥0.5, got %f", score)
	}
}

func TestClassifierClassWeight(t *testing.T) {
	X, y := makeIrisLike()
	rf := NewRandomForestClassifier().WithNEstimators(20).WithClassWeight("balanced").WithRandomState(42)
	rf.Fit(X, y)
	score, _ := rf.Score(X, y)
	if score < 0.5 {
		t.Errorf("balanced: expected ≥0.5, got %f", score)
	}
}

func TestClassifierNoBootstrap(t *testing.T) {
	X, y := makeIrisLike()
	rf := NewRandomForestClassifier().WithNEstimators(10).WithRandomState(42)
	rf.Bootstrap = false
	rf.Fit(X, y)
	score, _ := rf.Score(X, y)
	if score < 0.8 {
		t.Errorf("no bootstrap: expected ≥0.8, got %f", score)
	}
}

func TestClassifierDeterminism(t *testing.T) {
	X, y := makeIrisLike()
	fit := func() []float64 {
		rf := NewRandomForestClassifier().WithNEstimators(10).WithRandomState(42)
		rf.Fit(X, y)
		p, _ := rf.Predict(X)
		return p.Data()
	}
	first := fit()
	for i := 0; i < 5; i++ {
		for j, v := range fit() {
			if v != first[j] {
				t.Fatal("not deterministic")
			}
		}
	}
}

func TestClassifierNotFitted(t *testing.T) {
	rf := NewRandomForestClassifier()
	_, err := rf.Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted")
	}
}

func TestClassifierNilInput(t *testing.T) {
	if err := NewRandomForestClassifier().Fit(nil, nil); err == nil {
		t.Error("nil input should error")
	}
}

func TestClassifierJSON(t *testing.T) {
	X, y := makeIrisLike()
	rf := NewRandomForestClassifier().WithNEstimators(10).WithRandomState(42)
	rf.Fit(X, y)
	data, _ := json.Marshal(rf)
	rf2 := &RandomForestClassifier{}
	rf2.UnmarshalJSON(data)
	pred1, _ := rf.Predict(X)
	pred2, _ := rf2.Predict(X)
	for i, v := range pred1.Data() {
		if v != pred2.Data()[i] {
			t.Fatal("JSON roundtrip different")
		}
	}
}

func TestClassifierJSONInvalid(t *testing.T) {
	rf := &RandomForestClassifier{}
	if err := rf.UnmarshalJSON([]byte(`{bad`)); err == nil {
		t.Error("invalid JSON should error")
	}
}

func TestClassifierGetSetParams(t *testing.T) {
	rf := NewRandomForestClassifier()
	rf.SetParams(map[string]any{"n_estimators": 50, "max_depth": 5, "max_features": 2, "random_state": int64(123)})
	params := rf.GetParams()
	if params["n_estimators"] != 50 {
		t.Error("n_estimators not set")
	}
}

func TestClassifierClasses(t *testing.T) {
	X, y := makeIrisLike()
	rf := NewRandomForestClassifier().WithNEstimators(5).WithRandomState(42)
	rf.Fit(X, y)
	classes := rf.Classes()
	if len(classes) != 3 {
		t.Errorf("expected 3 classes, got %d", len(classes))
	}
}

func TestClassifierMinSamples(t *testing.T) {
	X, y := makeIrisLike()
	rf := NewRandomForestClassifier().WithNEstimators(10).
		WithMinSamplesSplit(5).WithMinSamplesLeaf(2).WithRandomState(42)
	rf.Fit(X, y)
	_, _ = rf.Predict(X)
}

func TestClassifierEmptyImportances(t *testing.T) {
	rf := &RandomForestClassifier{}
	if rf.FeatureImportances() != nil {
		t.Error("unfitted should return nil importances")
	}
}

// === RandomForestRegressor ===

func TestRegressorSimple(t *testing.T) {
	X, y := makeLinear()
	rf := NewRandomForestRegressor().WithNEstimators(50).WithRandomState(42)
	if err := rf.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	score, _ := rf.Score(X, y)
	if score < 0.9 {
		t.Errorf("RF regressor R²: expected ≥0.9, got %f", score)
	}
}

func TestRegressorOOBScore(t *testing.T) {
	X, y := makeLinear()
	rf := NewRandomForestRegressor().WithNEstimators(50).WithOOBScore(true).WithRandomState(42)
	rf.Fit(X, y)
	oob := rf.OOBScore()
	if oob < 0.3 {
		t.Errorf("regressor OOB R²: expected ≥0.3, got %f", oob)
	}
}

func TestRegressorFeatureImportances(t *testing.T) {
	X, y := makeLinear()
	rf := NewRandomForestRegressor().WithNEstimators(20).WithRandomState(42)
	rf.Fit(X, y)
	imp := rf.FeatureImportances()
	sum := 0.0
	for _, v := range imp {
		sum += v
	}
	if sum > 0 && math.Abs(sum-1.0) > 0.01 {
		t.Errorf("importances should sum to 1.0, got %f", sum)
	}
}

func TestRegressorNotFitted(t *testing.T) {
	rf := NewRandomForestRegressor()
	_, err := rf.Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted")
	}
}

func TestRegressorNilInput(t *testing.T) {
	if err := NewRandomForestRegressor().Fit(nil, nil); err == nil {
		t.Error("nil input should error")
	}
}

func TestRegressorJSON(t *testing.T) {
	X, y := makeLinear()
	rf := NewRandomForestRegressor().WithNEstimators(10).WithRandomState(42)
	rf.Fit(X, y)
	data, _ := json.Marshal(rf)
	rf2 := &RandomForestRegressor{}
	rf2.UnmarshalJSON(data)
	pred1, _ := rf.Predict(X)
	pred2, _ := rf2.Predict(X)
	for i, v := range pred1.Data() {
		if math.Abs(v-pred2.Data()[i]) > 1e-10 {
			t.Fatal("JSON roundtrip different")
		}
	}
}

func TestRegressorJSONInvalid(t *testing.T) {
	rf := &RandomForestRegressor{}
	if err := rf.UnmarshalJSON([]byte(`{bad`)); err == nil {
		t.Error("invalid JSON should error")
	}
}

func TestRegressorGetSetParams(t *testing.T) {
	rf := NewRandomForestRegressor()
	rf.SetParams(map[string]any{"n_estimators": 50, "max_depth": 5})
	params := rf.GetParams()
	if params["n_estimators"] != 50 {
		t.Error("n_estimators not set")
	}
}

func TestRegressorNoBootstrap(t *testing.T) {
	X, y := makeLinear()
	rf := NewRandomForestRegressor().WithNEstimators(10).WithRandomState(42)
	rf.Bootstrap = false
	rf.Fit(X, y)
	score, _ := rf.Score(X, y)
	if score < 0.8 {
		t.Errorf("no bootstrap: expected ≥0.8, got %f", score)
	}
}

func TestRegressorMaxFeatures(t *testing.T) {
	X, y := makeLinear()
	rf := NewRandomForestRegressor().WithNEstimators(20).WithMaxFeatures(1).WithRandomState(42)
	rf.Fit(X, y)
	pred, _ := rf.Predict(X)
	if pred.Shape()[0] != 30 {
		t.Error("should predict 30 samples")
	}
}

func TestClassifierWithMaxDepthDirect(t *testing.T) {
	X, y := makeIrisLike()
	rf := NewRandomForestClassifier().WithNEstimators(5).WithMaxDepth(2).WithRandomState(42)
	rf.Fit(X, y)
	_, _ = rf.Predict(X)
}

func TestRegressorWithMaxDepthDirect(t *testing.T) {
	X, y := makeLinear()
	rf := NewRandomForestRegressor().WithNEstimators(5).WithMaxDepth(2).WithRandomState(42)
	rf.Fit(X, y)
	_, _ = rf.Predict(X)
}

func TestClassifierSingleFeature(t *testing.T) {
	// 1 feature → sqrt(1)=1, maxFeat < 1 guard may trigger
	xd := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	yd := []float64{0, 0, 0, 0, 0, 1, 1, 1, 1, 1}
	X := numgo.NewNDArray([]int{10, 1}, xd)
	y := numgo.NewNDArray([]int{10}, yd)
	rf := NewRandomForestClassifier().WithNEstimators(10).WithRandomState(42)
	rf.Fit(X, y)
	score, _ := rf.Score(X, y)
	if score < 0.5 {
		t.Errorf("single feature: expected ≥0.5, got %f", score)
	}
}

func TestRegressorEmptyImportances(t *testing.T) {
	rf := &RandomForestRegressor{}
	if rf.FeatureImportances() != nil {
		t.Error("unfitted should return nil importances")
	}
}
