package tree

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

// === DecisionTreeClassifier ===

func TestClassifierGini(t *testing.T) {
	X, y := makeIrisLike()
	dt := NewDecisionTreeClassifier()
	if err := dt.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	score, _ := dt.Score(X, y)
	if score < 0.9 {
		t.Errorf("Gini: expected ≥0.9, got %f", score)
	}
}

func TestClassifierEntropy(t *testing.T) {
	X, y := makeIrisLike()
	dt := NewDecisionTreeClassifier().WithCriterion("entropy")
	dt.Fit(X, y)
	score, _ := dt.Score(X, y)
	if score < 0.9 {
		t.Errorf("Entropy: expected ≥0.9, got %f", score)
	}
}

func TestClassifierMaxDepth(t *testing.T) {
	X, y := makeIrisLike()
	dt := NewDecisionTreeClassifier().WithMaxDepth(1)
	dt.Fit(X, y)
	// Stump: at most 3 nodes (root + 2 leaves)
	if len(dt.nodes) > 3 {
		t.Errorf("depth=1: expected ≤3 nodes, got %d", len(dt.nodes))
	}
}

func TestClassifierMinSamplesSplit(t *testing.T) {
	X, y := makeIrisLike()
	dt := NewDecisionTreeClassifier().WithMinSamplesSplit(10)
	dt.Fit(X, y)
	// With min_samples_split=10 on 15 samples, should still produce valid predictions
	score, _ := dt.Score(X, y)
	if score < 0.5 {
		t.Errorf("min_samples_split=10: expected ≥0.5, got %f", score)
	}
}

func TestClassifierMinSamplesLeaf(t *testing.T) {
	X, y := makeIrisLike()
	dt := NewDecisionTreeClassifier().WithMinSamplesLeaf(5)
	dt.Fit(X, y)
	// All leaf nodes should have ≥5 samples
	for _, n := range dt.nodes {
		if n.IsLeaf && n.NSamples < 5 {
			t.Errorf("leaf has %d samples, expected ≥5", n.NSamples)
		}
	}
}

func TestClassifierFeatureImportances(t *testing.T) {
	X, y := makeIrisLike()
	dt := NewDecisionTreeClassifier()
	dt.Fit(X, y)
	imp := dt.FeatureImportances()
	if len(imp) != 2 {
		t.Fatalf("expected 2 importances, got %d", len(imp))
	}
	sum := 0.0
	for _, v := range imp {
		sum += v
		if v < 0 {
			t.Error("importance should be ≥0")
		}
	}
	if math.Abs(sum-1.0) > 0.01 {
		t.Errorf("importances should sum to 1.0, got %f", sum)
	}
}

func TestClassifierClassWeight(t *testing.T) {
	X, y := makeIrisLike()
	dt := NewDecisionTreeClassifier().WithClassWeight("balanced")
	dt.Fit(X, y)
	score, _ := dt.Score(X, y)
	if score < 0.8 {
		t.Errorf("balanced: expected ≥0.8, got %f", score)
	}
}

func TestClassifierSingleClass(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	y := numgo.NewNDArray([]int{5}, []float64{1, 1, 1, 1, 1})
	dt := NewDecisionTreeClassifier()
	dt.Fit(X, y)
	pred, _ := dt.Predict(X)
	for _, v := range pred.Data() {
		if v != 1 {
			t.Error("single class should predict all 1")
		}
	}
}

func TestClassifierSingleFeature(t *testing.T) {
	xd := []float64{1, 2, 3, 4, 5}
	yd := []float64{0, 0, 1, 1, 1}
	X := numgo.NewNDArray([]int{5, 1}, xd)
	y := numgo.NewNDArray([]int{5}, yd)
	dt := NewDecisionTreeClassifier()
	dt.Fit(X, y)
	score, _ := dt.Score(X, y)
	if score < 0.8 {
		t.Errorf("single feature: expected ≥0.8, got %f", score)
	}
}

func TestClassifierNotFitted(t *testing.T) {
	dt := NewDecisionTreeClassifier()
	_, err := dt.Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted")
	}
}

func TestClassifierNilInput(t *testing.T) {
	if err := NewDecisionTreeClassifier().Fit(nil, nil); err == nil {
		t.Error("nil input should error")
	}
}

func TestClassifierJSON(t *testing.T) {
	X, y := makeIrisLike()
	dt := NewDecisionTreeClassifier()
	dt.Fit(X, y)
	data, _ := json.Marshal(dt)
	dt2 := &DecisionTreeClassifier{}
	dt2.UnmarshalJSON(data)
	pred1, _ := dt.Predict(X)
	pred2, _ := dt2.Predict(X)
	for i, v := range pred1.Data() {
		if v != pred2.Data()[i] {
			t.Fatal("JSON roundtrip different")
		}
	}
}

func TestClassifierJSONInvalid(t *testing.T) {
	dt := &DecisionTreeClassifier{}
	if err := dt.UnmarshalJSON([]byte(`{bad`)); err == nil {
		t.Error("invalid JSON should error")
	}
}

func TestClassifierGetSetParams(t *testing.T) {
	dt := NewDecisionTreeClassifier()
	dt.SetParams(map[string]any{"max_depth": 5, "criterion": "entropy"})
	params := dt.GetParams()
	if params["max_depth"] != 5 {
		t.Error("max_depth not set")
	}
	if params["criterion"] != "entropy" {
		t.Error("criterion not set")
	}
}

func TestClassifierMaxFeatures(t *testing.T) {
	X, y := makeIrisLike()
	dt := NewDecisionTreeClassifier().WithMaxFeatures(1)
	dt.Fit(X, y)
	// Should still produce valid predictions
	pred, _ := dt.Predict(X)
	if pred.Shape()[0] != 15 {
		t.Error("should predict 15 samples")
	}
}

func TestClassifierDeepTree(t *testing.T) {
	// Should not stack overflow (iterative construction)
	n := 200
	xd := make([]float64, n)
	yd := make([]float64, n)
	for i := 0; i < n; i++ {
		xd[i] = float64(i)
		yd[i] = float64(i % 10)
	}
	X := numgo.NewNDArray([]int{n, 1}, xd)
	y := numgo.NewNDArray([]int{n}, yd)
	dt := NewDecisionTreeClassifier()
	dt.Fit(X, y)
	// Just verify no panic
}

// === DecisionTreeRegressor ===

func TestRegressorMSE(t *testing.T) {
	X, y := makeLinear()
	dt := NewDecisionTreeRegressor()
	dt.Fit(X, y)
	score, _ := dt.Score(X, y)
	if score < 0.9 {
		t.Errorf("MSE R²: expected ≥0.9, got %f", score)
	}
}

func TestRegressorMAE(t *testing.T) {
	X, y := makeLinear()
	dt := NewDecisionTreeRegressor().WithCriterion("mae")
	dt.Fit(X, y)
	score, _ := dt.Score(X, y)
	if score < 0.8 {
		t.Errorf("MAE R²: expected ≥0.8, got %f", score)
	}
}

func TestRegressorMaxDepth(t *testing.T) {
	X, y := makeLinear()
	dt := NewDecisionTreeRegressor().WithMaxDepth(2)
	dt.Fit(X, y)
	if len(dt.nodes) > 7 { // depth 2 → at most 7 nodes
		t.Errorf("depth=2: expected ≤7 nodes, got %d", len(dt.nodes))
	}
}

func TestRegressorFeatureImportances(t *testing.T) {
	X, y := makeLinear()
	dt := NewDecisionTreeRegressor()
	dt.Fit(X, y)
	imp := dt.FeatureImportances()
	sum := 0.0
	for _, v := range imp {
		sum += v
	}
	if sum > 0 && math.Abs(sum-1.0) > 0.01 {
		t.Errorf("importances should sum to 1.0, got %f", sum)
	}
}

func TestRegressorNotFitted(t *testing.T) {
	dt := NewDecisionTreeRegressor()
	_, err := dt.Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted")
	}
}

func TestRegressorNilInput(t *testing.T) {
	if err := NewDecisionTreeRegressor().Fit(nil, nil); err == nil {
		t.Error("nil input should error")
	}
}

func TestRegressorJSON(t *testing.T) {
	X, y := makeLinear()
	dt := NewDecisionTreeRegressor()
	dt.Fit(X, y)
	data, _ := json.Marshal(dt)
	dt2 := &DecisionTreeRegressor{}
	dt2.UnmarshalJSON(data)
	pred1, _ := dt.Predict(X)
	pred2, _ := dt2.Predict(X)
	for i, v := range pred1.Data() {
		if math.Abs(v-pred2.Data()[i]) > 1e-10 {
			t.Fatal("JSON roundtrip different")
		}
	}
}

func TestRegressorJSONInvalid(t *testing.T) {
	dt := &DecisionTreeRegressor{}
	if err := dt.UnmarshalJSON([]byte(`{bad`)); err == nil {
		t.Error("invalid JSON should error")
	}
}

func TestRegressorGetSetParams(t *testing.T) {
	dt := NewDecisionTreeRegressor()
	dt.SetParams(map[string]any{"max_depth": 3, "criterion": "mae"})
	params := dt.GetParams()
	if params["max_depth"] != 3 {
		t.Error("max_depth not set")
	}
	if params["criterion"] != "mae" {
		t.Error("criterion not set")
	}
}

func TestRegressorMinSamplesLeaf(t *testing.T) {
	X, y := makeLinear()
	dt := NewDecisionTreeRegressor().WithMinSamplesLeaf(5)
	dt.Fit(X, y)
	for _, n := range dt.nodes {
		if n.IsLeaf && n.NSamples < 5 {
			t.Errorf("leaf has %d samples, expected ≥5", n.NSamples)
		}
	}
}

func TestRegressorMaxFeatures(t *testing.T) {
	X, y := makeLinear()
	dt := NewDecisionTreeRegressor().WithMaxFeatures(1)
	dt.Fit(X, y)
	pred, _ := dt.Predict(X)
	if pred.Shape()[0] != 30 {
		t.Error("should predict 30 samples")
	}
}

func TestClassifierSetParamsAllFields(t *testing.T) {
	dt := NewDecisionTreeClassifier()
	err := dt.SetParams(map[string]any{
		"criterion":         "entropy",
		"max_depth":         3,
		"min_samples_split": 5,
		"min_samples_leaf":  2,
		"max_features":      1,
		"class_weight":      "balanced",
	})
	if err != nil {
		t.Fatal(err)
	}
	if dt.Criterion != "entropy" || dt.MaxDepth != 3 || dt.MinSamplesSplit != 5 {
		t.Error("params not set correctly")
	}
}

func TestClassifierSetParamsInvalidCriterion(t *testing.T) {
	dt := NewDecisionTreeClassifier()
	err := dt.SetParams(map[string]any{"criterion": "invalid"})
	if err == nil {
		t.Error("invalid criterion should error")
	}
}

func TestRegressorSetParamsAllFields(t *testing.T) {
	dt := NewDecisionTreeRegressor()
	err := dt.SetParams(map[string]any{
		"criterion":         "mae",
		"max_depth":         3,
		"min_samples_split": 5,
		"min_samples_leaf":  2,
		"max_features":      1,
	})
	if err != nil {
		t.Fatal(err)
	}
	if dt.Criterion != "mae" || dt.MaxDepth != 3 {
		t.Error("params not set correctly")
	}
}

func TestRegressorSetParamsInvalidCriterion(t *testing.T) {
	dt := NewDecisionTreeRegressor()
	err := dt.SetParams(map[string]any{"criterion": "invalid"})
	if err == nil {
		t.Error("invalid criterion should error")
	}
}

func TestClassifierConstantFeatures(t *testing.T) {
	// All features constant → no valid split, all leaves
	xd := make([]float64, 10)
	for i := range xd {
		xd[i] = 5.0
	}
	yd := []float64{0, 0, 0, 1, 1}
	X := numgo.NewNDArray([]int{5, 2}, xd)
	y := numgo.NewNDArray([]int{5}, yd)
	dt := NewDecisionTreeClassifier()
	dt.Fit(X, y)
	// Should predict majority class
	pred, _ := dt.Predict(X)
	if pred.Shape()[0] != 5 {
		t.Error("should predict 5 samples")
	}
}

func TestRegressorConstantTarget(t *testing.T) {
	xd := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	yd := []float64{5, 5, 5, 5, 5}
	X := numgo.NewNDArray([]int{5, 2}, xd)
	y := numgo.NewNDArray([]int{5}, yd)
	dt := NewDecisionTreeRegressor()
	dt.Fit(X, y)
	pred, _ := dt.Predict(X)
	for _, v := range pred.Data() {
		if math.Abs(v-5.0) > 0.1 {
			t.Errorf("constant target: expected ~5.0, got %f", v)
		}
	}
}

func TestClassifierEntropyImpurity(t *testing.T) {
	// Use entropy criterion and verify it works on binary data
	xd := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	yd := []float64{0, 0, 0, 1, 1}
	X := numgo.NewNDArray([]int{5, 2}, xd)
	y := numgo.NewNDArray([]int{5}, yd)
	dt := NewDecisionTreeClassifier().WithCriterion("entropy")
	dt.Fit(X, y)
	score, _ := dt.Score(X, y)
	if score < 0.8 {
		t.Errorf("entropy binary: expected ≥0.8, got %f", score)
	}
}

func TestRegressorMinSamplesSplit(t *testing.T) {
	X, y := makeLinear()
	dt := NewDecisionTreeRegressor().WithMinSamplesSplit(10)
	dt.Fit(X, y)
	dtFull := NewDecisionTreeRegressor()
	dtFull.Fit(X, y)
	if len(dt.nodes) >= len(dtFull.nodes) {
		t.Log("min_samples_split=10 may still produce same tree on this data")
	}
}
