package ensemble

import (
	"encoding/json"
	"errors"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// helpers
func etClassData(n int) (*numgo.NDArray, *numgo.NDArray) {
	xd := make([]float64, n*2)
	yd := make([]float64, n)
	for i := 0; i < n; i++ {
		xd[i*2] = float64(i)
		xd[i*2+1] = float64(i % 3)
		if i%2 == 0 {
			yd[i] = 0.0
		} else {
			yd[i] = 1.0
		}
	}
	return numgo.NewNDArray([]int{n, 2}, xd), numgo.NewNDArray([]int{n}, yd)
}

func etRegData(n int) (*numgo.NDArray, *numgo.NDArray) {
	xd := make([]float64, n*2)
	yd := make([]float64, n)
	for i := 0; i < n; i++ {
		xd[i*2] = float64(i)
		xd[i*2+1] = float64(i) * 0.5
		yd[i] = float64(i) * 2.0
	}
	return numgo.NewNDArray([]int{n, 2}, xd), numgo.NewNDArray([]int{n}, yd)
}

// === ExtraTreesClassifier ===

func TestExtraTreesClassifierFitPredict(t *testing.T) {
	X, y := etClassData(40)
	etc := NewExtraTreesClassifier().WithNEstimators(10).WithRandomState(1)
	if err := etc.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	preds, err := etc.Predict(X)
	if err != nil {
		t.Fatal(err)
	}
	if len(preds.Data()) != 40 {
		t.Errorf("expected 40 predictions, got %d", len(preds.Data()))
	}
}

func TestExtraTreesClassifierScore(t *testing.T) {
	X, y := etClassData(40)
	etc := NewExtraTreesClassifier().WithNEstimators(20).WithRandomState(42)
	if err := etc.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	score, err := etc.Score(X, y)
	if err != nil {
		t.Fatal(err)
	}
	if score < 0.5 {
		t.Errorf("expected accuracy >= 0.5, got %.4f", score)
	}
}

func TestExtraTreesClassifierNotFitted(t *testing.T) {
	etc := NewExtraTreesClassifier()
	X, _ := makeClassData(5)
	_, err := etc.Predict(X)
	if !errors.Is(err, base.ErrNotFitted) {
		t.Errorf("expected ErrNotFitted, got %v", err)
	}
}

func TestExtraTreesClassifierInvalidInput(t *testing.T) {
	etc := NewExtraTreesClassifier()
	err := etc.Fit(nil, nil)
	if err == nil {
		t.Error("nil input should return error")
	}
}

func TestExtraTreesClassifierGetSetParams(t *testing.T) {
	etc := NewExtraTreesClassifier().WithNEstimators(5).WithMaxDepth(3).WithMaxFeatures(2).WithRandomState(7)
	params := etc.GetParams()
	if params["n_estimators"] != 5 {
		t.Errorf("n_estimators mismatch: %v", params["n_estimators"])
	}
	if params["max_depth"] != 3 {
		t.Errorf("max_depth mismatch: %v", params["max_depth"])
	}
	if err := etc.SetParams(map[string]any{"n_estimators": 20, "random_state": int64(99)}); err != nil {
		t.Fatal(err)
	}
	if etc.NEstimators != 20 {
		t.Errorf("expected NEstimators=20, got %d", etc.NEstimators)
	}
	if etc.RandomState != 99 {
		t.Errorf("expected RandomState=99, got %d", etc.RandomState)
	}
}

func TestExtraTreesClassifierJSON(t *testing.T) {
	X, y := etClassData(20)
	etc := NewExtraTreesClassifier().WithNEstimators(5).WithRandomState(1)
	if err := etc.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(etc)
	if err != nil {
		t.Fatal(err)
	}
	var etc2 ExtraTreesClassifier
	if err := json.Unmarshal(data, &etc2); err != nil {
		t.Fatal(err)
	}
	if etc2.NEstimators != etc.NEstimators {
		t.Errorf("NEstimators mismatch after JSON round-trip")
	}
	if !etc2.fitted {
		t.Error("fitted should be true after unmarshalling")
	}
}

func TestExtraTreesClassifierMaxFeaturesCustom(t *testing.T) {
	X, y := etClassData(30)
	etc := NewExtraTreesClassifier().WithNEstimators(5).WithMaxFeatures(1).WithRandomState(3)
	if err := etc.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	for i, fi := range etc.featIdxs {
		if len(fi) != 1 {
			t.Errorf("tree %d: expected 1 feature, got %d", i, len(fi))
		}
	}
}

func TestExtraTreesClassifierMaxDepth(t *testing.T) {
	X, y := etClassData(40)
	etc := NewExtraTreesClassifier().WithNEstimators(5).WithMaxDepth(1).WithRandomState(5)
	if err := etc.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	// Should still produce valid predictions
	preds, err := etc.Predict(X)
	if err != nil {
		t.Fatal(err)
	}
	if len(preds.Data()) != 40 {
		t.Errorf("expected 40 predictions")
	}
}

func TestExtraTreesClassifierInterfaceCompliance(t *testing.T) {
	var _ base.Estimator = (*ExtraTreesClassifier)(nil)
	var _ base.Predictor = (*ExtraTreesClassifier)(nil)
	var _ base.Scorer = (*ExtraTreesClassifier)(nil)
}

// === ExtraTreesRegressor ===

func TestExtraTreesRegressorFitPredict(t *testing.T) {
	X, y := etRegData(40)
	etr := NewExtraTreesRegressor().WithNEstimators(10).WithRandomState(1)
	if err := etr.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	preds, err := etr.Predict(X)
	if err != nil {
		t.Fatal(err)
	}
	if len(preds.Data()) != 40 {
		t.Errorf("expected 40 predictions, got %d", len(preds.Data()))
	}
}

func TestExtraTreesRegressorScore(t *testing.T) {
	X, y := etRegData(40)
	etr := NewExtraTreesRegressor().WithNEstimators(20).WithRandomState(42)
	if err := etr.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	score, err := etr.Score(X, y)
	if err != nil {
		t.Fatal(err)
	}
	if score < 0.5 {
		t.Errorf("expected R² >= 0.5, got %.4f", score)
	}
}

func TestExtraTreesRegressorNotFitted(t *testing.T) {
	etr := NewExtraTreesRegressor()
	X, _ := etRegData(5)
	_, err := etr.Predict(X)
	if !errors.Is(err, base.ErrNotFitted) {
		t.Errorf("expected ErrNotFitted, got %v", err)
	}
}

func TestExtraTreesRegressorInvalidInput(t *testing.T) {
	etr := NewExtraTreesRegressor()
	err := etr.Fit(nil, nil)
	if err == nil {
		t.Error("nil input should return error")
	}
}

func TestExtraTreesRegressorGetSetParams(t *testing.T) {
	etr := NewExtraTreesRegressor().WithNEstimators(5).WithMaxDepth(2).WithMaxFeatures(1).WithRandomState(8)
	params := etr.GetParams()
	if params["n_estimators"] != 5 {
		t.Errorf("n_estimators mismatch: %v", params["n_estimators"])
	}
	if err := etr.SetParams(map[string]any{"n_estimators": 15, "max_depth": 4}); err != nil {
		t.Fatal(err)
	}
	if etr.NEstimators != 15 {
		t.Errorf("expected NEstimators=15, got %d", etr.NEstimators)
	}
	if etr.MaxDepth != 4 {
		t.Errorf("expected MaxDepth=4, got %d", etr.MaxDepth)
	}
}

func TestExtraTreesRegressorJSON(t *testing.T) {
	X, y := etRegData(20)
	etr := NewExtraTreesRegressor().WithNEstimators(5).WithRandomState(2)
	if err := etr.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(etr)
	if err != nil {
		t.Fatal(err)
	}
	var etr2 ExtraTreesRegressor
	if err := json.Unmarshal(data, &etr2); err != nil {
		t.Fatal(err)
	}
	if etr2.NEstimators != etr.NEstimators {
		t.Errorf("NEstimators mismatch after JSON round-trip")
	}
	if !etr2.fitted {
		t.Error("fitted should be true after unmarshalling")
	}
}

func TestExtraTreesRegressorMaxFeaturesCustom(t *testing.T) {
	X, y := etRegData(30)
	etr := NewExtraTreesRegressor().WithNEstimators(5).WithMaxFeatures(1).WithRandomState(4)
	if err := etr.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	for i, fi := range etr.featIdxs {
		if len(fi) != 1 {
			t.Errorf("tree %d: expected 1 feature, got %d", i, len(fi))
		}
	}
}

func TestExtraTreesRegressorInterfaceCompliance(t *testing.T) {
	var _ base.Estimator = (*ExtraTreesRegressor)(nil)
	var _ base.Predictor = (*ExtraTreesRegressor)(nil)
	var _ base.Scorer = (*ExtraTreesRegressor)(nil)
}

// === Coverage boosters for SetParams int64 path and maxFeatures clamp ===

func TestExtraTreesClassifierSetParamsInt(t *testing.T) {
	etc := NewExtraTreesClassifier()
	if err := etc.SetParams(map[string]any{
		"n_estimators": 7,
		"max_depth":    2,
		"max_features": 1,
		"random_state": int(55),
	}); err != nil {
		t.Fatal(err)
	}
	if etc.NEstimators != 7 {
		t.Errorf("expected 7, got %d", etc.NEstimators)
	}
	if etc.RandomState != 55 {
		t.Errorf("expected RandomState=55, got %d", etc.RandomState)
	}
}

func TestExtraTreesRegressorSetParamsInt(t *testing.T) {
	etr := NewExtraTreesRegressor()
	if err := etr.SetParams(map[string]any{
		"n_estimators": 8,
		"max_depth":    3,
		"max_features": 2,
		"random_state": int(66),
	}); err != nil {
		t.Fatal(err)
	}
	if etr.NEstimators != 8 {
		t.Errorf("expected 8, got %d", etr.NEstimators)
	}
	if etr.RandomState != 66 {
		t.Errorf("expected RandomState=66, got %d", etr.RandomState)
	}
}

func TestExtraTreesClassifierMaxFeaturesAutoSingle(t *testing.T) {
	// 1 feature: sqrt(1)=1, ensures mf >= 1 branch is exercised
	xd := make([]float64, 20)
	yd := make([]float64, 20)
	for i := 0; i < 20; i++ {
		xd[i] = float64(i)
		yd[i] = float64(i % 2)
	}
	X := numgo.NewNDArray([]int{20, 1}, xd)
	y := numgo.NewNDArray([]int{20}, yd)
	etc := NewExtraTreesClassifier().WithNEstimators(3).WithRandomState(10)
	if err := etc.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	for i, fi := range etc.featIdxs {
		if len(fi) != 1 {
			t.Errorf("tree %d: expected 1 feature, got %d", i, len(fi))
		}
	}
}

func TestExtraTreesRegressorMaxFeaturesAutoSingle(t *testing.T) {
	// 1 feature: exercises regMaxFeatures lower bound
	xd := make([]float64, 20)
	yd := make([]float64, 20)
	for i := 0; i < 20; i++ {
		xd[i] = float64(i)
		yd[i] = float64(i)
	}
	X := numgo.NewNDArray([]int{20, 1}, xd)
	y := numgo.NewNDArray([]int{20}, yd)
	etr := NewExtraTreesRegressor().WithNEstimators(3).WithRandomState(10)
	if err := etr.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	for i, fi := range etr.featIdxs {
		if len(fi) != 1 {
			t.Errorf("tree %d: expected 1 feature, got %d", i, len(fi))
		}
	}
}

func TestExtraTreesClassifierUnmarshalError(t *testing.T) {
	var etc ExtraTreesClassifier
	err := etc.UnmarshalJSON([]byte("invalid json"))
	if err == nil {
		t.Error("invalid JSON should return error")
	}
}

func TestExtraTreesRegressorUnmarshalError(t *testing.T) {
	var etr ExtraTreesRegressor
	err := etr.UnmarshalJSON([]byte("invalid json"))
	if err == nil {
		t.Error("invalid JSON should return error")
	}
}
