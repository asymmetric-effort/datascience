package ensemble

import (
	"encoding/json"
	"errors"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// --- helpers -----------------------------------------------------------------

// makeBinary returns a linearly-separable 2-class dataset (20 samples, 2 features).
func makeBinary() (*numgo.NDArray, *numgo.NDArray) {
	xd := make([]float64, 40)
	yd := make([]float64, 20)
	for i := 0; i < 10; i++ {
		xd[i*2] = float64(i) * 0.5
		xd[i*2+1] = float64(i) * 0.3
		yd[i] = 0
	}
	for i := 0; i < 10; i++ {
		xd[(10+i)*2] = 5.0 + float64(i)*0.5
		xd[(10+i)*2+1] = 5.0 + float64(i)*0.3
		yd[10+i] = 1
	}
	return numgo.NewNDArray([]int{20, 2}, xd), numgo.NewNDArray([]int{20}, yd)
}

// makeMultiClass returns a 3-class dataset (15 samples, 2 features) with
// widely separated clusters so depth-1 stumps can distinguish them.
func makeMultiClass() (*numgo.NDArray, *numgo.NDArray) {
	// Class 0: x ∈ [0,4],  class 1: x ∈ [10,14], class 2: x ∈ [20,24]
	xd := make([]float64, 30)
	yd := make([]float64, 15)
	for i := 0; i < 5; i++ {
		xd[(i)*2] = float64(i)
		xd[(i)*2+1] = 0
		yd[i] = 0
	}
	for i := 0; i < 5; i++ {
		xd[(5+i)*2] = 10.0 + float64(i)
		xd[(5+i)*2+1] = 0
		yd[5+i] = 1
	}
	for i := 0; i < 5; i++ {
		xd[(10+i)*2] = 20.0 + float64(i)
		xd[(10+i)*2+1] = 0
		yd[10+i] = 2
	}
	return numgo.NewNDArray([]int{15, 2}, xd), numgo.NewNDArray([]int{15}, yd)
}

// --- constructor / defaults --------------------------------------------------

func TestAdaBoostDefaults(t *testing.T) {
	a := NewAdaBoostClassifier()
	if a.NEstimators != 50 {
		t.Errorf("NEstimators default: want 50, got %d", a.NEstimators)
	}
	if a.LearningRate != 1.0 {
		t.Errorf("LearningRate default: want 1.0, got %f", a.LearningRate)
	}
	if a.RandomState != 0 {
		t.Errorf("RandomState default: want 0, got %d", a.RandomState)
	}
}

func TestAdaBoostChainableSetters(t *testing.T) {
	a := NewAdaBoostClassifier().
		WithNEstimators(10).
		WithLearningRate(0.5).
		WithRandomState(42)
	if a.NEstimators != 10 || a.LearningRate != 0.5 || a.RandomState != 42 {
		t.Error("chainable setters failed")
	}
}

// --- Fit / Predict / Score ---------------------------------------------------

func TestAdaBoostFitPredictBinary(t *testing.T) {
	X, y := makeBinary()
	a := NewAdaBoostClassifier().WithNEstimators(20)
	if err := a.Fit(X, y); err != nil {
		t.Fatalf("Fit: %v", err)
	}
	score, err := a.Score(X, y)
	if err != nil {
		t.Fatalf("Score: %v", err)
	}
	if score < 0.9 {
		t.Errorf("binary accuracy: want ≥0.9, got %f", score)
	}
}

func TestAdaBoostFitPredictMultiClass(t *testing.T) {
	X, y := makeMultiClass()
	// SAMME with depth-1 stumps can achieve ≥ 2/3 accuracy on this 3-class
	// problem per round (each stump separates one boundary).
	a := NewAdaBoostClassifier().WithNEstimators(50)
	if err := a.Fit(X, y); err != nil {
		t.Fatalf("Fit: %v", err)
	}
	score, err := a.Score(X, y)
	if err != nil {
		t.Fatalf("Score: %v", err)
	}
	// With well-separated clusters, the ensemble must do at least as well as a
	// single stump (2/3) and hopefully better.
	if score < 0.6 {
		t.Errorf("multiclass accuracy: want ≥0.6, got %f", score)
	}
}

func TestAdaBoostPredictOutputShape(t *testing.T) {
	X, y := makeBinary()
	a := NewAdaBoostClassifier().WithNEstimators(5)
	a.Fit(X, y) //nolint:errcheck
	preds, err := a.Predict(X)
	if err != nil {
		t.Fatalf("Predict: %v", err)
	}
	if preds.Shape()[0] != 20 {
		t.Errorf("output shape: want 20, got %d", preds.Shape()[0])
	}
}

func TestAdaBoostPredictBeforeFit(t *testing.T) {
	a := NewAdaBoostClassifier()
	X, _ := makeBinary()
	_, err := a.Predict(X)
	if err == nil {
		t.Fatal("expected error when predicting before Fit")
	}
	if !errors.Is(err, base.ErrNotFitted) {
		t.Errorf("want ErrNotFitted, got %v", err)
	}
}

func TestAdaBoostScoreBeforeFit(t *testing.T) {
	a := NewAdaBoostClassifier()
	X, y := makeBinary()
	_, err := a.Score(X, y)
	if err == nil {
		t.Fatal("expected error when scoring before Fit")
	}
}

func TestAdaBoostFitInvalidInput(t *testing.T) {
	a := NewAdaBoostClassifier()
	if err := a.Fit(nil, nil); err == nil {
		t.Error("expected error for nil X")
	}
}

func TestAdaBoostFitSingleClass(t *testing.T) {
	xd := []float64{1, 2, 3, 4}
	yd := []float64{0, 0, 0, 0}
	X := numgo.NewNDArray([]int{4, 1}, xd)
	y := numgo.NewNDArray([]int{4}, yd)
	a := NewAdaBoostClassifier()
	err := a.Fit(X, y)
	if err == nil {
		t.Error("expected error for single-class input")
	}
}

// --- FeatureImportances ------------------------------------------------------

func TestAdaBoostFeatureImportances(t *testing.T) {
	X, y := makeBinary()
	a := NewAdaBoostClassifier().WithNEstimators(10)
	a.Fit(X, y) //nolint:errcheck
	fi := a.FeatureImportances()
	if len(fi) != 2 {
		t.Fatalf("feature importances length: want 2, got %d", len(fi))
	}
	sum := fi[0] + fi[1]
	if sum <= 0 {
		t.Errorf("feature importances sum should be > 0, got %f", sum)
	}
}

func TestAdaBoostFeatureImportancesBeforeFit(t *testing.T) {
	a := NewAdaBoostClassifier()
	fi := a.FeatureImportances()
	if fi != nil {
		t.Error("FeatureImportances should return nil before Fit")
	}
}

// --- GetParams / SetParams ---------------------------------------------------

func TestAdaBoostGetParams(t *testing.T) {
	a := NewAdaBoostClassifier().WithNEstimators(15).WithLearningRate(0.3)
	p := a.GetParams()
	if p["n_estimators"].(int) != 15 {
		t.Errorf("n_estimators: want 15, got %v", p["n_estimators"])
	}
	if p["learning_rate"].(float64) != 0.3 {
		t.Errorf("learning_rate: want 0.3, got %v", p["learning_rate"])
	}
}

func TestAdaBoostSetParamsInt(t *testing.T) {
	a := NewAdaBoostClassifier()
	if err := a.SetParams(map[string]any{"n_estimators": 7}); err != nil {
		t.Fatal(err)
	}
	if a.NEstimators != 7 {
		t.Errorf("want 7, got %d", a.NEstimators)
	}
}

func TestAdaBoostSetParamsFloat(t *testing.T) {
	a := NewAdaBoostClassifier()
	if err := a.SetParams(map[string]any{
		"n_estimators":  float64(12),
		"learning_rate": float64(0.8),
		"random_state":  float64(99),
	}); err != nil {
		t.Fatal(err)
	}
	if a.NEstimators != 12 || a.LearningRate != 0.8 || a.RandomState != 99 {
		t.Error("SetParams float conversion failed")
	}
}

func TestAdaBoostSetParamsInvalid(t *testing.T) {
	a := NewAdaBoostClassifier()
	if err := a.SetParams(map[string]any{"n_estimators": "bad"}); err == nil {
		t.Error("expected error for bad n_estimators type")
	}
	if err := a.SetParams(map[string]any{"learning_rate": "bad"}); err == nil {
		t.Error("expected error for bad learning_rate type")
	}
	if err := a.SetParams(map[string]any{"random_state": "bad"}); err == nil {
		t.Error("expected error for bad random_state type")
	}
}

// --- JSON serialisation ------------------------------------------------------

func TestAdaBoostMarshalUnmarshal(t *testing.T) {
	X, y := makeBinary()
	a := NewAdaBoostClassifier().WithNEstimators(10)
	if err := a.Fit(X, y); err != nil {
		t.Fatalf("Fit: %v", err)
	}
	origScore, _ := a.Score(X, y)

	data, err := json.Marshal(a)
	if err != nil {
		t.Fatalf("Marshal: %v", err)
	}

	a2 := &AdaBoostClassifier{}
	if err := json.Unmarshal(data, a2); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}
	newScore, err := a2.Score(X, y)
	if err != nil {
		t.Fatalf("Score after unmarshal: %v", err)
	}
	if newScore != origScore {
		t.Errorf("score changed after round-trip: %f vs %f", origScore, newScore)
	}
}

func TestAdaBoostMarshalUnmarshalUnfitted(t *testing.T) {
	a := NewAdaBoostClassifier()
	data, err := json.Marshal(a)
	if err != nil {
		t.Fatalf("Marshal: %v", err)
	}
	a2 := &AdaBoostClassifier{}
	if err := json.Unmarshal(data, a2); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}
	if a2.NEstimators != 50 {
		t.Errorf("NEstimators after round-trip: want 50, got %d", a2.NEstimators)
	}
}

// --- Interface compliance ----------------------------------------------------

func TestAdaBoostImplementsInterfaces(t *testing.T) {
	var _ base.Estimator = (*AdaBoostClassifier)(nil)
	var _ base.Predictor = (*AdaBoostClassifier)(nil)
	var _ base.Scorer = (*AdaBoostClassifier)(nil)
}

// --- sortFloat64s helper ------------------------------------------------------

func TestSortFloat64s(t *testing.T) {
	s := []float64{3, 1, 4, 1, 5, 9, 2, 6}
	sortFloat64s(s)
	for i := 1; i < len(s); i++ {
		if s[i] < s[i-1] {
			t.Fatalf("not sorted at index %d: %v", i, s)
		}
	}
}

func TestAdaBoostSetParamsIntTypes(t *testing.T) {
	a := NewAdaBoostClassifier()
	// Test int learning_rate and int random_state
	a.SetParams(map[string]any{"learning_rate": 2, "random_state": 123})
	if a.RandomState != 123 {
		t.Error("random_state int not set")
	}
}

func TestAdaBoostSetParamsFloat64RandomState(t *testing.T) {
	a := NewAdaBoostClassifier()
	a.SetParams(map[string]any{"random_state": 42.0})
	if a.RandomState != 42 {
		t.Error("random_state float64 not set")
	}
}

func TestAdaBoostSetParamsInvalidLR(t *testing.T) {
	a := NewAdaBoostClassifier()
	err := a.SetParams(map[string]any{"learning_rate": "bad"})
	if err == nil {
		t.Error("invalid learning_rate type should error")
	}
}

func TestAdaBoostJSONInvalid(t *testing.T) {
	a := &AdaBoostClassifier{}
	if err := a.UnmarshalJSON([]byte(`{bad`)); err == nil {
		t.Error("invalid JSON should error")
	}
}

func TestAdaBoostEmptyStumps(t *testing.T) {
	// All identical data → stumps can't split → error expected
	xd := make([]float64, 20)
	yd := []float64{0, 0, 0, 0, 0, 1, 1, 1, 1, 1}
	X := numgo.NewNDArray([]int{10, 2}, xd)
	y := numgo.NewNDArray([]int{10}, yd)
	a := NewAdaBoostClassifier().WithNEstimators(5).WithRandomState(42)
	// Even if stumps are weak, should not panic
	a.Fit(X, y)
}
