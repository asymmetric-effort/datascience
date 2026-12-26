package base

import (
	"encoding/json"
	"errors"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// mockClassifier implements Estimator + Predictor for testing.
type mockClassifier struct {
	fitted bool
	params map[string]any
}

func (m *mockClassifier) Fit(X, y *numgo.NDArray) error {
	m.fitted = true
	return nil
}

func (m *mockClassifier) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !m.fitted {
		return nil, &NotFittedError{Name: "mockClassifier"}
	}
	// Predict all zeros
	n := X.Shape()[0]
	return numgo.NewNDArray([]int{n}, make([]float64, n)), nil
}

func (m *mockClassifier) GetParams() map[string]any {
	if m.params == nil {
		return map[string]any{}
	}
	return m.params
}

func (m *mockClassifier) SetParams(params map[string]any) error {
	m.params = params
	return nil
}

// mockRegressor implements Estimator + Predictor for regression testing.
type mockRegressor struct {
	fitted bool
}

func (m *mockRegressor) Fit(X, y *numgo.NDArray) error {
	m.fitted = true
	return nil
}

func (m *mockRegressor) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !m.fitted {
		return nil, &NotFittedError{Name: "mockRegressor"}
	}
	// Predict the mean (3.0)
	n := X.Shape()[0]
	data := make([]float64, n)
	for i := range data {
		data[i] = 3.0
	}
	return numgo.NewNDArray([]int{n}, data), nil
}

func (m *mockRegressor) GetParams() map[string]any {
	return map[string]any{}
}

func (m *mockRegressor) SetParams(params map[string]any) error {
	return nil
}

// mockTransformer implements Estimator + Transformer for testing.
type mockTransformer struct {
	fitted bool
}

func (m *mockTransformer) Fit(X, y *numgo.NDArray) error {
	m.fitted = true
	return nil
}

func (m *mockTransformer) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !m.fitted {
		return nil, &NotFittedError{Name: "mockTransformer"}
	}
	return X, nil
}

func (m *mockTransformer) FitTransform(X, y *numgo.NDArray) (*numgo.NDArray, error) {
	if err := m.Fit(X, y); err != nil {
		return nil, err
	}
	return m.Transform(X)
}

func (m *mockTransformer) GetParams() map[string]any {
	return map[string]any{}
}

func (m *mockTransformer) SetParams(params map[string]any) error {
	return nil
}

// --- Interface Compile-Time Assertions ---

var _ Estimator = (*mockClassifier)(nil)
var _ Predictor = (*mockClassifier)(nil)
var _ Estimator = (*mockRegressor)(nil)
var _ Predictor = (*mockRegressor)(nil)
var _ Estimator = (*mockTransformer)(nil)
var _ Transformer = (*mockTransformer)(nil)

// --- Interface Tests ---

func TestEstimatorFit(t *testing.T) {
	m := &mockClassifier{}
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	y := numgo.NewNDArray([]int{3}, []float64{0, 1, 0})
	err := m.Fit(X, y)
	if err != nil {
		t.Fatal(err)
	}
	if !m.fitted {
		t.Error("model should be fitted")
	}
}

func TestPredictorPredict(t *testing.T) {
	m := &mockClassifier{fitted: true}
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	pred, err := m.Predict(X)
	if err != nil {
		t.Fatal(err)
	}
	if pred.Shape()[0] != 3 {
		t.Errorf("expected 3 predictions, got %d", pred.Shape()[0])
	}
}

func TestPredictBeforeFit(t *testing.T) {
	m := &mockClassifier{}
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	_, err := m.Predict(X)
	if err == nil {
		t.Error("predict before fit should return error")
	}
	if !errors.Is(err, ErrNotFitted) {
		t.Error("error should be ErrNotFitted")
	}
}

func TestGetSetParams(t *testing.T) {
	m := &mockClassifier{}
	m.SetParams(map[string]any{"C": 1.0, "kernel": "rbf"})
	params := m.GetParams()
	if params["C"] != 1.0 {
		t.Error("param C should be 1.0")
	}
	if params["kernel"] != "rbf" {
		t.Error("param kernel should be rbf")
	}
}

// --- Error Type Tests ---

func TestNotFittedError(t *testing.T) {
	err := &NotFittedError{Name: "SVM"}
	if !errors.Is(err, ErrNotFitted) {
		t.Error("NotFittedError should match ErrNotFitted")
	}
	if err.Error() != "ml: SVM not fitted; call Fit() first" {
		t.Errorf("unexpected error message: %s", err.Error())
	}
}

func TestInvalidInputError(t *testing.T) {
	err := &InvalidInputError{Msg: "X has wrong shape"}
	if !errors.Is(err, ErrInvalidInput) {
		t.Error("InvalidInputError should match ErrInvalidInput")
	}
	if err.Error() != "ml: invalid input: X has wrong shape" {
		t.Errorf("unexpected error message: %s", err.Error())
	}
}

// --- Mixin Tests ---

func TestClassifierMixinScore(t *testing.T) {
	m := &mockClassifier{fitted: true}
	mixin := ClassifierMixin{}
	X := numgo.NewNDArray([]int{4, 1}, []float64{1, 2, 3, 4})
	y := numgo.NewNDArray([]int{4}, []float64{0, 0, 0, 0}) // all zeros → 100% accuracy
	score, err := mixin.Score(m, X, y)
	if err != nil {
		t.Fatal(err)
	}
	if score != 1.0 {
		t.Errorf("perfect accuracy expected 1.0, got %f", score)
	}
}

func TestClassifierMixinScoreLengthMismatch(t *testing.T) {
	m := &mockClassifier{fitted: true}
	mixin := ClassifierMixin{}
	X := numgo.NewNDArray([]int{4, 1}, []float64{1, 2, 3, 4})
	y := numgo.NewNDArray([]int{3}, []float64{0, 0, 0})
	_, err := mixin.Score(m, X, y)
	if err == nil {
		t.Error("mismatched lengths should return error")
	}
}

func TestRegressorMixinScore(t *testing.T) {
	m := &mockRegressor{fitted: true}
	mixin := RegressorMixin{}
	X := numgo.NewNDArray([]int{5, 1}, []float64{1, 2, 3, 4, 5})
	y := numgo.NewNDArray([]int{5}, []float64{1, 2, 3, 4, 5})
	score, err := mixin.Score(m, X, y)
	if err != nil {
		t.Fatal(err)
	}
	// Predicting constant 3.0 on data [1,2,3,4,5] → R² = 1 - SS_res/SS_tot
	// SS_res = (1-3)²+(2-3)²+(3-3)²+(4-3)²+(5-3)² = 10
	// SS_tot = (1-3)²+(2-3)²+(3-3)²+(4-3)²+(5-3)² = 10
	// R² = 1 - 10/10 = 0
	if math.Abs(score) > 0.01 {
		t.Errorf("R² for constant prediction should be ~0, got %f", score)
	}
}

func TestRegressorMixinScoreConstant(t *testing.T) {
	m := &mockRegressor{fitted: true}
	mixin := RegressorMixin{}
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	y := numgo.NewNDArray([]int{3}, []float64{3, 3, 3}) // all same as prediction
	score, err := mixin.Score(m, X, y)
	if err != nil {
		t.Fatal(err)
	}
	// SS_tot = 0 → R² = 0 (by convention)
	if score != 0 {
		t.Errorf("R² for constant true values should be 0, got %f", score)
	}
}

// --- Utility Tests ---

func TestIsFittedFalse(t *testing.T) {
	m := &mockClassifier{}
	if IsFitted(m) {
		t.Error("unfitted model should return false")
	}
}

func TestIsFittedTrue(t *testing.T) {
	m := &mockClassifier{fitted: true}
	if !IsFitted(m) {
		t.Error("fitted model should return true")
	}
}

func TestIsFittedTransformer(t *testing.T) {
	m := &mockTransformer{}
	if IsFitted(m) {
		t.Error("unfitted transformer should return false")
	}
	m.fitted = true
	if !IsFitted(m) {
		t.Error("fitted transformer should return true")
	}
}

func TestValidateInputValid(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	y := numgo.NewNDArray([]int{3}, []float64{0, 1, 0})
	err := ValidateInput(X, y)
	if err != nil {
		t.Errorf("valid input should not error: %v", err)
	}
}

func TestValidateInputNilX(t *testing.T) {
	err := ValidateInput(nil, nil)
	if err == nil {
		t.Error("nil X should return error")
	}
}

func TestValidateInputShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	y := numgo.NewNDArray([]int{5}, []float64{0, 1, 0, 1, 0})
	err := ValidateInput(X, y)
	if err == nil {
		t.Error("shape mismatch should return error")
	}
}

func TestValidateInputNaNInX(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, math.NaN(), 3})
	err := ValidateInput(X, nil)
	if err == nil {
		t.Error("NaN in X should return error")
	}
}

func TestValidateInputNaNInY(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	y := numgo.NewNDArray([]int{3}, []float64{0, math.NaN(), 1})
	err := ValidateInput(X, y)
	if err == nil {
		t.Error("NaN in y should return error")
	}
}

func TestValidateInputNilY(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	err := ValidateInput(X, nil)
	if err != nil {
		t.Error("nil y should be allowed (unsupervised)")
	}
}

// --- JSON Tests ---

func TestParamsToJSON(t *testing.T) {
	params := map[string]any{"C": 1.0, "kernel": "rbf"}
	data, err := ParamsToJSON(params)
	if err != nil {
		t.Fatal(err)
	}
	var decoded map[string]any
	json.Unmarshal(data, &decoded)
	if decoded["kernel"] != "rbf" {
		t.Error("JSON should preserve kernel param")
	}
}

func TestParamsFromJSON(t *testing.T) {
	data := []byte(`{"C": 1.0, "kernel": "rbf"}`)
	params, err := ParamsFromJSON(data)
	if err != nil {
		t.Fatal(err)
	}
	if params["kernel"] != "rbf" {
		t.Error("should parse kernel param")
	}
}

func TestParamsFromJSONInvalid(t *testing.T) {
	_, err := ParamsFromJSON([]byte(`{invalid`))
	if err == nil {
		t.Error("invalid JSON should return error")
	}
}

func TestClassifierMixinScoreNotFitted(t *testing.T) {
	m := &mockClassifier{} // not fitted
	mixin := ClassifierMixin{}
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	y := numgo.NewNDArray([]int{3}, []float64{0, 1, 0})
	_, err := mixin.Score(m, X, y)
	if err == nil {
		t.Error("score on unfitted should return error")
	}
}

func TestRegressorMixinScoreNotFitted(t *testing.T) {
	m := &mockRegressor{} // not fitted
	mixin := RegressorMixin{}
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	y := numgo.NewNDArray([]int{3}, []float64{1, 2, 3})
	_, err := mixin.Score(m, X, y)
	if err == nil {
		t.Error("score on unfitted should return error")
	}
}

func TestRegressorMixinScoreLengthMismatch(t *testing.T) {
	m := &mockRegressor{fitted: true}
	mixin := RegressorMixin{}
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	y := numgo.NewNDArray([]int{5}, []float64{1, 2, 3, 4, 5})
	_, err := mixin.Score(m, X, y)
	if err == nil {
		t.Error("mismatched lengths should return error")
	}
}

func TestIsFittedNonPredictorNonTransformer(t *testing.T) {
	// A model that is Estimator only (no Predict or Transform)
	type simpleEstimator struct {
		mockClassifier
	}
	// IsFitted falls through to false for non-predictor/non-transformer
	// But mockClassifier IS a Predictor, so this test just verifies the probe behavior
	m := &simpleEstimator{}
	if IsFitted(m) {
		t.Error("unfitted should return false")
	}
}

func TestValidateInputEmptyShape(t *testing.T) {
	X := numgo.NewNDArray([]int{}, nil)
	err := ValidateInput(X, nil)
	if err == nil {
		t.Error("empty shape should return error")
	}
}

func TestValidateInputYEmptyShape(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	y := numgo.NewNDArray([]int{}, nil)
	err := ValidateInput(X, y)
	if err == nil {
		t.Error("y with empty shape should return error")
	}
}

func TestTransformerMixinFitTransform(t *testing.T) {
	m := &mockTransformer{}
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	result, err := m.FitTransform(X, nil)
	if err != nil {
		t.Fatal(err)
	}
	if result == nil {
		t.Error("FitTransform should return result")
	}
	if !m.fitted {
		t.Error("FitTransform should fit the model")
	}
}

// pureEstimator implements only Estimator (no Predictor, no Transformer).
type pureEstimator struct{}

func (p *pureEstimator) Fit(X, y *numgo.NDArray) error         { return nil }
func (p *pureEstimator) GetParams() map[string]any             { return nil }
func (p *pureEstimator) SetParams(params map[string]any) error { return nil }

func TestIsFittedPureEstimator(t *testing.T) {
	// Estimator with no Predict or Transform → IsFitted returns false
	pe := &pureEstimator{}
	if IsFitted(pe) {
		t.Error("pure Estimator (no Predictor/Transformer) should return false")
	}
}

func TestClone_NoCloner(t *testing.T) {
	est := &pureEstimator{}
	_, err := Clone(est)
	if err == nil {
		t.Error("expected error for non-Cloner estimator")
	}
}

// mockCloner implements Cloner for testing.
type mockCloner struct {
	pureEstimator
	cloned bool
}

func (m *mockCloner) Clone() Estimator {
	return &mockCloner{cloned: true}
}

func TestClone_WithCloner(t *testing.T) {
	est := &mockCloner{}
	cloned, err := Clone(est)
	if err != nil {
		t.Fatalf("Clone: %v", err)
	}
	mc, ok := cloned.(*mockCloner)
	if !ok {
		t.Fatal("expected *mockCloner")
	}
	if !mc.cloned {
		t.Error("expected cloned flag to be set")
	}
}
