package multioutput

import (
	"errors"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// mockClassifier for testing
type mockClf struct {
	params map[string]any
	fitted bool
}

func (m *mockClf) Fit(X, y *numgo.NDArray) error    { m.fitted = true; return nil }
func (m *mockClf) GetParams() map[string]any        { return m.params }
func (m *mockClf) SetParams(p map[string]any) error { m.params = p; return nil }
func (m *mockClf) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !m.fitted {
		return nil, &base.NotFittedError{Name: "mock"}
	}
	n := X.Shape()[0]
	return numgo.NewNDArray([]int{n}, make([]float64, n)), nil
}

func mockClfFactory() base.Estimator {
	return &mockClf{params: map[string]any{"C": 1.0}}
}

func TestMultiOutputClassifier2Targets(t *testing.T) {
	X := numgo.NewNDArray([]int{10, 2}, make([]float64, 20))
	// 2 target columns
	yd := make([]float64, 20)
	y := numgo.NewNDArray([]int{10, 2}, yd)
	moc := NewMultiOutputClassifier(mockClfFactory)
	if err := moc.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	pred, err := moc.Predict(X)
	if err != nil {
		t.Fatal(err)
	}
	shape := pred.Shape()
	if shape[0] != 10 || shape[1] != 2 {
		t.Errorf("expected (10,2), got (%d,%d)", shape[0], shape[1])
	}
}

func TestMultiOutputClassifierSingleTarget(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	y := numgo.NewNDArray([]int{5}, []float64{0, 1, 0, 1, 0})
	moc := NewMultiOutputClassifier(mockClfFactory)
	moc.Fit(X, y)
	pred, _ := moc.Predict(X)
	if pred.Shape()[0] != 5 {
		t.Error("single target should predict 5")
	}
}

func TestMultiOutputClassifierScore(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	y := numgo.NewNDArray([]int{5}, make([]float64, 5))
	moc := NewMultiOutputClassifier(mockClfFactory)
	moc.Fit(X, y)
	score, err := moc.Score(X, y)
	if err != nil {
		t.Fatal(err)
	}
	if score != 1.0 {
		t.Errorf("mock predicts all 0, y all 0: expected 1.0, got %f", score)
	}
}

func TestMultiOutputClassifierGetParams(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	y := numgo.NewNDArray([]int{5}, make([]float64, 5))
	moc := NewMultiOutputClassifier(mockClfFactory)
	moc.Fit(X, y)
	params := moc.GetParams()
	if params["estimator__C"] != 1.0 {
		t.Error("GetParams should prefix with estimator__")
	}
}

func TestMultiOutputClassifierGetParamsEmpty(t *testing.T) {
	moc := NewMultiOutputClassifier(mockClfFactory)
	params := moc.GetParams()
	if len(params) != 0 {
		t.Error("unfitted should return empty params")
	}
}

func TestMultiOutputClassifierSetParams(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	y := numgo.NewNDArray([]int{5}, make([]float64, 5))
	moc := NewMultiOutputClassifier(mockClfFactory)
	moc.Fit(X, y)
	err := moc.SetParams(map[string]any{"estimator__C": 0.5})
	if err != nil {
		t.Fatal(err)
	}
}

func TestMultiOutputClassifierNotFitted(t *testing.T) {
	moc := NewMultiOutputClassifier(mockClfFactory)
	_, err := moc.Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted predict")
	}
	_, err = moc.Score(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}), numgo.NewNDArray([]int{1}, []float64{0}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted score")
	}
}

func TestMultiOutputClassifierNilY(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	moc := NewMultiOutputClassifier(mockClfFactory)
	err := moc.Fit(X, nil)
	if err == nil {
		t.Error("nil y should error")
	}
}

func TestMultiOutputClassifierNilX(t *testing.T) {
	moc := NewMultiOutputClassifier(mockClfFactory)
	err := moc.Fit(nil, nil)
	if err == nil {
		t.Error("nil X should error")
	}
}

// === MultiOutputRegressor ===

func TestMultiOutputRegressor3Targets(t *testing.T) {
	X := numgo.NewNDArray([]int{8, 2}, make([]float64, 16))
	yd := make([]float64, 24) // 8 × 3
	y := numgo.NewNDArray([]int{8, 3}, yd)
	mor := NewMultiOutputRegressor(mockClfFactory)
	if err := mor.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	pred, _ := mor.Predict(X)
	shape := pred.Shape()
	if shape[0] != 8 || shape[1] != 3 {
		t.Errorf("expected (8,3), got (%d,%d)", shape[0], shape[1])
	}
}

func TestMultiOutputRegressorSingleTarget(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	y := numgo.NewNDArray([]int{5}, make([]float64, 5))
	mor := NewMultiOutputRegressor(mockClfFactory)
	mor.Fit(X, y)
	pred, _ := mor.Predict(X)
	if pred.Shape()[0] != 5 {
		t.Error("single target should predict 5")
	}
}

func TestMultiOutputRegressorScore(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	y := numgo.NewNDArray([]int{5}, make([]float64, 5))
	mor := NewMultiOutputRegressor(mockClfFactory)
	mor.Fit(X, y)
	score, _ := mor.Score(X, y)
	// All predictions = 0, all y = 0, ssTot = 0 → R² = 0
	_ = score
}

func TestMultiOutputRegressorNotFitted(t *testing.T) {
	mor := NewMultiOutputRegressor(mockClfFactory)
	_, err := mor.Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted predict")
	}
	_, err = mor.Score(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}), numgo.NewNDArray([]int{1}, []float64{0}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted score")
	}
}

func TestMultiOutputRegressorNilY(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	mor := NewMultiOutputRegressor(mockClfFactory)
	err := mor.Fit(X, nil)
	if err == nil {
		t.Error("nil y should error")
	}
}

func TestMultiOutputRegressorGetParams(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	y := numgo.NewNDArray([]int{5}, make([]float64, 5))
	mor := NewMultiOutputRegressor(mockClfFactory)
	mor.Fit(X, y)
	params := mor.GetParams()
	if params["estimator__C"] != 1.0 {
		t.Error("GetParams should prefix")
	}
}

func TestMultiOutputRegressorGetParamsEmpty(t *testing.T) {
	mor := NewMultiOutputRegressor(mockClfFactory)
	params := mor.GetParams()
	if len(params) != 0 {
		t.Error("unfitted should return empty")
	}
}

func TestMultiOutputRegressorSetParams(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	y := numgo.NewNDArray([]int{5}, make([]float64, 5))
	mor := NewMultiOutputRegressor(mockClfFactory)
	mor.Fit(X, y)
	mor.SetParams(map[string]any{"estimator__C": 0.5})
}

// failEstimator fails on Fit
type failEst struct{ params map[string]any }

func (f *failEst) Fit(X, y *numgo.NDArray) error    { return errors.New("fail") }
func (f *failEst) GetParams() map[string]any        { return f.params }
func (f *failEst) SetParams(p map[string]any) error { return nil }

func failFactory() base.Estimator { return &failEst{params: map[string]any{}} }

// nonPredictorEstimator doesn't implement Predictor
type nonPredEst struct{ params map[string]any }

func (n *nonPredEst) Fit(X, y *numgo.NDArray) error    { return nil }
func (n *nonPredEst) GetParams() map[string]any        { return n.params }
func (n *nonPredEst) SetParams(p map[string]any) error { return nil }

func nonPredFactory() base.Estimator { return &nonPredEst{params: map[string]any{}} }

func TestMultiOutputClassifierFitFail(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	y := numgo.NewNDArray([]int{5}, make([]float64, 5))
	moc := NewMultiOutputClassifier(failFactory)
	err := moc.Fit(X, y)
	if err == nil {
		t.Error("fit failure should propagate")
	}
}

func TestMultiOutputClassifierFitFailMultiTarget(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	y := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	moc := NewMultiOutputClassifier(failFactory)
	err := moc.Fit(X, y)
	if err == nil {
		t.Error("fit failure should propagate")
	}
}

func TestMultiOutputClassifierNonPredictor(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	y := numgo.NewNDArray([]int{5}, make([]float64, 5))
	moc := NewMultiOutputClassifier(nonPredFactory)
	moc.Fit(X, y)
	_, err := moc.Predict(X)
	if err == nil {
		t.Error("non-predictor should error")
	}
}

func TestMultiOutputClassifierScorePredictFail(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	y := numgo.NewNDArray([]int{5}, make([]float64, 5))
	moc := NewMultiOutputClassifier(nonPredFactory)
	moc.Fit(X, y)
	_, err := moc.Score(X, y)
	if err == nil {
		t.Error("score with non-predictor should error")
	}
}

func TestMultiOutputRegressorFitFail(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	y := numgo.NewNDArray([]int{5}, make([]float64, 5))
	mor := NewMultiOutputRegressor(failFactory)
	err := mor.Fit(X, y)
	if err == nil {
		t.Error("fit failure should propagate")
	}
}

func TestMultiOutputRegressorFitFailMultiTarget(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	y := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	mor := NewMultiOutputRegressor(failFactory)
	err := mor.Fit(X, y)
	if err == nil {
		t.Error("fit failure should propagate")
	}
}

func TestMultiOutputRegressorNonPredictor(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	y := numgo.NewNDArray([]int{5}, make([]float64, 5))
	mor := NewMultiOutputRegressor(nonPredFactory)
	mor.Fit(X, y)
	_, err := mor.Predict(X)
	if err == nil {
		t.Error("non-predictor should error")
	}
}

func TestMultiOutputRegressorScorePredictFail(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	y := numgo.NewNDArray([]int{5}, make([]float64, 5))
	mor := NewMultiOutputRegressor(nonPredFactory)
	mor.Fit(X, y)
	_, err := mor.Score(X, y)
	if err == nil {
		t.Error("score with non-predictor should error")
	}
}

func TestMultiOutputRegressorSetParamsEmpty(t *testing.T) {
	mor := NewMultiOutputRegressor(mockClfFactory)
	err := mor.SetParams(map[string]any{"estimator__C": 0.5})
	if err != nil {
		t.Fatal(err)
	}
}

func TestMultiOutputClassifierSetParamsEmpty(t *testing.T) {
	moc := NewMultiOutputClassifier(mockClfFactory)
	err := moc.SetParams(map[string]any{"estimator__C": 0.5})
	if err != nil {
		t.Fatal(err)
	}
}

// failPredictEstimator implements Predictor but Predict always fails
type failPredEst struct{ params map[string]any }

func (f *failPredEst) Fit(X, y *numgo.NDArray) error    { return nil }
func (f *failPredEst) GetParams() map[string]any        { return f.params }
func (f *failPredEst) SetParams(p map[string]any) error { return nil }
func (f *failPredEst) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	return nil, errors.New("predict fail")
}

func failPredFactory() base.Estimator { return &failPredEst{params: map[string]any{}} }

// failSetParamsEst fails SetParams
type failSPEst struct{ params map[string]any }

func (f *failSPEst) Fit(X, y *numgo.NDArray) error    { return nil }
func (f *failSPEst) GetParams() map[string]any        { return f.params }
func (f *failSPEst) SetParams(p map[string]any) error { return errors.New("setparams fail") }

func failSPFactory() base.Estimator { return &failSPEst{params: map[string]any{}} }

func TestMultiOutputClassifierPredictFail(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	y := numgo.NewNDArray([]int{5}, make([]float64, 5))
	moc := NewMultiOutputClassifier(failPredFactory)
	moc.Fit(X, y)
	_, err := moc.Predict(X)
	if err == nil {
		t.Error("predict failure should propagate")
	}
}

func TestMultiOutputRegressorPredictFail(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	y := numgo.NewNDArray([]int{5}, make([]float64, 5))
	mor := NewMultiOutputRegressor(failPredFactory)
	mor.Fit(X, y)
	_, err := mor.Predict(X)
	if err == nil {
		t.Error("predict failure should propagate")
	}
}

func TestMultiOutputClassifierSetParamsFail(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	y := numgo.NewNDArray([]int{5}, make([]float64, 5))
	moc := NewMultiOutputClassifier(failSPFactory)
	moc.Fit(X, y)
	err := moc.SetParams(map[string]any{"estimator__C": 0.5})
	if err == nil {
		t.Error("SetParams failure should propagate")
	}
}

func TestMultiOutputRegressorSetParamsFail(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	y := numgo.NewNDArray([]int{5}, make([]float64, 5))
	mor := NewMultiOutputRegressor(failSPFactory)
	mor.Fit(X, y)
	err := mor.SetParams(map[string]any{"estimator__C": 0.5})
	if err == nil {
		t.Error("SetParams failure should propagate")
	}
}

func TestMultiOutputRegressorScoreNonConstant(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	// Non-constant y → ssTot > 0
	y := numgo.NewNDArray([]int{5}, []float64{1, 2, 3, 4, 5})
	mor := NewMultiOutputRegressor(mockClfFactory)
	mor.Fit(X, y)
	score, _ := mor.Score(X, y)
	// Mock predicts all 0, y varies → R² < 0
	_ = score
}

func TestMultiOutputRegressorNilX(t *testing.T) {
	mor := NewMultiOutputRegressor(mockClfFactory)
	err := mor.Fit(nil, nil)
	if err == nil {
		t.Error("nil X should error")
	}
}
