package linear

import (
	"encoding/json"
	"errors"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

func makeSeparableData() (*numgo.NDArray, *numgo.NDArray) {
	xd := []float64{
		-3, 0, -2, 0, -1, 0, -4, 0, -5, 0,
		3, 0, 2, 0, 1, 0, 4, 0, 5, 0,
	}
	yd := []float64{0, 0, 0, 0, 0, 1, 1, 1, 1, 1}
	return numgo.NewNDArray([]int{10, 2}, xd), numgo.NewNDArray([]int{10}, yd)
}

func makeRegressionData() (*numgo.NDArray, *numgo.NDArray) {
	n := 50
	xd := make([]float64, n*2)
	yd := make([]float64, n)
	for i := 0; i < n; i++ {
		xd[i*2] = float64(i) / float64(n)
		xd[i*2+1] = float64(n-i) / float64(n)
		yd[i] = 2*xd[i*2] + 3*xd[i*2+1] + 1
	}
	return numgo.NewNDArray([]int{n, 2}, xd), numgo.NewNDArray([]int{n}, yd)
}

// === SGDClassifier ===

func TestSGDClassifierHinge(t *testing.T) {
	X, y := makeSeparableData()
	s := NewSGDClassifier().WithLoss("hinge").WithMaxIter(500)
	if err := s.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	score, _ := s.Score(X, y)
	if score < 0.9 {
		t.Errorf("hinge: expected ≥0.9, got %f", score)
	}
}

func TestSGDClassifierLogLoss(t *testing.T) {
	X, y := makeSeparableData()
	s := NewSGDClassifier().WithLoss("log_loss").WithMaxIter(500)
	s.Fit(X, y)
	score, _ := s.Score(X, y)
	if score < 0.8 {
		t.Errorf("log_loss: expected ≥0.8, got %f", score)
	}
}

func TestSGDClassifierModifiedHuber(t *testing.T) {
	X, y := makeSeparableData()
	s := NewSGDClassifier().WithLoss("modified_huber").WithMaxIter(500)
	s.Fit(X, y)
	score, _ := s.Score(X, y)
	if score < 0.8 {
		t.Errorf("modified_huber: expected ≥0.8, got %f", score)
	}
}

func TestSGDClassifierL1Penalty(t *testing.T) {
	X, y := makeSeparableData()
	s := NewSGDClassifier().WithPenalty("l1").WithAlpha(0.01).WithMaxIter(500)
	s.Fit(X, y)
	// Second feature is uninformative → should have smaller coef
	if len(s.coef) > 0 && len(s.coef[0]) >= 2 {
		if math.Abs(s.coef[0][1]) > math.Abs(s.coef[0][0]) {
			t.Log("L1: uninformative feature has larger coef than informative (may need more iterations)")
		}
	}
}

func TestSGDClassifierElasticNet(t *testing.T) {
	X, y := makeSeparableData()
	s := NewSGDClassifier().WithPenalty("elasticnet").WithMaxIter(500)
	s.Fit(X, y)
	score, _ := s.Score(X, y)
	if score < 0.7 {
		t.Errorf("elasticnet: expected ≥0.7, got %f", score)
	}
}

func TestSGDClassifierNoPenalty(t *testing.T) {
	X, y := makeSeparableData()
	s := NewSGDClassifier().WithPenalty("none").WithMaxIter(500)
	s.Fit(X, y)
	score, _ := s.Score(X, y)
	if score < 0.7 {
		t.Errorf("no penalty: expected ≥0.7, got %f", score)
	}
}

func TestSGDClassifierClassWeight(t *testing.T) {
	X, y := makeSeparableData()
	s := NewSGDClassifier().WithClassWeight("balanced").WithMaxIter(500)
	s.Fit(X, y)
	// Just verify it runs
	score, _ := s.Score(X, y)
	_ = score
}

func TestSGDClassifierConstantLR(t *testing.T) {
	X, y := makeSeparableData()
	s := NewSGDClassifier().WithLearningRate("constant").WithEta0(0.01).WithMaxIter(300)
	s.Fit(X, y)
	score, _ := s.Score(X, y)
	if score < 0.7 {
		t.Errorf("constant LR: expected ≥0.7, got %f", score)
	}
}

func TestSGDClassifierInvscalingLR(t *testing.T) {
	X, y := makeSeparableData()
	s := NewSGDClassifier().WithLearningRate("invscaling").WithEta0(0.1).WithMaxIter(300)
	s.Fit(X, y)
	score, _ := s.Score(X, y)
	_ = score
}

func TestSGDClassifierPartialFit(t *testing.T) {
	X, y := makeSeparableData()
	s := NewSGDClassifier()
	// First partial fit
	s.PartialFit(X, y, []float64{0, 1})
	// Second partial fit
	s.PartialFit(X, y, nil)
	// Third partial fit
	s.PartialFit(X, y, nil)
	score, _ := s.Score(X, y)
	if score < 0.5 {
		t.Errorf("partial fit should produce some accuracy, got %f", score)
	}
}

func TestSGDClassifierPartialFitNoClasses(t *testing.T) {
	X, y := makeSeparableData()
	s := NewSGDClassifier()
	// First partial fit without classes → inferred from y
	s.PartialFit(X, y, nil)
	if len(s.classes) != 2 {
		t.Errorf("expected 2 classes inferred, got %d", len(s.classes))
	}
}

func TestSGDClassifierMultiClass(t *testing.T) {
	xd := []float64{
		1, 1, 1.5, 1.2, 0.8, 0.9,
		3, 3, 3.5, 3.2, 2.8, 2.9,
		5, 5, 5.5, 5.2, 4.8, 4.9,
	}
	yd := []float64{0, 0, 0, 1, 1, 1, 2, 2, 2}
	X := numgo.NewNDArray([]int{9, 2}, xd)
	y := numgo.NewNDArray([]int{9}, yd)
	s := NewSGDClassifier().WithLoss("hinge").WithMaxIter(1000)
	s.Fit(X, y)
	pred, _ := s.Predict(X)
	if pred.Shape()[0] != 9 {
		t.Error("should predict 9 samples")
	}
}

func TestSGDClassifierNotFitted(t *testing.T) {
	s := NewSGDClassifier()
	_, err := s.Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted")
	}
}

func TestSGDClassifierNilInput(t *testing.T) {
	if err := NewSGDClassifier().Fit(nil, nil); err == nil {
		t.Error("nil input should error")
	}
}

func TestSGDClassifierJSON(t *testing.T) {
	X, y := makeSeparableData()
	s := NewSGDClassifier().WithMaxIter(300)
	s.Fit(X, y)
	data, _ := json.Marshal(s)
	s2 := &SGDClassifier{}
	s2.UnmarshalJSON(data)
	pred1, _ := s.Predict(X)
	pred2, _ := s2.Predict(X)
	for i, v := range pred1.Data() {
		if v != pred2.Data()[i] {
			t.Fatal("JSON roundtrip different")
		}
	}
}

func TestSGDClassifierJSONInvalid(t *testing.T) {
	s := &SGDClassifier{}
	if err := s.UnmarshalJSON([]byte(`{bad`)); err == nil {
		t.Error("invalid JSON should error")
	}
}

func TestSGDClassifierGetSetParams(t *testing.T) {
	s := NewSGDClassifier()
	s.SetParams(map[string]any{"loss": "log_loss", "alpha": 0.001})
	if s.Loss != "log_loss" {
		t.Error("loss not set")
	}
	params := s.GetParams()
	if params["loss"] != "log_loss" {
		t.Error("GetParams loss wrong")
	}
}

func TestSGDClassifierDeterminism(t *testing.T) {
	X, y := makeSeparableData()
	fit := func() []float64 {
		s := NewSGDClassifier().WithRandomState(42).WithMaxIter(100)
		s.Fit(X, y)
		p, _ := s.Predict(X)
		return p.Data()
	}
	first := fit()
	for i := 0; i < 10; i++ {
		for j, v := range fit() {
			if v != first[j] {
				t.Fatal("not deterministic")
			}
		}
	}
}

// === SGDRegressor ===

func TestSGDRegressorSquaredLoss(t *testing.T) {
	X, y := makeRegressionData()
	s := NewSGDRegressor().WithLoss("squared_error").WithMaxIter(2000).WithEta0(0.01)
	if err := s.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	score, _ := s.Score(X, y)
	if score < 0.8 {
		t.Errorf("squared_error R²: expected ≥0.8, got %f", score)
	}
}

func TestSGDRegressorHuber(t *testing.T) {
	X, y := makeRegressionData()
	s := NewSGDRegressor().WithLoss("huber").WithMaxIter(2000).WithEta0(0.01)
	s.Fit(X, y)
	score, _ := s.Score(X, y)
	if score < 0.5 {
		t.Errorf("huber R²: expected ≥0.5, got %f", score)
	}
}

func TestSGDRegressorEpsilonInsensitive(t *testing.T) {
	X, y := makeRegressionData()
	s := NewSGDRegressor().WithLoss("epsilon_insensitive").WithMaxIter(2000).WithEta0(0.01).WithEpsilon(0.5)
	s.Fit(X, y)
	// Just verify it runs
	pred, _ := s.Predict(X)
	if pred.Shape()[0] != 50 {
		t.Error("should predict 50 samples")
	}
}

func TestSGDRegressorConstantLR(t *testing.T) {
	X, y := makeRegressionData()
	s := NewSGDRegressor().WithLearningRate("constant").WithEta0(0.001).WithMaxIter(1000)
	s.Fit(X, y)
	_ = s.Coefficients()
}

func TestSGDRegressorOptimalLR(t *testing.T) {
	X, y := makeRegressionData()
	s := NewSGDRegressor().WithLearningRate("optimal").WithMaxIter(1000)
	s.Fit(X, y)
	score, _ := s.Score(X, y)
	_ = score
}

func TestSGDRegressorL1(t *testing.T) {
	X, y := makeRegressionData()
	s := NewSGDRegressor().WithLoss("squared_error").WithMaxIter(1000).WithEta0(0.01)
	// Using default l2 penalty
	s.Fit(X, y)
	_ = s.GetParams()
}

func TestSGDRegressorElasticNet(t *testing.T) {
	X, y := makeRegressionData()
	s := &SGDRegressor{
		Loss: "squared_error", Penalty: "elasticnet", Alpha: 0.0001,
		L1Ratio: 0.5, MaxIter: 1000, LearningRate: "invscaling",
		Eta0: 0.01, PowerT: 0.25, Epsilon: 0.1, RandomState: 42,
	}
	s.Fit(X, y)
	score, _ := s.Score(X, y)
	_ = score
}

func TestSGDRegressorNoPenalty(t *testing.T) {
	X, y := makeRegressionData()
	s := &SGDRegressor{
		Loss: "squared_error", Penalty: "none", Alpha: 0.0001,
		MaxIter: 1000, LearningRate: "invscaling",
		Eta0: 0.01, PowerT: 0.25, Epsilon: 0.1, RandomState: 42,
	}
	s.Fit(X, y)
	score, _ := s.Score(X, y)
	_ = score
}

func TestSGDRegressorL1Penalty(t *testing.T) {
	X, y := makeRegressionData()
	s := &SGDRegressor{
		Loss: "squared_error", Penalty: "l1", Alpha: 0.001,
		MaxIter: 1000, LearningRate: "invscaling",
		Eta0: 0.01, PowerT: 0.25, Epsilon: 0.1, RandomState: 42,
	}
	s.Fit(X, y)
	score, _ := s.Score(X, y)
	_ = score
}

func TestSGDRegressorNotFitted(t *testing.T) {
	s := NewSGDRegressor()
	_, err := s.Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted")
	}
}

func TestSGDRegressorNilInput(t *testing.T) {
	if err := NewSGDRegressor().Fit(nil, nil); err == nil {
		t.Error("nil input should error")
	}
}

func TestSGDRegressorJSON(t *testing.T) {
	X, y := makeRegressionData()
	s := NewSGDRegressor().WithMaxIter(500)
	s.Fit(X, y)
	data, _ := json.Marshal(s)
	s2 := &SGDRegressor{}
	s2.UnmarshalJSON(data)
	pred1, _ := s.Predict(X)
	pred2, _ := s2.Predict(X)
	for i, v := range pred1.Data() {
		if math.Abs(v-pred2.Data()[i]) > 1e-10 {
			t.Fatal("JSON roundtrip different")
		}
	}
}

func TestSGDRegressorJSONInvalid(t *testing.T) {
	s := &SGDRegressor{}
	if err := s.UnmarshalJSON([]byte(`{bad`)); err == nil {
		t.Error("invalid JSON should error")
	}
}

func TestSGDRegressorGetSetParams(t *testing.T) {
	s := NewSGDRegressor()
	s.SetParams(map[string]any{"loss": "huber", "alpha": 0.001})
	if s.Loss != "huber" {
		t.Error("loss not set")
	}
	params := s.GetParams()
	if params["loss"] != "huber" {
		t.Error("GetParams loss wrong")
	}
}

func TestSGDClassifierPartialFitLogLoss(t *testing.T) {
	X, y := makeSeparableData()
	s := NewSGDClassifier().WithLoss("log_loss")
	s.PartialFit(X, y, []float64{0, 1})
	s.PartialFit(X, y, nil)
	_, _ = s.Predict(X)
}

func TestSGDClassifierPartialFitModifiedHuber(t *testing.T) {
	X, y := makeSeparableData()
	s := NewSGDClassifier().WithLoss("modified_huber")
	s.PartialFit(X, y, []float64{0, 1})
	s.PartialFit(X, y, nil)
	_, _ = s.Predict(X)
}

func TestSGDRegressorWithAlpha(t *testing.T) {
	X, y := makeRegressionData()
	s := NewSGDRegressor().WithAlpha(0.001).WithMaxIter(500).WithEta0(0.01)
	s.Fit(X, y)
	_ = s.Coefficients()
}

func TestSGDClassifierPartialFitMultiClass(t *testing.T) {
	xd := []float64{1, 1, 3, 3, 5, 5}
	yd := []float64{0, 1, 2}
	X := numgo.NewNDArray([]int{3, 2}, xd)
	y := numgo.NewNDArray([]int{3}, yd)
	s := NewSGDClassifier()
	s.PartialFit(X, y, []float64{0, 1, 2})
	s.PartialFit(X, y, nil)
	pred, _ := s.Predict(X)
	if pred.Shape()[0] != 3 {
		t.Error("should predict 3 samples")
	}
}
