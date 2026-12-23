package svm

import (
	"encoding/json"
	"errors"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// helpers
func svrMat(nRows, nCols int, data []float64) *numgo.NDArray {
	return numgo.NewNDArray([]int{nRows, nCols}, data)
}

func svrVec(data ...float64) *numgo.NDArray {
	return numgo.NewNDArray([]int{len(data)}, data)
}

// === Construction / defaults ===

func TestSVRDefaults(t *testing.T) {
	s := NewSVR()
	if s.C != 1.0 {
		t.Errorf("expected C=1.0, got %f", s.C)
	}
	if s.Epsilon != 0.1 {
		t.Errorf("expected Epsilon=0.1, got %f", s.Epsilon)
	}
	if s.Kernel != "linear" {
		t.Errorf("expected Kernel=linear, got %s", s.Kernel)
	}
	if s.MaxIter != 1000 {
		t.Errorf("expected MaxIter=1000, got %d", s.MaxIter)
	}
}

// === Fit / Predict ===

func TestSVRFitPredictShape(t *testing.T) {
	n := 30
	xd := make([]float64, n)
	yd := make([]float64, n)
	for i := 0; i < n; i++ {
		xd[i] = float64(i)
		yd[i] = float64(i) * 2.0
	}
	X := svrMat(n, 1, xd)
	y := svrVec(yd...)

	svr := NewSVR().WithMaxIter(500).WithC(0.1)
	if err := svr.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	preds, err := svr.Predict(X)
	if err != nil {
		t.Fatal(err)
	}
	if len(preds.Data()) != n {
		t.Errorf("expected %d predictions, got %d", n, len(preds.Data()))
	}
}

func TestSVRPredictNotFitted(t *testing.T) {
	svr := NewSVR()
	X := svrMat(5, 1, make([]float64, 5))
	_, err := svr.Predict(X)
	if !errors.Is(err, base.ErrNotFitted) {
		t.Errorf("expected ErrNotFitted, got %v", err)
	}
}

func TestSVRScoreNotFitted(t *testing.T) {
	svr := NewSVR()
	X := svrMat(5, 1, make([]float64, 5))
	y := svrVec(0, 1, 2, 3, 4)
	_, err := svr.Score(X, y)
	if !errors.Is(err, base.ErrNotFitted) {
		t.Errorf("expected ErrNotFitted, got %v", err)
	}
}

func TestSVRFitInvalidInput(t *testing.T) {
	svr := NewSVR()
	err := svr.Fit(nil, nil)
	if err == nil {
		t.Error("nil input should return error")
	}
}

func TestSVRPositiveR2(t *testing.T) {
	// y = 3x, well-conditioned linear problem.
	// Use very small C (weak regularization) so SGD can fit the slope.
	n := 50
	xd := make([]float64, n)
	yd := make([]float64, n)
	for i := 0; i < n; i++ {
		xd[i] = float64(i+1) / float64(n)
		yd[i] = 3.0 * xd[i]
	}
	X := svrMat(n, 1, xd)
	y := svrVec(yd...)

	svr := NewSVR().WithC(0.001).WithEpsilon(0.01).WithMaxIter(3000).WithRandomState(42)
	if err := svr.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	score, err := svr.Score(X, y)
	if err != nil {
		t.Fatal(err)
	}
	if score < 0.5 {
		t.Errorf("expected R² > 0.5 on linear data, got %.4f", score)
	}
}

// === GetParams / SetParams ===

func TestSVRGetParams(t *testing.T) {
	svr := NewSVR().WithC(2.0).WithEpsilon(0.2).WithMaxIter(500)
	params := svr.GetParams()
	if params["C"] != 2.0 {
		t.Errorf("C mismatch: %v", params["C"])
	}
	if params["epsilon"] != 0.2 {
		t.Errorf("epsilon mismatch: %v", params["epsilon"])
	}
	if params["max_iter"] != 500 {
		t.Errorf("max_iter mismatch: %v", params["max_iter"])
	}
	if params["kernel"] != "linear" {
		t.Errorf("kernel mismatch: %v", params["kernel"])
	}
}

func TestSVRSetParamsValid(t *testing.T) {
	svr := NewSVR()
	err := svr.SetParams(map[string]any{
		"C":            0.5,
		"epsilon":      0.01,
		"max_iter":     200,
		"random_state": int64(7),
		"kernel":       "linear",
	})
	if err != nil {
		t.Fatal(err)
	}
	if svr.C != 0.5 {
		t.Errorf("C not set: %f", svr.C)
	}
	if svr.Epsilon != 0.01 {
		t.Errorf("Epsilon not set: %f", svr.Epsilon)
	}
	if svr.MaxIter != 200 {
		t.Errorf("MaxIter not set: %d", svr.MaxIter)
	}
	if svr.RandomState != 7 {
		t.Errorf("RandomState not set: %d", svr.RandomState)
	}
}

func TestSVRSetParamsInvalidKernel(t *testing.T) {
	svr := NewSVR()
	err := svr.SetParams(map[string]any{"kernel": "rbf"})
	if err == nil {
		t.Error("non-linear kernel should return error")
	}
}

// === JSON round-trip ===

func TestSVRMarshalUnmarshal(t *testing.T) {
	n := 20
	xd := make([]float64, n)
	yd := make([]float64, n)
	for i := 0; i < n; i++ {
		xd[i] = float64(i)
		yd[i] = float64(i) * 2.0
	}
	X := svrMat(n, 1, xd)
	y := svrVec(yd...)

	svr := NewSVR().WithC(0.5).WithEpsilon(0.05).WithMaxIter(300).WithRandomState(1)
	if err := svr.Fit(X, y); err != nil {
		t.Fatal(err)
	}

	data, err := json.Marshal(svr)
	if err != nil {
		t.Fatal(err)
	}

	var svr2 SVR
	if err := json.Unmarshal(data, &svr2); err != nil {
		t.Fatal(err)
	}
	if svr2.C != svr.C {
		t.Errorf("C mismatch after JSON round-trip")
	}
	if svr2.Epsilon != svr.Epsilon {
		t.Errorf("Epsilon mismatch after JSON round-trip")
	}
	if !svr2.fitted {
		t.Error("fitted should be true after unmarshalling")
	}
	if len(svr2.coef) != len(svr.coef) {
		t.Errorf("coef length mismatch after JSON round-trip")
	}
}

// === Interface compliance ===

func TestSVRInterfaceCompliance(t *testing.T) {
	var _ base.Estimator = (*SVR)(nil)
	var _ base.Predictor = (*SVR)(nil)
	var _ base.Scorer = (*SVR)(nil)
}

// === WithRandomState int (not int64) ===

func TestSVRSetParamsRandomStateInt(t *testing.T) {
	svr := NewSVR()
	if err := svr.SetParams(map[string]any{"random_state": 42}); err != nil {
		t.Fatal(err)
	}
	if svr.RandomState != 42 {
		t.Errorf("expected RandomState=42, got %d", svr.RandomState)
	}
}

func TestSVRWithKernel(t *testing.T) {
	svr := NewSVR().WithKernel("linear")
	if svr.Kernel != "linear" {
		t.Errorf("expected kernel=linear, got %s", svr.Kernel)
	}
}

func TestSVRUnmarshalError(t *testing.T) {
	var svr SVR
	err := svr.UnmarshalJSON([]byte("not json"))
	if err == nil {
		t.Error("invalid JSON should return error")
	}
}
