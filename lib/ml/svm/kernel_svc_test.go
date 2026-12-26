package svm

import (
	"encoding/json"
	"errors"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// makeLinearlySeparable creates a simple 2-class linearly separable dataset.
func makeLinearlySeparable(n int) (*numgo.NDArray, *numgo.NDArray) {
	xData := make([]float64, n*2)
	yData := make([]float64, n)
	for i := 0; i < n; i++ {
		xData[i*2] = float64(i)
		xData[i*2+1] = float64(i) * 0.1
		if i < n/2 {
			yData[i] = 0
			xData[i*2] -= 5
		} else {
			yData[i] = 1
			xData[i*2] += 5
		}
	}
	return numgo.NewNDArray([]int{n, 2}, xData), numgo.NewNDArray([]int{n}, yData)
}

func TestSVC_FitPredictLinear(t *testing.T) {
	X, y := makeLinearlySeparable(20)
	svc := NewSVC().WithKernel("linear").WithC(1.0).WithMaxIter(500)
	if err := svc.Fit(X, y); err != nil {
		t.Fatalf("Fit (linear): %v", err)
	}
	pred, err := svc.Predict(X)
	if err != nil {
		t.Fatalf("Predict: %v", err)
	}
	if pred.Shape()[0] != 20 {
		t.Errorf("expected 20 predictions, got %d", pred.Shape()[0])
	}
}

func TestSVC_FitPredictRBF(t *testing.T) {
	X, y := makeLinearlySeparable(16)
	svc := NewSVC().WithKernel("rbf").WithGamma(0.1).WithC(1.0).WithMaxIter(300)
	if err := svc.Fit(X, y); err != nil {
		t.Fatalf("Fit (rbf): %v", err)
	}
	pred, err := svc.Predict(X)
	if err != nil {
		t.Fatalf("Predict: %v", err)
	}
	if pred.Shape()[0] != 16 {
		t.Errorf("expected 16 predictions")
	}
}

func TestSVC_FitPredictPoly(t *testing.T) {
	X, y := makeLinearlySeparable(16)
	svc := NewSVC().WithKernel("poly").WithDegree(2).WithC(0.5).WithMaxIter(300)
	if err := svc.Fit(X, y); err != nil {
		t.Fatalf("Fit (poly): %v", err)
	}
	pred, err := svc.Predict(X)
	if err != nil {
		t.Fatalf("Predict: %v", err)
	}
	if pred.Shape()[0] != 16 {
		t.Errorf("expected 16 predictions")
	}
}

func TestSVC_PredictNotFitted(t *testing.T) {
	svc := NewSVC()
	X, _ := makeLinearlySeparable(5)
	_, err := svc.Predict(X)
	if !errors.Is(err, base.ErrNotFitted) {
		t.Errorf("expected ErrNotFitted, got %v", err)
	}
}

func TestSVC_DecisionFunctionNotFitted(t *testing.T) {
	svc := NewSVC()
	X, _ := makeLinearlySeparable(5)
	_, err := svc.DecisionFunction(X)
	if !errors.Is(err, base.ErrNotFitted) {
		t.Errorf("expected ErrNotFitted, got %v", err)
	}
}

func TestSVC_DecisionFunction(t *testing.T) {
	X, y := makeLinearlySeparable(16)
	svc := NewSVC().WithKernel("linear").WithC(1.0).WithMaxIter(500)
	_ = svc.Fit(X, y)
	scores, err := svc.DecisionFunction(X)
	if err != nil {
		t.Fatalf("DecisionFunction: %v", err)
	}
	if scores.Shape()[0] != 16 {
		t.Errorf("expected 16 scores")
	}
}

func TestSVC_Score(t *testing.T) {
	X, y := makeLinearlySeparable(20)
	svc := NewSVC().WithKernel("linear").WithC(1.0).WithMaxIter(500)
	_ = svc.Fit(X, y)
	score, err := svc.Score(X, y)
	if err != nil {
		t.Fatalf("Score: %v", err)
	}
	if score < 0 || score > 1 {
		t.Errorf("score out of range: %f", score)
	}
}

func TestSVC_NonBinaryError(t *testing.T) {
	xData := make([]float64, 9*2)
	yData := []float64{0, 0, 0, 1, 1, 1, 2, 2, 2}
	for i := range xData {
		xData[i] = float64(i)
	}
	X := numgo.NewNDArray([]int{9, 2}, xData)
	y := numgo.NewNDArray([]int{9}, yData)
	svc := NewSVC()
	if err := svc.Fit(X, y); err == nil {
		t.Error("expected error for non-binary classification")
	}
}

func TestSVC_GetSetParams(t *testing.T) {
	svc := NewSVC()
	p := svc.GetParams()
	if p["kernel"] != "rbf" {
		t.Errorf("expected kernel=rbf, got %v", p["kernel"])
	}
	_ = svc.SetParams(map[string]any{
		"C": 2.0, "kernel": "linear", "gamma": 0.5,
		"degree": 3, "max_iter": 500, "tol": 1e-4,
	})
	if svc.C != 2.0 || svc.Kernel != "linear" || svc.Gamma != 0.5 {
		t.Error("SetParams did not update correctly")
	}
}

func TestSVC_SetParamsInvalidKernel(t *testing.T) {
	svc := NewSVC()
	if err := svc.SetParams(map[string]any{"kernel": "invalid"}); err == nil {
		t.Error("expected error for invalid kernel")
	}
}

func TestSVC_MarshalUnmarshal(t *testing.T) {
	X, y := makeLinearlySeparable(16)
	svc := NewSVC().WithKernel("linear").WithMaxIter(300)
	_ = svc.Fit(X, y)
	data, err := json.Marshal(svc)
	if err != nil {
		t.Fatalf("MarshalJSON: %v", err)
	}
	var svc2 SVC
	if err := json.Unmarshal(data, &svc2); err != nil {
		t.Fatalf("UnmarshalJSON: %v", err)
	}
	if !svc2.fitted || svc2.Kernel != "linear" {
		t.Error("state not restored correctly")
	}
	// Predictions should match after deserialization.
	p1, _ := svc.Predict(X)
	svc2.mixin = svc.mixin // mixin is not serialized
	p2, _ := svc2.Predict(X)
	d1, d2 := p1.Data(), p2.Data()
	for i := range d1 {
		if math.Abs(d1[i]-d2[i]) > 1e-9 {
			t.Errorf("predictions differ after unmarshal at index %d", i)
		}
	}
}

func TestSVC_NilInput(t *testing.T) {
	svc := NewSVC()
	if err := svc.Fit(nil, nil); err == nil {
		t.Error("expected error for nil input")
	}
}

func TestSVC_InterfaceAssertions(t *testing.T) {
	svc := NewSVC()
	var _ base.Estimator = svc
	var _ base.Predictor = svc
	var _ base.Scorer = svc
}

func TestSVC_UnmarshalInvalidJSON(t *testing.T) {
	var svc SVC
	if err := svc.UnmarshalJSON([]byte(`not-json`)); err == nil {
		t.Error("expected error for invalid JSON")
	}
}

func TestSVC_SetParamsTol(t *testing.T) {
	svc := NewSVC()
	_ = svc.SetParams(map[string]any{"tol": 1e-5, "coef0": 0.5})
	if svc.Tol != 1e-5 || svc.Coef0 != 0.5 {
		t.Errorf("SetParams tol/coef0 failed: tol=%f coef0=%f", svc.Tol, svc.Coef0)
	}
}

func TestSVC_PredictLabels(t *testing.T) {
	// Confirm predictions are from the original label set (not +1/-1).
	X, y := makeLinearlySeparable(16)
	svc := NewSVC().WithKernel("linear").WithMaxIter(500)
	_ = svc.Fit(X, y)
	pred, _ := svc.Predict(X)
	labels := make(map[float64]bool)
	for _, v := range pred.Data() {
		labels[v] = true
	}
	// All predicted labels should be 0 or 1 (the original classes).
	for l := range labels {
		if l != 0 && l != 1 {
			t.Errorf("unexpected label %f in predictions", l)
		}
	}
}

func TestSVC_SupportVectors(t *testing.T) {
	svc := NewSVC().WithKernel("linear").WithC(1.0).WithMaxIter(500)
	// Before fit: should be nil/zero
	if svc.SupportVectors() != nil {
		t.Error("expected nil support vectors before fit")
	}
	if svc.NSupportVectors() != 0 {
		t.Error("expected 0 support vectors before fit")
	}
	if len(svc.SupportVectorIndices()) != 0 {
		t.Error("expected empty indices before fit")
	}

	// Fit with linearly separable data
	X, y := makeLinearlySeparable(20)
	if err := svc.Fit(X, y); err != nil {
		t.Fatalf("Fit: %v", err)
	}

	nsv := svc.NSupportVectors()
	if nsv == 0 {
		t.Skip("SMO found 0 support vectors — cannot test accessors")
	}

	sv := svc.SupportVectors()
	if len(sv) != nsv {
		t.Errorf("SupportVectors length %d != NSupportVectors %d", len(sv), nsv)
	}
	if len(svc.SupportVectorIndices()) != nsv {
		t.Errorf("indices length %d != NSupportVectors %d", len(svc.SupportVectorIndices()), nsv)
	}

	// Verify deep copy — modifying returned slice should not affect internal state
	sv[0][0] = -999
	origSV := svc.SupportVectors()
	if origSV[0][0] == -999 {
		t.Error("SupportVectors should return a defensive copy")
	}
}
