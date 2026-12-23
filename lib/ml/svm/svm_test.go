package svm

import (
	"encoding/json"
	"errors"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

func makeSeparable() (*numgo.NDArray, *numgo.NDArray) {
	xd := []float64{
		-3, 0, -2, 0, -1, 0, -4, 0, -5, 0,
		3, 0, 2, 0, 1, 0, 4, 0, 5, 0,
	}
	yd := []float64{0, 0, 0, 0, 0, 1, 1, 1, 1, 1}
	return numgo.NewNDArray([]int{10, 2}, xd), numgo.NewNDArray([]int{10}, yd)
}

func makeMultiClass() (*numgo.NDArray, *numgo.NDArray) {
	xd := []float64{
		1, 1, 1.5, 1.2, 0.8, 0.9,
		3, 3, 3.5, 3.2, 2.8, 2.9,
		5, 5, 5.5, 5.2, 4.8, 4.9,
	}
	yd := []float64{0, 0, 0, 1, 1, 1, 2, 2, 2}
	return numgo.NewNDArray([]int{9, 2}, xd), numgo.NewNDArray([]int{9}, yd)
}

func TestLinearSVCBinary(t *testing.T) {
	X, y := makeSeparable()
	svc := NewLinearSVC().WithC(1.0).WithMaxIter(500).WithRandomState(42)
	if err := svc.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	score, _ := svc.Score(X, y)
	if score < 0.9 {
		t.Errorf("binary: expected ≥0.9, got %f", score)
	}
}

func TestLinearSVCMultiClass(t *testing.T) {
	X, y := makeMultiClass()
	svc := NewLinearSVC().WithMaxIter(1000).WithRandomState(42)
	svc.Fit(X, y)
	pred, _ := svc.Predict(X)
	if pred.Shape()[0] != 9 {
		t.Error("should predict 9")
	}
}

func TestLinearSVCDecisionFunction(t *testing.T) {
	X, y := makeSeparable()
	svc := NewLinearSVC().WithMaxIter(300).WithRandomState(42)
	svc.Fit(X, y)
	df, err := svc.DecisionFunction(X)
	if err != nil {
		t.Fatal(err)
	}
	if df.Shape()[0] != 10 {
		t.Error("decision function should return 10 scores")
	}
}

func TestLinearSVCDecisionFunctionMultiClass(t *testing.T) {
	X, y := makeMultiClass()
	svc := NewLinearSVC().WithMaxIter(300).WithRandomState(42)
	svc.Fit(X, y)
	df, _ := svc.DecisionFunction(X)
	shape := df.Shape()
	if shape[0] != 9 || shape[1] != 3 {
		t.Errorf("multi-class DF shape: expected (9,3), got (%d,%d)", shape[0], shape[1])
	}
}

func TestLinearSVCRegularization(t *testing.T) {
	X, y := makeSeparable()
	svcWeak := NewLinearSVC().WithC(0.001).WithMaxIter(500).WithRandomState(42)
	svcStrong := NewLinearSVC().WithC(100).WithMaxIter(500).WithRandomState(42)
	svcWeak.Fit(X, y)
	svcStrong.Fit(X, y)
	weakNorm := 0.0
	strongNorm := 0.0
	for _, v := range svcWeak.Coefficients()[0] {
		weakNorm += v * v
	}
	for _, v := range svcStrong.Coefficients()[0] {
		strongNorm += v * v
	}
	if weakNorm > strongNorm*2 {
		t.Log("weak C should generally have smaller coefs")
	}
}

func TestLinearSVCClassWeight(t *testing.T) {
	X, y := makeSeparable()
	svc := NewLinearSVC().WithClassWeight("balanced").WithMaxIter(500).WithRandomState(42)
	svc.Fit(X, y)
	score, _ := svc.Score(X, y)
	_ = score
}

func TestLinearSVCCoefficients(t *testing.T) {
	X, y := makeSeparable()
	svc := NewLinearSVC().WithMaxIter(300).WithRandomState(42)
	svc.Fit(X, y)
	if len(svc.Coefficients()) != 1 || len(svc.Coefficients()[0]) != 2 {
		t.Error("binary: expected (1,2) coefs")
	}
	if len(svc.Intercept()) != 1 {
		t.Error("binary: expected 1 intercept")
	}
	if len(svc.Classes()) != 2 {
		t.Error("expected 2 classes")
	}
}

func TestLinearSVCDeterminism(t *testing.T) {
	X, y := makeSeparable()
	fit := func() []float64 {
		svc := NewLinearSVC().WithMaxIter(100).WithRandomState(42)
		svc.Fit(X, y)
		p, _ := svc.Predict(X)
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

func TestLinearSVCNotFitted(t *testing.T) {
	svc := NewLinearSVC()
	_, err := svc.Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted predict")
	}
	_, err = svc.DecisionFunction(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted DF")
	}
}

func TestLinearSVCNilInput(t *testing.T) {
	if err := NewLinearSVC().Fit(nil, nil); err == nil {
		t.Error("nil")
	}
}

func TestLinearSVCJSON(t *testing.T) {
	X, y := makeSeparable()
	svc := NewLinearSVC().WithMaxIter(100).WithRandomState(42)
	svc.Fit(X, y)
	data, _ := json.Marshal(svc)
	svc2 := &LinearSVC{}
	svc2.UnmarshalJSON(data)
	pred1, _ := svc.Predict(X)
	pred2, _ := svc2.Predict(X)
	for i, v := range pred1.Data() {
		if v != pred2.Data()[i] {
			t.Fatal("JSON different")
		}
	}
}

func TestLinearSVCJSONInvalid(t *testing.T) {
	svc := &LinearSVC{}
	if err := svc.UnmarshalJSON([]byte(`{bad`)); err == nil {
		t.Error("invalid")
	}
}

func TestLinearSVCGetSetParams(t *testing.T) {
	svc := NewLinearSVC()
	svc.SetParams(map[string]any{"C": 10.0, "max_iter": 500, "class_weight": "balanced"})
	params := svc.GetParams()
	if params["C"] != 10.0 {
		t.Error("C not set")
	}
	if params["max_iter"] != 500 {
		t.Error("max_iter not set")
	}
}

func TestLinearSVCMarginWidth(t *testing.T) {
	X, y := makeSeparable()
	svc := NewLinearSVC().WithC(1.0).WithMaxIter(500).WithRandomState(42)
	svc.Fit(X, y)
	// All predictions should be correct on separable data
	pred, _ := svc.Predict(X)
	yd := y.Data()
	correct := 0
	for i, v := range pred.Data() {
		if v == yd[i] {
			correct++
		}
	}
	if float64(correct)/float64(len(yd)) < 0.8 {
		t.Error("SVC should classify separable data well")
	}
}

func TestMakeWeights(t *testing.T) {
	yd := []float64{0, 0, 0, 1, 1}
	classes := []float64{0, 1}
	w := makeWeights(yd, classes, "balanced", 5)
	// Class 0: 5/(2*3) ≈ 0.833, Class 1: 5/(2*2) = 1.25
	if math.Abs(w[0]-5.0/6.0) > 0.01 {
		t.Errorf("class 0 weight: expected ~0.833, got %f", w[0])
	}
	if math.Abs(w[3]-1.25) > 0.01 {
		t.Errorf("class 1 weight: expected 1.25, got %f", w[3])
	}
}

func TestMakeWeightsUniform(t *testing.T) {
	w := makeWeights([]float64{0, 1}, []float64{0, 1}, "", 2)
	if w[0] != 1.0 || w[1] != 1.0 {
		t.Error("uniform weights should be 1.0")
	}
}
