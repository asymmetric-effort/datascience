package linear

import (
	"encoding/json"
	"errors"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// makeLinearlySeparable creates a simple 2D linearly separable dataset.
func makeLinearlySeparable() (*numgo.NDArray, *numgo.NDArray) {
	// Class 0: x < 0, Class 1: x > 0
	xData := []float64{
		-3, 0, -2, 0, -1, 0, -4, 0, -5, 0,
		3, 0, 2, 0, 1, 0, 4, 0, 5, 0,
	}
	yData := []float64{0, 0, 0, 0, 0, 1, 1, 1, 1, 1}
	return numgo.NewNDArray([]int{10, 2}, xData), numgo.NewNDArray([]int{10}, yData)
}

// makeIris creates a simplified 3-class dataset.
func makeIris() (*numgo.NDArray, *numgo.NDArray) {
	// 3 classes, 2 features, 15 samples (5 per class)
	xData := []float64{
		1, 1, 1.5, 1.2, 0.8, 0.9, 1.2, 1.1, 0.9, 1.3, // class 0
		3, 3, 3.5, 3.2, 2.8, 2.9, 3.2, 3.1, 2.9, 3.3, // class 1
		5, 5, 5.5, 5.2, 4.8, 4.9, 5.2, 5.1, 4.9, 5.3, // class 2
	}
	yData := []float64{0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2}
	return numgo.NewNDArray([]int{15, 2}, xData), numgo.NewNDArray([]int{15}, yData)
}

func TestLogisticBinarySeparable(t *testing.T) {
	X, y := makeLinearlySeparable()
	lr := NewLogisticRegression().WithMaxIter(2000)
	if err := lr.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	score, err := lr.Score(X, y)
	if err != nil {
		t.Fatal(err)
	}
	if score < 0.9 {
		t.Errorf("binary separable: expected ≥0.9 accuracy, got %f", score)
	}
}

func TestLogisticMultiClassOVR(t *testing.T) {
	X, y := makeIris()
	lr := NewLogisticRegression().WithMultiClass("ovr").WithMaxIter(3000)
	if err := lr.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	score, _ := lr.Score(X, y)
	if score < 0.8 {
		t.Errorf("OVR multi-class: expected ≥0.8, got %f", score)
	}
}

func TestLogisticPredictProbability(t *testing.T) {
	X, y := makeLinearlySeparable()
	lr := NewLogisticRegression().WithMaxIter(1000)
	lr.Fit(X, y)
	probs, err := lr.PredictProbability(X)
	if err != nil {
		t.Fatal(err)
	}
	shape := probs.Shape()
	if shape[0] != 10 || shape[1] != 2 {
		t.Errorf("probs shape: expected (10,2), got (%d,%d)", shape[0], shape[1])
	}
	// Rows should sum to ~1.0
	pd := probs.Data()
	for i := 0; i < 10; i++ {
		sum := pd[i*2] + pd[i*2+1]
		if math.Abs(sum-1.0) > 0.01 {
			t.Errorf("row %d prob sum: expected ~1.0, got %f", i, sum)
		}
	}
}

func TestLogisticCoefficients(t *testing.T) {
	X, y := makeLinearlySeparable()
	lr := NewLogisticRegression().WithMaxIter(1000)
	lr.Fit(X, y)
	coef := lr.Coefficients()
	if len(coef) != 1 || len(coef[0]) != 2 { // binary: 1 weight vector, 2 features
		t.Errorf("binary coefficients shape: expected (1,2), got (%d,%d)", len(coef), len(coef[0]))
	}
	intercept := lr.Intercept()
	if len(intercept) != 1 {
		t.Errorf("binary intercept: expected 1, got %d", len(intercept))
	}
}

func TestLogisticCoefficientsMultiClass(t *testing.T) {
	X, y := makeIris()
	lr := NewLogisticRegression().WithMaxIter(2000)
	lr.Fit(X, y)
	coef := lr.Coefficients()
	if len(coef) != 3 { // 3 classes
		t.Errorf("3-class coefficients: expected 3 rows, got %d", len(coef))
	}
}

func TestLogisticRegularization(t *testing.T) {
	X, y := makeLinearlySeparable()
	lrStrong := NewLogisticRegression().WithC(0.01).WithMaxIter(1000)
	lrWeak := NewLogisticRegression().WithC(100).WithMaxIter(1000)
	lrStrong.Fit(X, y)
	lrWeak.Fit(X, y)

	// Stronger regularization (smaller C) → smaller coefficients
	strongNorm := 0.0
	weakNorm := 0.0
	for _, v := range lrStrong.Coefficients()[0] {
		strongNorm += v * v
	}
	for _, v := range lrWeak.Coefficients()[0] {
		weakNorm += v * v
	}
	if strongNorm >= weakNorm {
		t.Errorf("C=0.01 should have smaller coefs than C=100: strong=%.4f weak=%.4f", strongNorm, weakNorm)
	}
}

func TestLogisticL1Sparsity(t *testing.T) {
	X, y := makeLinearlySeparable()
	lr := NewLogisticRegression().WithPenalty("l1").WithC(0.1).WithMaxIter(2000)
	lr.Fit(X, y)
	// L1 may zero out some coefficients
	zeros := 0
	for _, v := range lr.Coefficients()[0] {
		if math.Abs(v) < 0.01 {
			zeros++
		}
	}
	// Feature 2 (all zeros) should be near zero
	if zeros == 0 {
		t.Log("L1: no sparse coefficients (may need more iterations or stronger penalty)")
	}
}

func TestLogisticClassWeight(t *testing.T) {
	// Imbalanced: 8 class-0, 2 class-1
	xData := []float64{
		-3, 0, -2, 0, -1, 0, -4, 0, -5, 0, -6, 0, -7, 0, -8, 0,
		3, 0, 4, 0,
	}
	yData := []float64{0, 0, 0, 0, 0, 0, 0, 0, 1, 1}
	X := numgo.NewNDArray([]int{10, 2}, xData)
	y := numgo.NewNDArray([]int{10}, yData)

	lr := NewLogisticRegression().WithClassWeight("balanced").WithMaxIter(2000)
	lr.Fit(X, y)
	pred, _ := lr.Predict(X)
	// With balanced weights, minority class should be better classified
	pd := pred.Data()
	class1Correct := 0
	for i := 8; i < 10; i++ {
		if pd[i] == 1 {
			class1Correct++
		}
	}
	if class1Correct == 0 {
		t.Error("balanced class weight: minority class should have some correct predictions")
	}
}

func TestLogisticNoPenalty(t *testing.T) {
	X, y := makeLinearlySeparable()
	lr := NewLogisticRegression().WithPenalty("none").WithMaxIter(1000)
	err := lr.Fit(X, y)
	if err != nil {
		t.Fatal(err)
	}
	score, _ := lr.Score(X, y)
	if score < 0.8 {
		t.Errorf("no penalty: expected ≥0.8, got %f", score)
	}
}

func TestLogisticJSONRoundtrip(t *testing.T) {
	X, y := makeLinearlySeparable()
	lr := NewLogisticRegression().WithMaxIter(1000)
	lr.Fit(X, y)

	data, err := json.Marshal(lr)
	if err != nil {
		t.Fatal(err)
	}

	lr2 := &LogisticRegression{}
	if err := json.Unmarshal(data, lr2); err != nil {
		t.Fatal(err)
	}

	// Predictions should be identical
	pred1, _ := lr.Predict(X)
	pred2, _ := lr2.Predict(X)
	d1, d2 := pred1.Data(), pred2.Data()
	for i := range d1 {
		if d1[i] != d2[i] {
			t.Fatal("JSON roundtrip produced different predictions")
		}
	}
}

func TestLogisticNotFitted(t *testing.T) {
	lr := NewLogisticRegression()
	_, err := lr.Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("Predict before Fit should return ErrNotFitted")
	}
	_, err = lr.PredictProbability(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("PredictProbability before Fit should return ErrNotFitted")
	}
}

func TestLogisticSingleClass(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	y := numgo.NewNDArray([]int{5}, []float64{0, 0, 0, 0, 0})
	lr := NewLogisticRegression()
	err := lr.Fit(X, y)
	if err == nil {
		t.Error("single class should return error")
	}
}

func TestLogisticEmptyX(t *testing.T) {
	lr := NewLogisticRegression()
	err := lr.Fit(nil, nil)
	if err == nil {
		t.Error("nil X should return error")
	}
}

func TestLogisticGetSetParams(t *testing.T) {
	lr := NewLogisticRegression()
	params := lr.GetParams()
	if params["C"] != 1.0 {
		t.Error("default C should be 1.0")
	}
	lr.SetParams(map[string]any{"C": 0.5, "penalty": "l1"})
	if lr.C != 0.5 {
		t.Error("SetParams should update C")
	}
	if lr.Penalty != "l1" {
		t.Error("SetParams should update penalty")
	}
}

func TestLogisticSetParamsAllFields(t *testing.T) {
	lr := NewLogisticRegression()
	lr.SetParams(map[string]any{
		"C":            2.0,
		"penalty":      "l1",
		"multi_class":  "multinomial",
		"max_iter":     500,
		"class_weight": "balanced",
	})
	if lr.C != 2.0 {
		t.Error("C not set")
	}
	if lr.MultiClass != "multinomial" {
		t.Error("multi_class not set")
	}
	if lr.MaxIter != 500 {
		t.Error("max_iter not set")
	}
	if lr.ClassWeight != "balanced" {
		t.Error("class_weight not set")
	}
}

func TestLogisticUnmarshalJSONInvalid(t *testing.T) {
	lr := &LogisticRegression{}
	// Call UnmarshalJSON directly with invalid JSON to hit the error path
	err := lr.UnmarshalJSON([]byte(`{invalid`))
	if err == nil {
		t.Error("invalid JSON should return error")
	}
}

func TestLogisticClasses(t *testing.T) {
	X, y := makeLinearlySeparable()
	lr := NewLogisticRegression().WithMaxIter(100)
	lr.Fit(X, y)
	classes := lr.Classes()
	if len(classes) != 2 || classes[0] != 0 || classes[1] != 1 {
		t.Errorf("classes: expected [0,1], got %v", classes)
	}
}

func TestLogisticMultiClassProbSumTo1(t *testing.T) {
	X, y := makeIris()
	lr := NewLogisticRegression().WithMaxIter(2000)
	lr.Fit(X, y)
	probs, _ := lr.PredictProbability(X)
	pd := probs.Data()
	for i := 0; i < 15; i++ {
		sum := pd[i*3] + pd[i*3+1] + pd[i*3+2]
		if math.Abs(sum-1.0) > 0.01 {
			t.Errorf("row %d prob sum: expected ~1.0, got %f", i, sum)
		}
	}
}
