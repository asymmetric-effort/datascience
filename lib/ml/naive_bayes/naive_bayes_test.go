package naive_bayes

import (
	"encoding/json"
	"errors"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

func makeGaussianData() (*numgo.NDArray, *numgo.NDArray) {
	xd := []float64{
		1, 1, 1.5, 1.2, 0.8, 0.9, 1.2, 1.1, 0.9, 1.3,
		3, 3, 3.5, 3.2, 2.8, 2.9, 3.2, 3.1, 2.9, 3.3,
		5, 5, 5.5, 5.2, 4.8, 4.9, 5.2, 5.1, 4.9, 5.3,
	}
	yd := []float64{0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2}
	return numgo.NewNDArray([]int{15, 2}, xd), numgo.NewNDArray([]int{15}, yd)
}

func makeCountData() (*numgo.NDArray, *numgo.NDArray) {
	xd := []float64{
		3, 0, 1, 0, 0, 2, 2, 1, 0, 1,
		0, 2, 0, 3, 1, 0, 0, 1, 2, 3,
	}
	yd := []float64{0, 0, 0, 0, 0, 1, 1, 1, 1, 1}
	return numgo.NewNDArray([]int{10, 2}, xd), numgo.NewNDArray([]int{10}, yd)
}

func makeBinaryData() (*numgo.NDArray, *numgo.NDArray) {
	xd := []float64{
		1, 0, 1, 0, 1, 1, 0, 0, 0, 1,
		0, 1, 0, 1, 0, 0, 1, 1, 1, 0,
	}
	yd := []float64{0, 0, 0, 0, 0, 1, 1, 1, 1, 1}
	return numgo.NewNDArray([]int{10, 2}, xd), numgo.NewNDArray([]int{10}, yd)
}

// === GaussianNB ===

func TestGaussianNBFit(t *testing.T) {
	X, y := makeGaussianData()
	g := NewGaussianNB()
	if err := g.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	score, _ := g.Score(X, y)
	if score < 0.9 {
		t.Errorf("GaussianNB: expected ≥0.9, got %f", score)
	}
}

func TestGaussianNBPredictProbability(t *testing.T) {
	X, y := makeGaussianData()
	g := NewGaussianNB()
	g.Fit(X, y)
	probs, err := g.PredictProbability(X)
	if err != nil {
		t.Fatal(err)
	}
	pd := probs.Data()
	for i := 0; i < 15; i++ {
		sum := pd[i*3] + pd[i*3+1] + pd[i*3+2]
		if math.Abs(sum-1.0) > 0.01 {
			t.Errorf("row %d prob sum: %f", i, sum)
		}
	}
}

func TestGaussianNBTheta(t *testing.T) {
	X, y := makeGaussianData()
	g := NewGaussianNB()
	g.Fit(X, y)
	theta := g.Theta()
	if len(theta) != 3 || len(theta[0]) != 2 {
		t.Error("theta shape wrong")
	}
}

func TestGaussianNBSigma(t *testing.T) {
	X, y := makeGaussianData()
	g := NewGaussianNB()
	g.Fit(X, y)
	sigma := g.Sigma()
	for _, row := range sigma {
		for _, v := range row {
			if v <= 0 {
				t.Error("sigma should be > 0 (smoothed)")
			}
		}
	}
}

func TestGaussianNBVarSmoothing(t *testing.T) {
	X, y := makeGaussianData()
	g := NewGaussianNB().WithVarSmoothing(1.0) // large smoothing
	g.Fit(X, y)
	score, _ := g.Score(X, y)
	_ = score // just verify no panic
}

func TestGaussianNBNotFitted(t *testing.T) {
	g := NewGaussianNB()
	_, err := g.Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted predict")
	}
	_, err = g.PredictProbability(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted proba")
	}
}

func TestGaussianNBNilInput(t *testing.T) {
	if err := NewGaussianNB().Fit(nil, nil); err == nil {
		t.Error("nil")
	}
}

func TestGaussianNBJSON(t *testing.T) {
	X, y := makeGaussianData()
	g := NewGaussianNB()
	g.Fit(X, y)
	data, _ := json.Marshal(g)
	g2 := &GaussianNB{}
	g2.UnmarshalJSON(data)
	pred1, _ := g.Predict(X)
	pred2, _ := g2.Predict(X)
	for i, v := range pred1.Data() {
		if v != pred2.Data()[i] {
			t.Fatal("JSON different")
		}
	}
}

func TestGaussianNBJSONInvalid(t *testing.T) {
	g := &GaussianNB{}
	if err := g.UnmarshalJSON([]byte(`{bad`)); err == nil {
		t.Error("invalid")
	}
}

func TestGaussianNBGetSetParams(t *testing.T) {
	g := NewGaussianNB()
	g.SetParams(map[string]any{"var_smoothing": 1e-6})
	params := g.GetParams()
	if params["var_smoothing"] != 1e-6 {
		t.Error("not set")
	}
}

func TestGaussianNBClasses(t *testing.T) {
	X, y := makeGaussianData()
	g := NewGaussianNB()
	g.Fit(X, y)
	if len(g.Classes()) != 3 {
		t.Error("expected 3 classes")
	}
}

// === MultinomialNB ===

func TestMultinomialNBFit(t *testing.T) {
	X, y := makeCountData()
	m := NewMultinomialNB()
	if err := m.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	score, _ := m.Score(X, y)
	if score < 0.7 {
		t.Errorf("MultinomialNB: expected ≥0.7, got %f", score)
	}
}

func TestMultinomialNBAlpha(t *testing.T) {
	X, y := makeCountData()
	m := NewMultinomialNB().WithAlpha(0.01)
	m.Fit(X, y)
	flp := m.FeatureLogProb()
	if len(flp) != 2 {
		t.Error("expected 2 classes")
	}
}

func TestMultinomialNBNotFitted(t *testing.T) {
	m := NewMultinomialNB()
	_, err := m.Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted")
	}
}

func TestMultinomialNBNilInput(t *testing.T) {
	if err := NewMultinomialNB().Fit(nil, nil); err == nil {
		t.Error("nil")
	}
}

func TestMultinomialNBJSON(t *testing.T) {
	X, y := makeCountData()
	m := NewMultinomialNB()
	m.Fit(X, y)
	data, _ := json.Marshal(m)
	m2 := &MultinomialNB{}
	m2.UnmarshalJSON(data)
	pred1, _ := m.Predict(X)
	pred2, _ := m2.Predict(X)
	for i, v := range pred1.Data() {
		if v != pred2.Data()[i] {
			t.Fatal("JSON different")
		}
	}
}

func TestMultinomialNBJSONInvalid(t *testing.T) {
	m := &MultinomialNB{}
	if err := m.UnmarshalJSON([]byte(`{bad`)); err == nil {
		t.Error("invalid")
	}
}

func TestMultinomialNBGetSetParams(t *testing.T) {
	m := NewMultinomialNB()
	m.SetParams(map[string]any{"alpha": 0.5})
	params := m.GetParams()
	if params["alpha"] != 0.5 {
		t.Error("not set")
	}
}

func TestMultinomialNBClasses(t *testing.T) {
	X, y := makeCountData()
	m := NewMultinomialNB()
	m.Fit(X, y)
	if len(m.Classes()) != 2 {
		t.Error("expected 2 classes")
	}
}

// === BernoulliNB ===

func TestBernoulliNBFit(t *testing.T) {
	X, y := makeBinaryData()
	b := NewBernoulliNB()
	if err := b.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	score, _ := b.Score(X, y)
	if score < 0.5 {
		t.Errorf("BernoulliNB: expected ≥0.5, got %f", score)
	}
}

func TestBernoulliNBBinarize(t *testing.T) {
	X, y := makeBinaryData()
	b := NewBernoulliNB().WithBinarize(0.5).WithAlpha(0.5)
	b.Fit(X, y)
	pred, _ := b.Predict(X)
	if pred.Shape()[0] != 10 {
		t.Error("should predict 10")
	}
}

func TestBernoulliNBNotFitted(t *testing.T) {
	b := NewBernoulliNB()
	_, err := b.Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 0}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted")
	}
}

func TestBernoulliNBNilInput(t *testing.T) {
	if err := NewBernoulliNB().Fit(nil, nil); err == nil {
		t.Error("nil")
	}
}

func TestBernoulliNBJSON(t *testing.T) {
	X, y := makeBinaryData()
	b := NewBernoulliNB()
	b.Fit(X, y)
	data, _ := json.Marshal(b)
	b2 := &BernoulliNB{}
	b2.UnmarshalJSON(data)
	pred1, _ := b.Predict(X)
	pred2, _ := b2.Predict(X)
	for i, v := range pred1.Data() {
		if v != pred2.Data()[i] {
			t.Fatal("JSON different")
		}
	}
}

func TestBernoulliNBJSONInvalid(t *testing.T) {
	b := &BernoulliNB{}
	if err := b.UnmarshalJSON([]byte(`{bad`)); err == nil {
		t.Error("invalid")
	}
}

func TestBernoulliNBGetSetParams(t *testing.T) {
	b := NewBernoulliNB()
	b.SetParams(map[string]any{"alpha": 0.5, "binarize": 0.3})
	params := b.GetParams()
	if params["alpha"] != 0.5 {
		t.Error("alpha not set")
	}
	if params["binarize"] != 0.3 {
		t.Error("binarize not set")
	}
}
