package neighbors

import (
	"encoding/json"
	"errors"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

func makeIrisLike() (*numgo.NDArray, *numgo.NDArray) {
	xd := []float64{
		1, 1, 1.5, 1.2, 0.8, 0.9, 1.2, 1.1, 0.9, 1.3,
		3, 3, 3.5, 3.2, 2.8, 2.9, 3.2, 3.1, 2.9, 3.3,
		5, 5, 5.5, 5.2, 4.8, 4.9, 5.2, 5.1, 4.9, 5.3,
	}
	yd := []float64{0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2}
	return numgo.NewNDArray([]int{15, 2}, xd), numgo.NewNDArray([]int{15}, yd)
}

func makeSine() (*numgo.NDArray, *numgo.NDArray) {
	n := 30
	xd := make([]float64, n)
	yd := make([]float64, n)
	for i := 0; i < n; i++ {
		xd[i] = float64(i) / float64(n) * 2 * math.Pi
		yd[i] = math.Sin(xd[i])
	}
	return numgo.NewNDArray([]int{n, 1}, xd), numgo.NewNDArray([]int{n}, yd)
}

// === KNeighborsClassifier ===

func TestClassifierIris(t *testing.T) {
	X, y := makeIrisLike()
	knn := NewKNeighborsClassifier().WithNNeighbors(3)
	knn.Fit(X, y)
	score, _ := knn.Score(X, y)
	if score < 0.9 {
		t.Errorf("KNN: expected ≥0.9, got %f", score)
	}
}

func TestClassifierK1(t *testing.T) {
	X, y := makeIrisLike()
	knn := NewKNeighborsClassifier().WithNNeighbors(1)
	knn.Fit(X, y)
	score, _ := knn.Score(X, y)
	if score != 1.0 {
		t.Errorf("k=1 should memorize: expected 1.0, got %f", score)
	}
}

func TestClassifierDistanceWeight(t *testing.T) {
	X, y := makeIrisLike()
	knn := NewKNeighborsClassifier().WithNNeighbors(5).WithWeights("distance")
	knn.Fit(X, y)
	score, _ := knn.Score(X, y)
	if score < 0.8 {
		t.Errorf("distance weight: expected ≥0.8, got %f", score)
	}
}

func TestClassifierDistanceWeightZeroDist(t *testing.T) {
	// Query point is exactly a training point → distance=0
	X, y := makeIrisLike()
	knn := NewKNeighborsClassifier().WithNNeighbors(3).WithWeights("distance")
	knn.Fit(X, y)
	// Predict on training data (exact matches)
	pred, _ := knn.Predict(X)
	if pred.Shape()[0] != 15 {
		t.Error("should predict 15")
	}
}

func TestClassifierManhattan(t *testing.T) {
	X, y := makeIrisLike()
	knn := NewKNeighborsClassifier().WithNNeighbors(3).WithMetric("manhattan")
	knn.Fit(X, y)
	score, _ := knn.Score(X, y)
	if score < 0.8 {
		t.Errorf("manhattan: expected ≥0.8, got %f", score)
	}
}

func TestClassifierChebyshev(t *testing.T) {
	X, y := makeIrisLike()
	knn := NewKNeighborsClassifier().WithNNeighbors(3).WithMetric("chebyshev")
	knn.Fit(X, y)
	score, _ := knn.Score(X, y)
	if score < 0.7 {
		t.Errorf("chebyshev: expected ≥0.7, got %f", score)
	}
}

func TestClassifierNotFitted(t *testing.T) {
	knn := NewKNeighborsClassifier()
	_, err := knn.Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted")
	}
}

func TestClassifierNilInput(t *testing.T) {
	if err := NewKNeighborsClassifier().Fit(nil, nil); err == nil {
		t.Error("nil")
	}
}

func TestClassifierJSON(t *testing.T) {
	X, y := makeIrisLike()
	knn := NewKNeighborsClassifier().WithNNeighbors(3)
	knn.Fit(X, y)
	data, err := json.Marshal(knn)
	if err != nil {
		t.Fatal(err)
	}
	knn2 := &KNeighborsClassifier{}
	if err := knn2.UnmarshalJSON(data); err != nil {
		t.Fatal(err)
	}
	pred1, _ := knn.Predict(X)
	pred2, _ := knn2.Predict(X)
	for i, v := range pred1.Data() {
		if v != pred2.Data()[i] {
			t.Fatal("JSON roundtrip different")
		}
	}
}

func TestClassifierJSONInvalid(t *testing.T) {
	knn := &KNeighborsClassifier{}
	if err := knn.UnmarshalJSON([]byte(`{bad`)); err == nil {
		t.Error("invalid")
	}
}

func TestClassifierGetSetParams(t *testing.T) {
	knn := NewKNeighborsClassifier()
	knn.SetParams(map[string]any{"n_neighbors": 10, "weights": "distance", "metric": "manhattan"})
	params := knn.GetParams()
	if params["n_neighbors"] != 10 {
		t.Error("n_neighbors not set")
	}
	if params["weights"] != "distance" {
		t.Error("weights not set")
	}
}

func TestClassifierDeterminism(t *testing.T) {
	X, y := makeIrisLike()
	fit := func() []float64 {
		knn := NewKNeighborsClassifier().WithNNeighbors(3)
		knn.Fit(X, y)
		p, _ := knn.Predict(X)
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

// === KNeighborsRegressor ===

func TestRegressorSine(t *testing.T) {
	X, y := makeSine()
	knn := NewKNeighborsRegressor().WithNNeighbors(3)
	knn.Fit(X, y)
	score, _ := knn.Score(X, y)
	if score < 0.8 {
		t.Errorf("KNN regressor R²: expected ≥0.8, got %f", score)
	}
}

func TestRegressorDistanceWeight(t *testing.T) {
	X, y := makeSine()
	knn := NewKNeighborsRegressor().WithNNeighbors(5).WithWeights("distance")
	knn.Fit(X, y)
	score, _ := knn.Score(X, y)
	if score < 0.7 {
		t.Errorf("distance weight R²: expected ≥0.7, got %f", score)
	}
}

func TestRegressorDistanceWeightZeroDist(t *testing.T) {
	X, y := makeSine()
	knn := NewKNeighborsRegressor().WithNNeighbors(3).WithWeights("distance")
	knn.Fit(X, y)
	pred, _ := knn.Predict(X)
	if pred.Shape()[0] != 30 {
		t.Error("should predict 30")
	}
}

func TestRegressorManhattan(t *testing.T) {
	X, y := makeSine()
	knn := NewKNeighborsRegressor().WithNNeighbors(3).WithMetric("manhattan")
	knn.Fit(X, y)
	score, _ := knn.Score(X, y)
	if score < 0.5 {
		t.Errorf("manhattan R²: expected ≥0.5, got %f", score)
	}
}

func TestRegressorNotFitted(t *testing.T) {
	knn := NewKNeighborsRegressor()
	_, err := knn.Predict(numgo.NewNDArray([]int{1, 1}, []float64{1}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted")
	}
}

func TestRegressorNilInput(t *testing.T) {
	if err := NewKNeighborsRegressor().Fit(nil, nil); err == nil {
		t.Error("nil")
	}
}

func TestRegressorJSON(t *testing.T) {
	X, y := makeSine()
	knn := NewKNeighborsRegressor().WithNNeighbors(3)
	knn.Fit(X, y)
	data, _ := json.Marshal(knn)
	knn2 := &KNeighborsRegressor{}
	knn2.UnmarshalJSON(data)
	pred1, _ := knn.Predict(X)
	pred2, _ := knn2.Predict(X)
	for i, v := range pred1.Data() {
		if math.Abs(v-pred2.Data()[i]) > 1e-10 {
			t.Fatal("JSON different")
		}
	}
}

func TestRegressorJSONInvalid(t *testing.T) {
	knn := &KNeighborsRegressor{}
	if err := knn.UnmarshalJSON([]byte(`{bad`)); err == nil {
		t.Error("invalid")
	}
}

func TestRegressorGetSetParams(t *testing.T) {
	knn := NewKNeighborsRegressor()
	knn.SetParams(map[string]any{"n_neighbors": 10, "weights": "distance"})
	params := knn.GetParams()
	if params["n_neighbors"] != 10 {
		t.Error("n_neighbors not set")
	}
}

func TestClassifierKLargerThanN(t *testing.T) {
	// k=20 on 15 samples → clamp to 15
	X, y := makeIrisLike()
	knn := NewKNeighborsClassifier().WithNNeighbors(20)
	knn.Fit(X, y)
	pred, _ := knn.Predict(X)
	if pred.Shape()[0] != 15 {
		t.Error("should predict 15")
	}
}

func TestClassifierHighDim(t *testing.T) {
	// 50 features
	n := 20
	p := 50
	xd := make([]float64, n*p)
	yd := make([]float64, n)
	for i := 0; i < n; i++ {
		for j := 0; j < p; j++ {
			xd[i*p+j] = float64((i + j) % 10)
		}
		yd[i] = float64(i % 3)
	}
	X := numgo.NewNDArray([]int{n, p}, xd)
	y := numgo.NewNDArray([]int{n}, yd)
	knn := NewKNeighborsClassifier().WithNNeighbors(3)
	knn.Fit(X, y)
	pred, _ := knn.Predict(X)
	if pred.Shape()[0] != n {
		t.Error("should predict all samples")
	}
}
