package cluster

import (
	"encoding/json"
	"errors"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

func make3Blobs() (*numgo.NDArray, []float64) {
	// 3 well-separated clusters
	xd := []float64{
		0, 0, 0.1, 0.1, -0.1, -0.1, 0.05, -0.05, -0.05, 0.05,
		5, 5, 5.1, 5.1, 4.9, 4.9, 5.05, 4.95, 4.95, 5.05,
		10, 0, 10.1, 0.1, 9.9, -0.1, 10.05, -0.05, 9.95, 0.05,
	}
	trueLabels := []float64{0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2}
	return numgo.NewNDArray([]int{15, 2}, xd), trueLabels
}

func clusterAccuracy(pred, true_ []float64) float64 {
	// Best permutation matching (brute force for small k)
	n := len(pred)
	predSet := make(map[float64]bool)
	trueSet := make(map[float64]bool)
	for _, v := range pred {
		predSet[v] = true
	}
	for _, v := range true_ {
		trueSet[v] = true
	}

	best := 0
	// Try all permutations of predicted labels mapping to true labels
	predLabels := make([]float64, 0)
	for k := range predSet {
		predLabels = append(predLabels, k)
	}
	trueLabels := make([]float64, 0)
	for k := range trueSet {
		trueLabels = append(trueLabels, k)
	}

	// Simple: for each pred label, find best matching true label
	mapping := make(map[float64]float64)
	used := make(map[float64]bool)
	for _, pl := range predLabels {
		bestTL, bestCount := 0.0, 0
		for _, tl := range trueLabels {
			if used[tl] {
				continue
			}
			count := 0
			for i := range pred {
				if pred[i] == pl && true_[i] == tl {
					count++
				}
			}
			if count > bestCount {
				bestCount = count
				bestTL = tl
			}
		}
		mapping[pl] = bestTL
		used[bestTL] = true
	}
	for i := range pred {
		if mapping[pred[i]] == true_[i] {
			best++
		}
	}
	return float64(best) / float64(n)
}

func TestKMeans3Blobs(t *testing.T) {
	X, trueLabels := make3Blobs()
	km := NewKMeans(3).WithRandomState(42)
	if err := km.Fit(X, nil); err != nil {
		t.Fatal(err)
	}
	acc := clusterAccuracy(km.Labels(), trueLabels)
	if acc < 0.9 {
		t.Errorf("3 blobs: expected ≥0.9 accuracy, got %f", acc)
	}
}

func TestKMeansInertia(t *testing.T) {
	X, _ := make3Blobs()
	km := NewKMeans(3).WithRandomState(42)
	km.Fit(X, nil)
	if km.Inertia() <= 0 {
		t.Error("inertia should be > 0")
	}
}

func TestKMeansNInit(t *testing.T) {
	X, _ := make3Blobs()
	km1 := NewKMeans(3).WithNInit(1).WithRandomState(42)
	km10 := NewKMeans(3).WithNInit(10).WithRandomState(42)
	km1.Fit(X, nil)
	km10.Fit(X, nil)
	// NInit=10 should find equal or better inertia
	if km10.Inertia() > km1.Inertia()*1.1 {
		t.Errorf("n_init=10 inertia %f should be ≤ n_init=1 %f", km10.Inertia(), km1.Inertia())
	}
}

func TestKMeansClusterCenters(t *testing.T) {
	X, _ := make3Blobs()
	km := NewKMeans(3).WithRandomState(42)
	km.Fit(X, nil)
	centers := km.ClusterCenters()
	if len(centers) != 3 {
		t.Errorf("expected 3 centers, got %d", len(centers))
	}
	for _, c := range centers {
		if len(c) != 2 {
			t.Errorf("center should have 2 dims, got %d", len(c))
		}
	}
}

func TestKMeansNIter(t *testing.T) {
	X, _ := make3Blobs()
	km := NewKMeans(3).WithRandomState(42)
	km.Fit(X, nil)
	if km.NIter() < 1 {
		t.Error("n_iter should be ≥ 1")
	}
}

func TestKMeansPredict(t *testing.T) {
	X, _ := make3Blobs()
	km := NewKMeans(3).WithRandomState(42)
	km.Fit(X, nil)
	pred, err := km.Predict(X)
	if err != nil {
		t.Fatal(err)
	}
	if pred.Shape()[0] != 15 {
		t.Error("should predict 15")
	}
}

func TestKMeansK1(t *testing.T) {
	X, _ := make3Blobs()
	km := NewKMeans(1).WithRandomState(42)
	km.Fit(X, nil)
	for _, l := range km.Labels() {
		if l != 0 {
			t.Error("k=1: all labels should be 0")
		}
	}
}

func TestKMeansScore(t *testing.T) {
	X, _ := make3Blobs()
	km := NewKMeans(3).WithRandomState(42)
	km.Fit(X, nil)
	score, _ := km.Score(X, nil)
	if score >= 0 {
		t.Errorf("score should be negative inertia, got %f", score)
	}
}

func TestKMeansDeterminism(t *testing.T) {
	X, _ := make3Blobs()
	fit := func() []float64 {
		km := NewKMeans(3).WithRandomState(42)
		km.Fit(X, nil)
		return km.Labels()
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

func TestKMeansNotFitted(t *testing.T) {
	km := NewKMeans(3)
	_, err := km.Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted")
	}
	_, err = km.Score(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}), nil)
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("score not fitted")
	}
}

func TestKMeansNilInput(t *testing.T) {
	if err := NewKMeans(3).Fit(nil, nil); err == nil {
		t.Error("nil")
	}
}

func TestKMeansJSON(t *testing.T) {
	X, _ := make3Blobs()
	km := NewKMeans(3).WithRandomState(42)
	km.Fit(X, nil)
	data, _ := json.Marshal(km)
	km2 := &KMeans{}
	km2.UnmarshalJSON(data)
	pred1, _ := km.Predict(X)
	pred2, _ := km2.Predict(X)
	for i, v := range pred1.Data() {
		if v != pred2.Data()[i] {
			t.Fatal("JSON different")
		}
	}
}

func TestKMeansJSONInvalid(t *testing.T) {
	km := &KMeans{}
	if err := km.UnmarshalJSON([]byte(`{bad`)); err == nil {
		t.Error("invalid")
	}
}

func TestKMeansGetSetParams(t *testing.T) {
	km := NewKMeans(3)
	km.SetParams(map[string]any{"n_clusters": 5, "max_iter": 100, "n_init": 5})
	params := km.GetParams()
	if params["n_clusters"] != 5 {
		t.Error("n_clusters")
	}
}

func TestKMeans1D(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 1, 1, 1, 1, 1})
	km := NewKMeans(1).WithNInit(1).WithRandomState(42)
	if err := km.Fit(X, nil); err != nil {
		t.Fatal(err)
	}
}

// === MiniBatchKMeans ===

func TestMiniBatchKMeans(t *testing.T) {
	X, trueLabels := make3Blobs()
	mb := NewMiniBatchKMeans(3).WithMaxIter(50).WithRandomState(42)
	if err := mb.Fit(X, nil); err != nil {
		t.Fatal(err)
	}
	acc := clusterAccuracy(mb.Labels(), trueLabels)
	if acc < 0.7 {
		t.Errorf("mini-batch: expected ≥0.7, got %f", acc)
	}
}

func TestMiniBatchKMeansPartialFit(t *testing.T) {
	X, _ := make3Blobs()
	mb := NewMiniBatchKMeans(3).WithRandomState(42)
	// First batch
	mb.PartialFit(X)
	// Second batch
	mb.PartialFit(X)
	// Should be fitted
	pred, err := mb.Predict(X)
	if err != nil {
		t.Fatal(err)
	}
	if pred.Shape()[0] != 15 {
		t.Error("should predict 15")
	}
}

func TestMiniBatchKMeansNotFitted(t *testing.T) {
	mb := NewMiniBatchKMeans(3)
	_, err := mb.Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted")
	}
}

func TestMiniBatchKMeansNilInput(t *testing.T) {
	if err := NewMiniBatchKMeans(3).Fit(nil, nil); err == nil {
		t.Error("nil")
	}
}

func TestMiniBatchKMeansPartialFitNil(t *testing.T) {
	mb := NewMiniBatchKMeans(3)
	if err := mb.PartialFit(nil); err == nil {
		t.Error("nil")
	}
}

func TestMiniBatchKMeansGetSetParams(t *testing.T) {
	mb := NewMiniBatchKMeans(3)
	mb.SetParams(map[string]any{"n_clusters": 5, "batch_size": 50})
	params := mb.GetParams()
	if params["n_clusters"] != 5 {
		t.Error("n_clusters")
	}
}

func TestMiniBatchKMeansLargeBatch(t *testing.T) {
	X, _ := make3Blobs()
	mb := NewMiniBatchKMeans(3).WithBatchSize(1000).WithMaxIter(20).WithRandomState(42)
	mb.Fit(X, nil)
	if mb.Inertia() <= 0 {
		t.Error("inertia should be > 0")
	}
}

func TestMiniBatchKMeansClusterCenters(t *testing.T) {
	X, _ := make3Blobs()
	mb := NewMiniBatchKMeans(3).WithMaxIter(50).WithRandomState(42)
	mb.Fit(X, nil)
	centers := mb.ClusterCenters()
	if len(centers) != 3 {
		t.Error("expected 3 centers")
	}
}

func TestKMeansWithTolAndRandomState(t *testing.T) {
	X, _ := make3Blobs()
	km := NewKMeans(3).WithTol(0.001).WithRandomState(123)
	km.Fit(X, nil)
	if len(km.Labels()) != 15 {
		t.Error("should have 15 labels")
	}
}

func TestKMeans1DInput(t *testing.T) {
	// 1D array → "X must be 2D" error
	X := numgo.NewNDArray([]int{5}, []float64{1, 2, 3, 4, 5})
	err := NewKMeans(2).Fit(X, nil)
	if err == nil {
		t.Error("1D input should error")
	}
}

func TestKMeansEmptyCluster(t *testing.T) {
	// Force empty cluster by using k > distinct points
	// 3 identical points with k=2 → one cluster always empty
	xd := []float64{0, 0, 0, 0, 0, 0}
	X := numgo.NewNDArray([]int{3, 2}, xd)
	km := NewKMeans(2).WithNInit(1).WithMaxIter(5).WithRandomState(42)
	km.Fit(X, nil)
	// Should not panic; empty cluster reinitialized
}

func TestEuclideanDist(t *testing.T) {
	d := euclideanDist([]float64{0, 0}, []float64{3, 4})
	if math.Abs(d-5.0) > 1e-10 {
		t.Errorf("expected 5.0, got %f", d)
	}
}
