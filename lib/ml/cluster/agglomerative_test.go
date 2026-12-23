package cluster

import (
	"encoding/json"
	"errors"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

func makeClusterData(n, feats int) *numgo.NDArray {
	data := make([]float64, n*feats)
	for i := 0; i < n; i++ {
		for j := 0; j < feats; j++ {
			data[i*feats+j] = float64(i%3)*10.0 + float64(j)
		}
	}
	return numgo.NewNDArray([]int{n, feats}, data)
}

func TestAgglomerative_FitWard(t *testing.T) {
	X := makeClusterData(9, 2)
	a := NewAgglomerativeClustering(3)
	if err := a.Fit(X, nil); err != nil {
		t.Fatalf("Fit (ward): %v", err)
	}
	labels := a.Labels()
	if len(labels) != 9 {
		t.Errorf("expected 9 labels, got %d", len(labels))
	}
	// Should have exactly 3 unique labels.
	uniq := make(map[int]bool)
	for _, l := range labels {
		uniq[l] = true
	}
	if len(uniq) != 3 {
		t.Errorf("expected 3 unique labels, got %d", len(uniq))
	}
}

func TestAgglomerative_FitComplete(t *testing.T) {
	X := makeClusterData(6, 2)
	a := NewAgglomerativeClustering(2).WithLinkage("complete")
	if err := a.Fit(X, nil); err != nil {
		t.Fatalf("Fit (complete): %v", err)
	}
	uniq := make(map[int]bool)
	for _, l := range a.Labels() {
		uniq[l] = true
	}
	if len(uniq) != 2 {
		t.Errorf("expected 2 clusters, got %d", len(uniq))
	}
}

func TestAgglomerative_FitSingle(t *testing.T) {
	X := makeClusterData(6, 2)
	a := NewAgglomerativeClustering(2).WithLinkage("single")
	if err := a.Fit(X, nil); err != nil {
		t.Fatalf("Fit (single): %v", err)
	}
	if len(a.Labels()) != 6 {
		t.Errorf("expected 6 labels")
	}
}

func TestAgglomerative_FitAverage(t *testing.T) {
	X := makeClusterData(6, 2)
	a := NewAgglomerativeClustering(3).WithLinkage("average")
	if err := a.Fit(X, nil); err != nil {
		t.Fatalf("Fit (average): %v", err)
	}
	if len(a.Labels()) != 6 {
		t.Errorf("expected 6 labels")
	}
}

func TestAgglomerative_NClusters1(t *testing.T) {
	X := makeClusterData(5, 2)
	a := NewAgglomerativeClustering(1)
	if err := a.Fit(X, nil); err != nil {
		t.Fatalf("Fit with 1 cluster: %v", err)
	}
	uniq := make(map[int]bool)
	for _, l := range a.Labels() {
		uniq[l] = true
	}
	if len(uniq) != 1 {
		t.Errorf("expected 1 cluster, got %d", len(uniq))
	}
}

func TestAgglomerative_InvalidNClusters(t *testing.T) {
	X := makeClusterData(5, 2)
	a := NewAgglomerativeClustering(0)
	if err := a.Fit(X, nil); err == nil {
		t.Error("expected error for n_clusters=0")
	}
}

func TestAgglomerative_NClustersExceedsSamples(t *testing.T) {
	X := makeClusterData(3, 2)
	a := NewAgglomerativeClustering(10)
	if err := a.Fit(X, nil); err == nil {
		t.Error("expected error for n_clusters > n_samples")
	}
}

func TestAgglomerative_PredictTrainingData(t *testing.T) {
	X := makeClusterData(6, 2)
	a := NewAgglomerativeClustering(2)
	_ = a.Fit(X, nil)
	pred, err := a.Predict(X)
	if err != nil {
		t.Fatalf("Predict: %v", err)
	}
	if pred.Shape()[0] != 6 {
		t.Errorf("expected 6 predictions")
	}
}

func TestAgglomerative_PredictNotFitted(t *testing.T) {
	a := NewAgglomerativeClustering(2)
	X := makeClusterData(5, 2)
	_, err := a.Predict(X)
	if !errors.Is(err, base.ErrNotFitted) {
		t.Errorf("expected ErrNotFitted, got %v", err)
	}
}

func TestAgglomerative_GetSetParams(t *testing.T) {
	a := NewAgglomerativeClustering(3)
	p := a.GetParams()
	if p["n_clusters"] != 3 || p["linkage"] != "ward" {
		t.Errorf("unexpected params: %v", p)
	}
	_ = a.SetParams(map[string]any{"n_clusters": 5, "linkage": "single"})
	if a.NClusters != 5 || a.Linkage != "single" {
		t.Error("SetParams did not update correctly")
	}
}

func TestAgglomerative_SetParamsInvalidLinkage(t *testing.T) {
	a := NewAgglomerativeClustering(2)
	if err := a.SetParams(map[string]any{"linkage": "bogus"}); err == nil {
		t.Error("expected error for invalid linkage")
	}
}

func TestAgglomerative_MarshalUnmarshal(t *testing.T) {
	X := makeClusterData(6, 2)
	a := NewAgglomerativeClustering(2)
	_ = a.Fit(X, nil)
	data, err := json.Marshal(a)
	if err != nil {
		t.Fatalf("MarshalJSON: %v", err)
	}
	var a2 AgglomerativeClustering
	if err := json.Unmarshal(data, &a2); err != nil {
		t.Fatalf("UnmarshalJSON: %v", err)
	}
	if a2.NClusters != 2 || !a2.fitted || len(a2.labels) != 6 {
		t.Error("state not restored correctly")
	}
}

func TestAgglomerative_InterfaceAssertions(t *testing.T) {
	a := NewAgglomerativeClustering(2)
	var _ base.Estimator = a
	var _ base.Predictor = a
}

func TestAgglomerative_PredictDifferentSize(t *testing.T) {
	X := makeClusterData(6, 2)
	a := NewAgglomerativeClustering(2)
	_ = a.Fit(X, nil)
	// Predict with different-sized input should return an error.
	Xnew := makeClusterData(3, 2)
	if _, err := a.Predict(Xnew); err == nil {
		t.Error("expected error when predicting with different-sized input")
	}
}

func TestAgglomerative_UnmarshalInvalidJSON(t *testing.T) {
	var a AgglomerativeClustering
	if err := a.UnmarshalJSON([]byte(`not-json`)); err == nil {
		t.Error("expected error for invalid JSON")
	}
}

func TestAgglomerative_NilInput(t *testing.T) {
	a := NewAgglomerativeClustering(2)
	if err := a.Fit(nil, nil); err == nil {
		t.Error("expected error for nil input")
	}
}

func TestAgglomerative_1DInput(t *testing.T) {
	a := NewAgglomerativeClustering(2)
	X := numgo.NewNDArray([]int{5}, make([]float64, 5))
	if err := a.Fit(X, nil); err == nil {
		t.Error("expected error for 1D input")
	}
}
