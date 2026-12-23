package cluster

import (
	"testing"

	"github.com/asymmetric-effort/datascience/lib/numgo"
)

func make3BlobsDBSCAN() *numgo.NDArray {
	xd := []float64{
		0, 0, 0.1, 0.1, -0.1, -0.1, 0.05, -0.05, -0.05, 0.05,
		5, 5, 5.1, 5.1, 4.9, 4.9, 5.05, 4.95, 4.95, 5.05,
		10, 0, 10.1, 0.1, 9.9, -0.1, 10.05, -0.05, 9.95, 0.05,
	}
	return numgo.NewNDArray([]int{15, 2}, xd)
}

func TestDBSCAN3Blobs(t *testing.T) {
	X := make3BlobsDBSCAN()
	db := NewDBSCAN(1.0, 2)
	if err := db.Fit(X, nil); err != nil {
		t.Fatal(err)
	}
	labels := db.Labels()
	if len(labels) != 15 {
		t.Fatalf("expected 15 labels, got %d", len(labels))
	}
	if db.NClusters() < 2 {
		t.Errorf("expected ≥2 clusters, got %d", db.NClusters())
	}
}

func TestDBSCANNoise(t *testing.T) {
	// Add an outlier far from clusters
	xd := []float64{
		0, 0, 0.1, 0.1, -0.1, -0.1,
		5, 5, 5.1, 5.1, 4.9, 4.9,
		100, 100, // outlier
	}
	X := numgo.NewNDArray([]int{7, 2}, xd)
	db := NewDBSCAN(1.0, 2)
	db.Fit(X, nil)
	labels := db.Labels()
	// Last point should be noise (-1)
	if labels[6] != -1 {
		t.Errorf("outlier should be noise (-1), got %f", labels[6])
	}
}

func TestDBSCANCoreSamples(t *testing.T) {
	X := make3BlobsDBSCAN()
	db := NewDBSCAN(0.5, 2)
	db.Fit(X, nil)
	cores := db.CoreSampleIndices()
	if len(cores) == 0 {
		t.Error("should have core samples")
	}
}

func TestDBSCANSingleCluster(t *testing.T) {
	xd := []float64{0, 0, 0.1, 0.1, 0.2, 0.2}
	X := numgo.NewNDArray([]int{3, 2}, xd)
	db := NewDBSCAN(1.0, 2)
	db.Fit(X, nil)
	if db.NClusters() != 1 {
		t.Errorf("expected 1 cluster, got %d", db.NClusters())
	}
}

func TestDBSCANAllNoise(t *testing.T) {
	// Very small eps → all noise
	xd := []float64{0, 0, 10, 10, 20, 20}
	X := numgo.NewNDArray([]int{3, 2}, xd)
	db := NewDBSCAN(0.001, 3)
	db.Fit(X, nil)
	for _, l := range db.Labels() {
		if l != -1 {
			t.Error("all should be noise with tiny eps")
		}
	}
	if db.NClusters() != 0 {
		t.Errorf("expected 0 clusters, got %d", db.NClusters())
	}
}

func TestDBSCANNilInput(t *testing.T) {
	if err := NewDBSCAN(0.5, 2).Fit(nil, nil); err == nil {
		t.Error("nil should error")
	}
}

func TestDBSCAN1D(t *testing.T) {
	X := numgo.NewNDArray([]int{5}, []float64{1, 2, 3, 4, 5})
	err := NewDBSCAN(1.0, 2).Fit(X, nil)
	if err == nil {
		t.Error("1D should error")
	}
}

func TestDBSCANGetSetParams(t *testing.T) {
	db := NewDBSCAN(0.5, 3)
	db.SetParams(map[string]any{"eps": 1.0, "min_samples": 5})
	params := db.GetParams()
	if params["eps"] != 1.0 {
		t.Error("eps not set")
	}
	if params["min_samples"] != 5 {
		t.Error("min_samples not set")
	}
}

func TestDBSCANWithMetric(t *testing.T) {
	X := make3BlobsDBSCAN()
	db := NewDBSCAN(1.0, 2).WithMetric("euclidean")
	db.Fit(X, nil)
	if db.NClusters() < 1 {
		t.Error("should find clusters")
	}
}

func TestDBSCANDeterminism(t *testing.T) {
	X := make3BlobsDBSCAN()
	fit := func() []float64 {
		db := NewDBSCAN(1.0, 2)
		db.Fit(X, nil)
		return db.Labels()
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
