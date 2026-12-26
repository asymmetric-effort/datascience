//go:build unit

package feature

import (
	"encoding/json"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/numgo"
)

func TestFeatureHasher_Basic(t *testing.T) {
	fh := NewFeatureHasher(16)
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})

	result, err := fh.FitTransform(X)
	if err != nil {
		t.Fatalf("FitTransform: %v", err)
	}
	shape := result.Shape()
	if shape[0] != 3 || shape[1] != 16 {
		t.Errorf("expected (3,16), got (%d,%d)", shape[0], shape[1])
	}
}

func TestFeatureHasher_Alternate(t *testing.T) {
	fh := NewFeatureHasher(32).WithAlternate(true)
	X := numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6})

	result, err := fh.FitTransform(X)
	if err != nil {
		t.Fatalf("FitTransform: %v", err)
	}
	// With alternate, some entries should be negative
	data := result.Data()
	hasNeg := false
	for _, v := range data {
		if v < 0 {
			hasNeg = true
			break
		}
	}
	if !hasNeg {
		t.Error("alternate hashing should produce some negative values")
	}
}

func TestFeatureHasher_NotFitted(t *testing.T) {
	fh := NewFeatureHasher(8)
	X := numgo.NewNDArray([]int{2, 2}, []float64{1, 2, 3, 4})
	_, err := fh.Transform(X)
	if err == nil {
		t.Error("expected not-fitted error")
	}
}

func TestFeatureHasher_DefaultSize(t *testing.T) {
	fh := NewFeatureHasher(0) // should default to 256
	if fh.NFeatures != 256 {
		t.Errorf("expected default 256, got %d", fh.NFeatures)
	}
}

func TestFeatureHasher_JSON(t *testing.T) {
	fh := NewFeatureHasher(64).WithAlternate(true)
	X := numgo.NewNDArray([]int{2, 2}, []float64{1, 2, 3, 4})
	fh.Fit(X)

	data, err := json.Marshal(fh)
	if err != nil {
		t.Fatalf("Marshal: %v", err)
	}

	var fh2 FeatureHasher
	if err := json.Unmarshal(data, &fh2); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}
	if fh2.NFeatures != 64 || !fh2.Alternate || !fh2.IsFitted() {
		t.Errorf("state not restored: n=%d alt=%v fitted=%v", fh2.NFeatures, fh2.Alternate, fh2.IsFitted())
	}
}

func TestFeatureHasher_UnmarshalInvalid(t *testing.T) {
	var fh FeatureHasher
	if err := fh.UnmarshalJSON([]byte(`{bad`)); err == nil {
		t.Error("expected error for invalid JSON")
	}
}

func TestFeatureHasher_GetSetParams(t *testing.T) {
	fh := NewFeatureHasher(32)
	params := fh.GetParams()
	if params["n_features"] != 32 {
		t.Errorf("expected n_features=32, got %v", params["n_features"])
	}
	fh.SetParams(map[string]any{"n_features": float64(64), "alternate": true})
	if fh.NFeatures != 64 || !fh.Alternate {
		t.Error("SetParams didn't apply")
	}
}

func TestFeatureHasher_InputFeatures(t *testing.T) {
	fh := NewFeatureHasher(16)
	if fh.InputFeatures() != 0 {
		t.Error("expected 0 before fit")
	}
	X := numgo.NewNDArray([]int{3, 5}, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15})
	fh.Fit(X)
	if fh.InputFeatures() != 5 {
		t.Errorf("expected 5 input features, got %d", fh.InputFeatures())
	}
}

func TestFeatureHasher_Deterministic(t *testing.T) {
	fh := NewFeatureHasher(16)
	X := numgo.NewNDArray([]int{2, 2}, []float64{1, 2, 3, 4})
	r1, _ := fh.FitTransform(X)
	fh2 := NewFeatureHasher(16)
	r2, _ := fh2.FitTransform(X)

	d1, d2 := r1.Data(), r2.Data()
	for i := range d1 {
		if d1[i] != d2[i] {
			t.Errorf("index %d: %v != %v — hashing should be deterministic", i, d1[i], d2[i])
		}
	}
}
