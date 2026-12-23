package decomposition

import (
	"encoding/json"
	"errors"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

func makeMatrix(rows, cols int, fn func(i, j int) float64) *numgo.NDArray {
	data := make([]float64, rows*cols)
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			data[i*cols+j] = fn(i, j)
		}
	}
	return numgo.NewNDArray([]int{rows, cols}, data)
}

func TestTruncatedSVD_FitTransform(t *testing.T) {
	X := makeMatrix(10, 4, func(i, j int) float64 { return float64(i*4 + j + 1) })
	svd := NewTruncatedSVD(2)
	out, err := svd.FitTransform(X, nil)
	if err != nil {
		t.Fatalf("FitTransform: %v", err)
	}
	shape := out.Shape()
	if shape[0] != 10 || shape[1] != 2 {
		t.Errorf("expected (10,2), got %v", shape)
	}
}

func TestTruncatedSVD_TransformNotFitted(t *testing.T) {
	svd := NewTruncatedSVD(2)
	X := makeMatrix(5, 3, func(i, j int) float64 { return float64(i + j) })
	_, err := svd.Transform(X)
	if !errors.Is(err, base.ErrNotFitted) {
		t.Errorf("expected ErrNotFitted, got %v", err)
	}
}

func TestTruncatedSVD_FitThenTransform(t *testing.T) {
	X := makeMatrix(8, 3, func(i, j int) float64 { return float64(i*3+j+1) * 0.1 })
	svd := NewTruncatedSVD(2)
	if err := svd.Fit(X, nil); err != nil {
		t.Fatalf("Fit: %v", err)
	}
	out, err := svd.Transform(X)
	if err != nil {
		t.Fatalf("Transform: %v", err)
	}
	if out.Shape()[1] != 2 {
		t.Errorf("expected 2 components, got %d", out.Shape()[1])
	}
}

func TestTruncatedSVD_NComponentsClamp(t *testing.T) {
	X := makeMatrix(5, 3, func(i, j int) float64 { return float64(i + j) })
	svd := NewTruncatedSVD(10) // more than n_features
	out, err := svd.FitTransform(X, nil)
	if err != nil {
		t.Fatalf("FitTransform: %v", err)
	}
	// should clamp to min(n_features, n_samples)
	if out.Shape()[1] > 3 {
		t.Errorf("expected at most 3 components, got %d", out.Shape()[1])
	}
}

func TestTruncatedSVD_ExplainedVarianceRatio(t *testing.T) {
	X := makeMatrix(10, 4, func(i, j int) float64 { return float64(i*4+j+1) + 0.01*float64(i-j) })
	svd := NewTruncatedSVD(2)
	_, err := svd.FitTransform(X, nil)
	if err != nil {
		t.Fatalf("FitTransform: %v", err)
	}
	evr := svd.ExplainedVarianceRatio()
	if len(evr) != 2 {
		t.Fatalf("expected 2 ratios, got %d", len(evr))
	}
	total := 0.0
	for _, v := range evr {
		if v < 0 {
			t.Errorf("negative explained variance ratio: %f", v)
		}
		total += v
	}
	if total > 1.001 {
		t.Errorf("total explained variance ratio > 1: %f", total)
	}
}

func TestTruncatedSVD_Components(t *testing.T) {
	X := makeMatrix(10, 4, func(i, j int) float64 { return float64(i + j) })
	svd := NewTruncatedSVD(2)
	_ = svd.Fit(X, nil)
	comp := svd.Components()
	if comp == nil {
		t.Fatal("components is nil after Fit")
	}
	shape := comp.Shape()
	if shape[0] != 2 || shape[1] != 4 {
		t.Errorf("expected (2,4) components, got %v", shape)
	}
}

func TestTruncatedSVD_GetSetParams(t *testing.T) {
	svd := NewTruncatedSVD(3)
	p := svd.GetParams()
	if p["n_components"] != 3 {
		t.Errorf("expected n_components=3, got %v", p["n_components"])
	}
	_ = svd.SetParams(map[string]any{"n_components": 5, "n_iter": 50})
	if svd.NComponents != 5 || svd.NIter != 50 {
		t.Error("SetParams did not update correctly")
	}
}

func TestTruncatedSVD_MarshalUnmarshal(t *testing.T) {
	X := makeMatrix(8, 4, func(i, j int) float64 { return float64(i*4 + j) })
	svd := NewTruncatedSVD(2)
	_ = svd.Fit(X, nil)
	data, err := json.Marshal(svd)
	if err != nil {
		t.Fatalf("MarshalJSON: %v", err)
	}
	var svd2 TruncatedSVD
	if err := json.Unmarshal(data, &svd2); err != nil {
		t.Fatalf("UnmarshalJSON: %v", err)
	}
	if svd2.NComponents != 2 || !svd2.fitted {
		t.Error("state not restored")
	}
}

func TestTruncatedSVD_InvalidInput(t *testing.T) {
	svd := NewTruncatedSVD(2)
	X := numgo.NewNDArray([]int{5}, make([]float64, 5)) // 1D
	if err := svd.Fit(X, nil); err == nil {
		t.Error("expected error for 1D input")
	}
}

func TestTruncatedSVD_NilInput(t *testing.T) {
	svd := NewTruncatedSVD(2)
	if err := svd.Fit(nil, nil); err == nil {
		t.Error("expected error for nil input")
	}
}

func TestTruncatedSVD_NoCentering(t *testing.T) {
	// TruncatedSVD should NOT centre data; shifted data should give different results.
	X1 := makeMatrix(5, 2, func(i, j int) float64 { return float64(i*2 + j + 1) })
	// Shift X2 by adding a large constant.
	X2data := make([]float64, 10)
	for i, v := range X1.Data() {
		X2data[i] = v + 100
	}
	X2 := numgo.NewNDArray([]int{5, 2}, X2data)

	svd1 := NewTruncatedSVD(1)
	svd2 := NewTruncatedSVD(1)
	out1, _ := svd1.FitTransform(X1, nil)
	out2, _ := svd2.FitTransform(X2, nil)
	d1, d2 := out1.Data(), out2.Data()
	different := false
	for i := range d1 {
		if math.Abs(d1[i]-d2[i]) > 1e-8 {
			different = true
			break
		}
	}
	if !different {
		t.Error("TruncatedSVD should NOT centre data; results should differ for shifted input")
	}
}

func TestTruncatedSVD_InterfaceAssertions(t *testing.T) {
	svd := NewTruncatedSVD(2)
	var _ base.Estimator = svd
	var _ base.Transformer = svd
}

func TestTruncatedSVD_WithNIter(t *testing.T) {
	svd := NewTruncatedSVD(2).WithNIter(50)
	if svd.NIter != 50 {
		t.Errorf("expected NIter=50, got %d", svd.NIter)
	}
}

func TestTruncatedSVD_FitTransformError(t *testing.T) {
	svd := NewTruncatedSVD(2)
	// FitTransform with nil should fail.
	if _, err := svd.FitTransform(nil, nil); err == nil {
		t.Error("expected error from FitTransform with nil input")
	}
}

func TestTruncatedSVD_UnmarshalInvalidJSON(t *testing.T) {
	var svd TruncatedSVD
	if err := svd.UnmarshalJSON([]byte(`not-json`)); err == nil {
		t.Error("expected error for invalid JSON")
	}
}
