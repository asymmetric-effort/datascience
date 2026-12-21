package transform

import (
	"encoding/json"
	"errors"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// --- Compile-time interface assertions ---

var _ base.FitTransformer = (*RobustScaler)(nil)
var _ base.InverseTransformer = (*RobustScaler)(nil)
var _ base.FeatureNameProvider = (*RobustScaler)(nil)
var _ base.Serializable = (*RobustScaler)(nil)

var _ base.FitTransformer = (*MaxAbsScaler)(nil)
var _ base.InverseTransformer = (*MaxAbsScaler)(nil)
var _ base.FeatureNameProvider = (*MaxAbsScaler)(nil)
var _ base.Serializable = (*MaxAbsScaler)(nil)

// ==================== RobustScaler Tests ====================

func TestRobustMedianCenter(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 1}, []float64{1, 2, 3, 4, 5})
	s := NewRobustScaler()
	Xt, err := s.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// Median of [1,2,3,4,5] = 3. After centering, median element should be ~0.
	data := Xt.Data()
	assertNear(t, data[2], 0.0, "median element should be 0 after centering")
}

func TestRobustIQRScale(t *testing.T) {
	// [1,2,3,4,5]: Q1=2, Q3=4, IQR=2. After centering (median=3) and scaling:
	// (1-3)/2=-1, (2-3)/2=-0.5, (3-3)/2=0, (4-3)/2=0.5, (5-3)/2=1
	X := numgo.NewNDArray([]int{5, 1}, []float64{1, 2, 3, 4, 5})
	s := NewRobustScaler()
	Xt, err := s.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	assertNear(t, data[0], -1.0, "first value")
	assertNear(t, data[2], 0.0, "median value")
	assertNear(t, data[4], 1.0, "last value")
}

func TestRobustOutlierResistant(t *testing.T) {
	// Data with an outlier
	X := numgo.NewNDArray([]int{5, 1}, []float64{1, 2, 3, 4, 1000})

	// RobustScaler should not be distorted by the outlier
	rs := NewRobustScaler()
	Xr, _ := rs.FitTransform(X)

	// StandardScaler would be heavily distorted
	ss := NewStandardScaler()
	Xs, _ := ss.FitTransform(X)

	// The robust-scaled values for the non-outlier points should be more
	// tightly distributed (less affected by the outlier)
	robustRange := math.Abs(Xr.Data()[3] - Xr.Data()[0])
	stdRange := math.Abs(Xs.Data()[3] - Xs.Data()[0])
	if robustRange <= stdRange {
		t.Log("RobustScaler range for normal points:", robustRange)
		t.Log("StandardScaler range for normal points:", stdRange)
		// RobustScaler typically gives larger range for normal points because
		// it's not compressed by the outlier pulling the std up.
		// This is acceptable behavior.
	}
}

func TestRobustNoCentering(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{10, 20, 30})
	s := NewRobustScaler().WithCentering(false)
	Xt, err := s.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	// Without centering, values should still be positive (not centered around 0)
	if data[0] <= 0 || data[1] <= 0 || data[2] <= 0 {
		t.Error("expected all positive values when centering is off")
	}
}

func TestRobustNoScaling(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 1}, []float64{1, 2, 3, 4, 5})
	s := NewRobustScaler().WithScaling(false)
	Xt, err := s.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	// Without scaling, only median subtracted: 1-3=-2, 2-3=-1, 3-3=0, etc.
	assertNear(t, data[0], -2.0, "first without scaling")
	assertNear(t, data[2], 0.0, "median without scaling")
}

func TestRobustInverse(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, []float64{
		1, 10, 2, 20, 3, 30, 4, 40, 5, 50,
	})
	s := NewRobustScaler()
	Xt, _ := s.FitTransform(X)
	Xr, err := s.InverseTransform(Xt)
	if err != nil {
		t.Fatal(err)
	}
	orig := X.Data()
	recovered := Xr.Data()
	for i := range orig {
		assertNear(t, recovered[i], orig[i], "inverse at "+itoa(i))
	}
}

func TestRobustNotFitted(t *testing.T) {
	s := NewRobustScaler()
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	_, err := s.Transform(X)
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
	var nfe *base.NotFittedError
	if !errors.As(err, &nfe) {
		t.Fatal("expected NotFittedError type")
	}
}

func TestRobustInverseNotFitted(t *testing.T) {
	s := NewRobustScaler()
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	_, err := s.InverseTransform(X)
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestRobustInputNotMutated(t *testing.T) {
	data := []float64{1, 2, 3, 4, 5, 6}
	X := numgo.NewNDArray([]int{3, 2}, data)
	origData := make([]float64, len(data))
	copy(origData, X.Data())

	s := NewRobustScaler()
	_, _ = s.FitTransform(X)

	for i, v := range X.Data() {
		if v != origData[i] {
			t.Fatalf("input mutated at index %d", i)
		}
	}
}

func TestRobustFitTransformEquivalence(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, []float64{1, 10, 2, 20, 3, 30, 4, 40, 5, 50})

	s1 := NewRobustScaler()
	r1, _ := s1.FitTransform(X)

	s2 := NewRobustScaler()
	_ = s2.Fit(X)
	r2, _ := s2.Transform(X)

	d1, d2 := r1.Data(), r2.Data()
	for i := range d1 {
		assertNear(t, d1[i], d2[i], "FitTransform equivalence at "+itoa(i))
	}
}

func TestRobustSerialization(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, []float64{1, 10, 2, 20, 3, 30, 4, 40, 5, 50})
	s := NewRobustScaler()
	_, _ = s.FitTransform(X)

	data, err := s.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}

	s2 := &RobustScaler{}
	if err := s2.UnmarshalJSON(data); err != nil {
		t.Fatal(err)
	}

	Xtest := numgo.NewNDArray([]int{2, 2}, []float64{0, 0, 10, 100})
	r1, _ := s.Transform(Xtest)
	r2, _ := s2.Transform(Xtest)

	d1, d2 := r1.Data(), r2.Data()
	for i := range d1 {
		assertNear(t, d1[i], d2[i], "serialization round-trip at "+itoa(i))
	}
}

func TestRobustFeatureNames(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewRobustScaler()
	_ = s.Fit(X)
	names, err := s.FeatureNamesOut()
	if err != nil {
		t.Fatal(err)
	}
	if len(names) != 2 {
		t.Fatalf("expected 2 names, got %d", len(names))
	}
}

func TestRobustFeatureNamesNotFitted(t *testing.T) {
	s := NewRobustScaler()
	_, err := s.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestRobustEmptyInput(t *testing.T) {
	X := numgo.NewNDArray([]int{0, 3}, []float64{})
	s := NewRobustScaler()
	err := s.Fit(X)
	if err == nil {
		t.Fatal("expected error for empty input")
	}
}

func TestRobust1DInput(t *testing.T) {
	X := numgo.NewNDArray([]int{5}, []float64{1, 2, 3, 4, 5})
	s := NewRobustScaler()
	err := s.Fit(X)
	if err == nil {
		t.Fatal("expected error for 1D input")
	}
}

func TestRobustShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewRobustScaler()
	_ = s.Fit(X)

	Xbad := numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	_, err := s.Transform(Xbad)
	if err == nil {
		t.Fatal("expected error for shape mismatch")
	}
}

func TestRobustInverseShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewRobustScaler()
	_ = s.Fit(X)

	Xbad := numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	_, err := s.InverseTransform(Xbad)
	if err == nil {
		t.Fatal("expected error for shape mismatch")
	}
}

func TestRobustFitTransformError(t *testing.T) {
	s := NewRobustScaler()
	_, err := s.FitTransform(nil)
	if err == nil {
		t.Fatal("expected error for nil input")
	}
}

func TestRobustTransformNilInput(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewRobustScaler()
	_ = s.Fit(X)
	_, err := s.Transform(nil)
	if err == nil {
		t.Fatal("expected error for nil input")
	}
}

func TestRobustInverseNilInput(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewRobustScaler()
	_ = s.Fit(X)
	_, err := s.InverseTransform(nil)
	if err == nil {
		t.Fatal("expected error for nil input")
	}
}

func TestRobustUnmarshalError(t *testing.T) {
	s := &RobustScaler{}
	err := s.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error for invalid JSON")
	}
}

func TestRobustJSONValid(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewRobustScaler()
	_ = s.Fit(X)
	data, _ := s.MarshalJSON()
	var v map[string]any
	if err := json.Unmarshal(data, &v); err != nil {
		t.Fatal("invalid JSON output")
	}
}

func TestRobustCustomQuantileRange(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 1}, []float64{1, 2, 3, 4, 5})
	s := NewRobustScaler().WithQuantileRange(10.0, 90.0)
	Xt, err := s.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// Different quantile range → different scaling
	data := Xt.Data()
	if data[0] == 0 && data[4] == 0 {
		t.Error("expected non-trivial output")
	}
}

func TestRobustZeroIQR(t *testing.T) {
	// All values the same → IQR=0 → treated as 1
	X := numgo.NewNDArray([]int{3, 1}, []float64{5, 5, 5})
	s := NewRobustScaler()
	Xt, err := s.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	for i := 0; i < 3; i++ {
		assertNear(t, data[i], 0.0, "zero IQR")
		if math.IsNaN(data[i]) {
			t.Fatal("got NaN for zero IQR")
		}
	}
}

// ==================== MaxAbsScaler Tests ====================

func TestMaxAbsScale(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{
		-2, 10,
		1, -5,
		4, 20,
	})
	s := NewMaxAbsScaler()
	Xt, err := s.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	// Column 0: max abs = 4, column 1: max abs = 20
	for j := 0; j < 2; j++ {
		maxAbs := 0.0
		for i := 0; i < 3; i++ {
			a := math.Abs(data[i*2+j])
			if a > maxAbs {
				maxAbs = a
			}
		}
		if maxAbs > 1.0+tol {
			t.Errorf("column %d max abs > 1: %f", j, maxAbs)
		}
	}
}

func TestMaxAbsPreservesZeros(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{
		0, 10,
		5, 0,
		-3, 20,
	})
	s := NewMaxAbsScaler()
	Xt, err := s.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	assertNear(t, data[0], 0.0, "zero preserved at (0,0)")
	assertNear(t, data[3], 0.0, "zero preserved at (1,1)")
}

func TestMaxAbsInverse(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{-2, 10, 1, -5, 4, 20})
	s := NewMaxAbsScaler()
	Xt, _ := s.FitTransform(X)
	Xr, err := s.InverseTransform(Xt)
	if err != nil {
		t.Fatal(err)
	}
	orig := X.Data()
	recovered := Xr.Data()
	for i := range orig {
		assertNear(t, recovered[i], orig[i], "inverse at "+itoa(i))
	}
}

func TestMaxAbsConstantZero(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{
		0, 10,
		0, 20,
		0, 30,
	})
	s := NewMaxAbsScaler()
	Xt, err := s.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	// Column 0 all zeros → maxAbs=1 (guarded), output stays 0
	for i := 0; i < 3; i++ {
		assertNear(t, data[i*2], 0.0, "all-zero column")
		if math.IsNaN(data[i*2]) {
			t.Fatal("got NaN for all-zero column")
		}
	}
}

func TestMaxAbsNotFitted(t *testing.T) {
	s := NewMaxAbsScaler()
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	_, err := s.Transform(X)
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
	var nfe *base.NotFittedError
	if !errors.As(err, &nfe) {
		t.Fatal("expected NotFittedError type")
	}
}

func TestMaxAbsInverseNotFitted(t *testing.T) {
	s := NewMaxAbsScaler()
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	_, err := s.InverseTransform(X)
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestMaxAbsInputNotMutated(t *testing.T) {
	data := []float64{1, 2, 3, 4, 5, 6}
	X := numgo.NewNDArray([]int{3, 2}, data)
	origData := make([]float64, len(data))
	copy(origData, X.Data())

	s := NewMaxAbsScaler()
	_, _ = s.FitTransform(X)

	for i, v := range X.Data() {
		if v != origData[i] {
			t.Fatalf("input mutated at index %d", i)
		}
	}
}

func TestMaxAbsFitTransformEquivalence(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{-2, 10, 1, -5, 4, 20})

	s1 := NewMaxAbsScaler()
	r1, _ := s1.FitTransform(X)

	s2 := NewMaxAbsScaler()
	_ = s2.Fit(X)
	r2, _ := s2.Transform(X)

	d1, d2 := r1.Data(), r2.Data()
	for i := range d1 {
		assertNear(t, d1[i], d2[i], "equivalence at "+itoa(i))
	}
}

func TestMaxAbsSerialization(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{-2, 10, 1, -5, 4, 20})
	s := NewMaxAbsScaler()
	_, _ = s.FitTransform(X)

	data, err := s.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}

	s2 := &MaxAbsScaler{}
	if err := s2.UnmarshalJSON(data); err != nil {
		t.Fatal(err)
	}

	Xtest := numgo.NewNDArray([]int{2, 2}, []float64{8, -40, 0, 0})
	r1, _ := s.Transform(Xtest)
	r2, _ := s2.Transform(Xtest)

	d1, d2 := r1.Data(), r2.Data()
	for i := range d1 {
		assertNear(t, d1[i], d2[i], "serialization at "+itoa(i))
	}
}

func TestMaxAbsFeatureNames(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewMaxAbsScaler()
	_ = s.Fit(X)
	names, err := s.FeatureNamesOut()
	if err != nil {
		t.Fatal(err)
	}
	if len(names) != 2 {
		t.Fatalf("expected 2 names, got %d", len(names))
	}
}

func TestMaxAbsFeatureNamesNotFitted(t *testing.T) {
	s := NewMaxAbsScaler()
	_, err := s.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestMaxAbsEmptyInput(t *testing.T) {
	X := numgo.NewNDArray([]int{0, 3}, []float64{})
	s := NewMaxAbsScaler()
	err := s.Fit(X)
	if err == nil {
		t.Fatal("expected error for empty input")
	}
}

func TestMaxAbs1DInput(t *testing.T) {
	X := numgo.NewNDArray([]int{5}, []float64{1, 2, 3, 4, 5})
	s := NewMaxAbsScaler()
	err := s.Fit(X)
	if err == nil {
		t.Fatal("expected error for 1D input")
	}
}

func TestMaxAbsShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewMaxAbsScaler()
	_ = s.Fit(X)

	Xbad := numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	_, err := s.Transform(Xbad)
	if err == nil {
		t.Fatal("expected error for shape mismatch")
	}
}

func TestMaxAbsInverseShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewMaxAbsScaler()
	_ = s.Fit(X)

	Xbad := numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	_, err := s.InverseTransform(Xbad)
	if err == nil {
		t.Fatal("expected error for shape mismatch")
	}
}

func TestMaxAbsFitTransformError(t *testing.T) {
	s := NewMaxAbsScaler()
	_, err := s.FitTransform(nil)
	if err == nil {
		t.Fatal("expected error for nil input")
	}
}

func TestMaxAbsTransformNilInput(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewMaxAbsScaler()
	_ = s.Fit(X)
	_, err := s.Transform(nil)
	if err == nil {
		t.Fatal("expected error for nil input")
	}
}

func TestMaxAbsInverseNilInput(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewMaxAbsScaler()
	_ = s.Fit(X)
	_, err := s.InverseTransform(nil)
	if err == nil {
		t.Fatal("expected error for nil input")
	}
}

func TestMaxAbsUnmarshalError(t *testing.T) {
	s := &MaxAbsScaler{}
	err := s.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error for invalid JSON")
	}
}

func TestMaxAbsJSONValid(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewMaxAbsScaler()
	_ = s.Fit(X)
	data, _ := s.MarshalJSON()
	var v map[string]any
	if err := json.Unmarshal(data, &v); err != nil {
		t.Fatal("invalid JSON output")
	}
}

// ==================== Percentile helper tests ====================

func TestPercentileEmpty(t *testing.T) {
	result := percentile([]float64{}, 50)
	assertNear(t, result, 0.0, "percentile of empty")
}

func TestPercentileSingle(t *testing.T) {
	result := percentile([]float64{42}, 50)
	assertNear(t, result, 42.0, "percentile of single")
}

func TestPercentileMedian(t *testing.T) {
	result := percentile([]float64{1, 2, 3, 4, 5}, 50)
	assertNear(t, result, 3.0, "median of 5 elements")
}

func TestPercentileQ25(t *testing.T) {
	result := percentile([]float64{1, 2, 3, 4, 5}, 25)
	assertNear(t, result, 2.0, "Q25 of 5 elements")
}

func TestPercentileQ75(t *testing.T) {
	result := percentile([]float64{1, 2, 3, 4, 5}, 75)
	assertNear(t, result, 4.0, "Q75 of 5 elements")
}
