package transform

import (
	"encoding/json"
	"errors"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

const tol = 1e-10

func assertNear(t *testing.T, got, want float64, msg string) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Errorf("%s: got %f, want %f", msg, got, want)
	}
}

// --- Compile-time interface assertions ---

var _ base.FitTransformer = (*StandardScaler)(nil)
var _ base.InverseTransformer = (*StandardScaler)(nil)
var _ base.FeatureNameProvider = (*StandardScaler)(nil)
var _ base.Serializable = (*StandardScaler)(nil)

var _ base.FitTransformer = (*MinMaxScaler)(nil)
var _ base.InverseTransformer = (*MinMaxScaler)(nil)
var _ base.FeatureNameProvider = (*MinMaxScaler)(nil)
var _ base.Serializable = (*MinMaxScaler)(nil)

// ==================== StandardScaler Tests ====================

func TestStdScalerMeanZero(t *testing.T) {
	// 4 samples, 3 features
	X := numgo.NewNDArray([]int{4, 3}, []float64{
		1, 10, 100,
		2, 20, 200,
		3, 30, 300,
		4, 40, 400,
	})
	s := NewStandardScaler()
	Xt, err := s.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	nF := 3
	for j := 0; j < nF; j++ {
		mean := 0.0
		for i := 0; i < 4; i++ {
			mean += data[i*nF+j]
		}
		mean /= 4
		assertNear(t, mean, 0.0, "column "+itoa(j)+" mean")
	}
}

func TestStdScalerStdOne(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 2}, []float64{
		1, 10,
		2, 20,
		3, 30,
		4, 40,
	})
	s := NewStandardScaler()
	Xt, err := s.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	for j := 0; j < 2; j++ {
		variance := 0.0
		for i := 0; i < 4; i++ {
			variance += data[i*2+j] * data[i*2+j]
		}
		variance /= 4
		std := math.Sqrt(variance)
		assertNear(t, std, 1.0, "column "+itoa(j)+" std")
	}
}

func TestStdScalerNoMean(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{10, 20, 30})
	s := NewStandardScaler().WithMean(false)
	Xt, err := s.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// Without mean subtraction, values should not be centered
	data := Xt.Data()
	mean := (data[0] + data[1] + data[2]) / 3
	if math.Abs(mean) < 1.0 {
		t.Errorf("expected non-zero mean when WithMean(false), got %f", mean)
	}
}

func TestStdScalerNoStd(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{10, 20, 30})
	s := NewStandardScaler().WithStd(false)
	Xt, err := s.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// Without std scaling, values are just mean-subtracted
	data := Xt.Data()
	assertNear(t, data[0], -10.0, "first value") // 10 - 20 = -10
	assertNear(t, data[1], 0.0, "second value")  // 20 - 20 = 0
	assertNear(t, data[2], 10.0, "third value")  // 30 - 20 = 10
}

func TestStdScalerZeroVariance(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{
		5, 1,
		5, 2,
		5, 3,
	})
	s := NewStandardScaler()
	Xt, err := s.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	// Column 0 is constant → output should be 0 (not NaN)
	for i := 0; i < 3; i++ {
		assertNear(t, data[i*2], 0.0, "constant column")
		if math.IsNaN(data[i*2]) {
			t.Fatal("got NaN for zero-variance column")
		}
	}
}

func TestStdScalerInverse(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 3}, []float64{
		1, 10, 100,
		2, 20, 200,
		3, 30, 300,
		4, 40, 400,
	})
	s := NewStandardScaler()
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

func TestStdScalerNotFitted(t *testing.T) {
	s := NewStandardScaler()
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

func TestStdScalerInverseNotFitted(t *testing.T) {
	s := NewStandardScaler()
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	_, err := s.InverseTransform(X)
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestStdScalerInputNotMutated(t *testing.T) {
	data := []float64{1, 2, 3, 4, 5, 6}
	X := numgo.NewNDArray([]int{3, 2}, data)
	origData := make([]float64, len(data))
	copy(origData, X.Data())

	s := NewStandardScaler()
	_, _ = s.FitTransform(X)

	for i, v := range X.Data() {
		if v != origData[i] {
			t.Fatalf("input mutated at index %d: %f vs %f", i, v, origData[i])
		}
	}
}

func TestStdScalerFitTransformEquivalence(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 2}, []float64{1, 10, 2, 20, 3, 30, 4, 40})

	s1 := NewStandardScaler()
	r1, _ := s1.FitTransform(X)

	s2 := NewStandardScaler()
	_ = s2.Fit(X)
	r2, _ := s2.Transform(X)

	d1, d2 := r1.Data(), r2.Data()
	for i := range d1 {
		assertNear(t, d1[i], d2[i], "FitTransform equivalence at "+itoa(i))
	}
}

func TestStdScalerSerialization(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 2}, []float64{1, 10, 2, 20, 3, 30, 4, 40})
	s := NewStandardScaler()
	_, _ = s.FitTransform(X)

	data, err := s.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}

	s2 := &StandardScaler{}
	if err := s2.UnmarshalJSON(data); err != nil {
		t.Fatal(err)
	}

	Xtest := numgo.NewNDArray([]int{2, 2}, []float64{5, 50, 0, 0})
	r1, _ := s.Transform(Xtest)
	r2, _ := s2.Transform(Xtest)

	d1, d2 := r1.Data(), r2.Data()
	for i := range d1 {
		assertNear(t, d1[i], d2[i], "serialization round-trip at "+itoa(i))
	}
}

func TestStdScalerFeatureNames(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewStandardScaler()
	_ = s.Fit(X)
	names, err := s.FeatureNamesOut()
	if err != nil {
		t.Fatal(err)
	}
	if len(names) != 2 {
		t.Fatalf("expected 2 names, got %d", len(names))
	}
}

func TestStdScalerFeatureNamesNotFitted(t *testing.T) {
	s := NewStandardScaler()
	_, err := s.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestStdScalerEmptyInput(t *testing.T) {
	X := numgo.NewNDArray([]int{0, 3}, []float64{})
	s := NewStandardScaler()
	err := s.Fit(X)
	if err == nil {
		t.Fatal("expected error for empty input")
	}
}

func TestStdScalerShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewStandardScaler()
	_ = s.Fit(X)

	Xbad := numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	_, err := s.Transform(Xbad)
	if err == nil {
		t.Fatal("expected error for shape mismatch")
	}
}

func TestStdScaler1DInput(t *testing.T) {
	X := numgo.NewNDArray([]int{5}, []float64{1, 2, 3, 4, 5})
	s := NewStandardScaler()
	err := s.Fit(X)
	if err == nil {
		t.Fatal("expected error for 1D input")
	}
}

func TestStdScalerNaN(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, math.NaN(), 3})
	s := NewStandardScaler()
	_, err := s.FitTransform(X)
	// NaN propagation: transform should produce NaN where input was NaN
	if err != nil {
		t.Fatal(err)
	}
}

func TestStdScalerSingleRow(t *testing.T) {
	X := numgo.NewNDArray([]int{1, 2}, []float64{5, 10})
	s := NewStandardScaler()
	Xt, err := s.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// Single row: mean=value, std=0 (treated as 1), so output = 0
	data := Xt.Data()
	assertNear(t, data[0], 0.0, "single row col 0")
	assertNear(t, data[1], 0.0, "single row col 1")
}

// ==================== MinMaxScaler Tests ====================

func TestMinMaxDefault(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 2}, []float64{
		1, 10,
		2, 20,
		3, 30,
		4, 40,
	})
	s := NewMinMaxScaler()
	Xt, err := s.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	for j := 0; j < 2; j++ {
		minVal, maxVal := data[j], data[j]
		for i := 1; i < 4; i++ {
			v := data[i*2+j]
			if v < minVal {
				minVal = v
			}
			if v > maxVal {
				maxVal = v
			}
		}
		assertNear(t, minVal, 0.0, "column "+itoa(j)+" min")
		assertNear(t, maxVal, 1.0, "column "+itoa(j)+" max")
	}
}

func TestMinMaxCustomRange(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{10, 20, 30})
	s := NewMinMaxScaler().WithFeatureRange(-1, 1)
	Xt, err := s.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	assertNear(t, data[0], -1.0, "min value")
	assertNear(t, data[2], 1.0, "max value")
	assertNear(t, data[1], 0.0, "mid value")
}

func TestMinMaxConstant(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{
		5, 1,
		5, 2,
		5, 3,
	})
	s := NewMinMaxScaler()
	Xt, err := s.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	// Column 0 is constant → output should be range_min (0)
	for i := 0; i < 3; i++ {
		assertNear(t, data[i*2], 0.0, "constant column")
		if math.IsNaN(data[i*2]) {
			t.Fatal("got NaN for constant column")
		}
	}
}

func TestMinMaxInverse(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 2}, []float64{
		1, 10,
		2, 20,
		3, 30,
		4, 40,
	})
	s := NewMinMaxScaler()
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

func TestMinMaxNotFitted(t *testing.T) {
	s := NewMinMaxScaler()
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

func TestMinMaxInverseNotFitted(t *testing.T) {
	s := NewMinMaxScaler()
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	_, err := s.InverseTransform(X)
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestMinMaxInputNotMutated(t *testing.T) {
	data := []float64{1, 2, 3, 4, 5, 6}
	X := numgo.NewNDArray([]int{3, 2}, data)
	origData := make([]float64, len(data))
	copy(origData, X.Data())

	s := NewMinMaxScaler()
	_, _ = s.FitTransform(X)

	for i, v := range X.Data() {
		if v != origData[i] {
			t.Fatalf("input mutated at index %d", i)
		}
	}
}

func TestMinMaxFitTransformEquivalence(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 2}, []float64{1, 10, 2, 20, 3, 30, 4, 40})

	s1 := NewMinMaxScaler()
	r1, _ := s1.FitTransform(X)

	s2 := NewMinMaxScaler()
	_ = s2.Fit(X)
	r2, _ := s2.Transform(X)

	d1, d2 := r1.Data(), r2.Data()
	for i := range d1 {
		assertNear(t, d1[i], d2[i], "FitTransform equivalence at "+itoa(i))
	}
}

func TestMinMaxSerialization(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 2}, []float64{1, 10, 2, 20, 3, 30, 4, 40})
	s := NewMinMaxScaler()
	_, _ = s.FitTransform(X)

	data, err := s.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}

	s2 := &MinMaxScaler{}
	if err := s2.UnmarshalJSON(data); err != nil {
		t.Fatal(err)
	}

	Xtest := numgo.NewNDArray([]int{2, 2}, []float64{5, 50, 0, 0})
	r1, _ := s.Transform(Xtest)
	r2, _ := s2.Transform(Xtest)

	d1, d2 := r1.Data(), r2.Data()
	for i := range d1 {
		assertNear(t, d1[i], d2[i], "serialization round-trip at "+itoa(i))
	}
}

func TestMinMaxFeatureNames(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewMinMaxScaler()
	_ = s.Fit(X)
	names, err := s.FeatureNamesOut()
	if err != nil {
		t.Fatal(err)
	}
	if len(names) != 2 {
		t.Fatalf("expected 2 names, got %d", len(names))
	}
}

func TestMinMaxFeatureNamesNotFitted(t *testing.T) {
	s := NewMinMaxScaler()
	_, err := s.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestMinMaxEmptyInput(t *testing.T) {
	X := numgo.NewNDArray([]int{0, 3}, []float64{})
	s := NewMinMaxScaler()
	err := s.Fit(X)
	if err == nil {
		t.Fatal("expected error for empty input")
	}
}

func TestMinMaxShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewMinMaxScaler()
	_ = s.Fit(X)

	Xbad := numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	_, err := s.Transform(Xbad)
	if err == nil {
		t.Fatal("expected error for shape mismatch")
	}
}

func TestMinMax1DInput(t *testing.T) {
	X := numgo.NewNDArray([]int{5}, []float64{1, 2, 3, 4, 5})
	s := NewMinMaxScaler()
	err := s.Fit(X)
	if err == nil {
		t.Fatal("expected error for 1D input")
	}
}

func TestMinMaxMinNotInFirstRow(t *testing.T) {
	// Data where the minimum appears in a later row, not the first
	X := numgo.NewNDArray([]int{3, 1}, []float64{10, 5, 20})
	s := NewMinMaxScaler()
	Xt, err := s.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	// min=5 (row 1), max=20 (row 2). Row 0 (10): (10-5)/(20-5) = 5/15 = 0.333...
	assertNear(t, data[0], 1.0/3.0, "row 0 should be 1/3")
	assertNear(t, data[1], 0.0, "row 1 (min) should be 0")
	assertNear(t, data[2], 1.0, "row 2 (max) should be 1")
}

func TestMinMaxSingleRow(t *testing.T) {
	X := numgo.NewNDArray([]int{1, 2}, []float64{5, 10})
	s := NewMinMaxScaler()
	Xt, err := s.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// Single row: min=max → output should be range_min (0)
	data := Xt.Data()
	assertNear(t, data[0], 0.0, "single row col 0")
	assertNear(t, data[1], 0.0, "single row col 1")
}

func TestMinMaxInverseShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewMinMaxScaler()
	_ = s.Fit(X)

	Xbad := numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	_, err := s.InverseTransform(Xbad)
	if err == nil {
		t.Fatal("expected error for shape mismatch")
	}
}

func TestStdScalerInverseShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewStandardScaler()
	_ = s.Fit(X)

	Xbad := numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	_, err := s.InverseTransform(Xbad)
	if err == nil {
		t.Fatal("expected error for shape mismatch")
	}
}

// --- Edge case coverage ---

func TestStdScalerFitTransformError(t *testing.T) {
	s := NewStandardScaler()
	_, err := s.FitTransform(nil)
	if err == nil {
		t.Fatal("expected error for nil input")
	}
}

func TestMinMaxFitTransformError(t *testing.T) {
	s := NewMinMaxScaler()
	_, err := s.FitTransform(nil)
	if err == nil {
		t.Fatal("expected error for nil input")
	}
}

func TestStdScalerUnmarshalError(t *testing.T) {
	s := &StandardScaler{}
	err := s.UnmarshalJSON([]byte("invalid json"))
	if err == nil {
		t.Fatal("expected error for invalid JSON")
	}
}

func TestMinMaxUnmarshalError(t *testing.T) {
	s := &MinMaxScaler{}
	err := s.UnmarshalJSON([]byte("invalid json"))
	if err == nil {
		t.Fatal("expected error for invalid JSON")
	}
}

func TestMinMaxInverseZeroRangeSpan(t *testing.T) {
	// Create a scaler with rangeMin == rangeMax (zero range span)
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	s := NewMinMaxScaler().WithFeatureRange(5, 5) // zero range span
	_ = s.Fit(X)
	Xscaled := numgo.NewNDArray([]int{2, 1}, []float64{5, 5})
	Xr, err := s.InverseTransform(Xscaled)
	if err != nil {
		t.Fatal(err)
	}
	// With zero range span, inverse should return dataMin
	data := Xr.Data()
	assertNear(t, data[0], 1.0, "inverse zero range span")
}

func TestItoaNegative(t *testing.T) {
	result := itoa(-42)
	if result != "-42" {
		t.Errorf("expected -42, got %s", result)
	}
}

func TestItoaZero(t *testing.T) {
	result := itoa(0)
	if result != "0" {
		t.Errorf("expected 0, got %s", result)
	}
}

func TestMinMaxTransformNilInput(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewMinMaxScaler()
	_ = s.Fit(X)
	_, err := s.Transform(nil)
	if err == nil {
		t.Fatal("expected error for nil input")
	}
}

func TestStdScalerTransformNilInput(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewStandardScaler()
	_ = s.Fit(X)
	_, err := s.Transform(nil)
	if err == nil {
		t.Fatal("expected error for nil input")
	}
}

func TestMinMaxInverseNilInput(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewMinMaxScaler()
	_ = s.Fit(X)
	_, err := s.InverseTransform(nil)
	if err == nil {
		t.Fatal("expected error for nil input")
	}
}

func TestStdScalerInverseNilInput(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewStandardScaler()
	_ = s.Fit(X)
	_, err := s.InverseTransform(nil)
	if err == nil {
		t.Fatal("expected error for nil input")
	}
}

// --- JSON round-trip correctness ---

func TestStdScalerJSONValid(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewStandardScaler()
	_ = s.Fit(X)
	data, _ := s.MarshalJSON()
	var v map[string]any
	if err := json.Unmarshal(data, &v); err != nil {
		t.Fatal("MarshalJSON produced invalid JSON")
	}
	if v["fitted"] != true {
		t.Fatal("expected fitted=true in JSON")
	}
}

func TestMinMaxScalerJSONValid(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewMinMaxScaler()
	_ = s.Fit(X)
	data, _ := s.MarshalJSON()
	var v map[string]any
	if err := json.Unmarshal(data, &v); err != nil {
		t.Fatal("MarshalJSON produced invalid JSON")
	}
	if v["fitted"] != true {
		t.Fatal("expected fitted=true in JSON")
	}
}
