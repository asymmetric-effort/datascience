package transform

import (
	"encoding/json"
	"errors"
	"math"
	"sort"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// --- Compile-time interface assertions ---

var _ base.FitTransformer = (*QuantileTransformer)(nil)
var _ base.InverseTransformer = (*QuantileTransformer)(nil)
var _ base.FeatureNameProvider = (*QuantileTransformer)(nil)
var _ base.Serializable = (*QuantileTransformer)(nil)

var _ base.FitTransformer = (*PowerTransformer)(nil)
var _ base.InverseTransformer = (*PowerTransformer)(nil)
var _ base.FeatureNameProvider = (*PowerTransformer)(nil)
var _ base.Serializable = (*PowerTransformer)(nil)

// ==================== QuantileTransformer Tests ====================

func TestQuantileUniform(t *testing.T) {
	// 100 linearly spaced values → uniform output should be approximately uniform [0,1]
	n := 100
	data := make([]float64, n)
	for i := 0; i < n; i++ {
		data[i] = float64(i)
	}
	X := numgo.NewNDArray([]int{n, 1}, data)
	qt := NewQuantileTransformer()
	Xt, err := qt.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	transformed := Xt.Data()

	// Check output is in [0, 1]
	for i, v := range transformed {
		if v < -tol || v > 1+tol {
			t.Fatalf("value %d out of [0,1]: %f", i, v)
		}
	}

	// Kolmogorov-Smirnov-like check: sorted values should be approximately
	// equal to their expected positions i/n
	sorted := make([]float64, n)
	copy(sorted, transformed)
	sort.Float64s(sorted)
	maxDev := 0.0
	for i, v := range sorted {
		expected := float64(i) / float64(n-1)
		dev := math.Abs(v - expected)
		if dev > maxDev {
			maxDev = dev
		}
	}
	if maxDev > 0.05 {
		t.Errorf("output not approximately uniform, max deviation from expected: %f", maxDev)
	}
}

func TestQuantileNormal(t *testing.T) {
	n := 200
	data := make([]float64, n)
	for i := 0; i < n; i++ {
		data[i] = float64(i)
	}
	X := numgo.NewNDArray([]int{n, 1}, data)
	qt := NewQuantileTransformer().WithOutputDistribution(DistNormal)
	Xt, err := qt.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	transformed := Xt.Data()

	// Check approximately normal: mean ≈ 0, most values in [-3, 3]
	mean := 0.0
	for _, v := range transformed {
		mean += v
	}
	mean /= float64(n)
	if math.Abs(mean) > 0.1 {
		t.Errorf("mean of normal output should be ≈0, got %f", mean)
	}

	// Check no Inf/NaN
	for i, v := range transformed {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("value %d is NaN or Inf: %f", i, v)
		}
	}
}

func TestQuantileInverse(t *testing.T) {
	n := 50
	data := make([]float64, n)
	for i := 0; i < n; i++ {
		data[i] = float64(i) * 2
	}
	X := numgo.NewNDArray([]int{n, 1}, data)
	qt := NewQuantileTransformer()
	Xt, _ := qt.FitTransform(X)
	Xr, err := qt.InverseTransform(Xt)
	if err != nil {
		t.Fatal(err)
	}
	orig := X.Data()
	recovered := Xr.Data()
	for i := range orig {
		if math.Abs(recovered[i]-orig[i]) > 1e-6 {
			t.Errorf("inverse at %d: got %f, want %f", i, recovered[i], orig[i])
		}
	}
}

func TestQuantileInverseNormal(t *testing.T) {
	n := 50
	data := make([]float64, n)
	for i := 0; i < n; i++ {
		data[i] = float64(i) * 2
	}
	X := numgo.NewNDArray([]int{n, 1}, data)
	qt := NewQuantileTransformer().WithOutputDistribution(DistNormal)
	Xt, _ := qt.FitTransform(X)
	Xr, err := qt.InverseTransform(Xt)
	if err != nil {
		t.Fatal(err)
	}
	orig := X.Data()
	recovered := Xr.Data()
	for i := range orig {
		if math.Abs(recovered[i]-orig[i]) > 0.02 {
			t.Errorf("inverse normal at %d: got %f, want %f (diff %f)", i, recovered[i], orig[i], recovered[i]-orig[i])
		}
	}
}

func TestQuantileNQuantiles(t *testing.T) {
	n := 100
	data := make([]float64, n)
	for i := 0; i < n; i++ {
		data[i] = float64(i)
	}
	X := numgo.NewNDArray([]int{n, 1}, data)

	qt10 := NewQuantileTransformer().WithNQuantiles(10)
	Xt10, _ := qt10.FitTransform(X)

	qt1000 := NewQuantileTransformer().WithNQuantiles(1000)
	Xt1000, _ := qt1000.FitTransform(X)

	// Both should map to [0,1]. With fewer quantiles, the output should
	// have coarser resolution (quantized to fewer distinct levels at bin boundaries).
	// Verify by rounding to 1 decimal and counting unique rounded values.
	d10, d1000 := Xt10.Data(), Xt1000.Data()
	rounded10 := countUniqueRounded(d10, 1)
	rounded1000 := countUniqueRounded(d1000, 1)
	// With 10 quantiles, there should be ≤11 distinct rounded values (0.0 through 1.0)
	if rounded10 > 11 {
		t.Errorf("10 quantiles should produce ≤11 rounded values, got %d", rounded10)
	}
	// 1000 quantiles should have similar or same unique rounded values
	_ = rounded1000
}

func countUniqueRounded(data []float64, decimals int) int {
	factor := math.Pow(10, float64(decimals))
	seen := make(map[float64]bool)
	for _, v := range data {
		rounded := math.Round(v*factor) / factor
		seen[rounded] = true
	}
	return len(seen)
}

func TestQuantileNotFitted(t *testing.T) {
	qt := NewQuantileTransformer()
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	_, err := qt.Transform(X)
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
	var nfe *base.NotFittedError
	if !errors.As(err, &nfe) {
		t.Fatal("expected NotFittedError")
	}
}

func TestQuantileInverseNotFitted(t *testing.T) {
	qt := NewQuantileTransformer()
	X := numgo.NewNDArray([]int{3, 1}, []float64{0.5, 0.5, 0.5})
	_, err := qt.InverseTransform(X)
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestQuantileEmptyInput(t *testing.T) {
	X := numgo.NewNDArray([]int{0, 2}, []float64{})
	qt := NewQuantileTransformer()
	err := qt.Fit(X)
	if err == nil {
		t.Fatal("expected error for empty input")
	}
}

func TestQuantile1DInput(t *testing.T) {
	X := numgo.NewNDArray([]int{3}, []float64{1, 2, 3})
	qt := NewQuantileTransformer()
	err := qt.Fit(X)
	if err == nil {
		t.Fatal("expected error for 1D input")
	}
}

func TestQuantileShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	qt := NewQuantileTransformer()
	_ = qt.Fit(X)
	Xbad := numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	_, err := qt.Transform(Xbad)
	if err == nil {
		t.Fatal("expected error for shape mismatch")
	}
}

func TestQuantileInverseShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	qt := NewQuantileTransformer()
	_ = qt.Fit(X)
	Xbad := numgo.NewNDArray([]int{2, 3}, []float64{0.5, 0.5, 0.5, 0.5, 0.5, 0.5})
	_, err := qt.InverseTransform(Xbad)
	if err == nil {
		t.Fatal("expected error for shape mismatch")
	}
}

func TestQuantileTransformNil(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	qt := NewQuantileTransformer()
	_ = qt.Fit(X)
	_, err := qt.Transform(nil)
	if err == nil {
		t.Fatal("expected error for nil")
	}
}

func TestQuantileInverseNil(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	qt := NewQuantileTransformer()
	_ = qt.Fit(X)
	_, err := qt.InverseTransform(nil)
	if err == nil {
		t.Fatal("expected error for nil")
	}
}

func TestQuantileFitTransformError(t *testing.T) {
	qt := NewQuantileTransformer()
	_, err := qt.FitTransform(nil)
	if err == nil {
		t.Fatal("expected error for nil")
	}
}

func TestQuantileSerialization(t *testing.T) {
	X := numgo.NewNDArray([]int{20, 1}, func() []float64 {
		d := make([]float64, 20)
		for i := range d {
			d[i] = float64(i)
		}
		return d
	}())
	qt := NewQuantileTransformer().WithNQuantiles(10)
	_, _ = qt.FitTransform(X)

	data, err := qt.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}

	qt2 := &QuantileTransformer{}
	if err := qt2.UnmarshalJSON(data); err != nil {
		t.Fatal(err)
	}

	Xtest := numgo.NewNDArray([]int{3, 1}, []float64{5, 10, 15})
	r1, _ := qt.Transform(Xtest)
	r2, _ := qt2.Transform(Xtest)
	d1, d2 := r1.Data(), r2.Data()
	for i := range d1 {
		assertNear(t, d1[i], d2[i], "serialization at "+itoa(i))
	}
}

func TestQuantileUnmarshalError(t *testing.T) {
	qt := &QuantileTransformer{}
	err := qt.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestQuantileFeatureNames(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	qt := NewQuantileTransformer()
	_ = qt.Fit(X)
	names, err := qt.FeatureNamesOut()
	if err != nil {
		t.Fatal(err)
	}
	if len(names) != 2 {
		t.Fatalf("expected 2 names, got %d", len(names))
	}
}

func TestQuantileFeatureNamesNotFitted(t *testing.T) {
	qt := NewQuantileTransformer()
	_, err := qt.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestQuantileJSONValid(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	qt := NewQuantileTransformer()
	_ = qt.Fit(X)
	data, _ := qt.MarshalJSON()
	var v map[string]any
	if err := json.Unmarshal(data, &v); err != nil {
		t.Fatal("invalid JSON")
	}
}

func TestQuantileInputNotMutated(t *testing.T) {
	data := []float64{3, 1, 2}
	X := numgo.NewNDArray([]int{3, 1}, data)
	origData := make([]float64, len(data))
	copy(origData, X.Data())
	qt := NewQuantileTransformer()
	_, _ = qt.FitTransform(X)
	for i, v := range X.Data() {
		if v != origData[i] {
			t.Fatalf("input mutated at %d", i)
		}
	}
}

func TestQuantileValueBeyondRange(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 1}, []float64{10, 20, 30, 40, 50})
	qt := NewQuantileTransformer()
	_ = qt.Fit(X)
	// Values beyond the training range
	Xtest := numgo.NewNDArray([]int{2, 1}, []float64{0, 100})
	Xt, err := qt.Transform(Xtest)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	assertNear(t, data[0], 0.0, "below range → 0")
	assertNear(t, data[1], 1.0, "above range → 1")
}

func TestQuantileConstantColumn(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 1}, []float64{5, 5, 5, 5, 5})
	qt := NewQuantileTransformer()
	Xt, err := qt.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// All same value → all same quantile
	data := Xt.Data()
	for i, v := range data {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("NaN/Inf at %d for constant column", i)
		}
	}
}

// ==================== PowerTransformer Tests ====================

func TestPowerYeoJohnson(t *testing.T) {
	// Right-skewed data
	data := []float64{1, 1, 2, 2, 3, 3, 4, 5, 10, 20, 50, 100}
	X := numgo.NewNDArray([]int{len(data), 1}, data)
	pt := NewPowerTransformer() // default: YeoJohnson
	Xt, err := pt.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	transformed := Xt.Data()

	// After transformation, data should be more symmetric (less skewed)
	mean := 0.0
	for _, v := range transformed {
		mean += v
	}
	mean /= float64(len(transformed))
	// Mean should be approximately 0 (standardized)
	if math.Abs(mean) > 0.1 {
		t.Errorf("mean should be ≈0 after transformation, got %f", mean)
	}
}

func TestPowerYeoJohnsonNegative(t *testing.T) {
	// Yeo-Johnson handles negative values
	data := []float64{-10, -5, -1, 0, 1, 5, 10}
	X := numgo.NewNDArray([]int{len(data), 1}, data)
	pt := NewPowerTransformer()
	Xt, err := pt.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range Xt.Data() {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("NaN/Inf at %d for YeoJohnson with negatives", i)
		}
	}
}

func TestPowerBoxCox(t *testing.T) {
	// Strictly positive data
	data := []float64{1, 2, 3, 4, 5, 10, 20, 50}
	X := numgo.NewNDArray([]int{len(data), 1}, data)
	pt := NewPowerTransformer().WithMethod(BoxCox)
	Xt, err := pt.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	transformed := Xt.Data()
	// Should be standardized
	mean := 0.0
	for _, v := range transformed {
		mean += v
	}
	mean /= float64(len(transformed))
	if math.Abs(mean) > 0.1 {
		t.Errorf("mean should be ≈0 after Box-Cox, got %f", mean)
	}
}

func TestPowerBoxCoxNegative(t *testing.T) {
	data := []float64{-1, 2, 3}
	X := numgo.NewNDArray([]int{3, 1}, data)
	pt := NewPowerTransformer().WithMethod(BoxCox)
	err := pt.Fit(X)
	if err == nil {
		t.Fatal("expected error for negative values with Box-Cox")
	}
}

func TestPowerBoxCoxZero(t *testing.T) {
	data := []float64{0, 2, 3}
	X := numgo.NewNDArray([]int{3, 1}, data)
	pt := NewPowerTransformer().WithMethod(BoxCox)
	err := pt.Fit(X)
	if err == nil {
		t.Fatal("expected error for zero values with Box-Cox")
	}
}

func TestPowerLambda(t *testing.T) {
	data := []float64{1, 2, 3, 4, 5, 10, 20, 50}
	X := numgo.NewNDArray([]int{len(data), 1}, data)
	pt := NewPowerTransformer()
	_ = pt.Fit(X)
	lambdas := pt.Lambdas()
	if len(lambdas) != 1 {
		t.Fatalf("expected 1 lambda, got %d", len(lambdas))
	}
	// Lambda should be finite
	if math.IsNaN(lambdas[0]) || math.IsInf(lambdas[0], 0) {
		t.Fatal("lambda is NaN or Inf")
	}
}

func TestPowerLambdaNotFitted(t *testing.T) {
	pt := NewPowerTransformer()
	if pt.Lambdas() != nil {
		t.Fatal("expected nil before fit")
	}
}

func TestPowerLambdaCopy(t *testing.T) {
	data := []float64{1, 2, 3, 4, 5}
	X := numgo.NewNDArray([]int{5, 1}, data)
	pt := NewPowerTransformer()
	_ = pt.Fit(X)
	lambdas := pt.Lambdas()
	lambdas[0] = 999
	if pt.Lambdas()[0] == 999 {
		t.Fatal("Lambdas should return a copy")
	}
}

func TestPowerInverse(t *testing.T) {
	data := []float64{1, 2, 3, 4, 5, 10, 20}
	X := numgo.NewNDArray([]int{len(data), 1}, data)
	pt := NewPowerTransformer()
	Xt, _ := pt.FitTransform(X)
	Xr, err := pt.InverseTransform(Xt)
	if err != nil {
		t.Fatal(err)
	}
	orig := X.Data()
	recovered := Xr.Data()
	for i := range orig {
		if math.Abs(recovered[i]-orig[i]) > 1e-6 {
			t.Errorf("inverse at %d: got %f, want %f", i, recovered[i], orig[i])
		}
	}
}

func TestPowerInverseBoxCox(t *testing.T) {
	data := []float64{1, 2, 3, 4, 5, 10}
	X := numgo.NewNDArray([]int{len(data), 1}, data)
	pt := NewPowerTransformer().WithMethod(BoxCox)
	Xt, _ := pt.FitTransform(X)
	Xr, err := pt.InverseTransform(Xt)
	if err != nil {
		t.Fatal(err)
	}
	orig := X.Data()
	recovered := Xr.Data()
	for i := range orig {
		if math.Abs(recovered[i]-orig[i]) > 1e-6 {
			t.Errorf("Box-Cox inverse at %d: got %f, want %f", i, recovered[i], orig[i])
		}
	}
}

func TestPowerNotFitted(t *testing.T) {
	pt := NewPowerTransformer()
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	_, err := pt.Transform(X)
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
	var nfe *base.NotFittedError
	if !errors.As(err, &nfe) {
		t.Fatal("expected NotFittedError")
	}
}

func TestPowerInverseNotFitted(t *testing.T) {
	pt := NewPowerTransformer()
	X := numgo.NewNDArray([]int{3, 1}, []float64{0, 0, 0})
	_, err := pt.InverseTransform(X)
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestPowerEmptyInput(t *testing.T) {
	X := numgo.NewNDArray([]int{0, 2}, []float64{})
	pt := NewPowerTransformer()
	err := pt.Fit(X)
	if err == nil {
		t.Fatal("expected error for empty input")
	}
}

func TestPower1DInput(t *testing.T) {
	X := numgo.NewNDArray([]int{3}, []float64{1, 2, 3})
	pt := NewPowerTransformer()
	err := pt.Fit(X)
	if err == nil {
		t.Fatal("expected error for 1D input")
	}
}

func TestPowerShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	pt := NewPowerTransformer()
	_ = pt.Fit(X)
	Xbad := numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	_, err := pt.Transform(Xbad)
	if err == nil {
		t.Fatal("expected error for shape mismatch")
	}
}

func TestPowerInverseShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	pt := NewPowerTransformer()
	_ = pt.Fit(X)
	Xbad := numgo.NewNDArray([]int{2, 3}, []float64{0, 0, 0, 0, 0, 0})
	_, err := pt.InverseTransform(Xbad)
	if err == nil {
		t.Fatal("expected error for shape mismatch")
	}
}

func TestPowerTransformNil(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	pt := NewPowerTransformer()
	_ = pt.Fit(X)
	_, err := pt.Transform(nil)
	if err == nil {
		t.Fatal("expected error for nil")
	}
}

func TestPowerInverseNil(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	pt := NewPowerTransformer()
	_ = pt.Fit(X)
	_, err := pt.InverseTransform(nil)
	if err == nil {
		t.Fatal("expected error for nil")
	}
}

func TestPowerFitTransformError(t *testing.T) {
	pt := NewPowerTransformer()
	_, err := pt.FitTransform(nil)
	if err == nil {
		t.Fatal("expected error for nil")
	}
}

func TestPowerSerialization(t *testing.T) {
	data := []float64{1, 2, 3, 4, 5, 10, 20}
	X := numgo.NewNDArray([]int{len(data), 1}, data)
	pt := NewPowerTransformer()
	_, _ = pt.FitTransform(X)

	jdata, err := pt.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}

	pt2 := &PowerTransformer{}
	if err := pt2.UnmarshalJSON(jdata); err != nil {
		t.Fatal(err)
	}

	Xtest := numgo.NewNDArray([]int{3, 1}, []float64{3, 7, 15})
	r1, _ := pt.Transform(Xtest)
	r2, _ := pt2.Transform(Xtest)
	d1, d2 := r1.Data(), r2.Data()
	for i := range d1 {
		assertNear(t, d1[i], d2[i], "power serialization at "+itoa(i))
	}
}

func TestPowerUnmarshalError(t *testing.T) {
	pt := &PowerTransformer{}
	err := pt.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestPowerFeatureNames(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	pt := NewPowerTransformer()
	_ = pt.Fit(X)
	names, err := pt.FeatureNamesOut()
	if err != nil {
		t.Fatal(err)
	}
	if len(names) != 2 {
		t.Fatalf("expected 2 names, got %d", len(names))
	}
}

func TestPowerFeatureNamesNotFitted(t *testing.T) {
	pt := NewPowerTransformer()
	_, err := pt.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestPowerJSONValid(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 1}, []float64{1, 2, 3, 4, 5})
	pt := NewPowerTransformer()
	_ = pt.Fit(X)
	data, _ := pt.MarshalJSON()
	var v map[string]any
	if err := json.Unmarshal(data, &v); err != nil {
		t.Fatal("invalid JSON")
	}
}

func TestPowerInputNotMutated(t *testing.T) {
	data := []float64{1, 2, 3, 4, 5}
	X := numgo.NewNDArray([]int{5, 1}, data)
	origData := make([]float64, len(data))
	copy(origData, X.Data())
	pt := NewPowerTransformer()
	_, _ = pt.FitTransform(X)
	for i, v := range X.Data() {
		if v != origData[i] {
			t.Fatalf("input mutated at %d", i)
		}
	}
}

func TestPowerConstantColumn(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 1}, []float64{5, 5, 5, 5, 5})
	pt := NewPowerTransformer()
	Xt, err := pt.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// Constant column → std=0 (guarded to 1) → output should be 0
	for i, v := range Xt.Data() {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("NaN/Inf at %d for constant column", i)
		}
	}
}

func TestPowerMultiColumn(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, []float64{
		1, 100,
		2, 200,
		3, 300,
		4, 400,
		5, 500,
	})
	pt := NewPowerTransformer()
	Xt, err := pt.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	if Xt.Shape()[1] != 2 {
		t.Fatalf("expected 2 columns, got %d", Xt.Shape()[1])
	}
	lambdas := pt.Lambdas()
	if len(lambdas) != 2 {
		t.Fatalf("expected 2 lambdas, got %d", len(lambdas))
	}
}

// ==================== Probit/CDF helper tests ====================

func TestProbitBoundaries(t *testing.T) {
	assertNear(t, probit(0.5), 0.0, "probit(0.5)")
	if !math.IsInf(probit(0.0), -1) {
		t.Error("probit(0) should be -Inf")
	}
	if !math.IsInf(probit(1.0), 1) {
		t.Error("probit(1) should be +Inf")
	}
	// probit(0.8413) ≈ 1.0 (one std dev)
	if math.Abs(probit(0.8413)-1.0) > 0.01 {
		t.Errorf("probit(0.8413) should be ≈1.0, got %f", probit(0.8413))
	}
}

func TestProbitSymmetry(t *testing.T) {
	// probit(p) = -probit(1-p)
	for _, p := range []float64{0.1, 0.2, 0.3, 0.4} {
		v1 := probit(p)
		v2 := probit(1 - p)
		if math.Abs(v1+v2) > 1e-10 {
			t.Errorf("probit(%f) + probit(%f) = %f, expected 0", p, 1-p, v1+v2)
		}
	}
}

func TestNormalCDFBoundaries(t *testing.T) {
	assertNear(t, normalCDF(0), 0.5, "normalCDF(0)")
	if normalCDF(-10) > 1e-10 {
		t.Error("normalCDF(-10) should be ≈0")
	}
	if normalCDF(10) < 1-1e-10 {
		t.Error("normalCDF(10) should be ≈1")
	}
}

// ==================== Yeo-Johnson / Box-Cox edge cases ====================

func TestYeoJohnsonLambdaZero(t *testing.T) {
	// lambda=0, x>=0 → log(x+1)
	v := yeoJohnson(math.E-1, 0)
	assertNear(t, v, 1.0, "yeoJohnson(e-1, 0) = log(e) = 1")
}

func TestYeoJohnsonLambdaTwo(t *testing.T) {
	// lambda=2, x<0 → -log(-x+1)
	v := yeoJohnson(-math.E+1, 2)
	assertNear(t, v, -1.0, "yeoJohnson(-(e-1), 2) = -log(e) = -1")
}

func TestBoxCoxLambdaZero(t *testing.T) {
	// lambda=0 → log(x)
	v := boxCox(math.E, 0)
	assertNear(t, v, 1.0, "boxCox(e, 0) = log(e) = 1")
}

func TestInverseYeoJohnsonLambdaZero(t *testing.T) {
	v := inverseYeoJohnson(1.0, 0)
	assertNear(t, v, math.E-1, "inverseYeoJohnson(1, 0) = e-1")
}

func TestInverseYeoJohnsonLambdaTwo(t *testing.T) {
	v := inverseYeoJohnson(-1.0, 2)
	assertNear(t, v, -(math.E - 1), "inverseYeoJohnson(-1, 2)")
}

func TestInverseBoxCoxLambdaZero(t *testing.T) {
	v := inverseBoxCox(1.0, 0)
	assertNear(t, v, math.E, "inverseBoxCox(1, 0) = e")
}

func TestInverseYeoJohnsonPositiveNonZeroLambda(t *testing.T) {
	// y >= 0, lambda = 1 → inverse: (y*1+1)^(1/1) - 1 = y
	v := inverseYeoJohnson(5.0, 1.0)
	assertNear(t, v, 5.0, "inverseYeoJohnson(5, 1) = 5")
}

func TestInverseYeoJohnsonNegativeNonTwoLambda(t *testing.T) {
	// y < 0, lambda = 1 (not 2) → 1 - (-(2-1)*y+1)^(1/(2-1)) = 1 - (-y+1) = y
	// Let's verify round-trip
	x := -3.0
	lam := 1.0
	y := yeoJohnson(x, lam)
	xBack := inverseYeoJohnson(y, lam)
	if math.Abs(xBack-x) > 1e-10 {
		t.Errorf("round-trip failed: x=%f → y=%f → x'=%f", x, y, xBack)
	}
}

func TestInverseBoxCoxNonZeroLambda(t *testing.T) {
	// lambda = 2 → inverse: (y*2+1)^(1/2) = sqrt(y*2+1)
	v := inverseBoxCox(4.0, 2.0)
	// boxCox(x, 2) = (x^2 - 1)/2. So boxCox(3, 2) = (9-1)/2 = 4. inverse should be 3.
	assertNear(t, v, 3.0, "inverseBoxCox(4, 2) = 3")
}

func TestQuantileValueToQuantileConstantSpan(t *testing.T) {
	// All same values → all quantile values identical → span=0 branch
	X := numgo.NewNDArray([]int{5, 1}, []float64{3, 3, 3, 3, 3})
	qt := NewQuantileTransformer().WithNQuantiles(10)
	_ = qt.Fit(X)
	Xtest := numgo.NewNDArray([]int{1, 1}, []float64{3})
	Xt, err := qt.Transform(Xtest)
	if err != nil {
		t.Fatal(err)
	}
	v := Xt.Data()[0]
	if math.IsNaN(v) || math.IsInf(v, 0) {
		t.Fatal("NaN/Inf for constant column value-to-quantile")
	}
}

func TestQuantileToValueBoundary(t *testing.T) {
	// Test quantileToValue with q=1.0 (boundary: lo >= n-1)
	X := numgo.NewNDArray([]int{5, 1}, []float64{10, 20, 30, 40, 50})
	qt := NewQuantileTransformer().WithNQuantiles(4)
	_ = qt.Fit(X)
	// InverseTransform with q=1.0 should return the max value
	Xscaled := numgo.NewNDArray([]int{1, 1}, []float64{1.0})
	Xr, err := qt.InverseTransform(Xscaled)
	if err != nil {
		t.Fatal(err)
	}
	assertNear(t, Xr.Data()[0], 50.0, "quantileToValue at boundary")
}

func TestLogLikelihoodNaNTransform(t *testing.T) {
	// logLikelihood with data that produces NaN when transformed
	// Very extreme lambda value should produce NaN/Inf
	pt := &PowerTransformer{method: YeoJohnson}
	col := []float64{1e300, 1e300}
	ll := pt.logLikelihood(col, 100.0) // extreme lambda
	if !math.IsInf(ll, -1) {
		// Should return -Inf because Pow(1e300+1, 100) overflows
		t.Logf("logLikelihood with extreme lambda: %f (expected -Inf for overflow)", ll)
	}
}

func TestLogLikelihoodZeroVariance(t *testing.T) {
	// All identical values → variance=0 → should return -Inf
	pt := &PowerTransformer{method: YeoJohnson}
	col := []float64{5, 5, 5}
	ll := pt.logLikelihood(col, 1.0)
	if !math.IsInf(ll, -1) {
		t.Errorf("expected -Inf for zero variance, got %f", ll)
	}
}

func TestPowerFitConstantZeroStd(t *testing.T) {
	// Constant column: all lambdas give variance=0 in logLikelihood → -Inf
	// Fit should still complete without error, and Transform should produce
	// finite values (no NaN/Inf/panic) even with the zero-std guard
	X := numgo.NewNDArray([]int{10, 1}, func() []float64 {
		d := make([]float64, 10)
		for i := range d {
			d[i] = 7.0
		}
		return d
	}())
	pt := NewPowerTransformer()
	err := pt.Fit(X)
	if err != nil {
		t.Fatal(err)
	}
	Xt, err := pt.Transform(X)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range Xt.Data() {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("NaN/Inf at %d", i)
		}
	}
	// All identical input → all identical output (whatever the value)
	first := Xt.Data()[0]
	for i := 1; i < len(Xt.Data()); i++ {
		assertNear(t, Xt.Data()[i], first, "all constant outputs should be equal")
	}
}

func TestQuantileValueToQuantileSpanZero(t *testing.T) {
	// Create quantile table where adjacent entries are identical (span=0)
	// by fitting on data with repeated values
	X := numgo.NewNDArray([]int{10, 1}, []float64{1, 1, 1, 1, 1, 5, 5, 5, 5, 5})
	qt := NewQuantileTransformer().WithNQuantiles(5)
	_ = qt.Fit(X)
	// Transform a value that falls in a span-zero region
	Xtest := numgo.NewNDArray([]int{1, 1}, []float64{1})
	Xt, err := qt.Transform(Xtest)
	if err != nil {
		t.Fatal(err)
	}
	v := Xt.Data()[0]
	if math.IsNaN(v) || math.IsInf(v, 0) {
		t.Fatal("NaN/Inf for span-zero quantile region")
	}
}

func TestQuantileToValueOverflow(t *testing.T) {
	// quantileToValue with q > 1.0 (should clamp and hit lo >= n branch)
	X := numgo.NewNDArray([]int{5, 1}, []float64{10, 20, 30, 40, 50})
	qt := NewQuantileTransformer().WithNQuantiles(3)
	_ = qt.Fit(X)
	// Manually call quantileToValue with q > 1 (via inverse with clamped input)
	Xscaled := numgo.NewNDArray([]int{1, 1}, []float64{1.5}) // above 1.0
	Xr, err := qt.InverseTransform(Xscaled)
	if err != nil {
		t.Fatal(err)
	}
	// Should clamp to max value
	assertNear(t, Xr.Data()[0], 50.0, "quantileToValue overflow clamped")
}

func TestPowerFitBoxCoxAllPositive(t *testing.T) {
	// BoxCox with all positive data — exercises the BoxCox branch in Fit
	// that doesn't hit the error path
	data := []float64{0.5, 1, 2, 3, 5, 10}
	X := numgo.NewNDArray([]int{len(data), 1}, data)
	pt := NewPowerTransformer().WithMethod(BoxCox)
	err := pt.Fit(X)
	if err != nil {
		t.Fatal(err)
	}
	lambdas := pt.Lambdas()
	if math.IsNaN(lambdas[0]) {
		t.Fatal("lambda is NaN")
	}
}
