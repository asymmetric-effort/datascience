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

var _ base.FitTransformer = (*SimpleImputer)(nil)
var _ base.FeatureNameProvider = (*SimpleImputer)(nil)
var _ base.Serializable = (*SimpleImputer)(nil)

// ==================== Named test plan items ====================

func TestImputerMean(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, math.NaN(), 3})
	imp := NewSimpleImputer() // default: mean
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	assertNear(t, data[0], 1.0, "row 0")
	assertNear(t, data[1], 2.0, "row 1 (imputed mean of 1,3)")
	assertNear(t, data[2], 3.0, "row 2")
}

func TestImputerMedian(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 1}, []float64{1, math.NaN(), 3, 4})
	imp := NewSimpleImputer().WithStrategy(ImputeMedian)
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	// Valid values: [1, 3, 4]. Median = 3.
	assertNear(t, data[1], 3.0, "imputed median")
}

func TestImputerMedianEvenCount(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 1}, []float64{1, math.NaN(), 2, 3, 4})
	imp := NewSimpleImputer().WithStrategy(ImputeMedian)
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	// Valid values: [1, 2, 3, 4]. Median = (2+3)/2 = 2.5
	assertNear(t, data[1], 2.5, "imputed median even count")
}

func TestImputerMostFrequent(t *testing.T) {
	// Most frequent value is 1.0 (appears 3 times vs 2.0 appears once)
	X := numgo.NewNDArray([]int{5, 1}, []float64{1, math.NaN(), 2, 1, 1})
	imp := NewSimpleImputer().WithStrategy(ImputeMostFrequent)
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	assertNear(t, data[1], 1.0, "imputed most frequent")
}

func TestImputerMostFrequentTiebreaker(t *testing.T) {
	// Two values tied: 1.0 and 2.0 both appear twice. Should pick smaller (1.0).
	X := numgo.NewNDArray([]int{5, 1}, []float64{1, math.NaN(), 2, 1, 2})
	imp := NewSimpleImputer().WithStrategy(ImputeMostFrequent)
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	assertNear(t, data[1], 1.0, "imputed most frequent tiebreaker (smaller value)")
}

func TestImputerConstant(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, math.NaN(), 3})
	imp := NewSimpleImputer().WithStrategy(ImputeConstant).WithFillValue(0)
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	assertNear(t, data[1], 0.0, "imputed constant 0")
}

func TestImputerConstantCustomValue(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, math.NaN(), 3})
	imp := NewSimpleImputer().WithStrategy(ImputeConstant).WithFillValue(-999)
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	assertNear(t, data[1], -999.0, "imputed constant -999")
}

func TestImputerAddIndicator(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{
		1, math.NaN(),
		math.NaN(), 20,
		3, 30,
	})
	imp := NewSimpleImputer().WithAddIndicator(true)
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// 2 data columns + 2 indicator columns = 4 total
	if Xt.Shape()[1] != 4 {
		t.Fatalf("expected 4 columns with indicator, got %d", Xt.Shape()[1])
	}
	data := Xt.Data()
	// Row 0: [1, imputed, 0, 1] — col1 was NaN
	assertNear(t, data[2], 0.0, "indicator col0 row0 (not missing)")
	assertNear(t, data[3], 1.0, "indicator col1 row0 (was missing)")
	// Row 1: [imputed, 20, 1, 0] — col0 was NaN
	assertNear(t, data[6], 1.0, "indicator col0 row1 (was missing)")
	assertNear(t, data[7], 0.0, "indicator col1 row1 (not missing)")
	// Row 2: [3, 30, 0, 0] — nothing missing
	assertNear(t, data[10], 0.0, "indicator col0 row2")
	assertNear(t, data[11], 0.0, "indicator col1 row2")
}

func TestImputerAllNaN(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{math.NaN(), math.NaN(), math.NaN()})
	imp := NewSimpleImputer() // default: AllNaNError
	err := imp.Fit(X)
	if err == nil {
		t.Fatal("expected error for all-NaN column")
	}
}

func TestImputerAllNaNConstant(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{math.NaN(), math.NaN(), math.NaN()})
	imp := NewSimpleImputer().
		WithStrategy(ImputeConstant).
		WithFillValue(0).
		WithAllNaNAction(AllNaNFillConstant)
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	for i := 0; i < 3; i++ {
		assertNear(t, data[i], 0.0, "all-NaN constant fill at "+itoa(i))
	}
}

func TestImputerAllNaNMeanFillConstant(t *testing.T) {
	// Mean strategy with AllNaNFillConstant — all-NaN column falls back to fillValue
	X := numgo.NewNDArray([]int{3, 1}, []float64{math.NaN(), math.NaN(), math.NaN()})
	imp := NewSimpleImputer().
		WithStrategy(ImputeMean).
		WithFillValue(42).
		WithAllNaNAction(AllNaNFillConstant)
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	for i := 0; i < 3; i++ {
		assertNear(t, data[i], 42.0, "all-NaN mean+constant at "+itoa(i))
	}
}

func TestImputerNoMissing(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 10, 2, 20, 3, 30})
	imp := NewSimpleImputer()
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	orig := X.Data()
	result := Xt.Data()
	for i := range orig {
		assertNear(t, result[i], orig[i], "no missing at "+itoa(i))
	}
}

func TestImputerMultiColumn(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 2}, []float64{
		1, 10,
		math.NaN(), 20,
		3, math.NaN(),
		4, 40,
	})
	imp := NewSimpleImputer() // mean
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	// Col 0: valid=[1,3,4], mean=8/3≈2.667
	assertNear(t, data[2], 8.0/3.0, "col0 imputed mean")
	// Col 1: valid=[10,20,40], mean=70/3≈23.333
	assertNear(t, data[5], 70.0/3.0, "col1 imputed mean")
	// Non-NaN values unchanged
	assertNear(t, data[0], 1.0, "col0 row0 unchanged")
	assertNear(t, data[1], 10.0, "col1 row0 unchanged")
}

func TestImputerSerialization(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 2}, []float64{
		1, 10,
		math.NaN(), 20,
		3, math.NaN(),
		4, 40,
	})
	imp := NewSimpleImputer().WithAddIndicator(true)
	_, _ = imp.FitTransform(X)

	data, err := imp.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}

	imp2 := &SimpleImputer{}
	if err := imp2.UnmarshalJSON(data); err != nil {
		t.Fatal(err)
	}

	Xtest := numgo.NewNDArray([]int{2, 2}, []float64{math.NaN(), 100, 5, math.NaN()})
	r1, _ := imp.Transform(Xtest)
	r2, _ := imp2.Transform(Xtest)
	d1, d2 := r1.Data(), r2.Data()
	for i := range d1 {
		assertNear(t, d1[i], d2[i], "serialization at "+itoa(i))
	}
}

func TestImputerNotFitted(t *testing.T) {
	imp := NewSimpleImputer()
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	_, err := imp.Transform(X)
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
	var nfe *base.NotFittedError
	if !errors.As(err, &nfe) {
		t.Fatal("expected NotFittedError type")
	}
}

func TestImputerInputNotMutated(t *testing.T) {
	data := []float64{1, math.NaN(), 3}
	X := numgo.NewNDArray([]int{3, 1}, data)
	origData := make([]float64, len(data))
	copy(origData, X.Data())

	imp := NewSimpleImputer()
	_, _ = imp.FitTransform(X)

	xData := X.Data()
	assertNear(t, xData[0], origData[0], "row 0 unchanged")
	// NaN != NaN so check with IsNaN
	if !math.IsNaN(xData[1]) {
		t.Fatal("row 1 should still be NaN in original")
	}
	assertNear(t, xData[2], origData[2], "row 2 unchanged")
}

// ==================== Additional coverage tests ====================

func TestImputerEmptyInput(t *testing.T) {
	X := numgo.NewNDArray([]int{0, 2}, []float64{})
	imp := NewSimpleImputer()
	err := imp.Fit(X)
	if err == nil {
		t.Fatal("expected error for empty input")
	}
}

func TestImputer1DInput(t *testing.T) {
	X := numgo.NewNDArray([]int{3}, []float64{1, 2, 3})
	imp := NewSimpleImputer()
	err := imp.Fit(X)
	if err == nil {
		t.Fatal("expected error for 1D input")
	}
}

func TestImputerShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	imp := NewSimpleImputer()
	_ = imp.Fit(X)
	Xbad := numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	_, err := imp.Transform(Xbad)
	if err == nil {
		t.Fatal("expected error for shape mismatch")
	}
}

func TestImputerTransformNil(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	imp := NewSimpleImputer()
	_ = imp.Fit(X)
	_, err := imp.Transform(nil)
	if err == nil {
		t.Fatal("expected error for nil")
	}
}

func TestImputerFitTransformError(t *testing.T) {
	imp := NewSimpleImputer()
	_, err := imp.FitTransform(nil)
	if err == nil {
		t.Fatal("expected error for nil")
	}
}

func TestImputerFitTransformFitError(t *testing.T) {
	// Trigger error in Fit (all-NaN with AllNaNError) via FitTransform
	X := numgo.NewNDArray([]int{3, 1}, []float64{math.NaN(), math.NaN(), math.NaN()})
	imp := NewSimpleImputer() // AllNaNError default
	_, err := imp.FitTransform(X)
	if err == nil {
		t.Fatal("expected error from all-NaN in FitTransform")
	}
}

func TestImputerUnmarshalError(t *testing.T) {
	imp := &SimpleImputer{}
	err := imp.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestImputerJSONValid(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	imp := NewSimpleImputer()
	_ = imp.Fit(X)
	data, _ := imp.MarshalJSON()
	var v map[string]any
	if err := json.Unmarshal(data, &v); err != nil {
		t.Fatal("invalid JSON")
	}
}

func TestImputerFeatureNames(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	imp := NewSimpleImputer()
	_ = imp.Fit(X)
	names, err := imp.FeatureNamesOut()
	if err != nil {
		t.Fatal(err)
	}
	if len(names) != 2 {
		t.Fatalf("expected 2 names, got %d", len(names))
	}
}

func TestImputerFeatureNamesWithIndicator(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	imp := NewSimpleImputer().WithAddIndicator(true)
	_ = imp.Fit(X)
	names, err := imp.FeatureNamesOut()
	if err != nil {
		t.Fatal(err)
	}
	if len(names) != 4 {
		t.Fatalf("expected 4 names (2 data + 2 indicator), got %d", len(names))
	}
	if names[2] != "x0_missing" || names[3] != "x1_missing" {
		t.Errorf("unexpected indicator names: %v", names[2:])
	}
}

func TestImputerFeatureNamesNotFitted(t *testing.T) {
	imp := NewSimpleImputer()
	_, err := imp.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestImputerStatistics(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 2}, []float64{1, 10, 2, 20, 3, 30, 4, 40})
	imp := NewSimpleImputer()
	_ = imp.Fit(X)
	stats := imp.Statistics()
	if len(stats) != 2 {
		t.Fatalf("expected 2 statistics, got %d", len(stats))
	}
	assertNear(t, stats[0], 2.5, "mean of col 0")
	assertNear(t, stats[1], 25.0, "mean of col 1")
}

func TestImputerStatisticsNotFitted(t *testing.T) {
	imp := NewSimpleImputer()
	stats := imp.Statistics()
	if stats != nil {
		t.Fatal("expected nil before fit")
	}
}

func TestImputerStatisticsCopy(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	imp := NewSimpleImputer()
	_ = imp.Fit(X)
	stats := imp.Statistics()
	stats[0] = 999
	// Original should be unchanged
	assertNear(t, imp.Statistics()[0], 2.0, "statistics should be a copy")
}

// ==================== Cross-validation tests ====================

func TestCrossValImputerMean(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "simple_imputer_mean" {
			continue
		}
		xData, nRows, nCols := toFloat64Matrix(tc.Input["X"])
		// Replace null with NaN (JSON null → Go 0, but sklearn uses NaN)
		for i := range xData {
			if xData[i] != xData[i] { // NaN check not needed; JSON has null→0
				// handled below
			}
		}
		X := numgo.NewNDArray([]int{nRows, nCols}, xData)

		imp := NewSimpleImputer()
		Xt, err := imp.FitTransform(X)
		if err != nil {
			t.Fatal(err)
		}
		expectedData, _, _ := toFloat64Matrix(tc.Expected["transformed"])
		assertMatrixNear(t, Xt.Data(), expectedData, "SimpleImputer mean")

		expectedStats := toFloat64Slice(tc.Expected["statistics"])
		assertMatrixNear(t, imp.Statistics(), expectedStats, "SimpleImputer mean statistics")
	}
}

func TestCrossValImputerMedian(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "simple_imputer_median" {
			continue
		}
		xData, nRows, nCols := toFloat64Matrix(tc.Input["X"])
		X := numgo.NewNDArray([]int{nRows, nCols}, xData)

		imp := NewSimpleImputer().WithStrategy(ImputeMedian)
		Xt, err := imp.FitTransform(X)
		if err != nil {
			t.Fatal(err)
		}
		expectedData, _, _ := toFloat64Matrix(tc.Expected["transformed"])
		assertMatrixNear(t, Xt.Data(), expectedData, "SimpleImputer median")

		expectedStats := toFloat64Slice(tc.Expected["statistics"])
		assertMatrixNear(t, imp.Statistics(), expectedStats, "SimpleImputer median statistics")
	}
}

func TestCrossValImputerConstant(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "simple_imputer_constant" {
			continue
		}
		xData, nRows, nCols := toFloat64Matrix(tc.Input["X"])
		X := numgo.NewNDArray([]int{nRows, nCols}, xData)

		fillValue := tc.Input["fill_value"].(float64)
		imp := NewSimpleImputer().WithStrategy(ImputeConstant).WithFillValue(fillValue)
		Xt, err := imp.FitTransform(X)
		if err != nil {
			t.Fatal(err)
		}
		expectedData, _, _ := toFloat64Matrix(tc.Expected["transformed"])
		assertMatrixNear(t, Xt.Data(), expectedData, "SimpleImputer constant")
	}
}
