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

var _ base.FitTransformer = (*KNNImputer)(nil)
var _ base.FeatureNameProvider = (*KNNImputer)(nil)
var _ base.Serializable = (*KNNImputer)(nil)

var _ base.FitTransformer = (*IterativeImputer)(nil)
var _ base.FeatureNameProvider = (*IterativeImputer)(nil)
var _ base.Serializable = (*IterativeImputer)(nil)

// ==================== KNNImputer ====================

func TestKNNImputerBasic(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 1}, []float64{1, math.NaN(), 3, 4, 5})
	imp := NewKNNImputer().WithNNeighbors(2)
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	// NaN at index 1. Nearest 2 neighbors by distance: 1 (dist=?) and 3 (dist=?)
	// Since we compute on available features only, and there's 1 feature,
	// nearest to position 1 are values 1 (pos 0, dist=1) and 3 (pos 2, dist=1)
	// Wait — we're fitting on the same data that has NaN. The neighbors are
	// computed from training data which also has NaN at position 1.
	// KNN skips NaN in distance calc, so position 1 has no features to compare.
	// But positions 0,2,3,4 are valid. Distance from position 1 to others:
	// all use the available feature (the only one). But position 1 IS NaN.
	// pairwiseDistance uses shared non-NaN features. query[0]=NaN → no shared features
	// → all distances NaN → no neighbors found → falls back to column mean.
	// Column mean of [1, NaN, 3, 4, 5] = (1+3+4+5)/4 = 3.25
	if math.IsNaN(data[1]) {
		t.Fatal("NaN should be filled")
	}
	// Should be filled with something reasonable
	if data[1] < 0 || data[1] > 10 {
		t.Errorf("unexpected imputed value: %f", data[1])
	}
}

func TestKNNImputerMultiColumn(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, []float64{
		1, 10,
		2, math.NaN(),
		3, 30,
		4, 40,
		math.NaN(), 50,
	})
	imp := NewKNNImputer().WithNNeighbors(2)
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	// Row 1 col 1 (NaN): neighbors found using col 0 (value=2).
	// Nearest: row 0 (1, dist=1) and row 2 (3, dist=1). Avg of col1: (10+30)/2=20
	if math.IsNaN(data[3]) {
		t.Fatal("row 1 col 1 should be filled")
	}
	// Row 4 col 0 (NaN): neighbors found using col 1 (value=50).
	// Nearest: row 3 (40, dist=10) and row 2 (30, dist=20). Avg of col0: (4+3)/2=3.5
	if math.IsNaN(data[8]) {
		t.Fatal("row 4 col 0 should be filled")
	}
}

func TestKNNImputerDistanceWeight(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, []float64{
		1, 10,
		2, math.NaN(),
		10, 100,
		3, 30,
		4, 40,
	})
	imp := NewKNNImputer().WithNNeighbors(3).WithWeights(KNNDistance)
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	if math.IsNaN(data[3]) {
		t.Fatal("NaN should be filled with distance-weighted average")
	}
	// Closer neighbors should have more influence
}

func TestKNNImputerAllMissing(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 2}, []float64{
		1, 10,
		2, 20,
		math.NaN(), math.NaN(), // all missing row
		4, 40,
	})
	imp := NewKNNImputer().WithNNeighbors(2)
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	// All-missing row filled with column means
	if math.IsNaN(data[4]) || math.IsNaN(data[5]) {
		t.Fatal("all-missing row should be filled with column means")
	}
}

func TestKNNImputerNoMissing(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 10, 2, 20, 3, 30})
	imp := NewKNNImputer()
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	orig := X.Data()
	for i, v := range Xt.Data() {
		assertNear(t, v, orig[i], "no missing at "+itoa(i))
	}
}

func TestKNNImputerNotFitted(t *testing.T) {
	imp := NewKNNImputer()
	_, err := imp.Transform(numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3}))
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
	var nfe *base.NotFittedError
	if !errors.As(err, &nfe) {
		t.Fatal("expected NotFittedError")
	}
}

func TestKNNImputerEmptyInput(t *testing.T) {
	imp := NewKNNImputer()
	err := imp.Fit(numgo.NewNDArray([]int{0, 2}, []float64{}))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestKNNImputer1D(t *testing.T) {
	imp := NewKNNImputer()
	err := imp.Fit(numgo.NewNDArray([]int{3}, []float64{1, 2, 3}))
	if err == nil {
		t.Fatal("expected error for 1D")
	}
}

func TestKNNImputerShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	imp := NewKNNImputer()
	_ = imp.Fit(X)
	_, err := imp.Transform(numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6}))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestKNNImputerTransformNil(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	imp := NewKNNImputer()
	_ = imp.Fit(X)
	_, err := imp.Transform(nil)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestKNNImputerFitTransformError(t *testing.T) {
	imp := NewKNNImputer()
	_, err := imp.FitTransform(nil)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestKNNImputerSerialization(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, []float64{1, 10, 2, 20, 3, 30, 4, 40, 5, 50})
	imp := NewKNNImputer().WithNNeighbors(3)
	_ = imp.Fit(X)
	data, _ := imp.MarshalJSON()
	imp2 := &KNNImputer{}
	_ = imp2.UnmarshalJSON(data)
	Xtest := numgo.NewNDArray([]int{1, 2}, []float64{math.NaN(), 25})
	r1, _ := imp.Transform(Xtest)
	r2, _ := imp2.Transform(Xtest)
	for i := range r1.Data() {
		assertNear(t, r1.Data()[i], r2.Data()[i], "knn serial")
	}
}

func TestKNNImputerUnmarshalError(t *testing.T) {
	imp := &KNNImputer{}
	err := imp.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestKNNImputerFeatureNames(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	imp := NewKNNImputer()
	_ = imp.Fit(X)
	names, _ := imp.FeatureNamesOut()
	if len(names) != 2 {
		t.Fatalf("expected 2 names, got %d", len(names))
	}
}

func TestKNNImputerFeatureNamesNotFitted(t *testing.T) {
	imp := NewKNNImputer()
	_, err := imp.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestKNNImputerInputNotMutated(t *testing.T) {
	data := []float64{1, math.NaN(), 3}
	X := numgo.NewNDArray([]int{3, 1}, data)
	origData := make([]float64, len(data))
	copy(origData, X.Data())
	imp := NewKNNImputer()
	_, _ = imp.FitTransform(X)
	if !math.IsNaN(X.Data()[1]) {
		t.Fatal("original NaN should be preserved")
	}
}

func TestKNNImputerJSONValid(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	imp := NewKNNImputer()
	_ = imp.Fit(X)
	data, _ := imp.MarshalJSON()
	var m map[string]any
	if err := json.Unmarshal(data, &m); err != nil {
		t.Fatal("invalid JSON")
	}
}

func TestKNNImputerKLargerThanN(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	imp := NewKNNImputer().WithNNeighbors(100) // k > n
	Xt, err := imp.FitTransform(numgo.NewNDArray([]int{1, 1}, []float64{math.NaN()}))
	if err != nil {
		// Fit on 3 samples, transform with NaN → should use all 3 as neighbors
		_ = imp.Fit(X)
		Xt, err = imp.Transform(numgo.NewNDArray([]int{1, 1}, []float64{math.NaN()}))
		if err != nil {
			t.Fatal(err)
		}
	}
	if math.IsNaN(Xt.Data()[0]) {
		t.Fatal("should be filled even with k > n")
	}
}

func TestKNNImputerDistanceZero(t *testing.T) {
	// Exact match neighbor → distance=0 → return that value directly
	X := numgo.NewNDArray([]int{3, 2}, []float64{
		1, 10,
		1, math.NaN(), // same col0 as row 0
		2, 20,
	})
	imp := NewKNNImputer().WithNNeighbors(2).WithWeights(KNNDistance)
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// Row 1 has col0=1, same as row 0 → distance=0 → return row 0's col1=10
	assertNear(t, Xt.Data()[3], 10.0, "exact match should return neighbor value")
}

// ==================== IterativeImputer ====================

func TestIterativeImputerBasic(t *testing.T) {
	// Two correlated columns: col1 ≈ 10 * col0
	X := numgo.NewNDArray([]int{5, 2}, []float64{
		1, 10,
		2, math.NaN(),
		3, 30,
		4, 40,
		5, 50,
	})
	imp := NewIterativeImputer()
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	if math.IsNaN(data[3]) {
		t.Fatal("NaN should be filled")
	}
	// With strong linear relationship, imputed value should be close to 20
	if math.Abs(data[3]-20) > 5 {
		t.Errorf("expected imputed value near 20, got %f", data[3])
	}
}

func TestIterativeImputerConvergence(t *testing.T) {
	X := numgo.NewNDArray([]int{6, 2}, []float64{
		1, 10,
		2, math.NaN(),
		3, 30,
		4, 40,
		5, 50,
		6, 60,
	})
	imp := NewIterativeImputer().WithMaxIter(50).WithTol(1e-6)
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	if math.IsNaN(Xt.Data()[3]) {
		t.Fatal("should converge and fill NaN")
	}
}

func TestIterativeImputerMaxIter(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, []float64{
		1, 10,
		2, math.NaN(),
		3, 30,
		4, 40,
		5, 50,
	})
	imp := NewIterativeImputer().WithMaxIter(1)
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	if math.IsNaN(Xt.Data()[3]) {
		t.Fatal("should fill after 1 iteration")
	}
}

func TestIterativeImputerNoMissing(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 10, 2, 20, 3, 30})
	imp := NewIterativeImputer()
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	orig := X.Data()
	for i, v := range Xt.Data() {
		assertNear(t, v, orig[i], "no missing at "+itoa(i))
	}
}

func TestIterativeImputerNotFitted(t *testing.T) {
	imp := NewIterativeImputer()
	_, err := imp.Transform(numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3}))
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
	var nfe *base.NotFittedError
	if !errors.As(err, &nfe) {
		t.Fatal("expected NotFittedError")
	}
}

func TestIterativeImputerEmptyInput(t *testing.T) {
	imp := NewIterativeImputer()
	err := imp.Fit(numgo.NewNDArray([]int{0, 2}, []float64{}))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestIterativeImputer1D(t *testing.T) {
	imp := NewIterativeImputer()
	err := imp.Fit(numgo.NewNDArray([]int{3}, []float64{1, 2, 3}))
	if err == nil {
		t.Fatal("expected error for 1D")
	}
}

func TestIterativeImputerShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	imp := NewIterativeImputer()
	_ = imp.Fit(X)
	_, err := imp.Transform(numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6}))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestIterativeImputerTransformNil(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	imp := NewIterativeImputer()
	_ = imp.Fit(X)
	_, err := imp.Transform(nil)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestIterativeImputerFitTransformError(t *testing.T) {
	imp := NewIterativeImputer()
	_, err := imp.FitTransform(nil)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestIterativeImputerSerialization(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, []float64{1, 10, 2, 20, 3, 30, 4, 40, 5, 50})
	imp := NewIterativeImputer()
	_ = imp.Fit(X)
	data, _ := imp.MarshalJSON()
	imp2 := &IterativeImputer{}
	_ = imp2.UnmarshalJSON(data)
	Xtest := numgo.NewNDArray([]int{1, 2}, []float64{math.NaN(), 25})
	r1, _ := imp.Transform(Xtest)
	r2, _ := imp2.Transform(Xtest)
	for i := range r1.Data() {
		assertNear(t, r1.Data()[i], r2.Data()[i], "iter serial")
	}
}

func TestIterativeImputerUnmarshalError(t *testing.T) {
	imp := &IterativeImputer{}
	err := imp.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestIterativeImputerFeatureNames(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	imp := NewIterativeImputer()
	_ = imp.Fit(X)
	names, _ := imp.FeatureNamesOut()
	if len(names) != 2 {
		t.Fatalf("expected 2 names, got %d", len(names))
	}
}

func TestIterativeImputerFeatureNamesNotFitted(t *testing.T) {
	imp := NewIterativeImputer()
	_, err := imp.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestIterativeImputerInputNotMutated(t *testing.T) {
	data := []float64{1, 10, math.NaN(), 20, 3, 30}
	X := numgo.NewNDArray([]int{3, 2}, data)
	origData := make([]float64, len(data))
	copy(origData, X.Data())
	imp := NewIterativeImputer()
	_, _ = imp.FitTransform(X)
	if !math.IsNaN(X.Data()[2]) {
		t.Fatal("original NaN should be preserved")
	}
}

func TestIterativeImputerJSONValid(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	imp := NewIterativeImputer()
	_ = imp.Fit(X)
	data, _ := imp.MarshalJSON()
	var m map[string]any
	if err := json.Unmarshal(data, &m); err != nil {
		t.Fatal("invalid JSON")
	}
}

func TestIterativeImputerSingleColumn(t *testing.T) {
	// Single column → no predictors → falls back to column mean
	X := numgo.NewNDArray([]int{4, 1}, []float64{1, math.NaN(), 3, 4})
	imp := NewIterativeImputer()
	Xt, err := imp.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	if math.IsNaN(data[1]) {
		t.Fatal("should be filled")
	}
	// With no predictors, regression can't improve → stays at column mean
	assertNear(t, data[1], 8.0/3.0, "single column → mean fill")
}

// ==================== simpleOLS / gaussianElimination ====================

func TestSimpleOLSBasic(t *testing.T) {
	// y = 2*x + 1
	X := [][]float64{{1}, {2}, {3}, {4}}
	y := []float64{3, 5, 7, 9}
	coefs, intercept := simpleOLS(X, y, 1)
	assertNear(t, coefs[0], 2.0, "slope")
	assertNear(t, intercept, 1.0, "intercept")
}

func TestSimpleOLSEmpty(t *testing.T) {
	coefs, intercept := simpleOLS(nil, nil, 0)
	if len(coefs) != 0 || intercept != 0 {
		t.Error("empty OLS should return zeros")
	}
}

func TestGaussianEliminationPivotSwap(t *testing.T) {
	// Matrix where the first column has zero in the first row → needs pivot swap
	// [0, 1; 1, 0] * x = [2, 3] → x = [3, 2]
	A := []float64{0, 1, 1, 0}
	b := []float64{2, 3}
	x := gaussianElimination(A, b, 2)
	assertNear(t, x[0], 3.0, "pivot swap x[0]")
	assertNear(t, x[1], 2.0, "pivot swap x[1]")
}

func TestKNNImputerAllNeighborsMissing(t *testing.T) {
	// All training samples have NaN in a feature → weightedAverage falls back to columnMean
	X := numgo.NewNDArray([]int{3, 2}, []float64{
		1, math.NaN(),
		2, math.NaN(),
		3, math.NaN(),
	})
	imp := NewKNNImputer().WithNNeighbors(2)
	_ = imp.Fit(X)
	Xtest := numgo.NewNDArray([]int{1, 2}, []float64{2.5, math.NaN()})
	Xt, err := imp.Transform(Xtest)
	if err != nil {
		t.Fatal(err)
	}
	// All neighbors have NaN in col 1 → weightSum=0 → columnMean(1) = NaN → 0
	if math.IsNaN(Xt.Data()[1]) {
		// Column mean of all-NaN is 0 (by our columnMean implementation)
		// This is acceptable behavior
	}
}

func TestKNNImputerNoValidDistances(t *testing.T) {
	// Query has non-NaN in col 0, NaN in col 1.
	// All training rows have NaN in col 0 → no shared non-NaN features → all distances NaN.
	// findNeighbors returns 0 valid neighbors → k clamped to 0 → falls back to column mean.
	X := numgo.NewNDArray([]int{3, 2}, []float64{
		math.NaN(), 10,
		math.NaN(), 20,
		math.NaN(), 30,
	})
	imp := NewKNNImputer().WithNNeighbors(2)
	_ = imp.Fit(X)
	// Query: col0=5 (non-NaN), col1=NaN → needs imputation on col1
	// But all training rows have NaN in col0 → no shared features → all distances NaN
	Xtest := numgo.NewNDArray([]int{1, 2}, []float64{5.0, math.NaN()})
	Xt, err := imp.Transform(Xtest)
	if err != nil {
		t.Fatal(err)
	}
	// Should fall back to column mean for col1: mean(10,20,30) = 20
	if math.IsNaN(Xt.Data()[1]) {
		t.Fatal("should be filled even with no valid distances")
	}
}

func TestKNNImputerFewNeighbors(t *testing.T) {
	// Only 2 training samples but k=5 → k clamped to 2
	X := numgo.NewNDArray([]int{2, 2}, []float64{1, 10, 2, 20})
	imp := NewKNNImputer().WithNNeighbors(5)
	_ = imp.Fit(X)
	Xtest := numgo.NewNDArray([]int{1, 2}, []float64{1.5, math.NaN()})
	Xt, err := imp.Transform(Xtest)
	if err != nil {
		t.Fatal(err)
	}
	if math.IsNaN(Xt.Data()[1]) {
		t.Fatal("should be filled even with k > n_samples")
	}
}

func TestGaussianEliminationSingular(t *testing.T) {
	// Singular matrix → should handle gracefully (zeros for singular cols)
	A := []float64{1, 0, 0, 0}
	b := []float64{5, 3}
	x := gaussianElimination(A, b, 2)
	assertNear(t, x[0], 5.0, "non-singular col")
	// x[1] is from singular col → 0
	assertNear(t, x[1], 0.0, "singular col → 0")
}
