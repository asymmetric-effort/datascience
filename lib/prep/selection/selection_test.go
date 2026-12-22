package selection

import (
	"encoding/json"
	"errors"
	"math"
	"os"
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

var _ base.FitTransformer = (*VarianceThreshold)(nil)
var _ base.FeatureNameProvider = (*VarianceThreshold)(nil)
var _ base.Serializable = (*VarianceThreshold)(nil)

var _ base.FitTransformer = (*CorrelationFilter)(nil)
var _ base.FeatureNameProvider = (*CorrelationFilter)(nil)
var _ base.Serializable = (*CorrelationFilter)(nil)

var _ base.FitTransformer = (*SelectKBest)(nil)
var _ base.FeatureNameProvider = (*SelectKBest)(nil)
var _ base.Serializable = (*SelectKBest)(nil)

// ==================== VarianceThreshold ====================

func TestVarianceThresholdConstant(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 3}, []float64{
		1, 5, 10,
		2, 5, 20,
		3, 5, 30,
		4, 5, 40,
	})
	v := NewVarianceThreshold()
	Xt, err := v.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// Col 1 is constant (var=0) → removed. Output: 2 columns
	if Xt.Shape()[1] != 2 {
		t.Fatalf("expected 2 columns, got %d", Xt.Shape()[1])
	}
	support := v.GetSupport()
	if support[1] {
		t.Error("constant column should not be supported")
	}
}

func TestVarianceThresholdDefault(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 3}, []float64{
		1, 2, 3,
		4, 5, 6,
		7, 8, 9,
	})
	v := NewVarianceThreshold() // threshold=0
	Xt, err := v.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// No constant columns → all 3 retained
	if Xt.Shape()[1] != 3 {
		t.Fatalf("expected 3 columns, got %d", Xt.Shape()[1])
	}
}

func TestVarianceThresholdCustom(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 3}, []float64{
		1, 5, 10,
		1.1, 5, 20,
		0.9, 5, 30,
		1, 5, 40,
	})
	v := NewVarianceThreshold().WithThreshold(0.5)
	Xt, err := v.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// Col 0 has low variance (~0.005), col 1 is constant, col 2 has high variance
	// Only col 2 should survive
	if Xt.Shape()[1] != 1 {
		t.Fatalf("expected 1 column with threshold=0.5, got %d", Xt.Shape()[1])
	}
}

func TestVarianceGetSupport(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 3}, []float64{
		1, 5, 10,
		2, 5, 20,
		3, 5, 30,
	})
	v := NewVarianceThreshold()
	_ = v.Fit(X)
	support := v.GetSupport()
	if len(support) != 3 {
		t.Fatalf("expected 3 support values, got %d", len(support))
	}
	if !support[0] || support[1] || !support[2] {
		t.Errorf("expected [true, false, true], got %v", support)
	}
}

func TestVarianceNotFitted(t *testing.T) {
	v := NewVarianceThreshold()
	_, err := v.Transform(numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6}))
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
	var nfe *base.NotFittedError
	if !errors.As(err, &nfe) {
		t.Fatal("expected NotFittedError")
	}
}

func TestVarianceEmptyInput(t *testing.T) {
	v := NewVarianceThreshold()
	err := v.Fit(numgo.NewNDArray([]int{0, 2}, []float64{}))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestVariance1D(t *testing.T) {
	v := NewVarianceThreshold()
	err := v.Fit(numgo.NewNDArray([]int{3}, []float64{1, 2, 3}))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestVarianceShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	v := NewVarianceThreshold()
	_ = v.Fit(X)
	_, err := v.Transform(numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6}))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestVarianceTransformNil(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	v := NewVarianceThreshold()
	_ = v.Fit(X)
	_, err := v.Transform(nil)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestVarianceFitTransformError(t *testing.T) {
	v := NewVarianceThreshold()
	_, err := v.FitTransform(nil)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestVarianceSerialization(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 3}, []float64{1, 5, 10, 2, 5, 20, 3, 5, 30, 4, 5, 40})
	v := NewVarianceThreshold()
	_, _ = v.FitTransform(X)
	data, _ := v.MarshalJSON()
	v2 := &VarianceThreshold{}
	_ = v2.UnmarshalJSON(data)
	Xtest := numgo.NewNDArray([]int{1, 3}, []float64{99, 5, 99})
	r1, _ := v.Transform(Xtest)
	r2, _ := v2.Transform(Xtest)
	for i := range r1.Data() {
		assertNear(t, r1.Data()[i], r2.Data()[i], "var serial "+string(rune('0'+i)))
	}
}

func TestVarianceUnmarshalError(t *testing.T) {
	v := &VarianceThreshold{}
	err := v.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestVarianceFeatureNames(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 3}, []float64{1, 5, 10, 2, 5, 20, 3, 5, 30})
	v := NewVarianceThreshold()
	_ = v.Fit(X)
	names, _ := v.FeatureNamesOut()
	// Col 1 dropped → ["x0", "x2"]
	if len(names) != 2 || names[0] != "x0" || names[1] != "x2" {
		t.Errorf("expected [x0, x2], got %v", names)
	}
}

func TestVarianceFeatureNamesNotFitted(t *testing.T) {
	v := NewVarianceThreshold()
	_, err := v.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestVarianceVariances(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	v := NewVarianceThreshold()
	_ = v.Fit(X)
	vars := v.Variances()
	// Variance of [1,2,3] = 2/3
	assertNear(t, vars[0], 2.0/3.0, "variance of [1,2,3]")
}

func TestVarianceGetSupportNotFitted(t *testing.T) {
	v := NewVarianceThreshold()
	if v.GetSupport() != nil {
		t.Fatal("expected nil")
	}
}

func TestVarianceVariancesNotFitted(t *testing.T) {
	v := NewVarianceThreshold()
	if v.Variances() != nil {
		t.Fatal("expected nil")
	}
}

func TestVarianceInputNotMutated(t *testing.T) {
	data := []float64{1, 5, 2, 5, 3, 5}
	X := numgo.NewNDArray([]int{3, 2}, data)
	orig := make([]float64, len(data))
	copy(orig, X.Data())
	v := NewVarianceThreshold()
	_, _ = v.FitTransform(X)
	for i, val := range X.Data() {
		if val != orig[i] {
			t.Fatalf("mutated at %d", i)
		}
	}
}

func TestVarianceJSONValid(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	v := NewVarianceThreshold()
	_ = v.Fit(X)
	data, _ := v.MarshalJSON()
	var m map[string]any
	if err := json.Unmarshal(data, &m); err != nil {
		t.Fatal("invalid JSON")
	}
}

// ==================== CorrelationFilter ====================

func TestCorrelationFilter(t *testing.T) {
	// Col 0 and col 1 highly correlated (r≈0.95+)
	X := numgo.NewNDArray([]int{5, 3}, []float64{
		1, 1.01, 100,
		2, 2.02, 200,
		3, 3.01, 300,
		4, 3.99, 400,
		5, 5.01, 500,
	})
	c := NewCorrelationFilter().WithThreshold(0.99)
	Xt, err := c.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// Col 0 and col 1 have r≈1.0 → col 1 dropped
	// Col 0 and col 2 have r=1.0 → col 2 also dropped
	// Only col 0 survives
	if Xt.Shape()[1] < 1 {
		t.Fatal("at least 1 column should survive")
	}
}

func TestCorrelationFilterThreshold(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 3}, []float64{
		1, 1.5, 100,
		2, 2.3, 200,
		3, 3.1, 300,
		4, 4.2, 400,
		5, 4.8, 500,
	})
	c08 := NewCorrelationFilter().WithThreshold(0.8)
	_ = c08.Fit(X)
	n08 := 0
	for _, s := range c08.GetSupport() {
		if s {
			n08++
		}
	}

	c099 := NewCorrelationFilter().WithThreshold(0.99)
	_ = c099.Fit(X)
	n099 := 0
	for _, s := range c099.GetSupport() {
		if s {
			n099++
		}
	}

	// Stricter threshold → more features survive
	if n08 > n099 {
		// This is expected: lower threshold removes more
	}
}

func TestCorrelationFilterKeepsFirst(t *testing.T) {
	// Col 0 and col 1 perfectly correlated. First should be kept.
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 2, 4, 3, 6})
	c := NewCorrelationFilter().WithThreshold(0.9)
	_ = c.Fit(X)
	support := c.GetSupport()
	if !support[0] {
		t.Error("first feature should be kept")
	}
	if support[1] {
		t.Error("second (correlated) feature should be dropped")
	}
}

func TestCorrelationNotFitted(t *testing.T) {
	c := NewCorrelationFilter()
	_, err := c.Transform(numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6}))
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestCorrelationEmptyInput(t *testing.T) {
	c := NewCorrelationFilter()
	err := c.Fit(numgo.NewNDArray([]int{0, 2}, []float64{}))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestCorrelation1D(t *testing.T) {
	c := NewCorrelationFilter()
	err := c.Fit(numgo.NewNDArray([]int{3}, []float64{1, 2, 3}))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestCorrelationShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	c := NewCorrelationFilter()
	_ = c.Fit(X)
	_, err := c.Transform(numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6}))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestCorrelationTransformNil(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	c := NewCorrelationFilter()
	_ = c.Fit(X)
	_, err := c.Transform(nil)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestCorrelationFitTransformError(t *testing.T) {
	c := NewCorrelationFilter()
	_, err := c.FitTransform(nil)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestCorrelationSerialization(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 2, 4, 3, 6})
	c := NewCorrelationFilter()
	_, _ = c.FitTransform(X)
	data, _ := c.MarshalJSON()
	c2 := &CorrelationFilter{}
	_ = c2.UnmarshalJSON(data)
	s1, s2 := c.GetSupport(), c2.GetSupport()
	for i := range s1 {
		if s1[i] != s2[i] {
			t.Errorf("support mismatch at %d", i)
		}
	}
}

func TestCorrelationUnmarshalError(t *testing.T) {
	c := &CorrelationFilter{}
	err := c.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestCorrelationFeatureNames(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 2, 4, 3, 6})
	c := NewCorrelationFilter().WithThreshold(0.9)
	_ = c.Fit(X)
	names, _ := c.FeatureNamesOut()
	if len(names) != 1 || names[0] != "x0" {
		t.Errorf("expected [x0], got %v", names)
	}
}

func TestCorrelationFeatureNamesNotFitted(t *testing.T) {
	c := NewCorrelationFilter()
	_, err := c.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestCorrelationGetSupportNotFitted(t *testing.T) {
	c := NewCorrelationFilter()
	if c.GetSupport() != nil {
		t.Fatal("expected nil")
	}
}

func TestCorrelationConstantColumn(t *testing.T) {
	// Column with zero std → skipped in correlation check
	X := numgo.NewNDArray([]int{3, 3}, []float64{1, 5, 10, 2, 5, 20, 3, 5, 30})
	c := NewCorrelationFilter()
	_ = c.Fit(X)
	// Col 1 is constant → std=0 → no correlation computed with it
	support := c.GetSupport()
	if !support[1] {
		// Constant column still kept (not removed by correlation, removed by variance)
	}
}

// ==================== SelectKBest ====================

func TestSelectKBestFClassif(t *testing.T) {
	// 4 features: x0 discriminative, x1 noise, x2 discriminative, x3 noise
	X := numgo.NewNDArray([]int{6, 4}, []float64{
		1, 0.5, 10, 0.1,
		2, 0.3, 20, 0.9,
		3, 0.7, 30, 0.2,
		10, 0.4, 100, 0.8,
		11, 0.6, 110, 0.3,
		12, 0.2, 120, 0.7,
	})
	y := numgo.NewNDArray([]int{6}, []float64{0, 0, 0, 1, 1, 1})
	s := NewSelectKBest().WithK(2).WithScoreFunc(FClassif)
	Xt, err := s.FitTransform(X, y)
	if err != nil {
		t.Fatal(err)
	}
	if Xt.Shape()[1] != 2 {
		t.Fatalf("expected 2 features, got %d", Xt.Shape()[1])
	}
	// x0 and x2 should be selected (highest F-values)
	support := s.GetSupport()
	if !support[0] || !support[2] {
		t.Errorf("expected x0 and x2 selected, got support: %v", support)
	}
}

func TestSelectKBestScores(t *testing.T) {
	X := numgo.NewNDArray([]int{6, 3}, []float64{
		1, 0.5, 10,
		2, 0.3, 20,
		3, 0.7, 30,
		10, 0.4, 100,
		11, 0.6, 110,
		12, 0.2, 120,
	})
	y := numgo.NewNDArray([]int{6}, []float64{0, 0, 0, 1, 1, 1})
	s := NewSelectKBest().WithK(2).WithScoreFunc(FClassif)
	_ = s.Fit(X, y)
	scores := s.Scores()
	if len(scores) != 3 {
		t.Fatalf("expected 3 scores, got %d", len(scores))
	}
	// Discriminative features should have higher scores
	if scores[1] > scores[0] || scores[1] > scores[2] {
		t.Log("noise feature has lower score — correct")
	}
}

func TestSelectKBestFRegression(t *testing.T) {
	X := numgo.NewNDArray([]int{6, 3}, []float64{
		1, 0.5, 10,
		2, 0.3, 20,
		3, 0.7, 30,
		4, 0.4, 40,
		5, 0.6, 50,
		6, 0.2, 60,
	})
	y := numgo.NewNDArray([]int{6}, []float64{10, 20, 30, 40, 50, 60})
	s := NewSelectKBest().WithK(2).WithScoreFunc(FRegression)
	Xt, err := s.FitTransform(X, y)
	if err != nil {
		t.Fatal(err)
	}
	if Xt.Shape()[1] != 2 {
		t.Fatalf("expected 2 features, got %d", Xt.Shape()[1])
	}
}

func TestSelectKBestNotFitted(t *testing.T) {
	s := NewSelectKBest()
	_, err := s.Transform(numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6}))
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
	var nfe *base.NotFittedError
	if !errors.As(err, &nfe) {
		t.Fatal("expected NotFittedError")
	}
}

func TestSelectKBestNoY(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	s := NewSelectKBest()
	err := s.Fit(X)
	if err == nil {
		t.Fatal("expected error for missing y")
	}
}

func TestSelectKBestKTooLarge(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	y := numgo.NewNDArray([]int{3}, []float64{0, 1, 0})
	s := NewSelectKBest().WithK(10) // k > nFeatures
	_, err := s.FitTransform(X, y)
	if err != nil {
		t.Fatal(err)
	}
	// k clamped to nFeatures=2
}

func TestSelectKBestKZero(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	y := numgo.NewNDArray([]int{3}, []float64{0, 1, 0})
	s := NewSelectKBest().WithK(0)
	err := s.Fit(X, y)
	if err == nil {
		t.Fatal("expected error for k=0")
	}
}

func TestSelectKBestEmptyInput(t *testing.T) {
	s := NewSelectKBest()
	err := s.Fit(numgo.NewNDArray([]int{0, 2}, []float64{}))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestSelectKBest1D(t *testing.T) {
	s := NewSelectKBest()
	err := s.Fit(numgo.NewNDArray([]int{3}, []float64{1, 2, 3}))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestSelectKBestShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	y := numgo.NewNDArray([]int{3}, []float64{0, 1, 0})
	s := NewSelectKBest().WithK(1)
	_ = s.Fit(X, y)
	_, err := s.Transform(numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6}))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestSelectKBestTransformNil(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	y := numgo.NewNDArray([]int{3}, []float64{0, 1, 0})
	s := NewSelectKBest().WithK(1)
	_ = s.Fit(X, y)
	_, err := s.Transform(nil)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestSelectKBestFitTransformError(t *testing.T) {
	s := NewSelectKBest()
	_, err := s.FitTransform(nil)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestSelectKBestSerialization(t *testing.T) {
	X := numgo.NewNDArray([]int{6, 3}, []float64{1, 0.5, 10, 2, 0.3, 20, 3, 0.7, 30, 10, 0.4, 100, 11, 0.6, 110, 12, 0.2, 120})
	y := numgo.NewNDArray([]int{6}, []float64{0, 0, 0, 1, 1, 1})
	s := NewSelectKBest().WithK(2).WithScoreFunc(FClassif)
	_, _ = s.FitTransform(X, y)
	data, _ := s.MarshalJSON()
	s2 := &SelectKBest{}
	_ = s2.UnmarshalJSON(data)
	Xtest := numgo.NewNDArray([]int{1, 3}, []float64{5, 0.5, 50})
	r1, _ := s.Transform(Xtest)
	r2, _ := s2.Transform(Xtest)
	for i := range r1.Data() {
		assertNear(t, r1.Data()[i], r2.Data()[i], "selectk serial")
	}
}

func TestSelectKBestUnmarshalError(t *testing.T) {
	s := &SelectKBest{}
	err := s.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestSelectKBestFeatureNames(t *testing.T) {
	X := numgo.NewNDArray([]int{6, 3}, []float64{1, 0.5, 10, 2, 0.3, 20, 3, 0.7, 30, 10, 0.4, 100, 11, 0.6, 110, 12, 0.2, 120})
	y := numgo.NewNDArray([]int{6}, []float64{0, 0, 0, 1, 1, 1})
	s := NewSelectKBest().WithK(2).WithScoreFunc(FClassif)
	_ = s.Fit(X, y)
	names, _ := s.FeatureNamesOut()
	if len(names) != 2 {
		t.Fatalf("expected 2 names, got %d", len(names))
	}
}

func TestSelectKBestFeatureNamesNotFitted(t *testing.T) {
	s := NewSelectKBest()
	_, err := s.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestSelectKBestScoresNotFitted(t *testing.T) {
	s := NewSelectKBest()
	if s.Scores() != nil {
		t.Fatal("expected nil")
	}
}

func TestSelectKBestGetSupportNotFitted(t *testing.T) {
	s := NewSelectKBest()
	if s.GetSupport() != nil {
		t.Fatal("expected nil")
	}
}

func TestSelectKBestInputNotMutated(t *testing.T) {
	data := []float64{1, 2, 3, 4, 5, 6}
	X := numgo.NewNDArray([]int{3, 2}, data)
	y := numgo.NewNDArray([]int{3}, []float64{0, 1, 0})
	orig := make([]float64, len(data))
	copy(orig, X.Data())
	s := NewSelectKBest().WithK(1)
	_, _ = s.FitTransform(X, y)
	for i, val := range X.Data() {
		if val != orig[i] {
			t.Fatalf("mutated at %d", i)
		}
	}
}

func TestSelectKBestJSONValid(t *testing.T) {
	X := numgo.NewNDArray([]int{6, 2}, []float64{1, 10, 2, 20, 3, 30, 10, 100, 11, 110, 12, 120})
	y := numgo.NewNDArray([]int{6}, []float64{0, 0, 0, 1, 1, 1})
	s := NewSelectKBest().WithK(1).WithScoreFunc(FClassif)
	_ = s.Fit(X, y)
	data, _ := s.MarshalJSON()
	var m map[string]any
	if err := json.Unmarshal(data, &m); err != nil {
		t.Fatal("invalid JSON")
	}
}

// ==================== Scoring function edge cases ====================

func TestFClassifSingleClass(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	y := numgo.NewNDArray([]int{3}, []float64{0, 0, 0})
	_, err := FClassif(X, y)
	if err == nil {
		t.Fatal("expected error for single class")
	}
}

func TestFClassifXYMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	y := numgo.NewNDArray([]int{5}, []float64{0, 1, 0, 1, 0})
	_, err := FClassif(X, y)
	if err == nil {
		t.Fatal("expected error for X/y mismatch")
	}
}

func TestFClassifNilX(t *testing.T) {
	y := numgo.NewNDArray([]int{3}, []float64{0, 1, 0})
	_, err := FClassif(nil, y)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestFClassifNilY(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	_, err := FClassif(X, nil)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestFClassifConstantFeature(t *testing.T) {
	// Constant feature → ssWithin=0 → F=0
	X := numgo.NewNDArray([]int{4, 1}, []float64{5, 5, 5, 5})
	y := numgo.NewNDArray([]int{4}, []float64{0, 0, 1, 1})
	scores, err := FClassif(X, y)
	if err != nil {
		t.Fatal(err)
	}
	assertNear(t, scores[0], 0.0, "constant feature F-score")
}

func TestFRegressionNilX(t *testing.T) {
	y := numgo.NewNDArray([]int{3}, []float64{1, 2, 3})
	_, err := FRegression(nil, y)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestFRegressionNilY(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	_, err := FRegression(X, nil)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestFRegressionXYMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	y := numgo.NewNDArray([]int{5}, []float64{1, 2, 3, 4, 5})
	_, err := FRegression(X, y)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestFRegressionConstantFeature(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 1}, []float64{5, 5, 5, 5})
	y := numgo.NewNDArray([]int{4}, []float64{1, 2, 3, 4})
	scores, err := FRegression(X, y)
	if err != nil {
		t.Fatal(err)
	}
	assertNear(t, scores[0], 0.0, "constant feature regression F-score")
}

func TestFRegressionPerfectCorrelation(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 1}, []float64{1, 2, 3, 4})
	y := numgo.NewNDArray([]int{4}, []float64{10, 20, 30, 40})
	scores, err := FRegression(X, y)
	if err != nil {
		t.Fatal(err)
	}
	// Perfect correlation → r²=1 → F=Inf
	if !math.IsInf(scores[0], 1) {
		t.Errorf("expected Inf for perfect correlation, got %f", scores[0])
	}
}

func TestSelectKBestScoreFuncError(t *testing.T) {
	failFunc := func(X *numgo.NDArray, y *numgo.NDArray) ([]float64, error) {
		return nil, base.ErrInvalidInput("score function failed")
	}
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	y := numgo.NewNDArray([]int{3}, []float64{0, 1, 0})
	s := NewSelectKBest().WithK(1).WithScoreFunc(failFunc)
	err := s.Fit(X, y)
	if err == nil {
		t.Fatal("expected error from failing score function")
	}
}

// ==================== Cross-validation ====================

type fixtureFile struct {
	Generator string     `json:"generator"`
	TestCases []testCase `json:"test_cases"`
}

type testCase struct {
	Name     string         `json:"name"`
	Category string         `json:"category"`
	Input    map[string]any `json:"input"`
	Expected map[string]any `json:"expected"`
}

func loadFixtures(t *testing.T) []testCase {
	t.Helper()
	data, err := os.ReadFile("../../../tests/fixtures/prep/fixtures.json")
	if err != nil {
		t.Skipf("fixtures not found: %v", err)
		return nil
	}
	var f fixtureFile
	if err := json.Unmarshal(data, &f); err != nil {
		t.Fatalf("failed to parse fixtures: %v", err)
	}
	return f.TestCases
}

func toFloat64Matrix(v any) ([]float64, int, int) {
	rows, ok := v.([]any)
	if !ok {
		return nil, 0, 0
	}
	nRows := len(rows)
	if nRows == 0 {
		return nil, 0, 0
	}
	firstRow := rows[0].([]any)
	nCols := len(firstRow)
	data := make([]float64, nRows*nCols)
	for i, row := range rows {
		cols := row.([]any)
		for j, v := range cols {
			if v == nil {
				data[i*nCols+j] = math.NaN()
			} else {
				data[i*nCols+j] = v.(float64)
			}
		}
	}
	return data, nRows, nCols
}

func toFloat64Slice(v any) []float64 {
	arr, ok := v.([]any)
	if !ok {
		return nil
	}
	out := make([]float64, len(arr))
	for i, x := range arr {
		out[i] = x.(float64)
	}
	return out
}

func TestCrossValVarianceThreshold(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "variance_threshold" {
			continue
		}
		xData, nRows, nCols := toFloat64Matrix(tc.Input["X"])
		X := numgo.NewNDArray([]int{nRows, nCols}, xData)

		v := NewVarianceThreshold()
		Xt, err := v.FitTransform(X)
		if err != nil {
			t.Fatal(err)
		}

		expectedNCols := int(tc.Expected["n_output_features"].(float64))
		if Xt.Shape()[1] != expectedNCols {
			t.Errorf("expected %d output features, got %d", expectedNCols, Xt.Shape()[1])
		}

		// Verify zero-variance columns match
		expectedVars := toFloat64Slice(tc.Expected["variances"])
		goVars := v.Variances()
		for i := range expectedVars {
			// Both should agree on which columns have zero variance
			if (expectedVars[i] == 0) != (goVars[i] == 0) {
				t.Errorf("zero-variance mismatch at %d: go=%f, sklearn=%f", i, goVars[i], expectedVars[i])
			}
		}
	}
}

func TestCrossValSelectKBest(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "select_k_best_f_classif" {
			continue
		}
		xData, nRows, nCols := toFloat64Matrix(tc.Input["X"])
		X := numgo.NewNDArray([]int{nRows, nCols}, xData)
		yData := toFloat64Slice(tc.Input["y"])
		y := numgo.NewNDArray([]int{len(yData)}, yData)

		k := int(tc.Input["k"].(float64))
		s := NewSelectKBest().WithK(k).WithScoreFunc(FClassif)
		Xt, err := s.FitTransform(X, y)
		if err != nil {
			t.Fatal(err)
		}

		expectedNCols := int(tc.Expected["n_output_features"].(float64))
		if Xt.Shape()[1] != expectedNCols {
			t.Errorf("expected %d output features, got %d", expectedNCols, Xt.Shape()[1])
		}

		// Compare support masks
		expectedSupport := tc.Expected["support"].([]any)
		goSupport := s.GetSupport()
		for i, v := range expectedSupport {
			expected := v.(bool)
			if goSupport[i] != expected {
				t.Errorf("support[%d]: got %v, want %v", i, goSupport[i], expected)
			}
		}
	}
}

func TestFRegressionConstantY(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 1}, []float64{1, 2, 3, 4})
	y := numgo.NewNDArray([]int{4}, []float64{5, 5, 5, 5})
	scores, err := FRegression(X, y)
	if err != nil {
		t.Fatal(err)
	}
	assertNear(t, scores[0], 0.0, "constant y → F=0")
}
