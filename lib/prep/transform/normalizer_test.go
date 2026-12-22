package transform

import (
	"encoding/json"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// --- Compile-time interface assertions ---

var _ base.FitTransformer = (*Normalizer)(nil)
var _ base.FeatureNameProvider = (*Normalizer)(nil)
var _ base.Serializable = (*Normalizer)(nil)

// ==================== Named test plan items ====================

func TestNormalizerL2(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 3}, []float64{
		3, 4, 0,
		1, 0, 0,
		0, 0, 5,
	})
	n := NewNormalizer() // default L2
	Xt, err := n.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	nCols := 3
	for i := 0; i < 3; i++ {
		sumSq := 0.0
		for j := 0; j < nCols; j++ {
			sumSq += data[i*nCols+j] * data[i*nCols+j]
		}
		norm := math.Sqrt(sumSq)
		assertNear(t, norm, 1.0, "row "+itoa(i)+" L2 norm")
	}
	// Row 0: [3,4,0] → norm=5 → [0.6, 0.8, 0]
	assertNear(t, data[0], 0.6, "row0 col0")
	assertNear(t, data[1], 0.8, "row0 col1")
}

func TestNormalizerL1(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 3}, []float64{
		3, 4, 0,
		1, 0, 0,
		0, -2, 5,
	})
	n := NewNormalizer().WithNorm(NormL1)
	Xt, err := n.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	nCols := 3
	for i := 0; i < 3; i++ {
		sumAbs := 0.0
		for j := 0; j < nCols; j++ {
			sumAbs += math.Abs(data[i*nCols+j])
		}
		assertNear(t, sumAbs, 1.0, "row "+itoa(i)+" L1 norm")
	}
}

func TestNormalizerMax(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 3}, []float64{
		3, -4, 0,
		1, 0, 0,
		0, 2, -5,
	})
	n := NewNormalizer().WithNorm(NormMax)
	Xt, err := n.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	nCols := 3
	for i := 0; i < 3; i++ {
		maxAbs := 0.0
		for j := 0; j < nCols; j++ {
			a := math.Abs(data[i*nCols+j])
			if a > maxAbs {
				maxAbs = a
			}
		}
		assertNear(t, maxAbs, 1.0, "row "+itoa(i)+" max norm")
	}
}

func TestNormalizerZeroRow(t *testing.T) {
	X := numgo.NewNDArray([]int{2, 3}, []float64{
		0, 0, 0,
		3, 4, 0,
	})
	n := NewNormalizer()
	Xt, err := n.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	// Row 0: all zeros → stays all zeros (no division by zero)
	for j := 0; j < 3; j++ {
		assertNear(t, data[j], 0.0, "zero row col "+itoa(j))
		if math.IsNaN(data[j]) || math.IsInf(data[j], 0) {
			t.Fatalf("NaN/Inf in zero row at col %d", j)
		}
	}
	// Row 1: [3,4,0] → normalized
	sumSq := 0.0
	for j := 0; j < 3; j++ {
		sumSq += data[3+j] * data[3+j]
	}
	assertNear(t, math.Sqrt(sumSq), 1.0, "row 1 L2 norm")
}

func TestNormalizerZeroRowL1(t *testing.T) {
	X := numgo.NewNDArray([]int{1, 3}, []float64{0, 0, 0})
	n := NewNormalizer().WithNorm(NormL1)
	Xt, err := n.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range Xt.Data() {
		assertNear(t, v, 0.0, "zero row L1")
	}
}

func TestNormalizerZeroRowMax(t *testing.T) {
	X := numgo.NewNDArray([]int{1, 3}, []float64{0, 0, 0})
	n := NewNormalizer().WithNorm(NormMax)
	Xt, err := n.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range Xt.Data() {
		assertNear(t, v, 0.0, "zero row max")
	}
}

func TestNormalizerStateless(t *testing.T) {
	// Transform works without calling Fit first
	X := numgo.NewNDArray([]int{2, 3}, []float64{3, 4, 0, 1, 0, 0})
	n := NewNormalizer()
	Xt, err := n.Transform(X) // no Fit
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	// Row 0: [3,4,0] → norm=5 → [0.6, 0.8, 0]
	assertNear(t, data[0], 0.6, "stateless row0 col0")
	assertNear(t, data[1], 0.8, "stateless row0 col1")
}

func TestNormalizerSingleFeature(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 1}, []float64{3, -5, 0, 1})
	n := NewNormalizer()
	Xt, err := n.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	// Single column L2: each value / |value| = ±1 or 0
	assertNear(t, data[0], 1.0, "single feature positive")
	assertNear(t, data[1], -1.0, "single feature negative")
	assertNear(t, data[2], 0.0, "single feature zero")
	assertNear(t, data[3], 1.0, "single feature small positive")
}

func TestNormalizerInputNotMutated(t *testing.T) {
	data := []float64{3, 4, 0, 1, 0, 0}
	X := numgo.NewNDArray([]int{2, 3}, data)
	origData := make([]float64, len(data))
	copy(origData, X.Data())

	n := NewNormalizer()
	_, _ = n.FitTransform(X)

	for i, v := range X.Data() {
		if v != origData[i] {
			t.Fatalf("input mutated at %d", i)
		}
	}
}

func TestNormalizerSerialization(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{3, 4, 1, 0, 0, 5})
	n := NewNormalizer().WithNorm(NormL1)
	_, _ = n.FitTransform(X)

	data, err := n.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}

	n2 := &Normalizer{}
	if err := n2.UnmarshalJSON(data); err != nil {
		t.Fatal(err)
	}

	Xtest := numgo.NewNDArray([]int{2, 2}, []float64{10, 20, 5, 5})
	r1, _ := n.Transform(Xtest)
	r2, _ := n2.Transform(Xtest)
	d1, d2 := r1.Data(), r2.Data()
	for i := range d1 {
		assertNear(t, d1[i], d2[i], "serialization at "+itoa(i))
	}
}

// ==================== Additional coverage tests ====================

func TestNormalizerEmptyInput(t *testing.T) {
	X := numgo.NewNDArray([]int{0, 2}, []float64{})
	n := NewNormalizer()
	err := n.Fit(X)
	if err == nil {
		t.Fatal("expected error for empty input")
	}
}

func TestNormalizer1DInput(t *testing.T) {
	X := numgo.NewNDArray([]int{3}, []float64{1, 2, 3})
	n := NewNormalizer()
	err := n.Fit(X)
	if err == nil {
		t.Fatal("expected error for 1D")
	}
}

func TestNormalizerTransform1D(t *testing.T) {
	X := numgo.NewNDArray([]int{3}, []float64{1, 2, 3})
	n := NewNormalizer()
	_, err := n.Transform(X)
	if err == nil {
		t.Fatal("expected error for 1D transform")
	}
}

func TestNormalizerTransformNil(t *testing.T) {
	n := NewNormalizer()
	_, err := n.Transform(nil)
	if err == nil {
		t.Fatal("expected error for nil")
	}
}

func TestNormalizerFitTransformError(t *testing.T) {
	n := NewNormalizer()
	_, err := n.FitTransform(nil)
	if err == nil {
		t.Fatal("expected error for nil")
	}
}

func TestNormalizerUnmarshalError(t *testing.T) {
	n := &Normalizer{}
	err := n.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestNormalizerJSONValid(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	n := NewNormalizer()
	_ = n.Fit(X)
	data, _ := n.MarshalJSON()
	var v map[string]any
	if err := json.Unmarshal(data, &v); err != nil {
		t.Fatal("invalid JSON")
	}
}

func TestNormalizerFeatureNames(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	n := NewNormalizer()
	_ = n.Fit(X)
	names, err := n.FeatureNamesOut()
	if err != nil {
		t.Fatal(err)
	}
	if len(names) != 2 {
		t.Fatalf("expected 2 names, got %d", len(names))
	}
}

func TestNormalizerFeatureNamesNotFitted(t *testing.T) {
	n := NewNormalizer()
	_, err := n.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestNormalizerFeatureNamesAfterStatelessTransform(t *testing.T) {
	// Transform without Fit → nFeatures should be set
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	n := NewNormalizer()
	_, _ = n.Transform(X) // stateless
	names, err := n.FeatureNamesOut()
	if err != nil {
		t.Fatal(err)
	}
	if len(names) != 2 {
		t.Fatalf("expected 2 names after stateless transform, got %d", len(names))
	}
}

// ==================== Cross-validation ====================

func TestCrossValNormalizerL2(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "normalizer_l2" {
			continue
		}
		xData, nRows, nCols := toFloat64Matrix(tc.Input["X"])
		X := numgo.NewNDArray([]int{nRows, nCols}, xData)
		n := NewNormalizer().WithNorm(NormL2)
		Xt, err := n.FitTransform(X)
		if err != nil {
			t.Fatal(err)
		}
		expectedData, _, _ := toFloat64Matrix(tc.Expected["transformed"])
		assertMatrixNear(t, Xt.Data(), expectedData, "Normalizer L2 cross-val")
	}
}

func TestCrossValNormalizerL1(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "normalizer_l1" {
			continue
		}
		xData, nRows, nCols := toFloat64Matrix(tc.Input["X"])
		X := numgo.NewNDArray([]int{nRows, nCols}, xData)
		n := NewNormalizer().WithNorm(NormL1)
		Xt, err := n.FitTransform(X)
		if err != nil {
			t.Fatal(err)
		}
		expectedData, _, _ := toFloat64Matrix(tc.Expected["transformed"])
		assertMatrixNear(t, Xt.Data(), expectedData, "Normalizer L1 cross-val")
	}
}

func TestCrossValNormalizerMax(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "normalizer_max" {
			continue
		}
		xData, nRows, nCols := toFloat64Matrix(tc.Input["X"])
		X := numgo.NewNDArray([]int{nRows, nCols}, xData)
		n := NewNormalizer().WithNorm(NormMax)
		Xt, err := n.FitTransform(X)
		if err != nil {
			t.Fatal(err)
		}
		expectedData, _, _ := toFloat64Matrix(tc.Expected["transformed"])
		assertMatrixNear(t, Xt.Data(), expectedData, "Normalizer Max cross-val")
	}
}
