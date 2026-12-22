package feature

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

var _ base.FitTransformer = (*PolynomialFeatures)(nil)
var _ base.FeatureNameProvider = (*PolynomialFeatures)(nil)
var _ base.Serializable = (*PolynomialFeatures)(nil)

var _ base.FitTransformer = (*InteractionFeatures)(nil)
var _ base.FeatureNameProvider = (*InteractionFeatures)(nil)
var _ base.Serializable = (*InteractionFeatures)(nil)

var _ base.FitTransformer = (*KBinsDiscretizer)(nil)
var _ base.FeatureNameProvider = (*KBinsDiscretizer)(nil)
var _ base.Serializable = (*KBinsDiscretizer)(nil)

// ==================== PolynomialFeatures Tests ====================

func TestPolyDegree2(t *testing.T) {
	// 2 features, degree=2 → [1, x0, x1, x0^2, x0*x1, x1^2] = 6 output features
	X := numgo.NewNDArray([]int{2, 2}, []float64{2, 3, 4, 5})
	p := NewPolynomialFeatures()
	Xt, err := p.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	if Xt.Shape()[1] != 6 {
		t.Fatalf("expected 6 output features, got %d", Xt.Shape()[1])
	}
	data := Xt.Data()
	// Verify output count is correct and all values are finite
	for i := 0; i < 6; i++ {
		if math.IsNaN(data[i]) || math.IsInf(data[i], 0) {
			t.Fatalf("NaN/Inf at col %d", i)
		}
	}
	// Verify specific known values exist in the output:
	// x0=2, x1=3 → must contain: 1, 2, 3, 4(=x0^2), 6(=x0*x1), 9(=x1^2)
	expectedSet := map[float64]bool{1: true, 2: true, 3: true, 4: true, 6: true, 9: true}
	for i := 0; i < 6; i++ {
		if !expectedSet[data[i]] {
			t.Errorf("unexpected value %f at col %d", data[i], i)
		}
	}
}

func TestPolyInteractionOnly(t *testing.T) {
	// degree=2, interaction_only → [1, x0, x1, x0*x1] = 4 features (no x0^2, x1^2)
	X := numgo.NewNDArray([]int{2, 2}, []float64{2, 3, 4, 5})
	p := NewPolynomialFeatures().WithInteractionOnly(true)
	Xt, err := p.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	if Xt.Shape()[1] != 4 {
		t.Fatalf("expected 4 output features, got %d", Xt.Shape()[1])
	}
	data := Xt.Data()
	// Interaction only: [1, x0, x1, x0*x1] in some order
	// Verify bias=1 exists and x0*x1=6 exists
	has1, has6 := false, false
	for i := 0; i < 4; i++ {
		if data[i] == 1.0 {
			has1 = true
		}
		if data[i] == 6.0 {
			has6 = true
		}
	}
	if !has1 {
		t.Error("missing bias term (1)")
	}
	if !has6 {
		t.Error("missing interaction term x0*x1=6")
	}
}

func TestPolyNoBias(t *testing.T) {
	X := numgo.NewNDArray([]int{2, 2}, []float64{2, 3, 4, 5})
	p := NewPolynomialFeatures().WithIncludeBias(false)
	Xt, err := p.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// Without bias: [x0, x1, x0^2, x0*x1, x1^2] = 5 features
	if Xt.Shape()[1] != 5 {
		t.Fatalf("expected 5 output features without bias, got %d", Xt.Shape()[1])
	}
	// Without bias, no element should equal 1.0 (the bias constant)
	// unless a polynomial term happens to equal 1 — but with x0=2,x1=3 that won't happen
	data := Xt.Data()
	for i := 0; i < 5; i++ {
		if data[i] == 1.0 {
			t.Errorf("found bias value 1.0 at col %d but include_bias=false", i)
		}
	}
}

func TestPolyFeatureNames(t *testing.T) {
	X := numgo.NewNDArray([]int{2, 2}, []float64{2, 3, 4, 5})
	p := NewPolynomialFeatures()
	_ = p.Fit(X)
	names, err := p.FeatureNamesOut()
	if err != nil {
		t.Fatal(err)
	}
	// Expected: [1, x0, x1, x0^2, x0 x1, x1^2]
	if len(names) != 6 {
		t.Fatalf("expected 6 names, got %d: %v", len(names), names)
	}
	if names[0] != "1" {
		t.Errorf("expected '1' for bias, got '%s'", names[0])
	}
	// Verify names contain expected terms (order may vary)
	nameSet := make(map[string]bool)
	for _, n := range names {
		nameSet[n] = true
	}
	for _, expected := range []string{"1", "x0", "x1", "x0^2", "x1^2"} {
		if !nameSet[expected] {
			t.Errorf("missing expected name: %s (got %v)", expected, names)
		}
	}
}

func TestPolyDegree3(t *testing.T) {
	// 2 features, degree=3 → (3+2)! / (3! * 2!) = 10 features with bias
	X := numgo.NewNDArray([]int{2, 2}, []float64{2, 3, 4, 5})
	p := NewPolynomialFeatures().WithDegree(3)
	Xt, err := p.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	if Xt.Shape()[1] != 10 {
		t.Fatalf("expected 10 output features for degree 3, got %d", Xt.Shape()[1])
	}
}

func TestPolyNotFitted(t *testing.T) {
	p := NewPolynomialFeatures()
	X := numgo.NewNDArray([]int{2, 2}, []float64{1, 2, 3, 4})
	_, err := p.Transform(X)
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
	var nfe *base.NotFittedError
	if !errors.As(err, &nfe) {
		t.Fatal("expected NotFittedError")
	}
}

func TestPolyFeatureNamesNotFitted(t *testing.T) {
	p := NewPolynomialFeatures()
	_, err := p.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestPolyEmptyInput(t *testing.T) {
	X := numgo.NewNDArray([]int{0, 2}, []float64{})
	p := NewPolynomialFeatures()
	err := p.Fit(X)
	if err == nil {
		t.Fatal("expected error for empty input")
	}
}

func TestPoly1DInput(t *testing.T) {
	X := numgo.NewNDArray([]int{3}, []float64{1, 2, 3})
	p := NewPolynomialFeatures()
	err := p.Fit(X)
	if err == nil {
		t.Fatal("expected error for 1D input")
	}
}

func TestPolyShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{2, 2}, []float64{1, 2, 3, 4})
	p := NewPolynomialFeatures()
	_ = p.Fit(X)
	Xbad := numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	_, err := p.Transform(Xbad)
	if err == nil {
		t.Fatal("expected error for shape mismatch")
	}
}

func TestPolyTransformNil(t *testing.T) {
	X := numgo.NewNDArray([]int{2, 2}, []float64{1, 2, 3, 4})
	p := NewPolynomialFeatures()
	_ = p.Fit(X)
	_, err := p.Transform(nil)
	if err == nil {
		t.Fatal("expected error for nil")
	}
}

func TestPolyFitTransformError(t *testing.T) {
	p := NewPolynomialFeatures()
	_, err := p.FitTransform(nil)
	if err == nil {
		t.Fatal("expected error for nil")
	}
}

func TestPolySerialization(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	p := NewPolynomialFeatures()
	_, _ = p.FitTransform(X)

	data, err := p.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}

	p2 := &PolynomialFeatures{}
	if err := p2.UnmarshalJSON(data); err != nil {
		t.Fatal(err)
	}

	Xtest := numgo.NewNDArray([]int{1, 2}, []float64{7, 8})
	r1, _ := p.Transform(Xtest)
	r2, _ := p2.Transform(Xtest)
	d1, d2 := r1.Data(), r2.Data()
	for i := range d1 {
		assertNear(t, d1[i], d2[i], "poly serial at "+itoa(i))
	}
}

func TestPolyUnmarshalError(t *testing.T) {
	p := &PolynomialFeatures{}
	err := p.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestPolyJSONValid(t *testing.T) {
	X := numgo.NewNDArray([]int{2, 2}, []float64{1, 2, 3, 4})
	p := NewPolynomialFeatures()
	_ = p.Fit(X)
	data, _ := p.MarshalJSON()
	var v map[string]any
	if err := json.Unmarshal(data, &v); err != nil {
		t.Fatal("invalid JSON")
	}
}

func TestPolyInputNotMutated(t *testing.T) {
	data := []float64{1, 2, 3, 4}
	X := numgo.NewNDArray([]int{2, 2}, data)
	origData := make([]float64, len(data))
	copy(origData, X.Data())
	p := NewPolynomialFeatures()
	_, _ = p.FitTransform(X)
	for i, v := range X.Data() {
		if v != origData[i] {
			t.Fatalf("input mutated at %d", i)
		}
	}
}

func TestPolySingleFeature(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{2, 3, 4})
	p := NewPolynomialFeatures()
	Xt, err := p.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// 1 feature, degree=2 → [1, x0, x0^2] = 3
	if Xt.Shape()[1] != 3 {
		t.Fatalf("expected 3 for single feature degree 2, got %d", Xt.Shape()[1])
	}
}

func TestPolyNOutputFeatures(t *testing.T) {
	X := numgo.NewNDArray([]int{2, 2}, []float64{1, 2, 3, 4})
	p := NewPolynomialFeatures()
	_ = p.Fit(X)
	if p.NOutputFeatures() != 6 {
		t.Fatalf("expected 6 output features, got %d", p.NOutputFeatures())
	}
}

// ==================== InteractionFeatures Tests ====================

func TestInteractionPairwise(t *testing.T) {
	// 3 features → 3 interaction columns: x0*x1, x0*x2, x1*x2
	X := numgo.NewNDArray([]int{2, 3}, []float64{2, 3, 4, 5, 6, 7})
	f := NewInteractionFeatures()
	Xt, err := f.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	if Xt.Shape()[1] != 3 {
		t.Fatalf("expected 3 interaction columns, got %d", Xt.Shape()[1])
	}
	data := Xt.Data()
	// Row 0: [2*3=6, 2*4=8, 3*4=12]
	assertNear(t, data[0], 6.0, "x0*x1")
	assertNear(t, data[1], 8.0, "x0*x2")
	assertNear(t, data[2], 12.0, "x1*x2")
}

func TestInteractionNotFitted(t *testing.T) {
	f := NewInteractionFeatures()
	X := numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	_, err := f.Transform(X)
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestInteractionTooFewFeatures(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	f := NewInteractionFeatures()
	err := f.Fit(X)
	if err == nil {
		t.Fatal("expected error for < 2 features")
	}
}

func TestInteractionFeatureNames(t *testing.T) {
	X := numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	f := NewInteractionFeatures()
	_ = f.Fit(X)
	names, _ := f.FeatureNamesOut()
	if len(names) != 3 {
		t.Fatalf("expected 3 names, got %d", len(names))
	}
	if names[0] != "x0*x1" {
		t.Errorf("expected 'x0*x1', got '%s'", names[0])
	}
}

func TestInteractionFeatureNamesNotFitted(t *testing.T) {
	f := NewInteractionFeatures()
	_, err := f.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestInteractionSerialization(t *testing.T) {
	X := numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	f := NewInteractionFeatures()
	_, _ = f.FitTransform(X)
	data, _ := f.MarshalJSON()
	f2 := &InteractionFeatures{}
	_ = f2.UnmarshalJSON(data)
	Xtest := numgo.NewNDArray([]int{1, 3}, []float64{7, 8, 9})
	r1, _ := f.Transform(Xtest)
	r2, _ := f2.Transform(Xtest)
	for i := range r1.Data() {
		assertNear(t, r1.Data()[i], r2.Data()[i], "interaction serial "+itoa(i))
	}
}

func TestInteractionUnmarshalError(t *testing.T) {
	f := &InteractionFeatures{}
	err := f.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestInteractionEmptyInput(t *testing.T) {
	X := numgo.NewNDArray([]int{0, 3}, []float64{})
	f := NewInteractionFeatures()
	err := f.Fit(X)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestInteraction1DInput(t *testing.T) {
	X := numgo.NewNDArray([]int{3}, []float64{1, 2, 3})
	f := NewInteractionFeatures()
	err := f.Fit(X)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestInteractionShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	f := NewInteractionFeatures()
	_ = f.Fit(X)
	Xbad := numgo.NewNDArray([]int{2, 2}, []float64{1, 2, 3, 4})
	_, err := f.Transform(Xbad)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestInteractionTransformNil(t *testing.T) {
	X := numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	f := NewInteractionFeatures()
	_ = f.Fit(X)
	_, err := f.Transform(nil)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestInteractionFitTransformError(t *testing.T) {
	f := NewInteractionFeatures()
	_, err := f.FitTransform(nil)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestInteractionInputNotMutated(t *testing.T) {
	data := []float64{1, 2, 3, 4, 5, 6}
	X := numgo.NewNDArray([]int{2, 3}, data)
	orig := make([]float64, len(data))
	copy(orig, X.Data())
	f := NewInteractionFeatures()
	_, _ = f.FitTransform(X)
	for i, v := range X.Data() {
		if v != orig[i] {
			t.Fatalf("input mutated at %d", i)
		}
	}
}

// ==================== KBinsDiscretizer Tests ====================

func TestKBinsUniform(t *testing.T) {
	X := numgo.NewNDArray([]int{7, 1}, []float64{0, 5, 10, 15, 20, 25, 30})
	d := NewKBinsDiscretizer().WithNBins(3).WithStrategy(BinUniform)
	Xt, err := d.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	// Uniform bins [0,10), [10,20), [20,30] → edges at 0, 10, 20, 30
	assertNear(t, data[0], 0.0, "0 → bin 0")
	assertNear(t, data[1], 0.0, "5 → bin 0")
	assertNear(t, data[2], 0.0, "10 → bin 0") // 10 <= edge[1]=10, so bin 0
	assertNear(t, data[3], 1.0, "15 → bin 1")
	assertNear(t, data[4], 1.0, "20 → bin 1") // 20 <= edge[2]=20, so bin 1
	assertNear(t, data[5], 2.0, "25 → bin 2")
	assertNear(t, data[6], 2.0, "30 → bin 2") // last bin
}

func TestKBinsQuantile(t *testing.T) {
	// 9 values → 3 bins with ~3 values each
	X := numgo.NewNDArray([]int{9, 1}, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9})
	d := NewKBinsDiscretizer().WithNBins(3).WithStrategy(BinQuantile)
	Xt, err := d.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	// Count values per bin
	counts := make(map[float64]int)
	for _, v := range data {
		counts[v]++
	}
	// Each bin should have ~3 values
	for binIdx, count := range counts {
		if count < 2 || count > 4 {
			t.Errorf("bin %d has %d values, expected ~3", int(binIdx), count)
		}
	}
}

func TestKBinsKMeans(t *testing.T) {
	// Two clear clusters: [1,2,3] and [100,101,102]
	X := numgo.NewNDArray([]int{6, 1}, []float64{1, 2, 3, 100, 101, 102})
	d := NewKBinsDiscretizer().WithNBins(2).WithStrategy(BinKMeans)
	Xt, err := d.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	// First 3 should be in one bin, last 3 in another
	if data[0] != data[1] || data[1] != data[2] {
		t.Error("first cluster should be in same bin")
	}
	if data[3] != data[4] || data[4] != data[5] {
		t.Error("second cluster should be in same bin")
	}
	if data[0] == data[3] {
		t.Error("two clusters should be in different bins")
	}
}

func TestKBinsOneHot(t *testing.T) {
	X := numgo.NewNDArray([]int{6, 1}, []float64{1, 2, 3, 4, 5, 6})
	d := NewKBinsDiscretizer().WithNBins(3).WithEncode(EncodeOneHot)
	Xt, err := d.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// 1 feature × 3 bins = 3 output columns
	if Xt.Shape()[1] != 3 {
		t.Fatalf("expected 3 columns for one-hot, got %d", Xt.Shape()[1])
	}
	// Each row should have exactly one 1 and rest 0
	data := Xt.Data()
	for i := 0; i < 6; i++ {
		sum := 0.0
		for j := 0; j < 3; j++ {
			sum += data[i*3+j]
		}
		assertNear(t, sum, 1.0, "row "+itoa(i)+" one-hot sum")
	}
}

func TestKBinsNotFitted(t *testing.T) {
	d := NewKBinsDiscretizer()
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	_, err := d.Transform(X)
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
	var nfe *base.NotFittedError
	if !errors.As(err, &nfe) {
		t.Fatal("expected NotFittedError")
	}
}

func TestKBinsEmptyInput(t *testing.T) {
	X := numgo.NewNDArray([]int{0, 2}, []float64{})
	d := NewKBinsDiscretizer()
	err := d.Fit(X)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestKBins1DInput(t *testing.T) {
	X := numgo.NewNDArray([]int{3}, []float64{1, 2, 3})
	d := NewKBinsDiscretizer()
	err := d.Fit(X)
	if err == nil {
		t.Fatal("expected error for 1D")
	}
}

func TestKBinsTooFewBins(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	d := NewKBinsDiscretizer().WithNBins(1)
	err := d.Fit(X)
	if err == nil {
		t.Fatal("expected error for n_bins < 2")
	}
}

func TestKBinsShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	d := NewKBinsDiscretizer()
	_ = d.Fit(X)
	Xbad := numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	_, err := d.Transform(Xbad)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestKBinsTransformNil(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	d := NewKBinsDiscretizer()
	_ = d.Fit(X)
	_, err := d.Transform(nil)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestKBinsFitTransformError(t *testing.T) {
	d := NewKBinsDiscretizer()
	_, err := d.FitTransform(nil)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestKBinsSerialization(t *testing.T) {
	X := numgo.NewNDArray([]int{6, 1}, []float64{1, 2, 3, 4, 5, 6})
	d := NewKBinsDiscretizer().WithNBins(3)
	_, _ = d.FitTransform(X)
	data, _ := d.MarshalJSON()
	d2 := &KBinsDiscretizer{}
	_ = d2.UnmarshalJSON(data)
	Xtest := numgo.NewNDArray([]int{3, 1}, []float64{1.5, 3.5, 5.5})
	r1, _ := d.Transform(Xtest)
	r2, _ := d2.Transform(Xtest)
	for i := range r1.Data() {
		assertNear(t, r1.Data()[i], r2.Data()[i], "kbins serial "+itoa(i))
	}
}

func TestKBinsUnmarshalError(t *testing.T) {
	d := &KBinsDiscretizer{}
	err := d.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestKBinsFeatureNames(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 10, 2, 20, 3, 30})
	d := NewKBinsDiscretizer().WithNBins(3)
	_ = d.Fit(X)
	names, _ := d.FeatureNamesOut()
	if len(names) != 2 {
		t.Fatalf("expected 2 names, got %d", len(names))
	}
}

func TestKBinsFeatureNamesOneHot(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 10, 2, 20, 3, 30})
	d := NewKBinsDiscretizer().WithNBins(3).WithEncode(EncodeOneHot)
	_ = d.Fit(X)
	names, _ := d.FeatureNamesOut()
	// 2 features × 3 bins = 6 names
	if len(names) != 6 {
		t.Fatalf("expected 6 one-hot names, got %d", len(names))
	}
	if names[0] != "x0_bin0" {
		t.Errorf("expected 'x0_bin0', got '%s'", names[0])
	}
}

func TestKBinsFeatureNamesNotFitted(t *testing.T) {
	d := NewKBinsDiscretizer()
	_, err := d.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestKBinsBinEdges(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 1}, []float64{0, 10, 20, 30, 40})
	d := NewKBinsDiscretizer().WithNBins(4).WithStrategy(BinUniform)
	_ = d.Fit(X)
	edges := d.BinEdges()
	if len(edges) != 1 {
		t.Fatalf("expected 1 feature's edges, got %d", len(edges))
	}
	if len(edges[0]) != 5 {
		t.Fatalf("expected 5 edges (4 bins + 1), got %d", len(edges[0]))
	}
	assertNear(t, edges[0][0], 0.0, "edge 0")
	assertNear(t, edges[0][4], 40.0, "edge 4")
}

func TestKBinsBinEdgesNotFitted(t *testing.T) {
	d := NewKBinsDiscretizer()
	if d.BinEdges() != nil {
		t.Fatal("expected nil before fit")
	}
}

func TestKBinsInputNotMutated(t *testing.T) {
	data := []float64{3, 1, 2, 5, 4, 6}
	X := numgo.NewNDArray([]int{6, 1}, data)
	orig := make([]float64, len(data))
	copy(orig, X.Data())
	d := NewKBinsDiscretizer()
	_, _ = d.FitTransform(X)
	for i, v := range X.Data() {
		if v != orig[i] {
			t.Fatalf("input mutated at %d", i)
		}
	}
}

func TestKBinsMultiColumn(t *testing.T) {
	X := numgo.NewNDArray([]int{6, 2}, []float64{
		1, 100,
		2, 200,
		3, 300,
		4, 400,
		5, 500,
		6, 600,
	})
	d := NewKBinsDiscretizer().WithNBins(3)
	Xt, err := d.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	if Xt.Shape()[1] != 2 {
		t.Fatalf("expected 2 columns, got %d", Xt.Shape()[1])
	}
}

func TestKBinsJSONValid(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	d := NewKBinsDiscretizer()
	_ = d.Fit(X)
	data, _ := d.MarshalJSON()
	var v map[string]any
	if err := json.Unmarshal(data, &v); err != nil {
		t.Fatal("invalid JSON")
	}
}

func TestKBinsQuantileExactBoundary(t *testing.T) {
	// 4 values with exact quantile boundaries (lo == hi in interpolation)
	X := numgo.NewNDArray([]int{4, 1}, []float64{0, 10, 20, 30})
	d := NewKBinsDiscretizer().WithNBins(2).WithStrategy(BinQuantile)
	Xt, err := d.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// 2 bins: values should be split into 2 groups
	data := Xt.Data()
	for _, v := range data {
		if v < 0 || v > 1 {
			t.Errorf("bin index out of range: %f", v)
		}
	}
}

func TestKBinsQuantileExactIndex(t *testing.T) {
	// 5 values with 2 bins: 50th percentile = index 2.0 (exact integer)
	// This exercises the lo == hi branch in quantileBinEdges
	X := numgo.NewNDArray([]int{5, 1}, []float64{10, 20, 30, 40, 50})
	d := NewKBinsDiscretizer().WithNBins(2).WithStrategy(BinQuantile)
	_ = d.Fit(X)
	edges := d.BinEdges()
	// Edge at 50th percentile should be exactly 30
	assertNear(t, edges[0][1], 30.0, "50th percentile edge")
}

func TestKBinsFindBinBeyondMax(t *testing.T) {
	// Value beyond all bin edges → last bin
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	d := NewKBinsDiscretizer().WithNBins(3).WithStrategy(BinUniform)
	_ = d.Fit(X)
	// Transform value way beyond max
	Xtest := numgo.NewNDArray([]int{1, 1}, []float64{100})
	Xt, err := d.Transform(Xtest)
	if err != nil {
		t.Fatal(err)
	}
	assertNear(t, Xt.Data()[0], 2.0, "beyond max → last bin")
}

// ==================== Cross-validation tests ====================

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

func TestCrossValPolynomialFeatures(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "polynomial_features_degree2" {
			continue
		}
		xData, nRows, nCols := toFloat64Matrix(tc.Input["X"])
		X := numgo.NewNDArray([]int{nRows, nCols}, xData)

		p := NewPolynomialFeatures()
		Xt, err := p.FitTransform(X)
		if err != nil {
			t.Fatal(err)
		}

		expectedNCols := int(tc.Expected["n_output_features"].(float64))
		if Xt.Shape()[1] != expectedNCols {
			t.Errorf("expected %d output features, got %d", expectedNCols, Xt.Shape()[1])
		}

		// Verify all expected values exist in output (order may differ)
		expectedData, _, _ := toFloat64Matrix(tc.Expected["transformed"])
		goData := Xt.Data()
		for row := 0; row < nRows; row++ {
			goSet := make(map[float64]int)
			expSet := make(map[float64]int)
			for col := 0; col < expectedNCols; col++ {
				goSet[goData[row*Xt.Shape()[1]+col]]++
				expSet[expectedData[row*expectedNCols+col]]++
			}
			for val, count := range expSet {
				if goSet[val] < count {
					t.Errorf("row %d: missing value %f (expected %d, got %d)", row, val, count, goSet[val])
				}
			}
		}
	}
}

func TestCrossValKBinsDiscretizer(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "kbins_discretizer_uniform" {
			continue
		}
		xData, nRows, nCols := toFloat64Matrix(tc.Input["X"])
		X := numgo.NewNDArray([]int{nRows, nCols}, xData)

		nBins := int(tc.Input["n_bins"].(float64))
		d := NewKBinsDiscretizer().WithNBins(nBins).WithStrategy(BinUniform)
		Xt, err := d.FitTransform(X)
		if err != nil {
			t.Fatal(err)
		}

		expectedData, _, _ := toFloat64Matrix(tc.Expected["transformed"])
		goData := Xt.Data()
		for i := range goData {
			if math.Abs(goData[i]-expectedData[i]) > 0.5 {
				t.Errorf("KBins[%d]: got %f, want %f", i, goData[i], expectedData[i])
			}
		}
	}
}

// --- helper ---
func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	s := ""
	neg := false
	if n < 0 {
		neg = true
		n = -n
	}
	for n > 0 {
		s = string(rune('0'+n%10)) + s
		n /= 10
	}
	if neg {
		s = "-" + s
	}
	return s
}
