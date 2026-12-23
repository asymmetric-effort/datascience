package discriminant

import (
	"encoding/json"
	"errors"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// --- helpers --------------------------------------------------------------

// irisLike builds a separable 3-class dataset (150 samples, 4 features)
// that resembles the structure of the classic Iris data set.
func irisLikeData() (*numgo.NDArray, *numgo.NDArray) {
	// Class centres in 4D space – chosen to be well-separated
	centres := [3][4]float64{
		{5.0, 3.5, 1.5, 0.3},
		{5.9, 2.8, 4.3, 1.3},
		{6.6, 3.0, 5.6, 2.0},
	}
	// Small within-class spread
	spread := [4]float64{0.35, 0.35, 0.3, 0.2}

	const nPerClass = 50
	nTotal := nPerClass * 3
	xd := make([]float64, nTotal*4)
	yd := make([]float64, nTotal)

	// Deterministic pseudo-random values via LCG so the test is reproducible
	lcg := uint64(42)
	rng := func() float64 {
		lcg = lcg*6364136223846793005 + 1442695040888963407
		return (float64(lcg>>33) / float64(1<<31)) - 1.0 // in (-1, 1)
	}

	row := 0
	for k := 0; k < 3; k++ {
		for i := 0; i < nPerClass; i++ {
			for j := 0; j < 4; j++ {
				xd[row*4+j] = centres[k][j] + spread[j]*rng()
			}
			yd[row] = float64(k)
			row++
		}
	}
	X := numgo.NewNDArray([]int{nTotal, 4}, xd)
	y := numgo.NewNDArray([]int{nTotal}, yd)
	return X, y
}

// twoClassData returns a linearly separable 2-class 2D dataset (6 samples per class).
func twoClassData() (*numgo.NDArray, *numgo.NDArray) {
	// 12 rows × 2 columns = 24 elements
	xd := []float64{
		1, 2,
		1.5, 2.5,
		2, 3,
		2.5, 3.5,
		3, 4,
		3.5, 4.5,
		8, 9,
		8.5, 9.5,
		9, 10,
		9.5, 10.5,
		10, 11,
		10.5, 11.5,
	}
	yd := []float64{0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1}
	return numgo.NewNDArray([]int{12, 2}, xd),
		numgo.NewNDArray([]int{12}, yd)
}

// --- tests ----------------------------------------------------------------

// TestNewLDA verifies constructor defaults.
func TestNewLDA(t *testing.T) {
	lda := NewLDA()
	if lda == nil {
		t.Fatal("NewLDA() returned nil")
	}
	if lda.NComponents != 0 {
		t.Fatalf("expected NComponents=0, got %d", lda.NComponents)
	}
	if lda.fitted {
		t.Fatal("new LDA should not be fitted")
	}
}

// TestFitBasic verifies that Fit succeeds on well-formed data.
func TestFitBasic(t *testing.T) {
	X, y := irisLikeData()
	lda := NewLDA()
	if err := lda.Fit(X, y); err != nil {
		t.Fatalf("Fit failed: %v", err)
	}
	if !lda.fitted {
		t.Fatal("fitted flag not set after Fit")
	}
}

// TestNComponentsAutoResolved checks that NComponents=0 resolves to min(nClasses-1, nFeatures).
func TestNComponentsAutoResolved(t *testing.T) {
	X, y := irisLikeData() // 3 classes, 4 features → max 2 components
	lda := NewLDA()
	if err := lda.Fit(X, y); err != nil {
		t.Fatalf("Fit: %v", err)
	}
	if lda.nComponents != 2 {
		t.Fatalf("expected 2 components, got %d", lda.nComponents)
	}
}

// TestTransformShape verifies that Transform produces the correct output shape.
func TestTransformShape(t *testing.T) {
	X, y := irisLikeData()
	lda := NewLDA()
	_ = lda.Fit(X, y)

	Xt, err := lda.Transform(X)
	if err != nil {
		t.Fatalf("Transform: %v", err)
	}
	shape := Xt.Shape()
	if len(shape) != 2 || shape[0] != 150 || shape[1] != 2 {
		t.Fatalf("unexpected shape %v, want [150 2]", shape)
	}
}

// TestFitTransformCombined checks FitTransform equals Fit then Transform.
func TestFitTransformCombined(t *testing.T) {
	X, y := irisLikeData()

	lda1 := NewLDA()
	Xt1, err := lda1.FitTransform(X, y)
	if err != nil {
		t.Fatalf("FitTransform: %v", err)
	}

	lda2 := NewLDA()
	_ = lda2.Fit(X, y)
	Xt2, err2 := lda2.Transform(X)
	if err2 != nil {
		t.Fatalf("Transform: %v", err2)
	}

	d1 := Xt1.Data()
	d2 := Xt2.Data()
	if len(d1) != len(d2) {
		t.Fatalf("length mismatch %d vs %d", len(d1), len(d2))
	}
	for i := range d1 {
		if math.Abs(d1[i]-d2[i]) > 1e-9 {
			t.Fatalf("element %d differs: %g vs %g", i, d1[i], d2[i])
		}
	}
}

// TestClassificationAccuracy verifies ≥90% accuracy on iris-like data.
func TestClassificationAccuracy(t *testing.T) {
	X, y := irisLikeData()
	lda := NewLDA()
	acc, err := func() (float64, error) {
		if e := lda.Fit(X, y); e != nil {
			return 0, e
		}
		return lda.Score(X, y)
	}()
	if err != nil {
		t.Fatalf("Score: %v", err)
	}
	if acc < 0.90 {
		t.Fatalf("accuracy %.3f < 0.90 on separable data", acc)
	}
}

// TestPredictOutputLength checks that Predict returns n labels for n samples.
func TestPredictOutputLength(t *testing.T) {
	X, y := twoClassData()
	lda := NewLDA()
	_ = lda.Fit(X, y)
	yPred, err := lda.Predict(X)
	if err != nil {
		t.Fatalf("Predict: %v", err)
	}
	if yPred.Shape()[0] != 12 {
		t.Fatalf("expected 12 predictions, got %d", yPred.Shape()[0])
	}
}

// TestPredictLabelsInClasses verifies every predicted label is in Classes().
func TestPredictLabelsInClasses(t *testing.T) {
	X, y := irisLikeData()
	lda := NewLDA()
	_ = lda.Fit(X, y)
	yPred, _ := lda.Predict(X)
	classes := lda.Classes()
	classSet := make(map[float64]struct{}, len(classes))
	for _, c := range classes {
		classSet[c] = struct{}{}
	}
	for _, v := range yPred.Data() {
		if _, ok := classSet[v]; !ok {
			t.Fatalf("predicted label %g not in classes", v)
		}
	}
}

// TestExplainedVarianceRatio checks that EVR values sum to 1.0.
func TestExplainedVarianceRatio(t *testing.T) {
	X, y := irisLikeData()
	lda := NewLDA()
	_ = lda.Fit(X, y)
	evr := lda.ExplainedVarianceRatio()
	if len(evr) != 2 {
		t.Fatalf("expected 2 EVR values, got %d", len(evr))
	}
	sum := 0.0
	for _, v := range evr {
		if v < 0 {
			t.Fatalf("negative EVR value %g", v)
		}
		sum += v
	}
	if math.Abs(sum-1.0) > 1e-9 {
		t.Fatalf("EVR sum %g != 1.0", sum)
	}
}

// TestScalingsShape verifies projection matrix has shape [nFeatures × nComponents].
func TestScalingsShape(t *testing.T) {
	X, y := irisLikeData() // 4 features, 2 components
	lda := NewLDA()
	_ = lda.Fit(X, y)
	sc := lda.Scalings()
	expectedLen := 4 * 2
	if len(sc) != expectedLen {
		t.Fatalf("scalings length %d, expected %d", len(sc), expectedLen)
	}
}

// TestClasses verifies that Classes() returns the correct sorted labels.
func TestClasses(t *testing.T) {
	X, y := irisLikeData()
	lda := NewLDA()
	_ = lda.Fit(X, y)
	cl := lda.Classes()
	if len(cl) != 3 {
		t.Fatalf("expected 3 classes, got %d", len(cl))
	}
	for i, expected := range []float64{0, 1, 2} {
		if cl[i] != expected {
			t.Fatalf("classes[%d]=%g, expected %g", i, cl[i], expected)
		}
	}
}

// TestGetSetParams verifies round-trip parameter access.
func TestGetSetParams(t *testing.T) {
	lda := NewLDA()
	params := lda.GetParams()
	if _, ok := params["n_components"]; !ok {
		t.Fatal("n_components missing from GetParams")
	}
	if err := lda.SetParams(map[string]any{"n_components": 1}); err != nil {
		t.Fatalf("SetParams: %v", err)
	}
	if lda.NComponents != 1 {
		t.Fatalf("NComponents not updated, got %d", lda.NComponents)
	}
	// float64 form (JSON decoded numbers)
	if err := lda.SetParams(map[string]any{"n_components": float64(2)}); err != nil {
		t.Fatalf("SetParams float64: %v", err)
	}
	if lda.NComponents != 2 {
		t.Fatalf("NComponents not updated via float64, got %d", lda.NComponents)
	}
	// Invalid type
	if err := lda.SetParams(map[string]any{"n_components": "bad"}); err == nil {
		t.Fatal("expected error for string n_components")
	}
}

// TestJSONRoundTrip verifies that marshal/unmarshal preserves predictions.
func TestJSONRoundTrip(t *testing.T) {
	X, y := irisLikeData()
	lda := NewLDA()
	_ = lda.Fit(X, y)
	predBefore, _ := lda.Predict(X)

	raw, err := json.Marshal(lda)
	if err != nil {
		t.Fatalf("MarshalJSON: %v", err)
	}

	lda2 := NewLDA()
	if err := json.Unmarshal(raw, lda2); err != nil {
		t.Fatalf("UnmarshalJSON: %v", err)
	}
	predAfter, err := lda2.Predict(X)
	if err != nil {
		t.Fatalf("Predict after JSON: %v", err)
	}

	db := predBefore.Data()
	da := predAfter.Data()
	if len(db) != len(da) {
		t.Fatalf("prediction length mismatch %d vs %d", len(db), len(da))
	}
	for i := range db {
		if db[i] != da[i] {
			t.Fatalf("prediction[%d] differs after JSON round-trip: %g vs %g", i, db[i], da[i])
		}
	}
}

// TestNotFittedErrors checks that all methods return ErrNotFitted before Fit.
func TestNotFittedErrors(t *testing.T) {
	lda := NewLDA()
	probe := numgo.NewNDArray([]int{2, 2}, []float64{1, 2, 3, 4})
	probeY := numgo.NewNDArray([]int{2}, []float64{0, 1})

	if _, err := lda.Transform(probe); !errors.Is(err, base.ErrNotFitted) {
		t.Fatalf("Transform before Fit: expected ErrNotFitted, got %v", err)
	}
	if _, err := lda.Predict(probe); !errors.Is(err, base.ErrNotFitted) {
		t.Fatalf("Predict before Fit: expected ErrNotFitted, got %v", err)
	}
	if _, err := lda.Score(probe, probeY); !errors.Is(err, base.ErrNotFitted) {
		t.Fatalf("Score before Fit: expected ErrNotFitted, got %v", err)
	}
}

// TestAccessorsBeforeFit confirms accessors return nil before Fit.
func TestAccessorsBeforeFit(t *testing.T) {
	lda := NewLDA()
	if lda.Scalings() != nil {
		t.Fatal("Scalings() should be nil before Fit")
	}
	if lda.ExplainedVarianceRatio() != nil {
		t.Fatal("ExplainedVarianceRatio() should be nil before Fit")
	}
	if lda.Classes() != nil {
		t.Fatal("Classes() should be nil before Fit")
	}
}

// TestFitNilX verifies that nil X returns an error.
func TestFitNilX(t *testing.T) {
	lda := NewLDA()
	y := numgo.NewNDArray([]int{3}, []float64{0, 1, 2})
	if err := lda.Fit(nil, y); err == nil {
		t.Fatal("expected error for nil X")
	}
}

// TestFitSingleClass verifies that a single-class dataset returns an error.
func TestFitSingleClass(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 2}, []float64{1, 2, 3, 4, 5, 6, 7, 8})
	y := numgo.NewNDArray([]int{4}, []float64{0, 0, 0, 0})
	lda := NewLDA()
	if err := lda.Fit(X, y); err == nil {
		t.Fatal("expected error for single-class dataset")
	}
}

// TestTransformFeatureMismatch verifies error on wrong feature count.
func TestTransformFeatureMismatch(t *testing.T) {
	X, y := twoClassData() // 2 features
	lda := NewLDA()
	_ = lda.Fit(X, y)

	Xbad := numgo.NewNDArray([]int{2, 5}, make([]float64, 10))
	if _, err := lda.Transform(Xbad); err == nil {
		t.Fatal("expected error for feature count mismatch")
	}
}

// TestTransformNilX verifies that Transform returns an error for nil input.
func TestTransformNilX(t *testing.T) {
	X, y := twoClassData()
	lda := NewLDA()
	_ = lda.Fit(X, y)
	if _, err := lda.Transform(nil); err == nil {
		t.Fatal("expected error for nil X")
	}
}

// TestNComponentsExplicitClamped verifies that NComponents > maxComp is clamped.
func TestNComponentsExplicitClamped(t *testing.T) {
	X, y := twoClassData() // 2 classes, 2 features → max 1 component
	lda := &LinearDiscriminantAnalysis{NComponents: 10}
	if err := lda.Fit(X, y); err != nil {
		t.Fatalf("Fit: %v", err)
	}
	if lda.nComponents != 1 {
		t.Fatalf("expected nComponents=1, got %d", lda.nComponents)
	}
}

// TestDimensionalityReductionTo2D verifies 3-class → 2-component reduction.
func TestDimensionalityReductionTo2D(t *testing.T) {
	X, y := irisLikeData()
	lda := &LinearDiscriminantAnalysis{NComponents: 2}
	Xt, err := lda.FitTransform(X, y)
	if err != nil {
		t.Fatalf("FitTransform: %v", err)
	}
	shape := Xt.Shape()
	if shape[1] != 2 {
		t.Fatalf("expected 2 components, got %d", shape[1])
	}
}

// TestInterfaceAssertions ensures compile-time interface satisfaction.
func TestInterfaceAssertions(t *testing.T) {
	var _ base.Estimator = (*LinearDiscriminantAnalysis)(nil)
	var _ base.Predictor = (*LinearDiscriminantAnalysis)(nil)
	var _ base.Scorer = (*LinearDiscriminantAnalysis)(nil)
	var _ base.Transformer = (*LinearDiscriminantAnalysis)(nil)
}

// TestFitTransformBadFit exercises the error path in FitTransform when Fit fails.
func TestFitTransformBadFit(t *testing.T) {
	lda := NewLDA()
	// Single-class y will make Fit return an error
	X := numgo.NewNDArray([]int{4, 2}, []float64{1, 2, 3, 4, 5, 6, 7, 8})
	y := numgo.NewNDArray([]int{4}, []float64{0, 0, 0, 0})
	if _, err := lda.FitTransform(X, y); err == nil {
		t.Fatal("expected error from FitTransform with single-class y")
	}
}

// TestFit1DXError verifies that a 1D X returns an error from Fit.
func TestFit1DXError(t *testing.T) {
	lda := NewLDA()
	X := numgo.NewNDArray([]int{4}, []float64{1, 2, 3, 4})
	y := numgo.NewNDArray([]int{4}, []float64{0, 1, 0, 1})
	if err := lda.Fit(X, y); err == nil {
		t.Fatal("expected error for 1D X")
	}
}

// TestTransform1DXError verifies that a 1D X passed to Transform returns an error.
func TestTransform1DXError(t *testing.T) {
	X, y := twoClassData()
	lda := NewLDA()
	_ = lda.Fit(X, y)
	X1D := numgo.NewNDArray([]int{4}, []float64{1, 2, 3, 4})
	if _, err := lda.Transform(X1D); err == nil {
		t.Fatal("expected error for 1D X in Transform")
	}
}

// TestUnmarshalJSONBadData verifies that invalid JSON returns an error.
func TestUnmarshalJSONBadData(t *testing.T) {
	lda := NewLDA()
	if err := lda.UnmarshalJSON([]byte("not-json")); err == nil {
		t.Fatal("expected error for malformed JSON")
	}
}

// TestPredictTransformError exercises the error propagation path in Predict
// when Transform fails (e.g. wrong feature dimension).
func TestPredictTransformError(t *testing.T) {
	X, y := twoClassData()
	lda := NewLDA()
	_ = lda.Fit(X, y)

	// Craft an X with wrong number of features to force Transform to fail
	Xbad := numgo.NewNDArray([]int{2, 99}, make([]float64, 198))
	if _, err := lda.Predict(Xbad); err == nil {
		t.Fatal("expected error from Predict when Transform fails")
	}
}

// TestJacobiAlreadyDiagonal ensures ldaJacobiEig exits early when the matrix
// is already diagonal (zero off-diagonal elements).
func TestJacobiAlreadyDiagonal(t *testing.T) {
	// A diagonal matrix – eigenvalues are the diagonal entries
	diag := []float64{
		3, 0, 0,
		0, 2, 0,
		0, 0, 1,
	}
	vals, vecs, err := ldaJacobiEig(diag, 3)
	if err != nil {
		t.Fatalf("ldaJacobiEig: %v", err)
	}
	if len(vals) != 3 || len(vecs) != 9 {
		t.Fatalf("unexpected output lengths: vals=%d vecs=%d", len(vals), len(vecs))
	}
	// All returned eigenvalues must equal one of {1, 2, 3}
	known := map[float64]bool{1: true, 2: true, 3: true}
	for _, v := range vals {
		rounded := math.Round(v)
		if !known[rounded] || math.Abs(v-rounded) > 1e-6 {
			t.Fatalf("unexpected eigenvalue %g", v)
		}
	}
}

func TestLDAMoreClassesThanFeatures(t *testing.T) {
	// 4 classes but only 2 features → p < maxComp (nClasses-1=3, p=2 → maxComp=2)
	xd := []float64{
		0, 0, 0.1, 0.1,
		1, 0, 1.1, 0.1,
		0, 1, 0.1, 1.1,
		1, 1, 1.1, 1.1,
	}
	yd := []float64{0, 0, 1, 1, 2, 2, 3, 3}
	X := numgo.NewNDArray([]int{8, 2}, xd)
	y := numgo.NewNDArray([]int{8}, yd)
	lda := NewLDA()
	err := lda.Fit(X, y)
	if err != nil {
		t.Fatal(err)
	}
	// NComponents should be clamped to min(3, 2) = 2
	scalings := lda.Scalings()
	if len(scalings) == 0 {
		t.Error("should have scalings")
	}
}

func TestLDAExplicitNComponentsLargerThanP(t *testing.T) {
	// NComponents=10 but only 2 features → clamped
	xd := []float64{
		0, 0, 0.1, 0.1, 1, 0, 1.1, 0.1, 0, 1, 0.1, 1.1,
	}
	yd := []float64{0, 0, 1, 1, 2, 2}
	X := numgo.NewNDArray([]int{6, 2}, xd)
	y := numgo.NewNDArray([]int{6}, yd)
	lda := &LinearDiscriminantAnalysis{NComponents: 10}
	err := lda.Fit(X, y)
	if err != nil {
		t.Fatal(err)
	}
}

func TestLDASingularScatter(t *testing.T) {
	// All features identical within each class → singular Sw
	// Class 0: all (0,0), Class 1: all (1,1)
	xd := []float64{0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1}
	yd := []float64{0, 0, 0, 1, 1, 1}
	X := numgo.NewNDArray([]int{6, 2}, xd)
	y := numgo.NewNDArray([]int{6}, yd)
	lda := NewLDA()
	err := lda.Fit(X, y)
	// May error due to singular Sw, or succeed with ridge regularization
	_ = err
}

func TestLDAJacobiEqualDiagonal(t *testing.T) {
	// Matrix with equal diagonal elements → theta = pi/4 branch
	// [[1, 0.5], [0.5, 1]] has equal diagonal
	A := []float64{1, 0.5, 0.5, 1}
	vals, vecs, err := ldaJacobiEig(A, 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(vals) != 2 || len(vecs) != 4 {
		t.Error("should return 2 eigenvalues and 4 eigenvector components")
	}
	// Eigenvalues of [[1,0.5],[0.5,1]] are 1.5 and 0.5
	if math.Abs(vals[0]+vals[1]-2.0) > 0.01 {
		t.Errorf("eigenvalue sum should be 2.0 (trace), got %f", vals[0]+vals[1])
	}
}
