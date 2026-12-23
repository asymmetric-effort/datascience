package decomposition

import (
	"encoding/json"
	"errors"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// --- helpers -----------------------------------------------------------------

// makeNMFData returns a simple non-negative matrix: 6 samples × 4 features.
func makeNMFData() *numgo.NDArray {
	// Two "topics": rows 0-2 weighted toward features 0-1, rows 3-5 toward 2-3.
	data := []float64{
		3, 4, 0, 0,
		2, 5, 0, 1,
		4, 3, 1, 0,
		0, 1, 5, 4,
		1, 0, 3, 5,
		0, 0, 4, 3,
	}
	return numgo.NewNDArray([]int{6, 4}, data)
}

// frobenius returns ‖A - B‖_F for two equal-length slices.
func frobenius(a, b []float64) float64 {
	sum := 0.0
	for i := range a {
		d := a[i] - b[i]
		sum += d * d
	}
	return math.Sqrt(sum)
}

// --- constructor / defaults --------------------------------------------------

func TestNMFDefaults(t *testing.T) {
	n := NewNMF(3)
	if n.NComponents != 3 {
		t.Errorf("NComponents: want 3, got %d", n.NComponents)
	}
	if n.MaxIter != 200 {
		t.Errorf("MaxIter: want 200, got %d", n.MaxIter)
	}
	if n.Tol != 1e-4 {
		t.Errorf("Tol: want 1e-4, got %g", n.Tol)
	}
}

func TestNMFChainableSetters(t *testing.T) {
	n := NewNMF(2).WithMaxIter(50).WithTol(1e-3).WithRandomState(7)
	if n.MaxIter != 50 || n.Tol != 1e-3 || n.RandomState != 7 {
		t.Error("chainable setters failed")
	}
}

// --- Fit / Transform / FitTransform ------------------------------------------

func TestNMFFit(t *testing.T) {
	X := makeNMFData()
	n := NewNMF(2).WithRandomState(42)
	if err := n.Fit(X, nil); err != nil {
		t.Fatalf("Fit: %v", err)
	}
	if n.ReconstructionError() <= 0 {
		t.Error("ReconstructionError should be > 0")
	}
}

func TestNMFFitReconstructionDecreases(t *testing.T) {
	X := makeNMFData()
	n1 := NewNMF(2).WithMaxIter(1).WithRandomState(1)
	n1.Fit(X, nil) //nolint:errcheck
	e1 := n1.ReconstructionError()

	n2 := NewNMF(2).WithMaxIter(500).WithRandomState(1)
	n2.Fit(X, nil) //nolint:errcheck
	e2 := n2.ReconstructionError()

	if e2 >= e1 {
		t.Errorf("more iterations should reduce error: iter1=%f iter500=%f", e1, e2)
	}
}

func TestNMFFitTransform(t *testing.T) {
	X := makeNMFData()
	n := NewNMF(2).WithRandomState(0)
	W, err := n.FitTransform(X, nil)
	if err != nil {
		t.Fatalf("FitTransform: %v", err)
	}
	shape := W.Shape()
	if shape[0] != 6 || shape[1] != 2 {
		t.Errorf("FitTransform shape: want [6 2], got %v", shape)
	}
}

func TestNMFFitTransformNonNegative(t *testing.T) {
	X := makeNMFData()
	n := NewNMF(2).WithRandomState(5)
	W, _ := n.FitTransform(X, nil)
	for _, v := range W.Data() {
		if v < 0 {
			t.Errorf("W contains negative value %f", v)
		}
	}
	for _, v := range n.Components() {
		if v < 0 {
			t.Errorf("H contains negative value %f", v)
		}
	}
}

func TestNMFTransform(t *testing.T) {
	X := makeNMFData()
	n := NewNMF(2).WithRandomState(3)
	n.Fit(X, nil) //nolint:errcheck
	W, err := n.Transform(X)
	if err != nil {
		t.Fatalf("Transform: %v", err)
	}
	if W.Shape()[0] != 6 || W.Shape()[1] != 2 {
		t.Errorf("Transform shape: want [6 2], got %v", W.Shape())
	}
}

func TestNMFTransformBeforeFit(t *testing.T) {
	n := NewNMF(2)
	X := makeNMFData()
	_, err := n.Transform(X)
	if err == nil {
		t.Fatal("expected error when Transform called before Fit")
	}
	if !isNotFittedError(err) {
		t.Errorf("want ErrNotFitted, got %v", err)
	}
}

func TestNMFTransformWrongFeatureCount(t *testing.T) {
	X := makeNMFData()
	n := NewNMF(2).WithRandomState(0)
	n.Fit(X, nil) //nolint:errcheck
	Xbad := numgo.NewNDArray([]int{3, 2}, make([]float64, 6))
	_, err := n.Transform(Xbad)
	if err == nil {
		t.Error("expected error for wrong feature count")
	}
}

// --- Components / ReconstructionError accessors ------------------------------

func TestNMFComponentsBeforeFit(t *testing.T) {
	n := NewNMF(2)
	if n.Components() != nil {
		t.Error("Components should be nil before Fit")
	}
}

func TestNMFComponentsShape(t *testing.T) {
	X := makeNMFData()
	n := NewNMF(2).WithRandomState(0)
	n.Fit(X, nil) //nolint:errcheck
	h := n.Components()
	// H should have NComponents × nFeatures = 2×4 = 8 elements
	if len(h) != 8 {
		t.Errorf("Components length: want 8, got %d", len(h))
	}
}

// --- Fit validation ----------------------------------------------------------

func TestNMFFitNilX(t *testing.T) {
	n := NewNMF(2)
	if err := n.Fit(nil, nil); err == nil {
		t.Error("expected error for nil X")
	}
}

func TestNMFFitNegativeValue(t *testing.T) {
	xd := []float64{1, -1, 2, 3}
	X := numgo.NewNDArray([]int{2, 2}, xd)
	n := NewNMF(1)
	if err := n.Fit(X, nil); err == nil {
		t.Error("expected error for negative value in X")
	}
}

func TestNMFFit1D(t *testing.T) {
	X := numgo.NewNDArray([]int{4}, []float64{1, 2, 3, 4})
	n := NewNMF(1)
	if err := n.Fit(X, nil); err == nil {
		t.Error("expected error for 1-D X")
	}
}

func TestNMFFitZeroComponents(t *testing.T) {
	X := makeNMFData()
	n := NewNMF(0)
	if err := n.Fit(X, nil); err == nil {
		t.Error("expected error for NComponents=0")
	}
}

// --- GetParams / SetParams ---------------------------------------------------

func TestNMFGetParams(t *testing.T) {
	n := NewNMF(3).WithMaxIter(100).WithTol(1e-3).WithRandomState(7)
	p := n.GetParams()
	if p["n_components"].(int) != 3 {
		t.Errorf("n_components: want 3, got %v", p["n_components"])
	}
	if p["max_iter"].(int) != 100 {
		t.Errorf("max_iter: want 100, got %v", p["max_iter"])
	}
}

func TestNMFSetParams(t *testing.T) {
	n := NewNMF(2)
	err := n.SetParams(map[string]any{
		"n_components": 4,
		"max_iter":     float64(50),
		"tol":          float64(1e-3),
		"random_state": int64(13),
	})
	if err != nil {
		t.Fatal(err)
	}
	if n.NComponents != 4 || n.MaxIter != 50 || n.Tol != 1e-3 || n.RandomState != 13 {
		t.Error("SetParams values not applied")
	}
}

func TestNMFSetParamsInvalid(t *testing.T) {
	n := NewNMF(2)
	cases := []map[string]any{
		{"n_components": "bad"},
		{"max_iter": "bad"},
		{"tol": "bad"},
		{"random_state": "bad"},
	}
	for _, p := range cases {
		if err := n.SetParams(p); err == nil {
			t.Errorf("expected error for params %v", p)
		}
	}
}

// --- JSON serialisation ------------------------------------------------------

func TestNMFMarshalUnmarshal(t *testing.T) {
	X := makeNMFData()
	n := NewNMF(2).WithRandomState(42)
	n.Fit(X, nil) //nolint:errcheck
	origH := n.Components()
	origErr := n.ReconstructionError()

	data, err := json.Marshal(n)
	if err != nil {
		t.Fatalf("Marshal: %v", err)
	}
	n2 := &NMF{}
	if err := json.Unmarshal(data, n2); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}
	newH := n2.Components()
	if len(newH) != len(origH) {
		t.Fatalf("H length changed: %d vs %d", len(origH), len(newH))
	}
	if frobenius(origH, newH) > 1e-9 {
		t.Error("H changed after JSON round-trip")
	}
	if math.Abs(origErr-n2.ReconstructionError()) > 1e-9 {
		t.Errorf("ReconstructionError changed: %f vs %f", origErr, n2.ReconstructionError())
	}
}

// --- Interface compliance ----------------------------------------------------

func TestNMFImplementsInterfaces(t *testing.T) {
	var _ base.Estimator = (*NMF)(nil)
	var _ base.Transformer = (*NMF)(nil)
}

// --- matMul helper -----------------------------------------------------------

func TestMatMulNoTranspose(t *testing.T) {
	// A[2×3] @ B[3×2] = C[2×2]
	a := []float64{1, 2, 3, 4, 5, 6}
	b := []float64{7, 8, 9, 10, 11, 12}
	c := matMul(a, b, 2, 3, 3, 2, false, false)
	// C[0,0] = 1*7 + 2*9 + 3*11 = 7+18+33 = 58
	// C[0,1] = 1*8 + 2*10 + 3*12 = 8+20+36 = 64
	// C[1,0] = 4*7 + 5*9 + 6*11 = 28+45+66 = 139
	// C[1,1] = 4*8 + 5*10 + 6*12 = 32+50+72 = 154
	want := []float64{58, 64, 139, 154}
	for i, v := range want {
		if math.Abs(c[i]-v) > 1e-9 {
			t.Errorf("C[%d]: want %f, got %f", i, v, c[i])
		}
	}
}

func TestMatMulTransposeA(t *testing.T) {
	// Aᵀ where A[2×3]: Aᵀ is [3×2]. Aᵀ @ B[2×2] = C[3×2]
	// A = [[1,2,3],[4,5,6]]; Aᵀ = [[1,4],[2,5],[3,6]]
	// B = [[1,0],[0,1]] (identity)
	a := []float64{1, 2, 3, 4, 5, 6} // shape 2×3
	b := []float64{1, 0, 0, 1}       // shape 2×2 (identity)
	c := matMul(a, b, 2, 3, 2, 2, true, false)
	// Aᵀ @ I = Aᵀ = [[1,4],[2,5],[3,6]]
	want := []float64{1, 4, 2, 5, 3, 6}
	for i, v := range want {
		if math.Abs(c[i]-v) > 1e-9 {
			t.Errorf("transposeA C[%d]: want %f, got %f", i, v, c[i])
		}
	}
}

func TestMatMulTransposeB(t *testing.T) {
	// A[2×3] @ Bᵀ where B[2×3]: Bᵀ is [3×2]. A @ Bᵀ = C[2×2]
	// A = [[1,2,3],[4,5,6]]; B = [[1,2,3],[4,5,6]]; Bᵀ = [[1,4],[2,5],[3,6]]
	// C[0,0] = 1*1+2*2+3*3 = 14; C[0,1] = 1*4+2*5+3*6 = 32
	// C[1,0] = 4*1+5*2+6*3 = 32; C[1,1] = 4*4+5*5+6*6 = 77
	a := []float64{1, 2, 3, 4, 5, 6}
	b := []float64{1, 2, 3, 4, 5, 6}
	c := matMul(a, b, 2, 3, 2, 3, false, true)
	want := []float64{14, 32, 32, 77}
	for i, v := range want {
		if math.Abs(c[i]-v) > 1e-9 {
			t.Errorf("transposeB C[%d]: want %f, got %f", i, v, c[i])
		}
	}
}

// --- frobeniusError helper ---------------------------------------------------

func TestFrobeniusError(t *testing.T) {
	// W = [[1,0],[0,1]], H = [[1,2],[3,4]], X = W@H = [[1,2],[3,4]]
	// Error should be 0.
	w := []float64{1, 0, 0, 1}
	h := []float64{1, 2, 3, 4}
	x := []float64{1, 2, 3, 4}
	err := frobeniusError(x, w, h, 2, 2, 2)
	if err > 1e-9 {
		t.Errorf("frobeniusError: want ~0, got %f", err)
	}
}

func TestNMFSetParamsFloat64(t *testing.T) {
	n := NewNMF(2)
	n.SetParams(map[string]any{"n_components": 3.0, "max_iter": 100.0, "tol": 1, "random_state": 42.0})
	if n.NComponents != 3 {
		t.Error("n_components float64")
	}
	if n.MaxIter != 100 {
		t.Error("max_iter float64")
	}
	if n.RandomState != 42 {
		t.Error("random_state float64")
	}
}

func TestNMFSetParamsInvalidTypes(t *testing.T) {
	n := NewNMF(2)
	if err := n.SetParams(map[string]any{"n_components": "bad"}); err == nil {
		t.Error("bad n_components type")
	}
	if err := n.SetParams(map[string]any{"max_iter": "bad"}); err == nil {
		t.Error("bad max_iter type")
	}
	if err := n.SetParams(map[string]any{"tol": "bad"}); err == nil {
		t.Error("bad tol type")
	}
	if err := n.SetParams(map[string]any{"random_state": "bad"}); err == nil {
		t.Error("bad random_state type")
	}
}

func TestNMFTransform1D(t *testing.T) {
	n := NewNMF(2)
	n.Fit(numgo.NewNDArray([]int{5, 3}, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}), nil)
	_, err := n.Transform(numgo.NewNDArray([]int{5}, []float64{1, 2, 3, 4, 5}))
	if err == nil {
		t.Error("1D transform should error")
	}
}

func TestNMFFitTransformError(t *testing.T) {
	n := NewNMF(2)
	_, err := n.FitTransform(nil, nil)
	if err == nil {
		t.Error("nil FitTransform should error")
	}
}

func TestNMFJSONInvalid(t *testing.T) {
	n := &NMF{}
	if err := n.UnmarshalJSON([]byte(`{bad`)); err == nil {
		t.Error("invalid JSON")
	}
}

// --- helpers -----------------------------------------------------------------

func isNotFittedError(err error) bool {
	var nfe *base.NotFittedError
	return err != nil && (errors.Is(err, base.ErrNotFitted) || errors.As(err, &nfe))
}
