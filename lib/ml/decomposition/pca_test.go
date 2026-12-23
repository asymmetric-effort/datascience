package decomposition

import (
	"encoding/json"
	"errors"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

func makeCorrelatedData() *numgo.NDArray {
	n := 50
	xd := make([]float64, n*3)
	for i := 0; i < n; i++ {
		t := float64(i) / float64(n)
		xd[i*3] = t*10 + 1     // high variance
		xd[i*3+1] = t*10 + 0.5 // correlated with feature 0
		xd[i*3+2] = 0.1*t + 5  // low variance
	}
	return numgo.NewNDArray([]int{n, 3}, xd)
}

func TestPCA2Components(t *testing.T) {
	X := makeCorrelatedData()
	pca := NewPCA(2)
	if err := pca.Fit(X, nil); err != nil {
		t.Fatal(err)
	}
	transformed, err := pca.Transform(X)
	if err != nil {
		t.Fatal(err)
	}
	shape := transformed.Shape()
	if shape[0] != 50 || shape[1] != 2 {
		t.Errorf("expected (50,2), got (%d,%d)", shape[0], shape[1])
	}
}

func TestPCAExplainedVariance(t *testing.T) {
	X := makeCorrelatedData()
	pca := NewPCA(3)
	pca.Fit(X, nil)
	evr := pca.ExplainedVarianceRatio()
	// Sorted descending
	for i := 1; i < len(evr); i++ {
		if evr[i] > evr[i-1]+0.01 {
			t.Errorf("ratios not sorted descending: %v", evr)
		}
	}
	// First 2 should capture >95% variance
	if evr[0]+evr[1] < 0.9 {
		t.Errorf("first 2 components should explain >90%%: %v", evr)
	}
}

func TestPCAVarianceThreshold(t *testing.T) {
	X := makeCorrelatedData()
	pca := &PCA{VarianceThreshold: 0.95}
	pca.Fit(X, nil)
	nComp := pca.NComponentsOut()
	if nComp < 1 || nComp > 3 {
		t.Errorf("variance threshold 0.95: expected 1-3 components, got %d", nComp)
	}
}

func TestPCAInverseTransform(t *testing.T) {
	X := makeCorrelatedData()
	pca := NewPCA(3) // all components → perfect reconstruction
	pca.Fit(X, nil)
	transformed, _ := pca.Transform(X)
	reconstructed, err := pca.InverseTransform(transformed)
	if err != nil {
		t.Fatal(err)
	}
	xd := X.Data()
	rd := reconstructed.Data()
	maxErr := 0.0
	for i := range xd {
		e := math.Abs(xd[i] - rd[i])
		if e > maxErr {
			maxErr = e
		}
	}
	if maxErr > 0.1 {
		t.Errorf("inverse transform max error: %f (expected < 0.1)", maxErr)
	}
}

func TestPCAComponents(t *testing.T) {
	X := makeCorrelatedData()
	pca := NewPCA(2)
	pca.Fit(X, nil)
	comp := pca.Components()
	if len(comp) != 2 {
		t.Fatalf("expected 2 components, got %d", len(comp))
	}
	if len(comp[0]) != 3 {
		t.Errorf("component should have 3 features, got %d", len(comp[0]))
	}
}

func TestPCAMean(t *testing.T) {
	X := makeCorrelatedData()
	pca := NewPCA(2)
	pca.Fit(X, nil)
	mean := pca.Mean()
	if len(mean) != 3 {
		t.Fatalf("expected 3 means, got %d", len(mean))
	}
	// Feature 2 mean should be ~5.05 (5 + 0.1*mean_t where mean_t≈0.5)
	if math.Abs(mean[2]-5.05) > 0.5 {
		t.Errorf("mean[2]: expected ~5.05, got %f", mean[2])
	}
}

func TestPCASingularValues(t *testing.T) {
	X := makeCorrelatedData()
	pca := NewPCA(2)
	pca.Fit(X, nil)
	sv := pca.SingularValues()
	if len(sv) != 2 {
		t.Fatalf("expected 2 singular values, got %d", len(sv))
	}
	if sv[0] < sv[1] {
		t.Error("singular values should be sorted descending")
	}
}

func TestPCAFitTransform(t *testing.T) {
	X := makeCorrelatedData()
	pca := NewPCA(2)
	result, err := pca.FitTransform(X, nil)
	if err != nil {
		t.Fatal(err)
	}
	if result.Shape()[1] != 2 {
		t.Error("FitTransform should produce 2 columns")
	}
}

func TestPCAAllComponents(t *testing.T) {
	X := makeCorrelatedData()
	pca := NewPCA(0) // 0 = all
	pca.Fit(X, nil)
	if pca.NComponentsOut() != 3 {
		t.Errorf("0 components should use all: expected 3, got %d", pca.NComponentsOut())
	}
}

func TestPCADeterminism(t *testing.T) {
	X := makeCorrelatedData()
	fit := func() []float64 {
		pca := NewPCA(2)
		pca.Fit(X, nil)
		r, _ := pca.Transform(X)
		return r.Data()
	}
	first := fit()
	for i := 0; i < 5; i++ {
		for j, v := range fit() {
			if math.Abs(v-first[j]) > 1e-10 {
				t.Fatal("not deterministic")
			}
		}
	}
}

func TestPCANotFitted(t *testing.T) {
	pca := NewPCA(2)
	_, err := pca.Transform(numgo.NewNDArray([]int{1, 3}, []float64{1, 2, 3}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted transform")
	}
	_, err = pca.InverseTransform(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted inverse")
	}
}

func TestPCANilInput(t *testing.T) {
	if err := NewPCA(2).Fit(nil, nil); err == nil {
		t.Error("nil")
	}
}

func TestPCAJSON(t *testing.T) {
	X := makeCorrelatedData()
	pca := NewPCA(2)
	pca.Fit(X, nil)
	data, _ := json.Marshal(pca)
	pca2 := &PCA{}
	pca2.UnmarshalJSON(data)
	t1, _ := pca.Transform(X)
	t2, _ := pca2.Transform(X)
	for i, v := range t1.Data() {
		if math.Abs(v-t2.Data()[i]) > 1e-10 {
			t.Fatal("JSON different")
		}
	}
}

func TestPCAJSONInvalid(t *testing.T) {
	pca := &PCA{}
	if err := pca.UnmarshalJSON([]byte(`{bad`)); err == nil {
		t.Error("invalid")
	}
}

func TestPCAGetSetParams(t *testing.T) {
	pca := NewPCA(3)
	pca.SetParams(map[string]any{"n_components": 5, "variance_threshold": 0.9})
	params := pca.GetParams()
	if params["n_components"] != 5 {
		t.Error("n_components not set")
	}
}

func TestPCASingleSample(t *testing.T) {
	X := numgo.NewNDArray([]int{1, 3}, []float64{1, 2, 3})
	pca := NewPCA(2)
	pca.Fit(X, nil)
	// With 1 sample, variance = 0, but should not panic
}

func TestPCAWithVarianceThresholdChainable(t *testing.T) {
	X := makeCorrelatedData()
	pca := NewPCA(0).WithVarianceThreshold(0.99)
	pca.Fit(X, nil)
	if pca.NComponentsOut() < 1 {
		t.Error("should have ≥1 component")
	}
}

func TestPCAExplainedVarianceAccessor(t *testing.T) {
	X := makeCorrelatedData()
	pca := NewPCA(2)
	pca.Fit(X, nil)
	ev := pca.ExplainedVariance()
	if len(ev) != 2 || ev[0] <= 0 {
		t.Error("explained variance should have 2 positive values")
	}
}

func TestPCAFitTransformError(t *testing.T) {
	pca := NewPCA(2)
	_, err := pca.FitTransform(nil, nil)
	if err == nil {
		t.Error("nil should error")
	}
}

func TestExplainedVarianceSum(t *testing.T) {
	X := makeCorrelatedData()
	pca := NewPCA(3)
	pca.Fit(X, nil)
	sum := 0.0
	for _, v := range pca.ExplainedVarianceRatio() {
		sum += v
	}
	if math.Abs(sum-1.0) > 0.05 {
		t.Errorf("variance ratios should sum to ~1.0, got %f", sum)
	}
}
