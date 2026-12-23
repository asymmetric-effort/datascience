package decomposition

import (
	"encoding/json"
	"errors"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

func TestKernelPCA_LinearFitTransform(t *testing.T) {
	X := makeMatrix(10, 4, func(i, j int) float64 { return float64(i*4+j+1) + float64(i-j)*0.1 })
	kpca := NewKernelPCA(2).WithKernel("linear")
	out, err := kpca.FitTransform(X, nil)
	if err != nil {
		t.Fatalf("FitTransform (linear): %v", err)
	}
	if out.Shape()[0] != 10 || out.Shape()[1] != 2 {
		t.Errorf("expected (10,2), got %v", out.Shape())
	}
}

func TestKernelPCA_RBFFitTransform(t *testing.T) {
	X := makeMatrix(10, 3, func(i, j int) float64 { return float64(i+j+1) * 0.5 })
	kpca := NewKernelPCA(2).WithKernel("rbf").WithGamma(0.5)
	out, err := kpca.FitTransform(X, nil)
	if err != nil {
		t.Fatalf("FitTransform (rbf): %v", err)
	}
	if out.Shape()[1] != 2 {
		t.Errorf("expected 2 components, got %d", out.Shape()[1])
	}
}

func TestKernelPCA_PolyFitTransform(t *testing.T) {
	X := makeMatrix(8, 3, func(i, j int) float64 { return float64(i+j) * 0.3 })
	kpca := NewKernelPCA(2).WithKernel("poly").WithDegree(2).WithCoef0(1.0)
	out, err := kpca.FitTransform(X, nil)
	if err != nil {
		t.Fatalf("FitTransform (poly): %v", err)
	}
	if out.Shape()[1] != 2 {
		t.Errorf("expected 2 components, got %d", out.Shape()[1])
	}
}

func TestKernelPCA_TransformNotFitted(t *testing.T) {
	kpca := NewKernelPCA(2)
	X := makeMatrix(5, 3, func(i, j int) float64 { return float64(i + j) })
	_, err := kpca.Transform(X)
	if !errors.Is(err, base.ErrNotFitted) {
		t.Errorf("expected ErrNotFitted, got %v", err)
	}
}

func TestKernelPCA_FitThenTransform(t *testing.T) {
	X := makeMatrix(10, 3, func(i, j int) float64 { return float64(i*3+j+1) * 0.1 })
	kpca := NewKernelPCA(2).WithKernel("rbf")
	if err := kpca.Fit(X, nil); err != nil {
		t.Fatalf("Fit: %v", err)
	}
	out, err := kpca.Transform(X)
	if err != nil {
		t.Fatalf("Transform: %v", err)
	}
	if out.Shape()[0] != 10 {
		t.Errorf("expected 10 rows, got %d", out.Shape()[0])
	}
}

func TestKernelPCA_NComponentsClamp(t *testing.T) {
	X := makeMatrix(5, 3, func(i, j int) float64 { return float64(i + j) })
	kpca := NewKernelPCA(100) // more than n_samples
	out, err := kpca.FitTransform(X, nil)
	if err != nil {
		t.Fatalf("FitTransform: %v", err)
	}
	if out.Shape()[1] > 5 {
		t.Errorf("components should be clamped to n_samples=5, got %d", out.Shape()[1])
	}
}

func TestKernelPCA_AutoGamma(t *testing.T) {
	X := makeMatrix(8, 4, func(i, j int) float64 { return float64(i + j) })
	kpca := NewKernelPCA(2).WithKernel("rbf") // gamma=0 → auto=1/4
	out, err := kpca.FitTransform(X, nil)
	if err != nil {
		t.Fatalf("FitTransform with auto gamma: %v", err)
	}
	if out.Shape()[1] != 2 {
		t.Errorf("expected 2 components, got %d", out.Shape()[1])
	}
}

func TestKernelPCA_GetSetParams(t *testing.T) {
	kpca := NewKernelPCA(3).WithKernel("poly")
	p := kpca.GetParams()
	if p["kernel"] != "poly" {
		t.Errorf("expected kernel=poly, got %v", p["kernel"])
	}
	_ = kpca.SetParams(map[string]any{"n_components": 5, "gamma": 0.1, "degree": 4})
	if kpca.NComponents != 5 || kpca.Gamma != 0.1 || kpca.Degree != 4 {
		t.Error("SetParams did not update correctly")
	}
}

func TestKernelPCA_SetParamsInvalidKernel(t *testing.T) {
	kpca := NewKernelPCA(2)
	if err := kpca.SetParams(map[string]any{"kernel": "bogus"}); err == nil {
		t.Error("expected error for invalid kernel")
	}
}

func TestKernelPCA_MarshalUnmarshal(t *testing.T) {
	X := makeMatrix(8, 3, func(i, j int) float64 { return float64(i*3 + j + 1) })
	kpca := NewKernelPCA(2).WithKernel("rbf")
	_ = kpca.Fit(X, nil)
	data, err := json.Marshal(kpca)
	if err != nil {
		t.Fatalf("MarshalJSON: %v", err)
	}
	var kpca2 KernelPCA
	if err := json.Unmarshal(data, &kpca2); err != nil {
		t.Fatalf("UnmarshalJSON: %v", err)
	}
	if kpca2.NComponents != 2 || !kpca2.fitted {
		t.Error("state not restored")
	}
}

func TestKernelPCA_InvalidInput(t *testing.T) {
	kpca := NewKernelPCA(2)
	X := numgo.NewNDArray([]int{5}, make([]float64, 5)) // 1D
	if err := kpca.Fit(X, nil); err == nil {
		t.Error("expected error for 1D input")
	}
}

func TestKernelPCA_InterfaceAssertions(t *testing.T) {
	kpca := NewKernelPCA(2)
	var _ base.Estimator = kpca
	var _ base.Transformer = kpca
}

func TestKernelPCA_FitTransformError(t *testing.T) {
	kpca := NewKernelPCA(2)
	if _, err := kpca.FitTransform(nil, nil); err == nil {
		t.Error("expected error from FitTransform with nil input")
	}
}

func TestKernelPCA_UnmarshalInvalidJSON(t *testing.T) {
	var kpca KernelPCA
	if err := kpca.UnmarshalJSON([]byte(`not-json`)); err == nil {
		t.Error("expected error for invalid JSON")
	}
}

func TestKernelPCA_SetParamsCoef0(t *testing.T) {
	kpca := NewKernelPCA(2)
	_ = kpca.SetParams(map[string]any{"coef0": 2.5})
	if kpca.Coef0 != 2.5 {
		t.Errorf("expected Coef0=2.5, got %f", kpca.Coef0)
	}
}
