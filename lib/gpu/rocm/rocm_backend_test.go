//go:build rocm && cgo && unit

package rocm

import (
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
	"github.com/asymmetric-effort/datascience/lib/gpu/gputest"
)

func getBackend(t *testing.T) *ROCmBackend {
	t.Helper()
	b, err := New()
	if err != nil {
		t.Skipf("ROCm not available: %v", err)
	}
	return b
}

// --- Compliance suite ---

func TestROCmComplianceSuite(t *testing.T) {
	b := getBackend(t)
	defer b.Close()
	gputest.RunComplianceSuite(t, b, 1e-12) // float64 precision
}

// --- Accuracy comparison vs CPU ---

func TestROCmVsCPU_MatMul(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	n := 100
	a := make([]float64, n*n)
	bm := make([]float64, n*n)
	for i := range a {
		a[i] = float64(i%10) / 10.0
		bm[i] = float64(i%7) / 7.0
	}

	rocmResult := mb.MatMul(a, bm, n, n, n)
	cpuResult := cb.MatMul(a, bm, n, n, n)

	for i := range rocmResult {
		if math.Abs(rocmResult[i]-cpuResult[i]) > 1e-9 {
			t.Fatalf("MatMul mismatch at %d: rocm=%f cpu=%f", i, rocmResult[i], cpuResult[i])
		}
	}
}

func TestROCmVsCPU_ElementWise(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	a := []float64{1.5, 2.5, 3.5, 4.5}
	b := []float64{0.5, 1.5, 2.5, 3.5}

	tests := []struct {
		name string
		mf   func([]float64, []float64) []float64
		cf   func([]float64, []float64) []float64
	}{
		{"Add", mb.ElementWiseAdd, cb.ElementWiseAdd},
		{"Sub", mb.ElementWiseSub, cb.ElementWiseSub},
		{"Mul", mb.ElementWiseMul, cb.ElementWiseMul},
		{"Div", mb.ElementWiseDiv, cb.ElementWiseDiv},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mr := tt.mf(a, b)
			cr := tt.cf(a, b)
			if !gputest.FloatsNear(mr, cr, 1e-12) {
				t.Errorf("rocm=%v cpu=%v", mr, cr)
			}
		})
	}
}

func TestROCmVsCPU_Softmax(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	a := []float64{1, 2, 3, 4, 5}
	mr := mb.Softmax(a)
	cr := cb.Softmax(a)
	if !gputest.FloatsNear(mr, cr, 1e-12) {
		t.Errorf("rocm=%v cpu=%v", mr, cr)
	}
}

func TestROCmVsCPU_ScalarOps(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	a := []float64{1.0, 2.0, 3.0, 4.0}

	t.Run("ScalarMul", func(t *testing.T) {
		mr := mb.ScalarMul(a, 2.5)
		cr := cb.ScalarMul(a, 2.5)
		if !gputest.FloatsNear(mr, cr, 1e-12) {
			t.Errorf("rocm=%v cpu=%v", mr, cr)
		}
	})

	t.Run("ScalarAdd", func(t *testing.T) {
		mr := mb.ScalarAdd(a, -1.0)
		cr := cb.ScalarAdd(a, -1.0)
		if !gputest.FloatsNear(mr, cr, 1e-12) {
			t.Errorf("rocm=%v cpu=%v", mr, cr)
		}
	})
}

func TestROCmVsCPU_Reductions(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	a := []float64{3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0}

	if math.Abs(mb.Sum(a)-cb.Sum(a)) > 1e-12 {
		t.Errorf("Sum: rocm=%v cpu=%v", mb.Sum(a), cb.Sum(a))
	}
	if math.Abs(mb.Max(a)-cb.Max(a)) > 1e-12 {
		t.Errorf("Max: rocm=%v cpu=%v", mb.Max(a), cb.Max(a))
	}
	if math.Abs(mb.Min(a)-cb.Min(a)) > 1e-12 {
		t.Errorf("Min: rocm=%v cpu=%v", mb.Min(a), cb.Min(a))
	}
}

func TestROCmVsCPU_Transcendental(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	a := []float64{0.5, 1.0, 2.0, 3.0}

	tests := []struct {
		name string
		mf   func([]float64) []float64
		cf   func([]float64) []float64
	}{
		{"Exp", mb.Exp, cb.Exp},
		{"Log", mb.Log, cb.Log},
		{"Sqrt", mb.Sqrt, cb.Sqrt},
		{"Abs", mb.Abs, cb.Abs},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mr := tt.mf(a)
			cr := tt.cf(a)
			if !gputest.FloatsNear(mr, cr, 1e-12) {
				t.Errorf("rocm=%v cpu=%v", mr, cr)
			}
		})
	}
}

// --- Device info ---

func TestROCmBackendName(t *testing.T) {
	b := getBackend(t)
	defer b.Close()
	if b.Name() != "rocm" {
		t.Errorf("expected 'rocm', got %q", b.Name())
	}
}

func TestROCmDeviceName(t *testing.T) {
	b := getBackend(t)
	defer b.Close()
	name := b.DeviceName(0)
	if name == "" {
		t.Error("DeviceName should return non-empty GPU name")
	}
	t.Logf("ROCm device: %s", name)
}

func TestROCmDeviceType(t *testing.T) {
	b := getBackend(t)
	defer b.Close()
	if b.DeviceType() != gpu.ROCm {
		t.Errorf("expected ROCm, got %v", b.DeviceType())
	}
}

// --- Resource management ---

func TestROCmClose(t *testing.T) {
	b, err := New()
	if err != nil {
		t.Skip("ROCm not available")
	}
	// Use it
	_ = b.MatMul([]float64{1, 0, 0, 1}, []float64{1, 2, 3, 4}, 2, 2, 2)
	// Close
	if err := b.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestROCmDoubleClose(t *testing.T) {
	b, err := New()
	if err != nil {
		t.Skip("ROCm not available")
	}
	b.Close()
	b.Close() // should not panic
}

// --- Interface assertions ---

func TestROCmBackendInterface(t *testing.T) {
	b := getBackend(t)
	defer b.Close()
	var _ gpu.Backend = b
	var _ gpu.GPUBackend = b
}

func TestROCmAsKernelBackend(t *testing.T) {
	b := getBackend(t)
	defer b.Close()
	kb, ok := gpu.AsKernelBackend(b)
	if !ok {
		t.Fatal("ROCmBackend should implement KernelBackend")
	}
	if kb.Name() != "rocm" {
		t.Errorf("got %q, want rocm", kb.Name())
	}
}
