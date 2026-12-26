//go:build cuda && cgo && unit

package cuda

import (
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
	"github.com/asymmetric-effort/datascience/lib/gpu/gputest"
)

func getBackend(t *testing.T) *CUDABackend {
	t.Helper()
	b, err := New()
	if err != nil {
		t.Skipf("CUDA not available: %v", err)
	}
	return b
}

// --- Compliance suite ---

func TestCUDAComplianceSuite(t *testing.T) {
	b := getBackend(t)
	defer b.Close()
	gputest.RunComplianceSuite(t, b, 1e-12) // float64 tolerance
}

// --- Accuracy comparison vs CPU ---

func TestCUDAVsCPU_MatMul(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	n := 100
	a := make([]float64, n*n)
	bm := make([]float64, n*n)
	for i := range a {
		a[i] = float64(i%10) / 10.0
		bm[i] = float64(i%7) / 7.0
	}

	cudaResult := cb.MatMul(a, bm, n, n, n)
	cpuResult := cpu.MatMul(a, bm, n, n, n)

	for i := range cudaResult {
		if math.Abs(cudaResult[i]-cpuResult[i]) > 1e-10 {
			t.Fatalf("MatMul mismatch at %d: cuda=%f cpu=%f", i, cudaResult[i], cpuResult[i])
		}
	}
}

func TestCUDAVsCPU_ElementWise(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	a := []float64{1.5, 2.5, 3.5, 4.5}
	b := []float64{0.5, 1.5, 2.5, 3.5}

	tests := []struct {
		name string
		cf   func([]float64, []float64) []float64
		gf   func([]float64, []float64) []float64
	}{
		{"Add", cpu.ElementWiseAdd, cb.ElementWiseAdd},
		{"Sub", cpu.ElementWiseSub, cb.ElementWiseSub},
		{"Mul", cpu.ElementWiseMul, cb.ElementWiseMul},
		{"Div", cpu.ElementWiseDiv, cb.ElementWiseDiv},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cr := tt.cf(a, b)
			gr := tt.gf(a, b)
			if !gputest.FloatsNear(cr, gr, 1e-12) {
				t.Errorf("cpu=%v cuda=%v", cr, gr)
			}
		})
	}
}

func TestCUDAVsCPU_Softmax(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	a := []float64{1, 2, 3, 4, 5}
	cr := cpu.Softmax(a)
	gr := cb.Softmax(a)
	if !gputest.FloatsNear(cr, gr, 1e-12) {
		t.Errorf("cpu=%v cuda=%v", cr, gr)
	}
}

// --- Device info ---

func TestCUDADeviceName(t *testing.T) {
	b := getBackend(t)
	defer b.Close()
	name := b.DeviceName(0)
	if name == "" {
		t.Error("DeviceName should return non-empty GPU name")
	}
	t.Logf("CUDA device: %s", name)
}

func TestCUDAIsAvailable(t *testing.T) {
	b := getBackend(t)
	defer b.Close()
	if !b.IsAvailable() {
		t.Error("IsAvailable should be true on CUDA hardware")
	}
}

func TestCUDADeviceCount(t *testing.T) {
	b := getBackend(t)
	defer b.Close()
	if b.DeviceCount() < 1 {
		t.Error("DeviceCount should be >= 1")
	}
}

func TestCUDADeviceType(t *testing.T) {
	b := getBackend(t)
	defer b.Close()
	if b.DeviceType() != gpu.CUDA {
		t.Errorf("expected CUDA, got %v", b.DeviceType())
	}
}

// --- Resource management ---

func TestCUDAClose(t *testing.T) {
	b, err := New()
	if err != nil {
		t.Skip("CUDA not available")
	}
	// Use it
	_ = b.MatMul([]float64{1, 0, 0, 1}, []float64{1, 2, 3, 4}, 2, 2, 2)
	// Close
	if err := b.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestCUDADoubleClose(t *testing.T) {
	b, err := New()
	if err != nil {
		t.Skip("CUDA not available")
	}
	b.Close()
	b.Close() // should not panic
}

// --- Interface assertions ---

func TestCUDABackendAssertion(t *testing.T) {
	b := getBackend(t)
	defer b.Close()
	var _ gpu.Backend = b
	var _ gpu.GPUBackend = b
}

func TestCUDAAsKernelBackend(t *testing.T) {
	b := getBackend(t)
	defer b.Close()
	kb, ok := gpu.AsKernelBackend(b)
	if !ok {
		t.Fatal("CUDABackend should implement KernelBackend")
	}
	if kb.Name() != "cuda" {
		t.Errorf("expected 'cuda', got %q", kb.Name())
	}
}
