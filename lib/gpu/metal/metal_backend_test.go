//go:build metal && darwin && cgo && unit

package metal

import (
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
	"github.com/asymmetric-effort/datascience/lib/gpu/gputest"
)

func getBackend(t *testing.T) *MetalBackend {
	t.Helper()
	b, err := New()
	if err != nil {
		t.Skipf("Metal not available: %v", err)
	}
	b.alwaysGPU = true // small inputs would otherwise run on the CPU
	return b
}

// --- Compliance suite ---

func TestMetalComplianceSuite(t *testing.T) {
	b := getBackend(t)
	defer b.Close()
	gputest.RunComplianceSuite(t, b, 1e-6) // float32 tolerance
}

// --- Accuracy comparison vs CPU ---

func TestMetalVsCPU_MatMul(t *testing.T) {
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

	metalResult := mb.MatMul(a, bm, n, n, n)
	cpuResult := cb.MatMul(a, bm, n, n, n)

	for i := range metalResult {
		if math.Abs(metalResult[i]-cpuResult[i]) > 1e-3 {
			t.Fatalf("MatMul mismatch at %d: metal=%f cpu=%f", i, metalResult[i], cpuResult[i])
		}
	}
}

func TestMetalVsCPU_ElementWise(t *testing.T) {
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
			if !gputest.FloatsNear(mr, cr, 1e-6) {
				t.Errorf("metal=%v cpu=%v", mr, cr)
			}
		})
	}
}

func TestMetalVsCPU_Softmax(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	a := []float64{1, 2, 3, 4, 5}
	mr := mb.Softmax(a)
	cr := cb.Softmax(a)
	if !gputest.FloatsNear(mr, cr, 1e-5) {
		t.Errorf("metal=%v cpu=%v", mr, cr)
	}
}

// --- Device info ---

func TestMetalDeviceName(t *testing.T) {
	b := getBackend(t)
	defer b.Close()
	name := b.DeviceName(0)
	if name == "" {
		t.Error("DeviceName should return non-empty GPU name")
	}
	t.Logf("Metal device: %s", name)
}

func TestMetalMemoryTotal(t *testing.T) {
	b := getBackend(t)
	defer b.Close()
	mem := b.MemoryTotal()
	if mem <= 0 {
		t.Errorf("MemoryTotal should be > 0, got %d", mem)
	}
	t.Logf("Metal GPU memory: %d MB", mem/(1024*1024))
}

func TestMetalIsAvailable(t *testing.T) {
	b := getBackend(t)
	defer b.Close()
	if !b.IsAvailable() {
		t.Error("IsAvailable should be true on Metal hardware")
	}
}

// --- Resource management ---

func TestMetalClose(t *testing.T) {
	b, err := New()
	if err != nil {
		t.Skip("Metal not available")
	}
	// Use it
	_ = b.MatMul([]float64{1, 0, 0, 1}, []float64{1, 2, 3, 4}, 2, 2, 2)
	// Close
	if err := b.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestMetalDoubleClose(t *testing.T) {
	b, err := New()
	if err != nil {
		t.Skip("Metal not available")
	}
	b.Close()
	b.Close() // should not panic
}
