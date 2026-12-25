//go:build metal && darwin && cgo && unit

package metal

import (
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
	"github.com/asymmetric-effort/datascience/lib/gpu/gputest"
)

// --- Kernel compliance suite on real Metal hardware ---

func TestMetalKernelComplianceSuite(t *testing.T) {
	b := getBackend(t)
	defer b.Close()
	gputest.RunKernelComplianceSuite(t, b, 1e-6) // float32 tolerance
}

// --- Per-kernel accuracy comparison vs CPU ---

func TestMetalKernel_ReLUvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	inputs := []float64{-10, -1, -0.001, 0, 0.001, 1, 10}
	mr := mb.ReLU(inputs)
	cr := cb.ReLU(inputs)
	if !gputest.FloatsNear(mr, cr, 1e-6) {
		t.Errorf("metal=%v cpu=%v", mr, cr)
	}
}

func TestMetalKernel_SigmoidvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	inputs := []float64{-5, -1, 0, 1, 5}
	mr := mb.Sigmoid(inputs)
	cr := cb.Sigmoid(inputs)
	if !gputest.FloatsNear(mr, cr, 1e-5) {
		t.Errorf("metal=%v cpu=%v", mr, cr)
	}
}

func TestMetalKernel_TanhvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	inputs := []float64{-3, -1, 0, 1, 3}
	mr := mb.Tanh(inputs)
	cr := cb.Tanh(inputs)
	if !gputest.FloatsNear(mr, cr, 1e-6) {
		t.Errorf("metal=%v cpu=%v", mr, cr)
	}
}

func TestMetalKernel_ClampvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	inputs := []float64{-10, -1, 0, 0.5, 1, 10}
	mr := mb.Clamp(inputs, -1, 1)
	cr := cb.Clamp(inputs, -1, 1)
	if !gputest.FloatsNear(mr, cr, 1e-6) {
		t.Errorf("metal=%v cpu=%v", mr, cr)
	}
}

func TestMetalKernel_FusedMulAddvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	a := []float64{1.5, 2.5, 3.5}
	b := []float64{0.5, 1.5, 2.5}
	c := []float64{0.1, 0.2, 0.3}
	mr := mb.FusedMulAdd(a, b, c)
	cr := cb.FusedMulAdd(a, b, c)
	if !gputest.FloatsNear(mr, cr, 1e-5) {
		t.Errorf("metal=%v cpu=%v", mr, cr)
	}
}

func TestMetalKernel_SumSquaresvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	data := []float64{3, 4}
	mr := mb.SumSquares(data)
	cr := cb.SumSquares(data)
	if math.Abs(mr-cr) > 1e-3 {
		t.Errorf("metal=%v cpu=%v", mr, cr)
	}
}

func TestMetalKernel_MeanvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	data := []float64{1, 2, 3, 4, 5}
	mr := mb.Mean(data)
	cr := cb.Mean(data)
	if math.Abs(mr-cr) > 1e-6 {
		t.Errorf("metal=%v cpu=%v", mr, cr)
	}
}

func TestMetalKernel_VariancevsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	data := []float64{1, 2, 3, 4, 5}
	mr := mb.Variance(data)
	cr := cb.Variance(data)
	if math.Abs(mr-cr) > 1e-5 {
		t.Errorf("metal=%v cpu=%v", mr, cr)
	}
}

// --- Interface assertion ---

func TestMetalKernelBackendAssertion(t *testing.T) {
	b := getBackend(t)
	defer b.Close()
	kb, ok := gpu.AsKernelBackend(b)
	if !ok {
		t.Fatal("MetalBackend should implement KernelBackend")
	}
	if kb.Name() != "metal" {
		t.Errorf("got %q, want metal", kb.Name())
	}
}
