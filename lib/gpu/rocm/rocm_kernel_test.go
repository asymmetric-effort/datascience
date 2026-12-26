//go:build rocm && cgo && unit

package rocm

import (
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
	"github.com/asymmetric-effort/datascience/lib/gpu/gputest"
)

// --- Kernel compliance suite on real ROCm hardware ---

func TestROCmKernelComplianceSuite(t *testing.T) {
	b := getBackend(t)
	defer b.Close()
	gputest.RunKernelComplianceSuite(t, b, 1e-12) // float64 precision
}

// --- Per-kernel accuracy comparison vs CPU ---

func TestROCmKernel_ReLUvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	inputs := []float64{-10, -1, -0.001, 0, 0.001, 1, 10}
	mr := mb.ReLU(inputs)
	cr := cb.ReLU(inputs)
	if !gputest.FloatsNear(mr, cr, 1e-12) {
		t.Errorf("rocm=%v cpu=%v", mr, cr)
	}
}

func TestROCmKernel_SigmoidvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	inputs := []float64{-5, -1, 0, 1, 5}
	mr := mb.Sigmoid(inputs)
	cr := cb.Sigmoid(inputs)
	if !gputest.FloatsNear(mr, cr, 1e-12) {
		t.Errorf("rocm=%v cpu=%v", mr, cr)
	}
}

func TestROCmKernel_TanhvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	inputs := []float64{-3, -1, 0, 1, 3}
	mr := mb.Tanh(inputs)
	cr := cb.Tanh(inputs)
	if !gputest.FloatsNear(mr, cr, 1e-12) {
		t.Errorf("rocm=%v cpu=%v", mr, cr)
	}
}

func TestROCmKernel_ClampvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	inputs := []float64{-10, -1, 0, 0.5, 1, 10}
	mr := mb.Clamp(inputs, -1, 1)
	cr := cb.Clamp(inputs, -1, 1)
	if !gputest.FloatsNear(mr, cr, 1e-12) {
		t.Errorf("rocm=%v cpu=%v", mr, cr)
	}
}

func TestROCmKernel_FusedMulAddvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	a := []float64{1.5, 2.5, 3.5}
	b := []float64{0.5, 1.5, 2.5}
	c := []float64{0.1, 0.2, 0.3}
	mr := mb.FusedMulAdd(a, b, c)
	cr := cb.FusedMulAdd(a, b, c)
	if !gputest.FloatsNear(mr, cr, 1e-12) {
		t.Errorf("rocm=%v cpu=%v", mr, cr)
	}
}

func TestROCmKernel_SumSquaresvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	data := []float64{3, 4}
	mr := mb.SumSquares(data)
	cr := cb.SumSquares(data)
	if math.Abs(mr-cr) > 1e-12 {
		t.Errorf("rocm=%v cpu=%v", mr, cr)
	}
}

func TestROCmKernel_MeanvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	data := []float64{1, 2, 3, 4, 5}
	mr := mb.Mean(data)
	cr := cb.Mean(data)
	if math.Abs(mr-cr) > 1e-12 {
		t.Errorf("rocm=%v cpu=%v", mr, cr)
	}
}

func TestROCmKernel_VariancevsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	data := []float64{1, 2, 3, 4, 5}
	mr := mb.Variance(data)
	cr := cb.Variance(data)
	if math.Abs(mr-cr) > 1e-12 {
		t.Errorf("rocm=%v cpu=%v", mr, cr)
	}
}

func TestROCmKernel_LeakyReLUvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	inputs := []float64{-2, -1, 0, 1, 2}
	mr := mb.LeakyReLU(inputs, 0.1)
	cr := cb.LeakyReLU(inputs, 0.1)
	if !gputest.FloatsNear(mr, cr, 1e-12) {
		t.Errorf("rocm=%v cpu=%v", mr, cr)
	}
}

func TestROCmKernel_ELUvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	inputs := []float64{-2, -1, 0, 1, 2}
	mr := mb.ELU(inputs, 1.0)
	cr := cb.ELU(inputs, 1.0)
	if !gputest.FloatsNear(mr, cr, 1e-12) {
		t.Errorf("rocm=%v cpu=%v", mr, cr)
	}
}

func TestROCmKernel_GELUvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	inputs := []float64{-2, -1, 0, 1, 2}
	mr := mb.GELU(inputs)
	cr := cb.GELU(inputs)
	if !gputest.FloatsNear(mr, cr, 1e-12) {
		t.Errorf("rocm=%v cpu=%v", mr, cr)
	}
}

func TestROCmKernel_SwishvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	inputs := []float64{-2, -1, 0, 1, 2}
	mr := mb.Swish(inputs)
	cr := cb.Swish(inputs)
	if !gputest.FloatsNear(mr, cr, 1e-12) {
		t.Errorf("rocm=%v cpu=%v", mr, cr)
	}
}

func TestROCmKernel_PowvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	inputs := []float64{1.0, 2.0, 3.0, 4.0}
	mr := mb.Pow(inputs, 2.0)
	cr := cb.Pow(inputs, 2.0)
	if !gputest.FloatsNear(mr, cr, 1e-12) {
		t.Errorf("rocm=%v cpu=%v", mr, cr)
	}
}

func TestROCmKernel_SignvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	inputs := []float64{-3, -0.5, 0, 0.5, 3}
	mr := mb.Sign(inputs)
	cr := cb.Sign(inputs)
	if !gputest.FloatsNear(mr, cr, 1e-12) {
		t.Errorf("rocm=%v cpu=%v", mr, cr)
	}
}

func TestROCmKernel_ThresholdvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	inputs := []float64{-1, 0, 0.5, 1, 2}
	mr := mb.Threshold(inputs, 0.5, -1.0)
	cr := cb.Threshold(inputs, 0.5, -1.0)
	if !gputest.FloatsNear(mr, cr, 1e-12) {
		t.Errorf("rocm=%v cpu=%v", mr, cr)
	}
}

func TestROCmKernel_TransposevsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	a := []float64{1, 2, 3, 4, 5, 6}
	mr := mb.Transpose(a, 2, 3)
	cr := cb.Transpose(a, 2, 3)
	if !gputest.FloatsNear(mr, cr, 1e-12) {
		t.Errorf("rocm=%v cpu=%v", mr, cr)
	}
}

func TestROCmKernel_L2NormvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	data := []float64{3, 4}
	mr := mb.L2Norm(data)
	cr := cb.L2Norm(data)
	if math.Abs(mr-cr) > 1e-12 {
		t.Errorf("rocm=%v cpu=%v", mr, cr)
	}
}

func TestROCmKernel_FillAndArange(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	mr := mb.Fill(5, 3.14)
	cr := cb.Fill(5, 3.14)
	if !gputest.FloatsNear(mr, cr, 1e-12) {
		t.Errorf("Fill: rocm=%v cpu=%v", mr, cr)
	}

	mr = mb.Arange(0, 5, 1)
	cr = cb.Arange(0, 5, 1)
	if !gputest.FloatsNear(mr, cr, 1e-12) {
		t.Errorf("Arange: rocm=%v cpu=%v", mr, cr)
	}
}

// --- Gradient kernels ---

func TestROCmKernel_ReLUGradvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	x := []float64{-1, 0, 1, 2}
	grad := []float64{1, 1, 1, 1}
	mr := mb.ReLUGrad(x, grad)
	cr := cb.ReLUGrad(x, grad)
	if !gputest.FloatsNear(mr, cr, 1e-12) {
		t.Errorf("rocm=%v cpu=%v", mr, cr)
	}
}

func TestROCmKernel_SigmoidGradvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	out := []float64{0.2, 0.5, 0.8}
	grad := []float64{1, 1, 1}
	mr := mb.SigmoidGrad(out, grad)
	cr := cb.SigmoidGrad(out, grad)
	if !gputest.FloatsNear(mr, cr, 1e-12) {
		t.Errorf("rocm=%v cpu=%v", mr, cr)
	}
}

func TestROCmKernel_TanhGradvsCPU(t *testing.T) {
	mb := getBackend(t)
	defer mb.Close()
	cb := gpu.NewCPUBackend()

	out := []float64{-0.5, 0, 0.5}
	grad := []float64{1, 1, 1}
	mr := mb.TanhGrad(out, grad)
	cr := cb.TanhGrad(out, grad)
	if !gputest.FloatsNear(mr, cr, 1e-12) {
		t.Errorf("rocm=%v cpu=%v", mr, cr)
	}
}

// --- Interface assertion ---

func TestROCmKernelBackendAssertion(t *testing.T) {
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
