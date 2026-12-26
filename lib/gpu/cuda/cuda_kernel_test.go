//go:build cuda && cgo && unit

package cuda

import (
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
	"github.com/asymmetric-effort/datascience/lib/gpu/gputest"
)

// --- Kernel compliance suite on real CUDA hardware ---

func TestCUDAKernelComplianceSuite(t *testing.T) {
	b := getBackend(t)
	defer b.Close()
	gputest.RunKernelComplianceSuite(t, b, 1e-12) // float64 tolerance
}

// --- Per-kernel accuracy comparison vs CPU ---

func TestCUDAKernel_ReLUvsCPU(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	inputs := []float64{-10, -1, -0.001, 0, 0.001, 1, 10}
	gr := cb.ReLU(inputs)
	cr := cpu.ReLU(inputs)
	if !gputest.FloatsNear(gr, cr, 1e-12) {
		t.Errorf("cuda=%v cpu=%v", gr, cr)
	}
}

func TestCUDAKernel_SigmoidvsCPU(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	inputs := []float64{-5, -1, 0, 1, 5}
	gr := cb.Sigmoid(inputs)
	cr := cpu.Sigmoid(inputs)
	if !gputest.FloatsNear(gr, cr, 1e-12) {
		t.Errorf("cuda=%v cpu=%v", gr, cr)
	}
}

func TestCUDAKernel_TanhvsCPU(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	inputs := []float64{-3, -1, 0, 1, 3}
	gr := cb.Tanh(inputs)
	cr := cpu.Tanh(inputs)
	if !gputest.FloatsNear(gr, cr, 1e-12) {
		t.Errorf("cuda=%v cpu=%v", gr, cr)
	}
}

func TestCUDAKernel_ClampvsCPU(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	inputs := []float64{-10, -1, 0, 0.5, 1, 10}
	gr := cb.Clamp(inputs, -1, 1)
	cr := cpu.Clamp(inputs, -1, 1)
	if !gputest.FloatsNear(gr, cr, 1e-12) {
		t.Errorf("cuda=%v cpu=%v", gr, cr)
	}
}

func TestCUDAKernel_FusedMulAddvsCPU(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	a := []float64{1.5, 2.5, 3.5}
	b := []float64{0.5, 1.5, 2.5}
	c := []float64{0.1, 0.2, 0.3}
	gr := cb.FusedMulAdd(a, b, c)
	cr := cpu.FusedMulAdd(a, b, c)
	if !gputest.FloatsNear(gr, cr, 1e-12) {
		t.Errorf("cuda=%v cpu=%v", gr, cr)
	}
}

func TestCUDAKernel_SumSquaresvsCPU(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	data := []float64{3, 4}
	gr := cb.SumSquares(data)
	cr := cpu.SumSquares(data)
	if math.Abs(gr-cr) > 1e-12 {
		t.Errorf("cuda=%v cpu=%v", gr, cr)
	}
}

func TestCUDAKernel_MeanvsCPU(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	data := []float64{1, 2, 3, 4, 5}
	gr := cb.Mean(data)
	cr := cpu.Mean(data)
	if math.Abs(gr-cr) > 1e-12 {
		t.Errorf("cuda=%v cpu=%v", gr, cr)
	}
}

func TestCUDAKernel_VariancevsCPU(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	data := []float64{1, 2, 3, 4, 5}
	gr := cb.Variance(data)
	cr := cpu.Variance(data)
	if math.Abs(gr-cr) > 1e-12 {
		t.Errorf("cuda=%v cpu=%v", gr, cr)
	}
}

func TestCUDAKernel_LeakyReLUvsCPU(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	inputs := []float64{-2, -1, 0, 1, 2}
	gr := cb.LeakyReLU(inputs, 0.1)
	cr := cpu.LeakyReLU(inputs, 0.1)
	if !gputest.FloatsNear(gr, cr, 1e-12) {
		t.Errorf("cuda=%v cpu=%v", gr, cr)
	}
}

func TestCUDAKernel_ELUvsCPU(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	inputs := []float64{-2, -1, 0, 1, 2}
	gr := cb.ELU(inputs, 1.0)
	cr := cpu.ELU(inputs, 1.0)
	if !gputest.FloatsNear(gr, cr, 1e-12) {
		t.Errorf("cuda=%v cpu=%v", gr, cr)
	}
}

func TestCUDAKernel_GELUvsCPU(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	inputs := []float64{-2, -1, 0, 1, 2}
	gr := cb.GELU(inputs)
	cr := cpu.GELU(inputs)
	if !gputest.FloatsNear(gr, cr, 1e-12) {
		t.Errorf("cuda=%v cpu=%v", gr, cr)
	}
}

func TestCUDAKernel_SwishvsCPU(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	inputs := []float64{-2, -1, 0, 1, 2}
	gr := cb.Swish(inputs)
	cr := cpu.Swish(inputs)
	if !gputest.FloatsNear(gr, cr, 1e-12) {
		t.Errorf("cuda=%v cpu=%v", gr, cr)
	}
}

func TestCUDAKernel_PowvsCPU(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	inputs := []float64{1, 2, 3, 4}
	gr := cb.Pow(inputs, 2.0)
	cr := cpu.Pow(inputs, 2.0)
	if !gputest.FloatsNear(gr, cr, 1e-12) {
		t.Errorf("cuda=%v cpu=%v", gr, cr)
	}
}

func TestCUDAKernel_SignvsCPU(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	inputs := []float64{-3, -0.5, 0, 0.5, 3}
	gr := cb.Sign(inputs)
	cr := cpu.Sign(inputs)
	if !gputest.FloatsNear(gr, cr, 1e-12) {
		t.Errorf("cuda=%v cpu=%v", gr, cr)
	}
}

func TestCUDAKernel_ThresholdvsCPU(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	inputs := []float64{-1, 0, 0.5, 1, 2}
	gr := cb.Threshold(inputs, 0.5, -1.0)
	cr := cpu.Threshold(inputs, 0.5, -1.0)
	if !gputest.FloatsNear(gr, cr, 1e-12) {
		t.Errorf("cuda=%v cpu=%v", gr, cr)
	}
}

func TestCUDAKernel_ReLUGradvsCPU(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	x := []float64{-1, 0, 1, 2}
	grad := []float64{1, 1, 1, 1}
	gr := cb.ReLUGrad(x, grad)
	cr := cpu.ReLUGrad(x, grad)
	if !gputest.FloatsNear(gr, cr, 1e-12) {
		t.Errorf("cuda=%v cpu=%v", gr, cr)
	}
}

func TestCUDAKernel_SigmoidGradvsCPU(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	out := []float64{0.2, 0.5, 0.8}
	grad := []float64{1, 1, 1}
	gr := cb.SigmoidGrad(out, grad)
	cr := cpu.SigmoidGrad(out, grad)
	if !gputest.FloatsNear(gr, cr, 1e-12) {
		t.Errorf("cuda=%v cpu=%v", gr, cr)
	}
}

func TestCUDAKernel_TanhGradvsCPU(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	out := []float64{-0.5, 0, 0.5}
	grad := []float64{1, 1, 1}
	gr := cb.TanhGrad(out, grad)
	cr := cpu.TanhGrad(out, grad)
	if !gputest.FloatsNear(gr, cr, 1e-12) {
		t.Errorf("cuda=%v cpu=%v", gr, cr)
	}
}

func TestCUDAKernel_TransposevsCPU(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	a := []float64{1, 2, 3, 4, 5, 6}
	gr := cb.Transpose(a, 2, 3)
	cr := cpu.Transpose(a, 2, 3)
	if !gputest.FloatsNear(gr, cr, 1e-12) {
		t.Errorf("cuda=%v cpu=%v", gr, cr)
	}
}

func TestCUDAKernel_L2NormvsCPU(t *testing.T) {
	cb := getBackend(t)
	defer cb.Close()
	cpu := gpu.NewCPUBackend()

	data := []float64{3, 4}
	gr := cb.L2Norm(data)
	cr := cpu.L2Norm(data)
	if math.Abs(gr-cr) > 1e-12 {
		t.Errorf("cuda=%v cpu=%v", gr, cr)
	}
}

// --- Interface assertion ---

func TestCUDAKernelBackendAssertion(t *testing.T) {
	b := getBackend(t)
	defer b.Close()
	kb, ok := gpu.AsKernelBackend(b)
	if !ok {
		t.Fatal("CUDABackend should implement KernelBackend")
	}
	if kb.Name() != "cuda" {
		t.Errorf("got %q, want cuda", kb.Name())
	}
}
