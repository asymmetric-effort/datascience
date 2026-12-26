//go:build unit

package gputest

import (
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// crossBackendTest defines a backend to compare against the CPU reference.
type crossBackendTest struct {
	name string
	b    gpu.KernelBackend
	tol  float64 // tolerance (1e-6 for float32, 1e-12 for float64)
}

func crossBackends() []crossBackendTest {
	return []crossBackendTest{
		{"SoftwareMetal", NewSoftwareMetalBackend(), 1e-5},
		{"SoftwareCUDA", NewSoftwareCUDABackend(), 1e-12},
		{"SoftwareROCm", NewSoftwareROCmBackend(), 1e-12},
	}
}

// --- Backend interface: cross-backend comparison against CPU ---

func TestCrossBackend_MatMul(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	a := []float64{1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5}
	b := []float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9}
	want := cpu.MatMul(a, b, 3, 3, 3)
	for _, cb := range crossBackends() {
		t.Run(cb.name, func(t *testing.T) {
			got := cb.b.MatMul(a, b, 3, 3, 3)
			assertFloatsNear(t, "matmul", got, want, cb.tol)
		})
	}
}

func TestCrossBackend_ElementWiseOps(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	a := []float64{1.1, 2.2, 3.3, 4.4, 5.5}
	b := []float64{0.5, 1.5, 2.5, 3.5, 4.5}

	tests := []struct {
		name string
		cpuf func([]float64, []float64) []float64
		bf   func(gpu.Backend, []float64, []float64) []float64
	}{
		{"Add", cpu.ElementWiseAdd, func(b gpu.Backend, a, bv []float64) []float64 { return b.ElementWiseAdd(a, bv) }},
		{"Sub", cpu.ElementWiseSub, func(b gpu.Backend, a, bv []float64) []float64 { return b.ElementWiseSub(a, bv) }},
		{"Mul", cpu.ElementWiseMul, func(b gpu.Backend, a, bv []float64) []float64 { return b.ElementWiseMul(a, bv) }},
		{"Div", cpu.ElementWiseDiv, func(b gpu.Backend, a, bv []float64) []float64 { return b.ElementWiseDiv(a, bv) }},
	}

	for _, tt := range tests {
		want := tt.cpuf(a, b)
		for _, cb := range crossBackends() {
			t.Run(tt.name+"/"+cb.name, func(t *testing.T) {
				got := tt.bf(cb.b, a, b)
				assertFloatsNear(t, tt.name, got, want, cb.tol)
			})
		}
	}
}

func TestCrossBackend_ScalarOps(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	a := []float64{1.1, 2.2, 3.3, 4.4}
	s := 2.7

	for _, cb := range crossBackends() {
		t.Run("ScalarMul/"+cb.name, func(t *testing.T) {
			assertFloatsNear(t, "smul", cb.b.ScalarMul(a, s), cpu.ScalarMul(a, s), cb.tol)
		})
		t.Run("ScalarAdd/"+cb.name, func(t *testing.T) {
			assertFloatsNear(t, "sadd", cb.b.ScalarAdd(a, s), cpu.ScalarAdd(a, s), cb.tol)
		})
	}
}

func TestCrossBackend_Transcendental(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	a := []float64{0.1, 0.5, 1.0, 2.0, 3.0}

	for _, cb := range crossBackends() {
		t.Run("Exp/"+cb.name, func(t *testing.T) {
			assertFloatsNear(t, "exp", cb.b.Exp(a), cpu.Exp(a), cb.tol)
		})
		t.Run("Log/"+cb.name, func(t *testing.T) {
			assertFloatsNear(t, "log", cb.b.Log(a), cpu.Log(a), cb.tol)
		})
		t.Run("Sqrt/"+cb.name, func(t *testing.T) {
			assertFloatsNear(t, "sqrt", cb.b.Sqrt(a), cpu.Sqrt(a), cb.tol)
		})
		t.Run("Abs/"+cb.name, func(t *testing.T) {
			mixed := []float64{-3.3, -1.1, 0, 1.1, 3.3}
			assertFloatsNear(t, "abs", cb.b.Abs(mixed), cpu.Abs(mixed), cb.tol)
		})
	}
}

func TestCrossBackend_Reductions(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	a := []float64{3.1, 1.4, 4.1, 1.5, 9.2, 6.5, 3.5}

	for _, cb := range crossBackends() {
		t.Run("Sum/"+cb.name, func(t *testing.T) {
			assertNear(t, "sum", cb.b.Sum(a), cpu.Sum(a), cb.tol)
		})
		t.Run("Max/"+cb.name, func(t *testing.T) {
			assertNear(t, "max", cb.b.Max(a), cpu.Max(a), cb.tol)
		})
		t.Run("Min/"+cb.name, func(t *testing.T) {
			assertNear(t, "min", cb.b.Min(a), cpu.Min(a), cb.tol)
		})
		t.Run("ArgMax/"+cb.name, func(t *testing.T) {
			assertEqual(t, "argmax", cb.b.ArgMax(a), cpu.ArgMax(a))
		})
		t.Run("ArgMin/"+cb.name, func(t *testing.T) {
			assertEqual(t, "argmin", cb.b.ArgMin(a), cpu.ArgMin(a))
		})
		t.Run("Dot/"+cb.name, func(t *testing.T) {
			b := []float64{2.7, 1.8, 2.8, 1.8, 2.8, 4.5, 9.0}
			assertNear(t, "dot", cb.b.Dot(a, b), cpu.Dot(a, b), cb.tol)
		})
	}
}

func TestCrossBackend_Normalize(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	a := []float64{3, 7, 5, 15, 20}
	want := cpu.Normalize(a)
	for _, cb := range crossBackends() {
		t.Run(cb.name, func(t *testing.T) {
			assertFloatsNear(t, "norm", cb.b.Normalize(a), want, cb.tol)
		})
	}
}

func TestCrossBackend_Softmax(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	a := []float64{1.0, 2.0, 3.0, 4.0, 5.0}
	want := cpu.Softmax(a)
	for _, cb := range crossBackends() {
		t.Run(cb.name, func(t *testing.T) {
			got := cb.b.Softmax(a)
			assertFloatsNear(t, "softmax", got, want, cb.tol)
		})
	}
}

func TestCrossBackend_LogSumExp(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	a := []float64{1.0, 2.0, 3.0, 4.0}
	for _, cb := range crossBackends() {
		t.Run(cb.name, func(t *testing.T) {
			assertNear(t, "lse", cb.b.LogSumExp(a), cpu.LogSumExp(a), cb.tol)
		})
	}
}

func TestCrossBackend_FactorOps(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	aV := []float64{0.3, 0.7}
	bV := []float64{0.2, 0.5, 0.3}
	aS, bS, rS := []int{2}, []int{3}, []int{2, 3}

	for _, cb := range crossBackends() {
		t.Run("FactorProduct/"+cb.name, func(t *testing.T) {
			assertFloatsNear(t, "fprod", cb.b.FactorProduct(aV, aS, bV, bS, rS), cpu.FactorProduct(aV, aS, bV, bS, rS), cb.tol)
		})

		vals := []float64{1, 2, 3, 4, 5, 6}
		shape := []int{2, 3}

		t.Run("Marginalize/"+cb.name, func(t *testing.T) {
			gotV, gotS := cb.b.Marginalize(vals, shape, 0)
			wantV, wantS := cpu.Marginalize(vals, shape, 0)
			assertFloatsNear(t, "marg v", gotV, wantV, cb.tol)
			assertIntsEqual(t, "marg s", gotS, wantS)
		})

		t.Run("FactorReduce/"+cb.name, func(t *testing.T) {
			gotV, gotS := cb.b.FactorReduce(vals, shape, 1, 2)
			wantV, wantS := cpu.FactorReduce(vals, shape, 1, 2)
			assertFloatsNear(t, "fred v", gotV, wantV, cb.tol)
			assertIntsEqual(t, "fred s", gotS, wantS)
		})

		t.Run("FactorMaximize/"+cb.name, func(t *testing.T) {
			gotV, gotS := cb.b.FactorMaximize(vals, shape, 1)
			wantV, wantS := cpu.FactorMaximize(vals, shape, 1)
			assertFloatsNear(t, "fmax v", gotV, wantV, cb.tol)
			assertIntsEqual(t, "fmax s", gotS, wantS)
		})
	}
}

func TestCrossBackend_BatchOps(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	a := []float64{1, 2, 3, 4, 5, 6, 7, 8}
	b := []float64{1, 0, 0, 1, 2, 0, 0, 2}

	for _, cb := range crossBackends() {
		t.Run("BatchMatMul/"+cb.name, func(t *testing.T) {
			assertFloatsNear(t, "bmm", cb.b.BatchMatMul(a, b, 2, 2, 2, 2), cpu.BatchMatMul(a, b, 2, 2, 2, 2), cb.tol)
		})
		t.Run("BatchNormalize/"+cb.name, func(t *testing.T) {
			data := []float64{1, 2, 3, 4, 10, 20, 30, 40}
			assertFloatsNear(t, "bnorm", cb.b.BatchNormalize(data, 2, 4), cpu.BatchNormalize(data, 2, 4), cb.tol)
		})
	}
}

// --- KernelBackend: cross-backend comparison against CPU ---

func TestCrossBackend_Activations(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	inputs := []float64{-3.0, -1.5, -0.5, 0, 0.5, 1.5, 3.0}

	for _, cb := range crossBackends() {
		t.Run("ReLU/"+cb.name, func(t *testing.T) {
			assertFloatsNear(t, "relu", cb.b.ReLU(inputs), cpu.ReLU(inputs), cb.tol)
		})
		t.Run("LeakyReLU/"+cb.name, func(t *testing.T) {
			assertFloatsNear(t, "lrelu", cb.b.LeakyReLU(inputs, 0.01), cpu.LeakyReLU(inputs, 0.01), cb.tol)
		})
		t.Run("ELU/"+cb.name, func(t *testing.T) {
			assertFloatsNear(t, "elu", cb.b.ELU(inputs, 1.0), cpu.ELU(inputs, 1.0), cb.tol)
		})
		t.Run("GELU/"+cb.name, func(t *testing.T) {
			assertFloatsNear(t, "gelu", cb.b.GELU(inputs), cpu.GELU(inputs), cb.tol)
		})
		t.Run("Swish/"+cb.name, func(t *testing.T) {
			assertFloatsNear(t, "swish", cb.b.Swish(inputs), cpu.Swish(inputs), cb.tol)
		})
		t.Run("Sigmoid/"+cb.name, func(t *testing.T) {
			assertFloatsNear(t, "sig", cb.b.Sigmoid(inputs), cpu.Sigmoid(inputs), cb.tol)
		})
		t.Run("Tanh/"+cb.name, func(t *testing.T) {
			assertFloatsNear(t, "tanh", cb.b.Tanh(inputs), cpu.Tanh(inputs), cb.tol)
		})
		t.Run("Clamp/"+cb.name, func(t *testing.T) {
			assertFloatsNear(t, "clamp", cb.b.Clamp(inputs, -1, 1), cpu.Clamp(inputs, -1, 1), cb.tol)
		})
	}
}

func TestCrossBackend_Gradients(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	x := []float64{-2.0, -0.5, 0.0, 0.5, 2.0}
	grad := []float64{1.0, 1.0, 1.0, 1.0, 1.0}
	sigOut := cpu.Sigmoid(x) // realistic sigmoid outputs for SigmoidGrad
	tanhOut := cpu.Tanh(x)   // realistic tanh outputs for TanhGrad

	for _, cb := range crossBackends() {
		t.Run("ReLUGrad/"+cb.name, func(t *testing.T) {
			assertFloatsNear(t, "relu_grad", cb.b.ReLUGrad(x, grad), cpu.ReLUGrad(x, grad), cb.tol)
		})
		t.Run("SigmoidGrad/"+cb.name, func(t *testing.T) {
			assertFloatsNear(t, "sig_grad", cb.b.SigmoidGrad(sigOut, grad), cpu.SigmoidGrad(sigOut, grad), cb.tol)
		})
		t.Run("TanhGrad/"+cb.name, func(t *testing.T) {
			assertFloatsNear(t, "tanh_grad", cb.b.TanhGrad(tanhOut, grad), cpu.TanhGrad(tanhOut, grad), cb.tol)
		})
	}
}

func TestCrossBackend_MathOps(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	a := []float64{0.5, 1.0, 2.0, 4.0, 9.0}

	for _, cb := range crossBackends() {
		t.Run("Pow_square/"+cb.name, func(t *testing.T) {
			assertFloatsNear(t, "pow2", cb.b.Pow(a, 2), cpu.Pow(a, 2), cb.tol)
		})
		t.Run("Pow_sqrt/"+cb.name, func(t *testing.T) {
			assertFloatsNear(t, "pow.5", cb.b.Pow(a, 0.5), cpu.Pow(a, 0.5), cb.tol)
		})
		t.Run("Sign/"+cb.name, func(t *testing.T) {
			mixed := []float64{-5, -0.1, 0, 0.1, 5}
			assertFloatsNear(t, "sign", cb.b.Sign(mixed), cpu.Sign(mixed), cb.tol)
		})
	}
}

func TestCrossBackend_Transpose(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	a := []float64{1.1, 2.2, 3.3, 4.4, 5.5, 6.6}
	for _, cb := range crossBackends() {
		t.Run(cb.name, func(t *testing.T) {
			assertFloatsNear(t, "trans", cb.b.Transpose(a, 2, 3), cpu.Transpose(a, 2, 3), cb.tol)
		})
	}
}

func TestCrossBackend_KernelReductions(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	a := []float64{1.1, 2.2, 3.3, 4.4, 5.5}

	for _, cb := range crossBackends() {
		t.Run("SumSquares/"+cb.name, func(t *testing.T) {
			assertNear(t, "ss", cb.b.SumSquares(a), cpu.SumSquares(a), cb.tol)
		})
		t.Run("Mean/"+cb.name, func(t *testing.T) {
			assertNear(t, "mean", cb.b.Mean(a), cpu.Mean(a), cb.tol)
		})
		t.Run("Variance/"+cb.name, func(t *testing.T) {
			assertNear(t, "var", cb.b.Variance(a), cpu.Variance(a), cb.tol)
		})
		t.Run("L2Norm/"+cb.name, func(t *testing.T) {
			assertNear(t, "l2", cb.b.L2Norm(a), cpu.L2Norm(a), cb.tol)
		})
	}
}

func TestCrossBackend_FusedMulAdd(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	a := []float64{1.1, 2.2, 3.3}
	b := []float64{4.4, 5.5, 6.6}
	c := []float64{7.7, 8.8, 9.9}
	for _, cb := range crossBackends() {
		t.Run(cb.name, func(t *testing.T) {
			assertFloatsNear(t, "fma", cb.b.FusedMulAdd(a, b, c), cpu.FusedMulAdd(a, b, c), cb.tol)
		})
	}
}

func TestCrossBackend_Fill(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	for _, cb := range crossBackends() {
		t.Run(cb.name, func(t *testing.T) {
			assertFloatsNear(t, "fill", cb.b.Fill(5, 3.14), cpu.Fill(5, 3.14), cb.tol)
		})
	}
}

func TestCrossBackend_Arange(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	for _, cb := range crossBackends() {
		t.Run("int_step/"+cb.name, func(t *testing.T) {
			assertFloatsNear(t, "arange", cb.b.Arange(0, 5, 1), cpu.Arange(0, 5, 1), cb.tol)
		})
		t.Run("frac_step/"+cb.name, func(t *testing.T) {
			assertFloatsNear(t, "arange_frac", cb.b.Arange(0, 1, 0.25), cpu.Arange(0, 1, 0.25), cb.tol)
		})
	}
}

func TestCrossBackend_Threshold(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	a := []float64{-2, -1, 0, 1, 2, 3}
	for _, cb := range crossBackends() {
		t.Run(cb.name, func(t *testing.T) {
			assertFloatsNear(t, "thresh", cb.b.Threshold(a, 0, -99), cpu.Threshold(a, 0, -99), cb.tol)
		})
	}
}

// --- Exact-value correctness tests for previously weak assertions ---

func TestSoftmax_ExactValues(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	a := []float64{1, 2, 3}
	got := cpu.Softmax(a)
	// Manually computed: softmax([1,2,3]) = exp([1,2,3]-3) / sum(exp([1,2,3]-3))
	// = [exp(-2), exp(-1), exp(0)] / (exp(-2)+exp(-1)+1)
	denom := math.Exp(-2) + math.Exp(-1) + 1.0
	want := []float64{math.Exp(-2) / denom, math.Exp(-1) / denom, 1.0 / denom}
	assertFloatsNear(t, "softmax exact", got, want, 1e-12)
}

func TestGELU_ExactValues(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	// GELU(x) = 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))
	k := math.Sqrt(2.0 / math.Pi)
	for _, x := range []float64{-2, -1, 0, 1, 2} {
		want := 0.5 * x * (1 + math.Tanh(k*(x+0.044715*x*x*x)))
		got := cpu.GELU([]float64{x})
		assertNear(t, "gelu exact", got[0], want, 1e-12)
	}
}

func TestSigmoidGrad_ExactFormula(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	// SigmoidGrad(out, grad) = grad * out * (1-out)
	outs := []float64{0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99}
	grad := []float64{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0}
	got := cpu.SigmoidGrad(outs, grad)
	for i, o := range outs {
		want := o * (1 - o)
		assertNear(t, "sig_grad exact", got[i], want, 1e-12)
	}
}

func TestTanhGrad_ExactFormula(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	// TanhGrad(out, grad) = grad * (1 - out*out)
	outs := []float64{-0.99, -0.5, 0, 0.5, 0.99}
	grad := []float64{1.0, 1.0, 1.0, 1.0, 1.0}
	got := cpu.TanhGrad(outs, grad)
	for i, o := range outs {
		want := 1.0 - o*o
		assertNear(t, "tanh_grad exact", got[i], want, 1e-12)
	}
}

// --- Metal float32 precision characterization ---

func TestCrossBackend_MetalFloat32Drift(t *testing.T) {
	metal := NewSoftwareMetalBackend()
	cpu := gpu.NewCPUBackend()

	// Large array accumulation where float32 error accumulates
	n := 1000
	data := make([]float64, n)
	for i := range data {
		data[i] = float64(i+1) * 0.001
	}

	// Sum: float32 accumulation drift
	metalSum := metal.Sum(data)
	cpuSum := cpu.Sum(data)
	sumDiff := math.Abs(metalSum - cpuSum)
	assertTrue(t, "sum drift < 0.1", sumDiff < 0.1)

	// MatMul: 50x50 accumulation
	m := 50
	a := make([]float64, m*m)
	b := make([]float64, m*m)
	for i := range a {
		a[i] = float64(i%10) * 0.1
		b[i] = float64(i%7) * 0.1
	}
	metalMM := metal.MatMul(a, b, m, m, m)
	cpuMM := cpu.MatMul(a, b, m, m, m)
	var maxDiff float64
	for i := range metalMM {
		d := math.Abs(metalMM[i] - cpuMM[i])
		if d > maxDiff {
			maxDiff = d
		}
	}
	assertTrue(t, "matmul drift < 1e-3", maxDiff < 1e-3)
}
