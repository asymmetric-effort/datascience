package gputest

import (
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// RunKernelComplianceSuite tests all KernelBackend methods with known inputs.
// tol is the numerical tolerance (1e-12 for float64 backends, 1e-6 for float32).
func RunKernelComplianceSuite(t *testing.T, b gpu.KernelBackend, tol float64) {
	t.Helper()

	// --- ReLU ---

	t.Run("ReLU/positive", func(t *testing.T) {
		assertFloatsNear(t, "relu pos", b.ReLU([]float64{1, 2, 3}), []float64{1, 2, 3}, tol)
	})
	t.Run("ReLU/negative", func(t *testing.T) {
		assertFloatsNear(t, "relu neg", b.ReLU([]float64{-1, -2, -3}), []float64{0, 0, 0}, tol)
	})
	t.Run("ReLU/mixed", func(t *testing.T) {
		assertFloatsNear(t, "relu mix", b.ReLU([]float64{-2, 0, 3, -1, 5}), []float64{0, 0, 3, 0, 5}, tol)
	})

	// --- LeakyReLU ---

	t.Run("LeakyReLU/positive", func(t *testing.T) {
		assertFloatsNear(t, "lrelu pos", b.LeakyReLU([]float64{1, 2, 3}, 0.01), []float64{1, 2, 3}, tol)
	})
	t.Run("LeakyReLU/negative", func(t *testing.T) {
		got := b.LeakyReLU([]float64{-10}, 0.1)
		assertNear(t, "lrelu neg", got[0], -1.0, tol)
	})
	t.Run("LeakyReLU/zero", func(t *testing.T) {
		got := b.LeakyReLU([]float64{0}, 0.01)
		assertNear(t, "lrelu zero", got[0], 0, tol)
	})

	// --- ELU ---

	t.Run("ELU/positive", func(t *testing.T) {
		assertFloatsNear(t, "elu pos", b.ELU([]float64{1, 2, 3}, 1.0), []float64{1, 2, 3}, tol)
	})
	t.Run("ELU/zero", func(t *testing.T) {
		got := b.ELU([]float64{0}, 1.0)
		assertNear(t, "elu zero", got[0], 0, tol)
	})
	t.Run("ELU/negative", func(t *testing.T) {
		got := b.ELU([]float64{-1}, 1.0)
		want := math.Exp(-1) - 1 // ≈ -0.6321
		assertNear(t, "elu neg", got[0], want, tol)
	})
	t.Run("ELU/large_negative", func(t *testing.T) {
		got := b.ELU([]float64{-100}, 1.0)
		assertNear(t, "elu large neg", got[0], -1.0, tol) // saturates at -alpha
	})

	// --- GELU ---

	t.Run("GELU/zero", func(t *testing.T) {
		assertNear(t, "gelu(0)", b.GELU([]float64{0})[0], 0, tol)
	})
	t.Run("GELU/exact_values", func(t *testing.T) {
		// GELU(x) = 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))
		k := math.Sqrt(2.0 / math.Pi)
		for _, x := range []float64{-2, -1, 0.5, 1, 2} {
			want := 0.5 * x * (1 + math.Tanh(k*(x+0.044715*x*x*x)))
			got := b.GELU([]float64{x})[0]
			assertNear(t, formatIdx("gelu", int(x*10)), got, want, tol)
		}
	})

	// --- Swish ---

	t.Run("Swish/zero", func(t *testing.T) {
		assertNear(t, "swish(0)", b.Swish([]float64{0})[0], 0, tol)
	})
	t.Run("Swish/positive", func(t *testing.T) {
		got := b.Swish([]float64{1})[0]
		want := 1.0 / (1.0 + math.Exp(-1)) // x * sigmoid(x)
		assertNear(t, "swish(1)", got, want, tol)
	})
	t.Run("Swish/negative", func(t *testing.T) {
		// swish(-1) = -1 / (1 + exp(1))
		want := -1.0 / (1.0 + math.Exp(1))
		assertNear(t, "swish(-1)", b.Swish([]float64{-1})[0], want, tol)
	})

	// --- Sigmoid ---

	t.Run("Sigmoid/zero", func(t *testing.T) {
		assertNear(t, "sig(0)", b.Sigmoid([]float64{0})[0], 0.5, tol)
	})
	t.Run("Sigmoid/symmetry", func(t *testing.T) {
		pos := b.Sigmoid([]float64{2})[0]
		neg := b.Sigmoid([]float64{-2})[0]
		assertNear(t, "sig sym", pos+neg, 1.0, tol)
	})
	t.Run("Sigmoid/exact_values", func(t *testing.T) {
		inputs := []float64{-2, -1, 0, 1, 2}
		got := b.Sigmoid(inputs)
		for i, x := range inputs {
			want := 1.0 / (1.0 + math.Exp(-x))
			assertNear(t, formatIdx("sig", i), got[i], want, tol)
		}
		assertMonotonic(t, "sig mono", got)
	})

	// --- Tanh ---

	t.Run("Tanh/zero", func(t *testing.T) {
		assertNear(t, "tanh(0)", b.Tanh([]float64{0})[0], 0, tol)
	})
	t.Run("Tanh/exact_values", func(t *testing.T) {
		inputs := []float64{-2, -1, 0, 1, 2}
		got := b.Tanh(inputs)
		for i, x := range inputs {
			want := math.Tanh(x)
			assertNear(t, formatIdx("tanh", i), got[i], want, tol)
		}
	})
	t.Run("Tanh/saturation", func(t *testing.T) {
		assertNear(t, "tanh(20)", b.Tanh([]float64{20})[0], 1.0, tol)
	})

	// --- Clamp ---

	t.Run("Clamp/mixed", func(t *testing.T) {
		assertFloatsNear(t, "clamp", b.Clamp([]float64{-10, 0.5, 10}, -1, 1), []float64{-1, 0.5, 1}, tol)
	})

	// --- Gradient kernels ---

	t.Run("ReLUGrad/positive", func(t *testing.T) {
		got := b.ReLUGrad([]float64{1, 2, 3}, []float64{10, 20, 30})
		assertFloatsNear(t, "relu grad pos", got, []float64{10, 20, 30}, tol)
	})
	t.Run("ReLUGrad/negative", func(t *testing.T) {
		got := b.ReLUGrad([]float64{-1, -2, -3}, []float64{10, 20, 30})
		assertFloatsNear(t, "relu grad neg", got, []float64{0, 0, 0}, tol)
	})
	t.Run("ReLUGrad/mixed", func(t *testing.T) {
		got := b.ReLUGrad([]float64{-1, 2, -3, 4}, []float64{1, 1, 1, 1})
		assertFloatsNear(t, "relu grad mix", got, []float64{0, 1, 0, 1}, tol)
	})

	t.Run("SigmoidGrad/basic", func(t *testing.T) {
		// At sigmoid output 0.5, gradient is 0.5 * 0.5 = 0.25 per unit upstream grad
		got := b.SigmoidGrad([]float64{0.5}, []float64{1.0})
		assertNear(t, "sig grad", got[0], 0.25, tol)
	})
	t.Run("SigmoidGrad/exact_formula", func(t *testing.T) {
		// SigmoidGrad(out, grad) = grad * out * (1 - out)
		outs := []float64{0.01, 0.25, 0.5, 0.75, 0.99}
		grad := []float64{1, 1, 1, 1, 1}
		got := b.SigmoidGrad(outs, grad)
		for i, o := range outs {
			want := o * (1 - o)
			assertNear(t, formatIdx("sig_grad", i), got[i], want, tol)
		}
	})

	t.Run("TanhGrad/basic", func(t *testing.T) {
		// At tanh output 0, gradient is 1.0 per unit upstream grad
		got := b.TanhGrad([]float64{0}, []float64{1.0})
		assertNear(t, "tanh grad 0", got[0], 1.0, tol)
	})
	t.Run("TanhGrad/exact_formula", func(t *testing.T) {
		// TanhGrad(out, grad) = grad * (1 - out*out)
		outs := []float64{-0.9, -0.5, 0, 0.5, 0.9}
		grad := []float64{1, 1, 1, 1, 1}
		got := b.TanhGrad(outs, grad)
		for i, o := range outs {
			want := 1.0 - o*o
			assertNear(t, formatIdx("tanh_grad", i), got[i], want, tol)
		}
	})

	// --- FusedMulAdd ---

	t.Run("FusedMulAdd/basic", func(t *testing.T) {
		assertFloatsNear(t, "fma", b.FusedMulAdd([]float64{1, 2, 3}, []float64{4, 5, 6}, []float64{7, 8, 9}),
			[]float64{11, 18, 27}, tol)
	})

	// --- Pow ---

	t.Run("Pow/square", func(t *testing.T) {
		assertFloatsNear(t, "pow2", b.Pow([]float64{2, 3, 4}, 2), []float64{4, 9, 16}, tol)
	})
	t.Run("Pow/sqrt", func(t *testing.T) {
		assertFloatsNear(t, "pow0.5", b.Pow([]float64{4, 9, 16}, 0.5), []float64{2, 3, 4}, tol)
	})
	t.Run("Pow/zero_exp", func(t *testing.T) {
		assertFloatsNear(t, "pow0", b.Pow([]float64{5, 10, 100}, 0), []float64{1, 1, 1}, tol)
	})

	// --- Sign ---

	t.Run("Sign/mixed", func(t *testing.T) {
		assertFloatsNear(t, "sign", b.Sign([]float64{-5, 0, 3}), []float64{-1, 0, 1}, tol)
	})

	// --- Transpose ---

	t.Run("Transpose/2x3", func(t *testing.T) {
		// [[1,2,3],[4,5,6]] → [[1,4],[2,5],[3,6]]
		got := b.Transpose([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
		assertFloatsNear(t, "trans", got, []float64{1, 4, 2, 5, 3, 6}, tol)
	})
	t.Run("Transpose/identity", func(t *testing.T) {
		// Transpose of 1x4 → 4x1 (same data)
		got := b.Transpose([]float64{1, 2, 3, 4}, 1, 4)
		assertFloatsNear(t, "trans 1x4", got, []float64{1, 2, 3, 4}, tol)
	})
	t.Run("Transpose/roundtrip", func(t *testing.T) {
		orig := []float64{1, 2, 3, 4, 5, 6}
		got := b.Transpose(b.Transpose(orig, 2, 3), 3, 2)
		assertFloatsNear(t, "trans roundtrip", got, orig, tol)
	})

	// --- SumSquares ---

	t.Run("SumSquares/345", func(t *testing.T) {
		assertNear(t, "ss", b.SumSquares([]float64{3, 4}), 25.0, tol)
	})

	// --- Mean ---

	t.Run("Mean/basic", func(t *testing.T) {
		assertNear(t, "mean", b.Mean([]float64{1, 2, 3, 4, 5}), 3.0, tol)
	})

	// --- Variance ---

	t.Run("Variance/constant", func(t *testing.T) {
		assertNear(t, "var const", b.Variance([]float64{5, 5, 5, 5}), 0, tol)
	})
	t.Run("Variance/basic", func(t *testing.T) {
		assertNear(t, "var", b.Variance([]float64{1, 2, 3, 4, 5}), 2.0, tol)
	})

	// --- L2Norm ---

	t.Run("L2Norm/345", func(t *testing.T) {
		assertNear(t, "l2", b.L2Norm([]float64{3, 4}), 5.0, tol)
	})
	t.Run("L2Norm/unit", func(t *testing.T) {
		assertNear(t, "l2 unit", b.L2Norm([]float64{1, 0, 0}), 1.0, tol)
	})

	// --- Fill ---

	t.Run("Fill/basic", func(t *testing.T) {
		got := b.Fill(5, 3.14)
		assertLenEqual(t, "fill len", got, 5)
		for i, v := range got {
			assertNear(t, formatIdx("fill", i), v, 3.14, tol)
		}
	})
	t.Run("Fill/zero", func(t *testing.T) {
		assertLenEqual(t, "fill zero", b.Fill(0, 1.0), 0)
	})

	// --- Arange ---

	t.Run("Arange/basic", func(t *testing.T) {
		got := b.Arange(0, 5, 1)
		assertFloatsNear(t, "arange", got, []float64{0, 1, 2, 3, 4}, tol)
	})
	t.Run("Arange/step2", func(t *testing.T) {
		got := b.Arange(0, 10, 2)
		assertFloatsNear(t, "arange s2", got, []float64{0, 2, 4, 6, 8}, tol)
	})
	t.Run("Arange/fractional", func(t *testing.T) {
		got := b.Arange(0, 1, 0.25)
		assertFloatsNear(t, "arange frac", got, []float64{0, 0.25, 0.5, 0.75}, tol)
	})

	// --- Threshold ---

	t.Run("Threshold/basic", func(t *testing.T) {
		got := b.Threshold([]float64{-1, 0, 1, 2}, 0, -99)
		assertFloatsNear(t, "thresh", got, []float64{-99, -99, 1, 2}, tol)
	})
	t.Run("Threshold/all_above", func(t *testing.T) {
		got := b.Threshold([]float64{5, 10}, 0, -1)
		assertFloatsNear(t, "thresh all", got, []float64{5, 10}, tol)
	})
}
