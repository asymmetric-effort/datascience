// Package gputest provides reusable test suites for validating GPU backend
// implementations against the Backend interface contract.
package gputest

import (
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// FloatsNear returns true if a and b have the same length and all
// corresponding elements are within tol of each other.
func FloatsNear(a, b []float64, tol float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Abs(a[i]-b[i]) > tol {
			return false
		}
	}
	return true
}

// IntsEqual returns true if a and b have the same elements.
func IntsEqual(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// RunComplianceSuite runs the full Backend compliance test suite.
// tol is the numerical tolerance (1e-12 for CPU, 1e-6 for float32 GPU).
func RunComplianceSuite(t *testing.T, b gpu.Backend, tol float64) {
	t.Helper()

	t.Run("Name", func(t *testing.T) {
		assertTrue(t, "Name non-empty", b.Name() != "")
	})

	t.Run("IsAvailable", func(t *testing.T) {
		_ = b.IsAvailable()
	})

	t.Run("Close", func(t *testing.T) {
		cpuB := gpu.NewCPUBackend()
		assertEqual(t, "CPUBackend.Close", cpuB.Close(), nil)
	})

	// --- MatMul ---

	t.Run("MatMul_2x2", func(t *testing.T) {
		assertFloatsNear(t, "2x2", b.MatMul([]float64{1, 2, 3, 4}, []float64{5, 6, 7, 8}, 2, 2, 2), []float64{19, 22, 43, 50}, tol)
	})

	t.Run("MatMul_NonSquare", func(t *testing.T) {
		assertFloatsNear(t, "2x3*3x2", b.MatMul([]float64{1, 2, 3, 4, 5, 6}, []float64{7, 8, 9, 10, 11, 12}, 2, 3, 2), []float64{58, 64, 139, 154}, tol)
	})

	t.Run("MatMul_Identity", func(t *testing.T) {
		a := []float64{1, 2, 3, 4}
		assertFloatsNear(t, "A*I=A", b.MatMul(a, []float64{1, 0, 0, 1}, 2, 2, 2), a, tol)
	})

	// --- Element-wise ---

	t.Run("ElementWiseMul", func(t *testing.T) {
		assertFloatsNear(t, "mul", b.ElementWiseMul([]float64{1, 2, 3, 4}, []float64{5, 6, 7, 8}), []float64{5, 12, 21, 32}, tol)
	})

	t.Run("ElementWiseMul_Empty", func(t *testing.T) {
		assertEmpty(t, "mul empty", b.ElementWiseMul([]float64{}, []float64{}))
	})

	t.Run("ElementWiseAdd", func(t *testing.T) {
		assertFloatsNear(t, "add", b.ElementWiseAdd([]float64{1, 2, 3}, []float64{4, 5, 6}), []float64{5, 7, 9}, tol)
	})

	t.Run("ElementWiseSub", func(t *testing.T) {
		assertFloatsNear(t, "sub", b.ElementWiseSub([]float64{10, 20, 30}, []float64{1, 2, 3}), []float64{9, 18, 27}, tol)
	})

	t.Run("ElementWiseDiv", func(t *testing.T) {
		assertFloatsNear(t, "div", b.ElementWiseDiv([]float64{10, 20, 30}, []float64{2, 5, 10}), []float64{5, 4, 3}, tol)
	})

	// --- Scalar ---

	t.Run("ScalarMul", func(t *testing.T) {
		assertFloatsNear(t, "smul", b.ScalarMul([]float64{1, 2, 3}, 3.0), []float64{3, 6, 9}, tol)
	})

	t.Run("ScalarAdd", func(t *testing.T) {
		assertFloatsNear(t, "sadd", b.ScalarAdd([]float64{1, 2, 3}, 10.0), []float64{11, 12, 13}, tol)
	})

	// --- Transcendental ---

	t.Run("Exp", func(t *testing.T) {
		assertFloatsNear(t, "exp", b.Exp([]float64{0, 1, 2}), []float64{1.0, math.E, math.E * math.E}, tol)
	})

	t.Run("Log", func(t *testing.T) {
		assertFloatsNear(t, "log", b.Log([]float64{1, math.E, math.E * math.E}), []float64{0, 1, 2}, tol)
	})

	t.Run("Sqrt", func(t *testing.T) {
		assertFloatsNear(t, "sqrt", b.Sqrt([]float64{0, 1, 4, 9, 16}), []float64{0, 1, 2, 3, 4}, tol)
	})

	t.Run("Abs", func(t *testing.T) {
		assertFloatsNear(t, "abs", b.Abs([]float64{-3, -1, 0, 1, 3}), []float64{3, 1, 0, 1, 3}, tol)
	})

	// --- Reductions ---

	t.Run("Sum", func(t *testing.T) {
		assertNear(t, "sum", b.Sum([]float64{1, 2, 3, 4}), 10, tol)
	})

	t.Run("Sum_Empty", func(t *testing.T) {
		assertEqual(t, "sum empty", b.Sum([]float64{}), 0.0)
	})

	t.Run("Max", func(t *testing.T) {
		assertEqual(t, "max", b.Max([]float64{3, 1, 4, 1, 5, 9, 2, 6}), 9.0)
	})

	t.Run("Min", func(t *testing.T) {
		assertEqual(t, "min", b.Min([]float64{3, 1, 4, 1, 5, 9, 2, 6}), 1.0)
	})

	t.Run("ArgMax", func(t *testing.T) {
		assertEqual(t, "argmax", b.ArgMax([]float64{1, 3, 2, 5, 4}), 3)
	})

	t.Run("ArgMin", func(t *testing.T) {
		assertEqual(t, "argmin", b.ArgMin([]float64{5, 3, 1, 2, 4}), 2)
	})

	t.Run("Dot", func(t *testing.T) {
		assertNear(t, "dot", b.Dot([]float64{1, 2, 3}, []float64{4, 5, 6}), 32.0, tol)
	})

	// --- Normalize ---

	t.Run("Normalize", func(t *testing.T) {
		assertFloatsNear(t, "norm", b.Normalize([]float64{1, 2, 3, 4}), []float64{0.1, 0.2, 0.3, 0.4}, tol)
	})

	t.Run("Normalize_ZeroSum", func(t *testing.T) {
		assertFloatsNear(t, "norm zero", b.Normalize([]float64{0, 0, 0}), []float64{0, 0, 0}, tol)
	})

	t.Run("Normalize_SumsToOne", func(t *testing.T) {
		assertSumsToOne(t, "norm sum", b.Normalize([]float64{3, 7, 5, 15}), tol)
	})

	// --- Edge cases ---

	t.Run("ElementWiseAdd_Empty", func(t *testing.T) {
		assertEmpty(t, "add empty", b.ElementWiseAdd([]float64{}, []float64{}))
	})

	t.Run("ElementWiseDiv_ByZero", func(t *testing.T) {
		assertPosInf(t, "div by zero", b.ElementWiseDiv([]float64{1}, []float64{0})[0])
	})

	t.Run("Max_SingleElement", func(t *testing.T) {
		assertEqual(t, "max single", b.Max([]float64{42}), 42.0)
	})

	t.Run("Min_Negative", func(t *testing.T) {
		assertEqual(t, "min neg", b.Min([]float64{-5, -1, 0, 3}), -5.0)
	})

	t.Run("ArgMax_FirstElement", func(t *testing.T) {
		assertEqual(t, "argmax first", b.ArgMax([]float64{9, 1, 2}), 0)
	})

	t.Run("Dot_Orthogonal", func(t *testing.T) {
		assertEqual(t, "dot orth", b.Dot([]float64{1, 0}, []float64{0, 1}), 0.0)
	})

	// --- Factor operations ---

	t.Run("FactorProduct", func(t *testing.T) {
		assertFloatsNear(t, "fprod", b.FactorProduct([]float64{0.4, 0.6}, []int{2}, []float64{0.1, 0.2, 0.7}, []int{3}, []int{2, 3}),
			[]float64{0.04, 0.08, 0.28, 0.06, 0.12, 0.42}, tol)
	})

	t.Run("Marginalize_Axis0", func(t *testing.T) {
		result, shape := b.Marginalize([]float64{1, 2, 3, 4, 5, 6}, []int{2, 3}, 0)
		assertFloatsNear(t, "marg0 val", result, []float64{5, 7, 9}, tol)
		assertIntsEqual(t, "marg0 shape", shape, []int{3})
	})

	t.Run("Marginalize_Axis1", func(t *testing.T) {
		result, shape := b.Marginalize([]float64{1, 2, 3, 4, 5, 6}, []int{2, 3}, 1)
		assertFloatsNear(t, "marg1 val", result, []float64{6, 15}, tol)
		assertIntsEqual(t, "marg1 shape", shape, []int{2})
	})

	t.Run("FactorReduce", func(t *testing.T) {
		result, shape := b.FactorReduce([]float64{1, 2, 3, 4, 5, 6}, []int{2, 3}, 0, 1)
		assertFloatsNear(t, "fred val", result, []float64{4, 5, 6}, tol)
		assertIntsEqual(t, "fred shape", shape, []int{3})
	})

	t.Run("FactorMaximize", func(t *testing.T) {
		result, shape := b.FactorMaximize([]float64{1, 2, 3, 4, 5, 6}, []int{2, 3}, 0)
		assertFloatsNear(t, "fmax val", result, []float64{4, 5, 6}, tol)
		assertIntsEqual(t, "fmax shape", shape, []int{3})
	})

	t.Run("FactorProduct_Scalar", func(t *testing.T) {
		assertFloatsNear(t, "fprod scalar", b.FactorProduct([]float64{2.0}, []int{1}, []float64{3.0, 4.0}, []int{2}, []int{1, 2}),
			[]float64{6.0, 8.0}, tol)
	})

	t.Run("Marginalize_3D", func(t *testing.T) {
		result, shape := b.Marginalize([]float64{1, 2, 3, 4, 5, 6, 7, 8}, []int{2, 2, 2}, 1)
		assertFloatsNear(t, "marg3d val", result, []float64{4, 6, 12, 14}, tol)
		assertIntsEqual(t, "marg3d shape", shape, []int{2, 2})
	})

	t.Run("FactorReduce_Axis1", func(t *testing.T) {
		result, shape := b.FactorReduce([]float64{1, 2, 3, 4, 5, 6}, []int{2, 3}, 1, 2)
		assertFloatsNear(t, "fred1 val", result, []float64{3, 6}, tol)
		assertIntsEqual(t, "fred1 shape", shape, []int{2})
	})

	t.Run("FactorReduce_3D", func(t *testing.T) {
		result, shape := b.FactorReduce([]float64{1, 2, 3, 4, 5, 6, 7, 8}, []int{2, 2, 2}, 1, 0)
		assertFloatsNear(t, "fred3d val", result, []float64{1, 2, 5, 6}, tol)
		assertIntsEqual(t, "fred3d shape", shape, []int{2, 2})
	})

	t.Run("FactorMaximize_Axis1", func(t *testing.T) {
		result, shape := b.FactorMaximize([]float64{1, 2, 3, 4, 5, 6}, []int{2, 3}, 1)
		assertFloatsNear(t, "fmax1 val", result, []float64{3, 6}, tol)
		assertIntsEqual(t, "fmax1 shape", shape, []int{2})
	})

	// --- LogSumExp / Softmax ---

	t.Run("LogSumExp", func(t *testing.T) {
		assertNear(t, "lse", b.LogSumExp([]float64{1, 2, 3}), 3+math.Log(1+math.Exp(-1)+math.Exp(-2)), tol)
	})

	t.Run("LogSumExp_NumericalStability", func(t *testing.T) {
		assertNear(t, "lse stable", b.LogSumExp([]float64{1000, 1001, 1002}), 1002+math.Log(1+math.Exp(-1)+math.Exp(-2)), tol)
	})

	t.Run("Softmax_ExactValues", func(t *testing.T) {
		got := b.Softmax([]float64{1, 2, 3})
		denom := math.Exp(-2) + math.Exp(-1) + 1.0
		want := []float64{math.Exp(-2) / denom, math.Exp(-1) / denom, 1.0 / denom}
		assertFloatsNear(t, "softmax exact", got, want, tol)
		assertSumsToOne(t, "softmax sum", got, tol)
		assertMonotonic(t, "softmax mono", got)
	})

	t.Run("Softmax_Uniform", func(t *testing.T) {
		assertFloatsNear(t, "softmax uniform", b.Softmax([]float64{0, 0, 0}), []float64{1.0 / 3, 1.0 / 3, 1.0 / 3}, tol)
	})

	// --- Batch ---

	t.Run("BatchMatMul_Single", func(t *testing.T) {
		a := []float64{1, 2, 3, 4}
		bm := []float64{5, 6, 7, 8}
		// Compare against known values, not self-reference
		assertFloatsNear(t, "batch1", b.BatchMatMul(a, bm, 1, 2, 2, 2), []float64{19, 22, 43, 50}, tol)
	})

	t.Run("BatchMatMul", func(t *testing.T) {
		assertFloatsNear(t, "batch2", b.BatchMatMul([]float64{1, 2, 3, 4, 5, 6, 7, 8}, []float64{1, 0, 0, 1, 2, 0, 0, 2}, 2, 2, 2, 2),
			[]float64{1, 2, 3, 4, 10, 12, 14, 16}, tol)
	})

	t.Run("BatchNormalize", func(t *testing.T) {
		assertFloatsNear(t, "bnorm", b.BatchNormalize([]float64{1, 2, 3, 4, 10, 20, 30, 40}, 2, 4),
			[]float64{0.1, 0.2, 0.3, 0.4, 0.1, 0.2, 0.3, 0.4}, tol)
	})

	t.Run("BatchNormalize_ZeroSum", func(t *testing.T) {
		result := b.BatchNormalize([]float64{0, 0, 0, 1, 2, 3}, 2, 3)
		assertFloatsNear(t, "bnorm zero", result[:3], []float64{0, 0, 0}, tol)
		assertSumsToOne(t, "bnorm nonzero", result[3:], tol)
	})

	// --- Memory ---

	t.Run("Alloc", func(t *testing.T) {
		data := b.Alloc(100)
		assertLenEqual(t, "alloc", data, 100)
		assertZeroed(t, "alloc zeroed", data)
	})

	t.Run("Free", func(t *testing.T) {
		b.Free(b.Alloc(10))
	})

	t.Run("CopyToDevice", func(t *testing.T) {
		orig := []float64{1, 2, 3}
		copied := b.CopyToDevice(orig)
		assertFloatsNear(t, "copy2dev", copied, orig, 0)
		assertNotShared(t, "copy2dev shared", orig, copied)
	})

	t.Run("CopyFromDevice", func(t *testing.T) {
		orig := []float64{4, 5, 6}
		copied := b.CopyFromDevice(orig)
		assertFloatsNear(t, "copyfromdev", copied, orig, 0)
		assertNotShared(t, "copyfromdev shared", orig, copied)
	})

	// --- Device info ---

	t.Run("DeviceCount", func(t *testing.T) {
		assertNonNegative(t, "device count", int64(b.DeviceCount()))
	})

	t.Run("DeviceName", func(t *testing.T) {
		_ = b.DeviceName(0)
	})

	t.Run("MemoryUsed", func(t *testing.T) {
		assertNonNegative(t, "mem used", b.MemoryUsed())
	})

	t.Run("MemoryTotal", func(t *testing.T) {
		assertNonNegative(t, "mem total", b.MemoryTotal())
	})
}
