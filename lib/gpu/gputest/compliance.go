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

	// --- Core methods ---

	t.Run("Name", func(t *testing.T) {
		name := b.Name()
		if name == "" {
			t.Error("Name() should return a non-empty string")
		}
	})

	t.Run("IsAvailable", func(t *testing.T) {
		// Just verify it doesn't panic; availability depends on hardware.
		_ = b.IsAvailable()
	})

	t.Run("Close", func(t *testing.T) {
		// Test Close on the CPUBackend directly (safe — it's a no-op).
		// GPU backends should test Close separately on a dedicated instance.
		cpuB := gpu.NewCPUBackend()
		if err := cpuB.Close(); err != nil {
			t.Errorf("CPUBackend.Close should not error: %v", err)
		}
	})

	// --- MatMul ---

	t.Run("MatMul_2x2", func(t *testing.T) {
		a := []float64{1, 2, 3, 4}
		bm := []float64{5, 6, 7, 8}
		result := b.MatMul(a, bm, 2, 2, 2)
		expected := []float64{19, 22, 43, 50}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
	})

	t.Run("MatMul_NonSquare", func(t *testing.T) {
		a := []float64{1, 2, 3, 4, 5, 6}
		bm := []float64{7, 8, 9, 10, 11, 12}
		result := b.MatMul(a, bm, 2, 3, 2)
		expected := []float64{58, 64, 139, 154}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
	})

	t.Run("MatMul_Identity", func(t *testing.T) {
		a := []float64{1, 2, 3, 4}
		eye := []float64{1, 0, 0, 1}
		result := b.MatMul(a, eye, 2, 2, 2)
		if !FloatsNear(result, a, tol) {
			t.Errorf("A×I should equal A: expected %v, got %v", a, result)
		}
	})

	// --- Element-wise operations ---

	t.Run("ElementWiseMul", func(t *testing.T) {
		result := b.ElementWiseMul([]float64{1, 2, 3, 4}, []float64{5, 6, 7, 8})
		expected := []float64{5, 12, 21, 32}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
	})

	t.Run("ElementWiseMul_Empty", func(t *testing.T) {
		result := b.ElementWiseMul([]float64{}, []float64{})
		if len(result) != 0 {
			t.Errorf("expected empty, got %v", result)
		}
	})

	t.Run("ElementWiseAdd", func(t *testing.T) {
		result := b.ElementWiseAdd([]float64{1, 2, 3}, []float64{4, 5, 6})
		expected := []float64{5, 7, 9}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
	})

	t.Run("ElementWiseSub", func(t *testing.T) {
		result := b.ElementWiseSub([]float64{10, 20, 30}, []float64{1, 2, 3})
		expected := []float64{9, 18, 27}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
	})

	t.Run("ElementWiseDiv", func(t *testing.T) {
		result := b.ElementWiseDiv([]float64{10, 20, 30}, []float64{2, 5, 10})
		expected := []float64{5, 4, 3}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
	})

	// --- Scalar operations ---

	t.Run("ScalarMul", func(t *testing.T) {
		result := b.ScalarMul([]float64{1, 2, 3}, 3.0)
		expected := []float64{3, 6, 9}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
	})

	t.Run("ScalarAdd", func(t *testing.T) {
		result := b.ScalarAdd([]float64{1, 2, 3}, 10.0)
		expected := []float64{11, 12, 13}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
	})

	// --- Transcendental operations ---

	t.Run("Exp", func(t *testing.T) {
		result := b.Exp([]float64{0, 1, 2})
		expected := []float64{1.0, math.E, math.E * math.E}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
	})

	t.Run("Log", func(t *testing.T) {
		result := b.Log([]float64{1, math.E, math.E * math.E})
		expected := []float64{0, 1, 2}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
	})

	t.Run("Sqrt", func(t *testing.T) {
		result := b.Sqrt([]float64{0, 1, 4, 9, 16})
		expected := []float64{0, 1, 2, 3, 4}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
	})

	t.Run("Abs", func(t *testing.T) {
		result := b.Abs([]float64{-3, -1, 0, 1, 3})
		expected := []float64{3, 1, 0, 1, 3}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
	})

	// --- Reduction operations ---

	t.Run("Sum", func(t *testing.T) {
		result := b.Sum([]float64{1, 2, 3, 4})
		if math.Abs(result-10) > tol {
			t.Errorf("expected 10, got %v", result)
		}
	})

	t.Run("Sum_Empty", func(t *testing.T) {
		result := b.Sum([]float64{})
		if result != 0 {
			t.Errorf("expected 0, got %v", result)
		}
	})

	t.Run("Max", func(t *testing.T) {
		result := b.Max([]float64{3, 1, 4, 1, 5, 9, 2, 6})
		if result != 9 {
			t.Errorf("expected 9, got %v", result)
		}
	})

	t.Run("Min", func(t *testing.T) {
		result := b.Min([]float64{3, 1, 4, 1, 5, 9, 2, 6})
		if result != 1 {
			t.Errorf("expected 1, got %v", result)
		}
	})

	t.Run("ArgMax", func(t *testing.T) {
		result := b.ArgMax([]float64{1, 3, 2, 5, 4})
		if result != 3 {
			t.Errorf("expected 3, got %v", result)
		}
	})

	t.Run("ArgMin", func(t *testing.T) {
		result := b.ArgMin([]float64{5, 3, 1, 2, 4})
		if result != 2 {
			t.Errorf("expected 2, got %v", result)
		}
	})

	t.Run("Dot", func(t *testing.T) {
		result := b.Dot([]float64{1, 2, 3}, []float64{4, 5, 6})
		expected := 32.0
		if math.Abs(result-expected) > tol {
			t.Errorf("expected %v, got %v", expected, result)
		}
	})

	// --- Normalize ---

	t.Run("Normalize", func(t *testing.T) {
		result := b.Normalize([]float64{1, 2, 3, 4})
		expected := []float64{0.1, 0.2, 0.3, 0.4}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
	})

	t.Run("Normalize_ZeroSum", func(t *testing.T) {
		result := b.Normalize([]float64{0, 0, 0})
		expected := []float64{0, 0, 0}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
	})

	t.Run("Normalize_SumsToOne", func(t *testing.T) {
		result := b.Normalize([]float64{3, 7, 5, 15})
		sum := b.Sum(result)
		if math.Abs(sum-1.0) > tol {
			t.Errorf("should sum to 1, got %v", sum)
		}
	})

	// --- Additional element-wise edge cases ---

	t.Run("ElementWiseAdd_Empty", func(t *testing.T) {
		result := b.ElementWiseAdd([]float64{}, []float64{})
		if len(result) != 0 {
			t.Errorf("expected empty, got %v", result)
		}
	})

	t.Run("ElementWiseDiv_ByZero", func(t *testing.T) {
		result := b.ElementWiseDiv([]float64{1}, []float64{0})
		if !math.IsInf(result[0], 1) {
			t.Errorf("expected +Inf, got %v", result[0])
		}
	})

	// --- Additional reduction edge cases ---

	t.Run("Max_SingleElement", func(t *testing.T) {
		if b.Max([]float64{42}) != 42 {
			t.Error("Max of single element should return that element")
		}
	})

	t.Run("Min_Negative", func(t *testing.T) {
		if b.Min([]float64{-5, -1, 0, 3}) != -5 {
			t.Errorf("expected -5")
		}
	})

	t.Run("ArgMax_FirstElement", func(t *testing.T) {
		if b.ArgMax([]float64{9, 1, 2}) != 0 {
			t.Error("ArgMax: expected index 0")
		}
	})

	t.Run("Dot_Orthogonal", func(t *testing.T) {
		result := b.Dot([]float64{1, 0}, []float64{0, 1})
		if result != 0 {
			t.Errorf("orthogonal dot product should be 0, got %v", result)
		}
	})

	// --- Factor operations ---

	t.Run("FactorProduct", func(t *testing.T) {
		aValues := []float64{0.4, 0.6}
		bValues := []float64{0.1, 0.2, 0.7}
		result := b.FactorProduct(aValues, []int{2}, bValues, []int{3}, []int{2, 3})
		expected := []float64{0.04, 0.08, 0.28, 0.06, 0.12, 0.42}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
	})

	t.Run("Marginalize_Axis0", func(t *testing.T) {
		values := []float64{1, 2, 3, 4, 5, 6}
		result, newShape := b.Marginalize(values, []int{2, 3}, 0)
		expected := []float64{5, 7, 9}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("values: expected %v, got %v", expected, result)
		}
		if !IntsEqual(newShape, []int{3}) {
			t.Errorf("shape: expected [3], got %v", newShape)
		}
	})

	t.Run("Marginalize_Axis1", func(t *testing.T) {
		values := []float64{1, 2, 3, 4, 5, 6}
		result, newShape := b.Marginalize(values, []int{2, 3}, 1)
		expected := []float64{6, 15}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("values: expected %v, got %v", expected, result)
		}
		if !IntsEqual(newShape, []int{2}) {
			t.Errorf("shape: expected [2], got %v", newShape)
		}
	})

	t.Run("FactorReduce", func(t *testing.T) {
		values := []float64{1, 2, 3, 4, 5, 6}
		result, newShape := b.FactorReduce(values, []int{2, 3}, 0, 1)
		expected := []float64{4, 5, 6}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
		if !IntsEqual(newShape, []int{3}) {
			t.Errorf("shape: expected [3], got %v", newShape)
		}
	})

	t.Run("FactorMaximize", func(t *testing.T) {
		values := []float64{1, 2, 3, 4, 5, 6}
		result, newShape := b.FactorMaximize(values, []int{2, 3}, 0)
		expected := []float64{4, 5, 6}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
		if !IntsEqual(newShape, []int{3}) {
			t.Errorf("shape: expected [3], got %v", newShape)
		}
	})

	t.Run("FactorProduct_Scalar", func(t *testing.T) {
		aValues := []float64{2.0}
		bValues := []float64{3.0, 4.0}
		result := b.FactorProduct(aValues, []int{1}, bValues, []int{2}, []int{1, 2})
		expected := []float64{6.0, 8.0}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
	})

	t.Run("Marginalize_3D", func(t *testing.T) {
		values := []float64{1, 2, 3, 4, 5, 6, 7, 8}
		result, newShape := b.Marginalize(values, []int{2, 2, 2}, 1)
		expected := []float64{4, 6, 12, 14}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("values: expected %v, got %v", expected, result)
		}
		if !IntsEqual(newShape, []int{2, 2}) {
			t.Errorf("shape: expected [2,2], got %v", newShape)
		}
	})

	t.Run("FactorReduce_Axis1", func(t *testing.T) {
		values := []float64{1, 2, 3, 4, 5, 6}
		result, newShape := b.FactorReduce(values, []int{2, 3}, 1, 2)
		expected := []float64{3, 6}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
		if !IntsEqual(newShape, []int{2}) {
			t.Errorf("shape: expected [2], got %v", newShape)
		}
	})

	t.Run("FactorReduce_3D", func(t *testing.T) {
		values := []float64{1, 2, 3, 4, 5, 6, 7, 8}
		result, newShape := b.FactorReduce(values, []int{2, 2, 2}, 1, 0)
		expected := []float64{1, 2, 5, 6}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
		if !IntsEqual(newShape, []int{2, 2}) {
			t.Errorf("shape: expected [2,2], got %v", newShape)
		}
	})

	t.Run("FactorMaximize_Axis1", func(t *testing.T) {
		values := []float64{1, 2, 3, 4, 5, 6}
		result, newShape := b.FactorMaximize(values, []int{2, 3}, 1)
		expected := []float64{3, 6}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
		if !IntsEqual(newShape, []int{2}) {
			t.Errorf("shape: expected [2], got %v", newShape)
		}
	})

	t.Run("BatchMatMul_Single", func(t *testing.T) {
		a := []float64{1, 2, 3, 4}
		bm := []float64{5, 6, 7, 8}
		result := b.BatchMatMul(a, bm, 1, 2, 2, 2)
		expected := b.MatMul(a, bm, 2, 2, 2)
		if !FloatsNear(result, expected, tol) {
			t.Errorf("single batch should equal non-batched: expected %v, got %v", expected, result)
		}
	})

	// --- LogSumExp and Softmax ---

	t.Run("LogSumExp", func(t *testing.T) {
		result := b.LogSumExp([]float64{1, 2, 3})
		expected := 3 + math.Log(1+math.Exp(-1)+math.Exp(-2))
		if math.Abs(result-expected) > tol {
			t.Errorf("expected %v, got %v", expected, result)
		}
	})

	t.Run("LogSumExp_NumericalStability", func(t *testing.T) {
		result := b.LogSumExp([]float64{1000, 1001, 1002})
		expected := 1002 + math.Log(1+math.Exp(-1)+math.Exp(-2))
		if math.Abs(result-expected) > tol {
			t.Errorf("expected %v, got %v", expected, result)
		}
	})

	t.Run("Softmax_SumsToOne", func(t *testing.T) {
		result := b.Softmax([]float64{1, 2, 3})
		sum := b.Sum(result)
		if math.Abs(sum-1.0) > tol {
			t.Errorf("should sum to 1, got %v", sum)
		}
	})

	t.Run("Softmax_Monotonic", func(t *testing.T) {
		result := b.Softmax([]float64{1, 2, 3})
		if result[0] >= result[1] || result[1] >= result[2] {
			t.Errorf("should be monotonically increasing, got %v", result)
		}
	})

	t.Run("Softmax_Uniform", func(t *testing.T) {
		result := b.Softmax([]float64{0, 0, 0})
		expected := []float64{1.0 / 3, 1.0 / 3, 1.0 / 3}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
	})

	// --- Batch operations ---

	t.Run("BatchMatMul", func(t *testing.T) {
		a := []float64{1, 2, 3, 4, 5, 6, 7, 8}
		bm := []float64{1, 0, 0, 1, 2, 0, 0, 2}
		result := b.BatchMatMul(a, bm, 2, 2, 2, 2)
		expected := []float64{1, 2, 3, 4, 10, 12, 14, 16}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
	})

	t.Run("BatchNormalize", func(t *testing.T) {
		a := []float64{1, 2, 3, 4, 10, 20, 30, 40}
		result := b.BatchNormalize(a, 2, 4)
		expected := []float64{0.1, 0.2, 0.3, 0.4, 0.1, 0.2, 0.3, 0.4}
		if !FloatsNear(result, expected, tol) {
			t.Errorf("expected %v, got %v", expected, result)
		}
	})

	t.Run("BatchNormalize_ZeroSum", func(t *testing.T) {
		a := []float64{0, 0, 0, 1, 2, 3}
		result := b.BatchNormalize(a, 2, 3)
		if result[0] != 0 || result[1] != 0 || result[2] != 0 {
			t.Errorf("zero batch should be zeros, got %v", result[:3])
		}
		if math.Abs(b.Sum(result[3:])-1.0) > tol {
			t.Error("non-zero batch should sum to 1")
		}
	})

	// --- Memory management ---

	t.Run("Alloc", func(t *testing.T) {
		data := b.Alloc(100)
		if len(data) != 100 {
			t.Errorf("expected len 100, got %d", len(data))
		}
		for i, v := range data {
			if v != 0 {
				t.Errorf("expected zero at index %d, got %v", i, v)
				break
			}
		}
	})

	t.Run("Free", func(t *testing.T) {
		data := b.Alloc(10)
		b.Free(data) // should not panic
	})

	t.Run("CopyToDevice", func(t *testing.T) {
		orig := []float64{1, 2, 3}
		copied := b.CopyToDevice(orig)
		if !FloatsNear(orig, copied, 0) {
			t.Errorf("expected %v, got %v", orig, copied)
		}
		copied[0] = 999
		if orig[0] == 999 {
			t.Error("should return a separate slice")
		}
	})

	t.Run("CopyFromDevice", func(t *testing.T) {
		orig := []float64{4, 5, 6}
		copied := b.CopyFromDevice(orig)
		if !FloatsNear(orig, copied, 0) {
			t.Errorf("expected %v, got %v", orig, copied)
		}
		copied[0] = 999
		if orig[0] == 999 {
			t.Error("should return a separate slice")
		}
	})

	// --- Device info ---

	t.Run("DeviceCount", func(t *testing.T) {
		count := b.DeviceCount()
		if count < 0 {
			t.Errorf("DeviceCount should be non-negative, got %d", count)
		}
		// Note: stubs with IsAvailable()=false may return 0.
		// Real backends should return ≥1.
	})

	t.Run("DeviceName", func(t *testing.T) {
		name := b.DeviceName(0)
		// Name may be empty for stub backends that have no real device.
		// Real backends should return a non-empty device name.
		_ = name
	})

	t.Run("MemoryUsed", func(t *testing.T) {
		mem := b.MemoryUsed()
		if mem < 0 {
			t.Errorf("MemoryUsed should be non-negative, got %d", mem)
		}
	})

	t.Run("MemoryTotal", func(t *testing.T) {
		mem := b.MemoryTotal()
		if mem < 0 {
			t.Errorf("MemoryTotal should be non-negative, got %d", mem)
		}
	})
}
