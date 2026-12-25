//go:build unit

package gputest

import (
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// --- Compliance ---

func TestSoftwareMetalCompliance(t *testing.T) {
	b := NewSoftwareMetalBackend()
	RunComplianceSuite(t, b, 1e-6) // float32 tolerance
}

// --- Identity and interface ---

func TestSoftwareMetalName(t *testing.T) {
	b := NewSoftwareMetalBackend()
	if b.Name() != "software-metal" {
		t.Errorf("expected 'software-metal', got %q", b.Name())
	}
}

func TestSoftwareMetalDeviceType(t *testing.T) {
	b := NewSoftwareMetalBackend()
	if b.DeviceType() != gpu.MPS {
		t.Errorf("expected MPS, got %v", b.DeviceType())
	}
}

func TestSoftwareMetalAvailability(t *testing.T) {
	b := NewSoftwareMetalBackend()
	if !b.IsAvailable() {
		t.Error("software backend should always be available")
	}
	b.Close()
	if b.IsAvailable() {
		t.Error("closed backend should not be available")
	}
}

func TestSoftwareMetalDeviceInfo(t *testing.T) {
	b := NewSoftwareMetalBackend()
	if b.DeviceCount() != 1 {
		t.Errorf("expected 1 device, got %d", b.DeviceCount())
	}
	if b.DeviceName(0) == "" {
		t.Error("DeviceName(0) should not be empty")
	}
	if b.MemoryTotal() <= 0 {
		t.Error("MemoryTotal should be > 0")
	}
}

// --- float32 precision characteristics ---

func TestSoftwareMetalPrecisionLoss(t *testing.T) {
	b := NewSoftwareMetalBackend()
	cpu := gpu.NewCPUBackend()

	// Values that differ in float32 but are identical in float64
	a := []float64{1.0000001, 2.0000002, 3.0000003}
	bv := []float64{1.0, 1.0, 1.0}

	metalResult := b.ElementWiseAdd(a, bv)
	cpuResult := cpu.ElementWiseAdd(a, bv)

	// Results should differ due to float32 rounding
	differs := false
	for i := range metalResult {
		if metalResult[i] != cpuResult[i] {
			differs = true
			break
		}
	}
	if !differs {
		t.Log("float32 precision loss not visible at this scale — values may be representable in both precisions")
	}

	// But they should be close within 1e-6
	for i := range metalResult {
		if math.Abs(metalResult[i]-cpuResult[i]) > 1e-6 {
			t.Errorf("index %d: metal=%v cpu=%v diff=%e", i, metalResult[i], cpuResult[i],
				math.Abs(metalResult[i]-cpuResult[i]))
		}
	}
}

func TestSoftwareMetalMatMulAccumulation(t *testing.T) {
	b := NewSoftwareMetalBackend()
	cpu := gpu.NewCPUBackend()

	// Large matrix multiply — float32 accumulation error grows with size
	n := 100
	a := make([]float64, n*n)
	bm := make([]float64, n*n)
	for i := range a {
		a[i] = float64(i%10) / 10.0
		bm[i] = float64(i%7) / 7.0
	}

	metalResult := b.MatMul(a, bm, n, n, n)
	cpuResult := cpu.MatMul(a, bm, n, n, n)

	maxDiff := 0.0
	for i := range metalResult {
		diff := math.Abs(metalResult[i] - cpuResult[i])
		if diff > maxDiff {
			maxDiff = diff
		}
	}

	// float32 MatMul on 100×100 should differ from float64 by at most ~1e-3
	if maxDiff > 1e-2 {
		t.Errorf("MatMul 100x100 max diff too large: %e", maxDiff)
	}
	if maxDiff == 0 {
		t.Error("MatMul 100x100 should show SOME float32 precision difference")
	}
	t.Logf("MatMul 100x100 max diff: %e", maxDiff)
}

func TestSoftwareMetalSoftmaxSumsToOne(t *testing.T) {
	b := NewSoftwareMetalBackend()
	result := b.Softmax([]float64{1, 2, 3, 4, 5})
	sum := 0.0
	for _, v := range result {
		sum += v
	}
	if math.Abs(sum-1.0) > 1e-6 {
		t.Errorf("softmax sum: expected ~1.0, got %f", sum)
	}
}

func TestSoftwareMetalLogSumExpStability(t *testing.T) {
	b := NewSoftwareMetalBackend()
	// Large values — should not overflow in float32
	result := b.LogSumExp([]float64{80, 81, 82})
	if math.IsNaN(result) || math.IsInf(result, 0) {
		t.Errorf("LogSumExp(80,81,82) should be finite, got %v", result)
	}
	// Expected: 82 + log(exp(-2) + exp(-1) + 1) ≈ 82.41
	expected := 82.0 + math.Log(1+math.Exp(-1)+math.Exp(-2))
	if math.Abs(result-expected) > 1e-4 {
		t.Errorf("expected ~%f, got %f", expected, result)
	}
}

func TestSoftwareMetalDenormals(t *testing.T) {
	b := NewSoftwareMetalBackend()
	// Very small values — float32 denormals
	tiny := []float64{1e-40, 2e-40, 3e-40}
	result := b.ElementWiseAdd(tiny, tiny)
	for i, v := range result {
		if math.IsNaN(v) {
			t.Errorf("denormal at %d produced NaN", i)
		}
	}
}

func TestSoftwareMetalLargeValues(t *testing.T) {
	b := NewSoftwareMetalBackend()
	// Values near float32 max (~3.4e38)
	large := []float64{1e30, 2e30}
	result := b.ElementWiseMul(large, []float64{1e5, 1e5})
	// 1e30 * 1e5 = 1e35 — within float32 range
	for _, v := range result {
		if math.IsInf(v, 0) || math.IsNaN(v) {
			t.Errorf("1e30 * 1e5 should be finite in float32, got %v", v)
		}
	}
}

func TestSoftwareMetalRegistration(t *testing.T) {
	gpu.ResetBackend()
	defer gpu.ResetBackend()

	b := NewSoftwareMetalBackend()
	gpu.RegisterBackend(b)

	selected := gpu.SelectBackend()
	if selected.Name() != "software-metal" {
		t.Errorf("expected software-metal, got %q", selected.Name())
	}

	devices := gpu.DetectDevices()
	hasMPS := false
	for _, d := range devices {
		if d.Type == gpu.MPS {
			hasMPS = true
		}
	}
	if !hasMPS {
		t.Error("registered software metal should appear in device list")
	}
}

func TestSoftwareMetalVsCPU_Normalize(t *testing.T) {
	b := NewSoftwareMetalBackend()
	cpu := gpu.NewCPUBackend()

	a := []float64{3, 7, 5, 15}
	metalResult := b.Normalize(a)
	cpuResult := cpu.Normalize(a)

	for i := range metalResult {
		if math.Abs(metalResult[i]-cpuResult[i]) > 1e-6 {
			t.Errorf("index %d: metal=%f cpu=%f", i, metalResult[i], cpuResult[i])
		}
	}

	// Both should sum to ~1.0
	metalSum := b.Sum(metalResult)
	if math.Abs(metalSum-1.0) > 1e-6 {
		t.Errorf("metal normalize sum: %f", metalSum)
	}
}

func TestSoftwareMetalClose(t *testing.T) {
	b := NewSoftwareMetalBackend()
	b.Close()
	b.Close() // double close should not panic
}
