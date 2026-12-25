//go:build unit

package gputest

import (
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

func TestSoftwareROCmCompliance(t *testing.T) {
	b := NewSoftwareROCmBackend()
	RunComplianceSuite(t, b, 1e-12) // float64 — same as CUDA
}

func TestSoftwareROCmName(t *testing.T) {
	b := NewSoftwareROCmBackend()
	if b.Name() != "software-rocm" {
		t.Errorf("expected 'software-rocm', got %q", b.Name())
	}
}

func TestSoftwareROCmDeviceType(t *testing.T) {
	b := NewSoftwareROCmBackend()
	if b.DeviceType() != gpu.ROCm {
		t.Errorf("expected ROCm, got %v", b.DeviceType())
	}
}

func TestSoftwareROCmAvailability(t *testing.T) {
	b := NewSoftwareROCmBackend()
	if !b.IsAvailable() {
		t.Error("should be available")
	}
	b.Close()
	if b.IsAvailable() {
		t.Error("closed should not be available")
	}
}

func TestSoftwareROCmDeviceInfo(t *testing.T) {
	b := NewSoftwareROCmBackend()
	if b.DeviceCount() != 1 {
		t.Errorf("expected 1, got %d", b.DeviceCount())
	}
	if b.DeviceName(0) == "" {
		t.Error("should have a device name")
	}
	if b.DeviceName(1) != "" {
		t.Error("index 1 should be empty")
	}
	if b.MemoryTotal() <= 0 {
		t.Error("MemoryTotal should be > 0")
	}
}

func TestSoftwareROCmExactMatchesCPU(t *testing.T) {
	rocm := NewSoftwareROCmBackend()
	cpu := gpu.NewCPUBackend()

	a := []float64{1.123456789012345, 2.234567890123456}
	bv := []float64{3.345678901234567, 4.456789012345678}

	rocmResult := rocm.ElementWiseAdd(a, bv)
	cpuResult := cpu.ElementWiseAdd(a, bv)
	for i := range rocmResult {
		if rocmResult[i] != cpuResult[i] {
			t.Errorf("index %d: rocm=%v cpu=%v", i, rocmResult[i], cpuResult[i])
		}
	}
}

func TestSoftwareROCmRegistration(t *testing.T) {
	gpu.ResetBackend()
	defer gpu.ResetBackend()

	b := NewSoftwareROCmBackend()
	gpu.RegisterBackend(b)

	selected := gpu.SelectBackend()
	if selected.Name() != "software-rocm" {
		t.Errorf("expected software-rocm, got %q", selected.Name())
	}
}

func TestSoftwareROCmPriority(t *testing.T) {
	gpu.ResetBackend()
	defer gpu.ResetBackend()

	metal := NewSoftwareMetalBackend()
	rocm := NewSoftwareROCmBackend()
	gpu.RegisterBackend(metal)
	gpu.RegisterBackend(rocm)

	// ROCm > MPS
	selected := gpu.SelectBackend()
	if selected.Name() != "software-rocm" {
		t.Errorf("ROCm should have priority over Metal: got %q", selected.Name())
	}
}

func TestSoftwareROCmPriorityCUDAWins(t *testing.T) {
	gpu.ResetBackend()
	defer gpu.ResetBackend()

	rocm := NewSoftwareROCmBackend()
	cuda := NewSoftwareCUDABackend()
	gpu.RegisterBackend(rocm)
	gpu.RegisterBackend(cuda)

	// CUDA > ROCm
	selected := gpu.SelectBackend()
	if selected.Name() != "software-cuda" {
		t.Errorf("CUDA should have priority over ROCm: got %q", selected.Name())
	}
}

func TestSoftwareROCmMemoryTracking(t *testing.T) {
	b := NewSoftwareROCmBackend()
	if b.MemoryUsed() != 0 {
		t.Error("initial should be 0")
	}
	data := b.Alloc(100)
	if b.MemoryUsed() != 800 {
		t.Errorf("expected 800, got %d", b.MemoryUsed())
	}
	b.Free(data)
	if b.MemoryUsed() != 0 {
		t.Errorf("expected 0 after free, got %d", b.MemoryUsed())
	}
}

func TestSoftwareROCmClose(t *testing.T) {
	b := NewSoftwareROCmBackend()
	b.Close()
	b.Close() // double close safe
}
