//go:build unit

package gputest

import (
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

func TestSoftwareCUDACompliance(t *testing.T) {
	b := NewSoftwareCUDABackend()
	RunComplianceSuite(t, b, 1e-12) // float64 precision — matches CPU exactly
}

func TestSoftwareCUDAName(t *testing.T) {
	b := NewSoftwareCUDABackend()
	if b.Name() != "software-cuda" {
		t.Errorf("expected 'software-cuda', got %q", b.Name())
	}
}

func TestSoftwareCUDADeviceType(t *testing.T) {
	b := NewSoftwareCUDABackend()
	if b.DeviceType() != gpu.CUDA {
		t.Errorf("expected CUDA, got %v", b.DeviceType())
	}
}

func TestSoftwareCUDAAvailability(t *testing.T) {
	b := NewSoftwareCUDABackend()
	if !b.IsAvailable() {
		t.Error("should be available")
	}
	b.Close()
	if b.IsAvailable() {
		t.Error("closed should not be available")
	}
}

func TestSoftwareCUDADeviceInfo(t *testing.T) {
	b := NewSoftwareCUDABackend()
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

func TestSoftwareCUDAExactMatchesCPU(t *testing.T) {
	cuda := NewSoftwareCUDABackend()
	cpu := gpu.NewCPUBackend()

	// CUDA uses float64 — results should be bit-identical to CPU
	a := []float64{1.123456789012345, 2.234567890123456, 3.345678901234567}
	bv := []float64{4.456789012345678, 5.567890123456789, 6.678901234567890}

	cudaAdd := cuda.ElementWiseAdd(a, bv)
	cpuAdd := cpu.ElementWiseAdd(a, bv)
	for i := range cudaAdd {
		if cudaAdd[i] != cpuAdd[i] {
			t.Errorf("index %d: cuda=%v cpu=%v — should be bit-identical", i, cudaAdd[i], cpuAdd[i])
		}
	}

	cudaMul := cuda.MatMul([]float64{1, 2, 3, 4}, []float64{5, 6, 7, 8}, 2, 2, 2)
	cpuMul := cpu.MatMul([]float64{1, 2, 3, 4}, []float64{5, 6, 7, 8}, 2, 2, 2)
	for i := range cudaMul {
		if cudaMul[i] != cpuMul[i] {
			t.Errorf("MatMul index %d: cuda=%v cpu=%v", i, cudaMul[i], cpuMul[i])
		}
	}
}

func TestSoftwareCUDAMemoryTracking(t *testing.T) {
	b := NewSoftwareCUDABackend()

	if b.MemoryUsed() != 0 {
		t.Error("initial memory should be 0")
	}

	data := b.Alloc(1000)
	if b.MemoryUsed() != 8000 { // 1000 float64 × 8 bytes
		t.Errorf("after alloc 1000: expected 8000, got %d", b.MemoryUsed())
	}

	b.Free(data)
	if b.MemoryUsed() != 0 {
		t.Errorf("after free: expected 0, got %d", b.MemoryUsed())
	}
}

func TestSoftwareCUDACopyIsolation(t *testing.T) {
	b := NewSoftwareCUDABackend()
	orig := []float64{1, 2, 3}

	deviceCopy := b.CopyToDevice(orig)
	deviceCopy[0] = 999
	if orig[0] == 999 {
		t.Error("CopyToDevice should isolate memory")
	}

	hostCopy := b.CopyFromDevice(orig)
	hostCopy[0] = 888
	if orig[0] == 888 {
		t.Error("CopyFromDevice should isolate memory")
	}
}

func TestSoftwareCUDARegistration(t *testing.T) {
	gpu.ResetBackend()
	defer gpu.ResetBackend()

	b := NewSoftwareCUDABackend()
	gpu.RegisterBackend(b)

	selected := gpu.SelectBackend()
	if selected.Name() != "software-cuda" {
		t.Errorf("expected software-cuda, got %q", selected.Name())
	}
}

func TestSoftwareCUDAPriorityOverMetal(t *testing.T) {
	gpu.ResetBackend()
	defer gpu.ResetBackend()

	metal := NewSoftwareMetalBackend()
	cuda := NewSoftwareCUDABackend()
	gpu.RegisterBackend(metal)
	gpu.RegisterBackend(cuda)

	selected := gpu.SelectBackend()
	if selected.Name() != "software-cuda" {
		t.Errorf("CUDA should have priority over Metal: got %q", selected.Name())
	}
}

func TestSoftwareCUDASoftmax(t *testing.T) {
	b := NewSoftwareCUDABackend()
	result := b.Softmax([]float64{1, 2, 3})
	sum := 0.0
	for _, v := range result {
		sum += v
	}
	if math.Abs(sum-1.0) > 1e-12 {
		t.Errorf("softmax sum: %f", sum)
	}
}

func TestSoftwareCUDAClose(t *testing.T) {
	b := NewSoftwareCUDABackend()
	b.Close()
	b.Close() // double close safe
}
