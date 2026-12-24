//go:build unit

package gputest

import (
	"sync"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

func TestMockBackendName(t *testing.T) {
	m := NewMockGPUBackend("test-gpu", gpu.MPS, true)
	if m.Name() != "test-gpu" {
		t.Errorf("expected 'test-gpu', got %q", m.Name())
	}
}

func TestMockBackendAvailable(t *testing.T) {
	m := NewMockGPUBackend("gpu", gpu.CUDA, true)
	if !m.IsAvailable() {
		t.Error("expected available")
	}
	m2 := NewMockGPUBackend("gpu", gpu.CUDA, false)
	if m2.IsAvailable() {
		t.Error("expected unavailable")
	}
}

func TestMockBackendDeviceType(t *testing.T) {
	m := NewMockGPUBackend("gpu", gpu.ROCm, true)
	if m.DeviceType() != gpu.ROCm {
		t.Errorf("expected ROCm, got %v", m.DeviceType())
	}
}

func TestMockBackendDelegatesCPU(t *testing.T) {
	m := NewMockGPUBackend("gpu", gpu.MPS, true)
	// MatMul should work via embedded CPUBackend
	result := m.MatMul([]float64{1, 2, 3, 4}, []float64{5, 6, 7, 8}, 2, 2, 2)
	expected := []float64{19, 22, 43, 50}
	if !FloatsNear(result, expected, 1e-12) {
		t.Errorf("MatMul delegation: expected %v, got %v", expected, result)
	}
}

func TestMockBackendComplianceSuite(t *testing.T) {
	m := NewMockGPUBackend("mock-gpu", gpu.MPS, true)
	RunComplianceSuite(t, m, 1e-12)
}

func TestRegisterAndSelectBackend(t *testing.T) {
	// Reset state
	gpu.ResetBackend()

	// Before registration, SelectBackend returns CPU
	b := gpu.SelectBackend()
	if b.Name() != "cpu" {
		t.Errorf("before registration: expected 'cpu', got %q", b.Name())
	}

	// Register an available MPS mock
	mps := NewMockGPUBackend("mock-mps", gpu.MPS, true)
	gpu.RegisterBackend(mps)

	// Now SelectBackend should return the MPS mock
	b = gpu.SelectBackend()
	if b.Name() != "mock-mps" {
		t.Errorf("after MPS registration: expected 'mock-mps', got %q", b.Name())
	}

	// Clean up
	gpu.ResetBackend()
}

func TestSelectBackendPriority(t *testing.T) {
	gpu.ResetBackend()

	// Register MPS then CUDA — CUDA should win despite registering second
	mps := NewMockGPUBackend("mock-mps", gpu.MPS, true)
	cuda := NewMockGPUBackend("mock-cuda", gpu.CUDA, true)
	gpu.RegisterBackend(mps)
	gpu.RegisterBackend(cuda)

	b := gpu.SelectBackend()
	if b.Name() != "mock-cuda" {
		t.Errorf("CUDA should have higher priority than MPS: got %q", b.Name())
	}

	gpu.ResetBackend()
}

func TestSelectBackendPriorityROCm(t *testing.T) {
	gpu.ResetBackend()

	mps := NewMockGPUBackend("mock-mps", gpu.MPS, true)
	rocm := NewMockGPUBackend("mock-rocm", gpu.ROCm, true)
	gpu.RegisterBackend(mps)
	gpu.RegisterBackend(rocm)

	b := gpu.SelectBackend()
	if b.Name() != "mock-rocm" {
		t.Errorf("ROCm should have higher priority than MPS: got %q", b.Name())
	}

	gpu.ResetBackend()
}

func TestSelectBackendFallback(t *testing.T) {
	gpu.ResetBackend()

	// Register an unavailable GPU
	unavailable := NewMockGPUBackend("dead-gpu", gpu.CUDA, false)
	gpu.RegisterBackend(unavailable)

	// Should fall back to CPU
	b := gpu.SelectBackend()
	if b.Name() != "cpu" {
		t.Errorf("unavailable GPU should fall back to CPU: got %q", b.Name())
	}

	gpu.ResetBackend()
}

func TestSelectBackendSkipsUnavailable(t *testing.T) {
	gpu.ResetBackend()

	// CUDA unavailable, MPS available → MPS wins
	cuda := NewMockGPUBackend("mock-cuda", gpu.CUDA, false)
	mps := NewMockGPUBackend("mock-mps", gpu.MPS, true)
	gpu.RegisterBackend(cuda)
	gpu.RegisterBackend(mps)

	b := gpu.SelectBackend()
	if b.Name() != "mock-mps" {
		t.Errorf("should skip unavailable CUDA and pick MPS: got %q", b.Name())
	}

	gpu.ResetBackend()
}

func TestDetectDevicesAlwaysIncludesCPU(t *testing.T) {
	gpu.ResetBackend()

	mps := NewMockGPUBackend("mock-mps", gpu.MPS, true)
	gpu.RegisterBackend(mps)

	devices := gpu.DetectDevices()
	hasCPU := false
	hasMPS := false
	for _, d := range devices {
		if d.Type == gpu.CPU {
			hasCPU = true
		}
		if d.Type == gpu.MPS {
			hasMPS = true
		}
	}
	if !hasCPU {
		t.Error("CPU should always be in device list")
	}
	if !hasMPS {
		t.Error("registered MPS should be in device list")
	}

	gpu.ResetBackend()
}

func TestDetectDevicesNoDuplicateCPU(t *testing.T) {
	gpu.ResetBackend()

	devices := gpu.DetectDevices()
	cpuCount := 0
	for _, d := range devices {
		if d.Type == gpu.CPU {
			cpuCount++
		}
	}
	if cpuCount != 1 {
		t.Errorf("expected exactly 1 CPU device, got %d", cpuCount)
	}

	gpu.ResetBackend()
}

func TestResetClearsRegistry(t *testing.T) {
	gpu.ResetBackend()

	mps := NewMockGPUBackend("mock-mps", gpu.MPS, true)
	gpu.RegisterBackend(mps)

	// After reset, registry should be empty
	gpu.ResetBackend()

	backends := gpu.RegisteredBackends()
	if len(backends) != 0 {
		t.Errorf("after reset, expected 0 registered backends, got %d", len(backends))
	}

	b := gpu.SelectBackend()
	if b.Name() != "cpu" {
		t.Errorf("after reset, SelectBackend should return CPU: got %q", b.Name())
	}
}

func TestROCmDeviceType(t *testing.T) {
	if gpu.ROCm.String() != "ROCm" {
		t.Errorf("expected 'ROCm', got %q", gpu.ROCm.String())
	}
}

// --- Thread safety ---

func TestConcurrentGetBackend(t *testing.T) {
	gpu.ResetBackend()
	var wg sync.WaitGroup
	for i := 0; i < 100; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			b := gpu.GetBackend()
			if b == nil {
				t.Error("GetBackend returned nil")
			}
		}()
	}
	wg.Wait()
}

func TestConcurrentSetGet(t *testing.T) {
	gpu.ResetBackend()
	var wg sync.WaitGroup

	// 50 readers
	for i := 0; i < 50; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			b := gpu.GetBackend()
			_ = b.Name()
		}()
	}

	// 10 writers
	for i := 0; i < 10; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			gpu.SetBackend(gpu.NewCPUBackend())
		}()
	}

	wg.Wait()
	gpu.ResetBackend()
}
