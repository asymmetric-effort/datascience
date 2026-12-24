//go:build unit

package gpu

import (
	"sync"
	"testing"
)

// testGPUBackend is a minimal GPUBackend for in-package testing.
type testGPUBackend struct {
	*CPUBackend
	name       string
	available  bool
	deviceType DeviceType
}

func newTestGPUBackend(name string, dt DeviceType, available bool) *testGPUBackend {
	return &testGPUBackend{
		CPUBackend: NewCPUBackend(),
		name:       name,
		available:  available,
		deviceType: dt,
	}
}

func (t *testGPUBackend) Name() string           { return t.name }
func (t *testGPUBackend) IsAvailable() bool      { return t.available }
func (t *testGPUBackend) DeviceType() DeviceType { return t.deviceType }

// --- DeviceType string coverage ---

func TestDeviceTypeStringROCm(t *testing.T) {
	if ROCm.String() != "ROCm" {
		t.Errorf("expected 'ROCm', got %q", ROCm.String())
	}
}

// --- RegisterBackend ---

func TestRegisterBackend(t *testing.T) {
	ResetBackend()
	defer ResetBackend()

	mock := newTestGPUBackend("test-mps", MPS, true)
	RegisterBackend(mock)

	backends := RegisteredBackends()
	if len(backends) != 1 {
		t.Fatalf("expected 1 registered backend, got %d", len(backends))
	}
	if backends[0].Name() != "test-mps" {
		t.Errorf("expected name 'test-mps', got %q", backends[0].Name())
	}
}

func TestRegisterMultipleBackends(t *testing.T) {
	ResetBackend()
	defer ResetBackend()

	RegisterBackend(newTestGPUBackend("gpu-a", MPS, true))
	RegisterBackend(newTestGPUBackend("gpu-b", CUDA, true))

	backends := RegisteredBackends()
	if len(backends) != 2 {
		t.Fatalf("expected 2 registered backends, got %d", len(backends))
	}
}

func TestRegisteredBackendsReturnsCopy(t *testing.T) {
	ResetBackend()
	defer ResetBackend()

	RegisterBackend(newTestGPUBackend("gpu", MPS, true))
	backends := RegisteredBackends()
	backends[0] = nil // mutate the copy

	// Original should be unaffected
	backends2 := RegisteredBackends()
	if backends2[0] == nil {
		t.Error("RegisteredBackends should return a copy, not the original slice")
	}
}

// --- SelectBackend priority ---

func TestSelectBackendCUDAOverMPS(t *testing.T) {
	ResetBackend()
	defer ResetBackend()

	RegisterBackend(newTestGPUBackend("mps-gpu", MPS, true))
	RegisterBackend(newTestGPUBackend("cuda-gpu", CUDA, true))

	b := SelectBackend()
	if b.Name() != "cuda-gpu" {
		t.Errorf("CUDA should have higher priority than MPS: got %q", b.Name())
	}
}

func TestSelectBackendROCmOverMPS(t *testing.T) {
	ResetBackend()
	defer ResetBackend()

	RegisterBackend(newTestGPUBackend("mps-gpu", MPS, true))
	RegisterBackend(newTestGPUBackend("rocm-gpu", ROCm, true))

	b := SelectBackend()
	if b.Name() != "rocm-gpu" {
		t.Errorf("ROCm should have higher priority than MPS: got %q", b.Name())
	}
}

func TestSelectBackendCUDAOverROCm(t *testing.T) {
	ResetBackend()
	defer ResetBackend()

	RegisterBackend(newTestGPUBackend("rocm-gpu", ROCm, true))
	RegisterBackend(newTestGPUBackend("cuda-gpu", CUDA, true))

	b := SelectBackend()
	if b.Name() != "cuda-gpu" {
		t.Errorf("CUDA should have higher priority than ROCm: got %q", b.Name())
	}
}

func TestSelectBackendOpenCLPriority(t *testing.T) {
	ResetBackend()
	defer ResetBackend()

	RegisterBackend(newTestGPUBackend("opencl-gpu", OpenCL, true))

	b := SelectBackend()
	if b.Name() != "opencl-gpu" {
		t.Errorf("OpenCL should be selected when it's the only GPU: got %q", b.Name())
	}
}

func TestSelectBackendSkipsUnavailable(t *testing.T) {
	ResetBackend()
	defer ResetBackend()

	RegisterBackend(newTestGPUBackend("dead-cuda", CUDA, false))
	RegisterBackend(newTestGPUBackend("live-mps", MPS, true))

	b := SelectBackend()
	if b.Name() != "live-mps" {
		t.Errorf("should skip unavailable CUDA and pick MPS: got %q", b.Name())
	}
}

func TestSelectBackendAllUnavailableFallsToCPU(t *testing.T) {
	ResetBackend()
	defer ResetBackend()

	RegisterBackend(newTestGPUBackend("dead-cuda", CUDA, false))
	RegisterBackend(newTestGPUBackend("dead-mps", MPS, false))

	b := SelectBackend()
	if b.Name() != "cpu" {
		t.Errorf("all unavailable should fall back to CPU: got %q", b.Name())
	}
}

func TestSelectBackendNoRegisteredFallsToCPU(t *testing.T) {
	ResetBackend()
	defer ResetBackend()

	b := SelectBackend()
	if b.Name() != "cpu" {
		t.Errorf("no registered backends should return CPU: got %q", b.Name())
	}
}

// --- DetectDevices with registry ---

func TestDetectDevicesIncludesRegistered(t *testing.T) {
	ResetBackend()
	defer ResetBackend()

	RegisterBackend(newTestGPUBackend("my-mps", MPS, true))

	devices := DetectDevices()
	hasCPU, hasMPS := false, false
	for _, d := range devices {
		if d.Type == CPU {
			hasCPU = true
		}
		if d.Type == MPS && d.Name == "my-mps" {
			hasMPS = true
		}
	}
	if !hasCPU {
		t.Error("CPU should always be in device list")
	}
	if !hasMPS {
		t.Error("registered MPS should appear in device list")
	}
}

func TestDetectDevicesMultipleGPUs(t *testing.T) {
	ResetBackend()
	defer ResetBackend()

	RegisterBackend(newTestGPUBackend("gpu-a", CUDA, true))
	RegisterBackend(newTestGPUBackend("gpu-b", ROCm, false))

	devices := DetectDevices()
	// CPU + 2 GPUs = 3 devices
	if len(devices) != 3 {
		t.Errorf("expected 3 devices, got %d", len(devices))
	}

	// Check that availability is reported correctly
	for _, d := range devices {
		if d.Name == "gpu-b" && d.Available {
			t.Error("gpu-b should be reported as unavailable")
		}
	}
}

// --- ResetBackend clears registry ---

func TestResetBackendClearsRegistry(t *testing.T) {
	ResetBackend()

	RegisterBackend(newTestGPUBackend("gpu", MPS, true))
	if len(RegisteredBackends()) != 1 {
		t.Fatal("should have 1 backend registered")
	}

	ResetBackend()

	if len(RegisteredBackends()) != 0 {
		t.Error("ResetBackend should clear registry")
	}
	b := SelectBackend()
	if b.Name() != "cpu" {
		t.Errorf("after reset, SelectBackend should return CPU: got %q", b.Name())
	}
}

// --- backendPriority ---

func TestBackendPriority(t *testing.T) {
	tests := []struct {
		dt      DeviceType
		wantPri int
	}{
		{CUDA, 0},
		{ROCm, 1},
		{MPS, 2},
		{OpenCL, 3},
		{CPU, 99},
		{DeviceType(99), 99},
	}
	for _, tt := range tests {
		got := backendPriority(tt.dt)
		if got != tt.wantPri {
			t.Errorf("backendPriority(%v) = %d, want %d", tt.dt, got, tt.wantPri)
		}
	}
}

// --- Thread safety ---

func TestConcurrentGetSetBackend(t *testing.T) {
	ResetBackend()
	defer ResetBackend()

	var wg sync.WaitGroup

	// 50 concurrent readers
	for i := 0; i < 50; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			b := GetBackend()
			if b == nil {
				t.Error("GetBackend returned nil")
			}
			_ = b.Name()
		}()
	}

	// 10 concurrent writers
	for i := 0; i < 10; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			SetBackend(NewCPUBackend())
		}()
	}

	// 5 concurrent register calls
	for i := 0; i < 5; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			RegisterBackend(newTestGPUBackend("concurrent-gpu", MPS, true))
		}(i)
	}

	wg.Wait()
}

func TestConcurrentSelectBackend(t *testing.T) {
	ResetBackend()
	defer ResetBackend()

	RegisterBackend(newTestGPUBackend("gpu", MPS, true))

	var wg sync.WaitGroup
	for i := 0; i < 50; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			b := SelectBackend()
			if b == nil {
				t.Error("SelectBackend returned nil")
			}
		}()
	}
	wg.Wait()
}

func TestConcurrentDetectDevices(t *testing.T) {
	ResetBackend()
	defer ResetBackend()

	RegisterBackend(newTestGPUBackend("gpu", CUDA, true))

	var wg sync.WaitGroup
	for i := 0; i < 50; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			devices := DetectDevices()
			if len(devices) < 1 {
				t.Error("DetectDevices should return at least CPU")
			}
		}()
	}
	wg.Wait()
}

// --- GPUBackend interface ---

func TestGPUBackendInterface(t *testing.T) {
	mock := newTestGPUBackend("test", CUDA, true)

	// Verify it satisfies both Backend and GPUBackend
	var _ Backend = mock
	var _ GPUBackend = mock

	if mock.DeviceType() != CUDA {
		t.Errorf("expected CUDA, got %v", mock.DeviceType())
	}
}
