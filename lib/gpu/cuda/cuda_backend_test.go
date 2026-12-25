//go:build cuda && cgo && unit

package cuda

import (
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
	"github.com/asymmetric-effort/datascience/lib/gpu/gputest"
)

func TestCUDABackendName(t *testing.T) {
	b, err := New()
	if err != nil {
		t.Fatal(err)
	}
	if b.Name() != "cuda" {
		t.Errorf("expected 'cuda', got %q", b.Name())
	}
}

func TestCUDABackendIsAvailable(t *testing.T) {
	b, _ := New()
	// Stub is not available
	if b.IsAvailable() {
		t.Error("stub should not be available")
	}
}

func TestCUDABackendDeviceType(t *testing.T) {
	b, _ := New()
	if b.DeviceType() != gpu.CUDA {
		t.Errorf("expected CUDA, got %v", b.DeviceType())
	}
}

func TestCUDABackendClose(t *testing.T) {
	b, _ := New()
	if err := b.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestCUDAComplianceSuite(t *testing.T) {
	b, _ := New()
	// Passes via CPU delegation
	gputest.RunComplianceSuite(t, b, 1e-12)
}

func TestCUDAKernelComplianceSuite(t *testing.T) {
	b, _ := New()
	gputest.RunKernelComplianceSuite(t, b, 1e-12)
}

func TestCUDAAsKernelBackend(t *testing.T) {
	b, _ := New()
	kb, ok := gpu.AsKernelBackend(b)
	if !ok {
		t.Fatal("CUDABackend should implement KernelBackend via CPUBackend promotion")
	}
	if kb.Name() != "cuda" {
		t.Errorf("expected 'cuda', got %q", kb.Name())
	}
}

func TestCUDADeviceInfo(t *testing.T) {
	b, _ := New()
	if b.DeviceCount() != 0 {
		t.Errorf("stub DeviceCount should be 0")
	}
	if b.DeviceName(0) != "" {
		t.Error("stub DeviceName should be empty")
	}
	if b.MemoryUsed() != 0 {
		t.Error("stub MemoryUsed should be 0")
	}
	if b.MemoryTotal() != 0 {
		t.Error("stub MemoryTotal should be 0")
	}
}
