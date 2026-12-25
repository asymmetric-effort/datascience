//go:build rocm && cgo && unit

package rocm

import (
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
	"github.com/asymmetric-effort/datascience/lib/gpu/gputest"
)

func TestROCmBackendName(t *testing.T) {
	b, err := New()
	if err != nil {
		t.Fatal(err)
	}
	if b.Name() != "rocm" {
		t.Errorf("expected 'rocm', got %q", b.Name())
	}
}

func TestROCmBackendIsAvailable(t *testing.T) {
	b, _ := New()
	if b.IsAvailable() {
		t.Error("stub should not be available")
	}
}

func TestROCmBackendDeviceType(t *testing.T) {
	b, _ := New()
	if b.DeviceType() != gpu.ROCm {
		t.Errorf("expected ROCm, got %v", b.DeviceType())
	}
}

func TestROCmBackendClose(t *testing.T) {
	b, _ := New()
	if err := b.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestROCmComplianceSuite(t *testing.T) {
	b, _ := New()
	gputest.RunComplianceSuite(t, b, 1e-12)
}

func TestROCmKernelComplianceSuite(t *testing.T) {
	b, _ := New()
	gputest.RunKernelComplianceSuite(t, b, 1e-12)
}

func TestROCmAsKernelBackend(t *testing.T) {
	b, _ := New()
	kb, ok := gpu.AsKernelBackend(b)
	if !ok {
		t.Fatal("ROCmBackend should implement KernelBackend via CPUBackend promotion")
	}
	if kb.Name() != "rocm" {
		t.Errorf("expected 'rocm', got %q", kb.Name())
	}
}

func TestROCmDeviceInfo(t *testing.T) {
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
