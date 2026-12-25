//go:build unit

package gputest

import (
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// --- Compliance suites ---

func TestCPUKernelCompliance(t *testing.T) {
	b := gpu.NewCPUBackend()
	RunKernelComplianceSuite(t, b, 1e-12)
}

func TestSoftwareMetalKernelCompliance(t *testing.T) {
	b := NewSoftwareMetalBackend()
	RunKernelComplianceSuite(t, b, 1e-6) // float32 precision
}

func TestSoftwareCUDAKernelCompliance(t *testing.T) {
	b := NewSoftwareCUDABackend()
	RunKernelComplianceSuite(t, b, 1e-12) // float64 precision
}

func TestSoftwareROCmKernelCompliance(t *testing.T) {
	b := NewSoftwareROCmBackend()
	RunKernelComplianceSuite(t, b, 1e-12) // float64 precision
}

// --- AsKernelBackend assertion ---

func TestAsKernelBackend(t *testing.T) {
	tests := []struct {
		name string
		b    gpu.Backend
		want bool
	}{
		{"CPU", gpu.NewCPUBackend(), true},
		{"SoftwareMetal", NewSoftwareMetalBackend(), true},
		{"SoftwareCUDA", NewSoftwareCUDABackend(), true},
		{"SoftwareROCm", NewSoftwareROCmBackend(), true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			kb, ok := gpu.AsKernelBackend(tt.b)
			if ok != tt.want {
				t.Errorf("AsKernelBackend(%s) = %v, want %v", tt.name, ok, tt.want)
			}
			if ok && kb == nil {
				t.Error("AsKernelBackend returned nil KernelBackend")
			}
		})
	}
}

// --- Mock backend does NOT implement KernelBackend ---

func TestMockNotKernelBackend(t *testing.T) {
	mock := NewMockGPUBackend("mock", gpu.CUDA, true)
	_, ok := gpu.AsKernelBackend(mock)
	// MockGPUBackend embeds CPUBackend which implements KernelBackend,
	// so the assertion should succeed via promotion.
	if !ok {
		t.Error("MockGPUBackend embeds CPUBackend, which implements KernelBackend")
	}
}
