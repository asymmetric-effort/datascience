//go:build cuda && cgo

package cuda

import (
	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// CUDABackend is a stub GPU backend for NVIDIA CUDA.
// All operations currently delegate to the embedded CPUBackend.
// IsAvailable returns false until real CUDA initialization is implemented.
type CUDABackend struct {
	*gpu.CPUBackend
}

// New creates a CUDABackend. Currently always succeeds (stub).
func New() (*CUDABackend, error) {
	return &CUDABackend{CPUBackend: gpu.NewCPUBackend()}, nil
}

// Name returns "cuda".
func (c *CUDABackend) Name() string { return "cuda" }

// IsAvailable returns false — CUDA initialization is not yet implemented.
func (c *CUDABackend) IsAvailable() bool { return false }

// DeviceType returns gpu.CUDA.
func (c *CUDABackend) DeviceType() gpu.DeviceType { return gpu.CUDA }

// Close is a no-op for the stub.
func (c *CUDABackend) Close() error { return nil }

// DeviceCount returns 0 for the stub.
func (c *CUDABackend) DeviceCount() int { return 0 }

// DeviceName returns empty for the stub.
func (c *CUDABackend) DeviceName(index int) string { return "" }

// MemoryUsed returns 0 for the stub.
func (c *CUDABackend) MemoryUsed() int64 { return 0 }

// MemoryTotal returns 0 for the stub.
func (c *CUDABackend) MemoryTotal() int64 { return 0 }

var _ gpu.Backend = (*CUDABackend)(nil)
var _ gpu.GPUBackend = (*CUDABackend)(nil)
var _ gpu.KernelBackend = (*CUDABackend)(nil) // promoted from embedded CPUBackend
