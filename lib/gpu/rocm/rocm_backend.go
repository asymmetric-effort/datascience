//go:build rocm && cgo

package rocm

import (
	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// ROCmBackend is a stub GPU backend for AMD ROCm/HIP.
// All operations currently delegate to the embedded CPUBackend.
// IsAvailable returns false until real ROCm initialization is implemented.
type ROCmBackend struct {
	*gpu.CPUBackend
}

// New creates a ROCmBackend. Currently always succeeds (stub).
func New() (*ROCmBackend, error) {
	return &ROCmBackend{CPUBackend: gpu.NewCPUBackend()}, nil
}

// Name returns "rocm".
func (r *ROCmBackend) Name() string { return "rocm" }

// IsAvailable returns false — ROCm initialization is not yet implemented.
func (r *ROCmBackend) IsAvailable() bool { return false }

// DeviceType returns gpu.ROCm.
func (r *ROCmBackend) DeviceType() gpu.DeviceType { return gpu.ROCm }

// Close is a no-op for the stub.
func (r *ROCmBackend) Close() error { return nil }

// DeviceCount returns 0 for the stub.
func (r *ROCmBackend) DeviceCount() int { return 0 }

// DeviceName returns empty for the stub.
func (r *ROCmBackend) DeviceName(index int) string { return "" }

// MemoryUsed returns 0 for the stub.
func (r *ROCmBackend) MemoryUsed() int64 { return 0 }

// MemoryTotal returns 0 for the stub.
func (r *ROCmBackend) MemoryTotal() int64 { return 0 }

var _ gpu.Backend = (*ROCmBackend)(nil)
var _ gpu.GPUBackend = (*ROCmBackend)(nil)
var _ gpu.KernelBackend = (*ROCmBackend)(nil) // promoted from embedded CPUBackend
