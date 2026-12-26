package gputest

import "github.com/asymmetric-effort/datascience/lib/gpu/software"

// SoftwareCUDABackend is an alias for software.CUDABackend.
type SoftwareCUDABackend = software.CUDABackend

// NewSoftwareCUDABackend creates a software CUDA simulator.
func NewSoftwareCUDABackend() *SoftwareCUDABackend {
	return software.NewCUDABackend()
}
