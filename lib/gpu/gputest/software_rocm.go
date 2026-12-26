package gputest

import "github.com/asymmetric-effort/datascience/lib/gpu/software"

// SoftwareROCmBackend is an alias for software.ROCmBackend.
type SoftwareROCmBackend = software.ROCmBackend

// NewSoftwareROCmBackend creates a software ROCm simulator.
func NewSoftwareROCmBackend() *SoftwareROCmBackend {
	return software.NewROCmBackend()
}
