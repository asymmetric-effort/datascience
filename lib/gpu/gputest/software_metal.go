package gputest

import "github.com/asymmetric-effort/datascience/lib/gpu/software"

// SoftwareMetalBackend is an alias for software.MetalBackend.
// Use software.NewMetalBackend() directly for application code.
type SoftwareMetalBackend = software.MetalBackend

// NewSoftwareMetalBackend creates a software Metal simulator.
// Prefer software.NewMetalBackend() for application code.
func NewSoftwareMetalBackend() *SoftwareMetalBackend {
	return software.NewMetalBackend()
}
