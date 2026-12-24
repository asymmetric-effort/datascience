package gputest

import (
	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// MockGPUBackend simulates a GPU backend for testing registration,
// selection, and fallback logic without real GPU hardware.
// It embeds CPUBackend for real computation.
type MockGPUBackend struct {
	*gpu.CPUBackend
	MockName       string
	MockAvailable  bool
	MockDeviceType gpu.DeviceType
}

// NewMockGPUBackend creates a mock with the given device type and availability.
func NewMockGPUBackend(name string, dt gpu.DeviceType, available bool) *MockGPUBackend {
	return &MockGPUBackend{
		CPUBackend:     gpu.NewCPUBackend(),
		MockName:       name,
		MockAvailable:  available,
		MockDeviceType: dt,
	}
}

// Name returns the mock backend name.
func (m *MockGPUBackend) Name() string { return m.MockName }

// IsAvailable returns the configured availability.
func (m *MockGPUBackend) IsAvailable() bool { return m.MockAvailable }

// DeviceType returns the configured device type.
func (m *MockGPUBackend) DeviceType() gpu.DeviceType { return m.MockDeviceType }

// Compile-time interface assertions.
var _ gpu.Backend = (*MockGPUBackend)(nil)
var _ gpu.GPUBackend = (*MockGPUBackend)(nil)
