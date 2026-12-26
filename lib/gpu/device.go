package gpu

import "sync"

// DeviceType represents the type of compute device.
type DeviceType int

const (
	// CPU represents a CPU compute device.
	CPU DeviceType = iota
	// CUDA represents an NVIDIA CUDA GPU device.
	CUDA
	// OpenCL represents an OpenCL compute device.
	OpenCL
	// MPS represents an Apple Metal Performance Shaders device.
	MPS
	// ROCm represents an AMD ROCm GPU device.
	ROCm
)

// String returns the human-readable name of the device type.
func (d DeviceType) String() string {
	switch d {
	case CPU:
		return "CPU"
	case CUDA:
		return "CUDA"
	case OpenCL:
		return "OpenCL"
	case MPS:
		return "MPS"
	case ROCm:
		return "ROCm"
	default:
		return "Unknown"
	}
}

// DeviceInfo describes a single compute device.
type DeviceInfo struct {
	// Type is the kind of device (CPU, CUDA, OpenCL, MPS, ROCm).
	Type DeviceType
	// Name is the human-readable device name.
	Name string
	// Index is the device index within its type.
	Index int
	// Memory is the total device memory in bytes (0 if unknown).
	Memory int64
	// Available indicates whether the device can be used.
	Available bool
}

// --- Backend Registry ---

// GPUBackend extends Backend with device type information for priority selection.
type GPUBackend interface {
	Backend
	DeviceType() DeviceType
}

var (
	registryMu         sync.Mutex
	registeredBackends []GPUBackend
)

// RegisterBackend adds a GPU backend to the registry. Called by build-tagged
// init() functions in each sub-package's register.go (metal/, cuda/, rocm/).
func RegisterBackend(b GPUBackend) {
	registryMu.Lock()
	defer registryMu.Unlock()
	registeredBackends = append(registeredBackends, b)
}

// RegisteredBackends returns a copy of the registered GPU backends.
func RegisteredBackends() []GPUBackend {
	registryMu.Lock()
	defer registryMu.Unlock()
	out := make([]GPUBackend, len(registeredBackends))
	copy(out, registeredBackends)
	return out
}

// --- Device Detection and Selection ---

// DetectDevices returns a list of available compute devices.
// Always includes CPU. Includes any registered GPU backends.
func DetectDevices() []DeviceInfo {
	devices := []DeviceInfo{
		{
			Type:      CPU,
			Name:      "cpu",
			Index:     0,
			Memory:    0,
			Available: true,
		},
	}
	registryMu.Lock()
	defer registryMu.Unlock()
	for i, b := range registeredBackends {
		devices = append(devices, DeviceInfo{
			Type:      b.DeviceType(),
			Name:      b.Name(),
			Index:     i,
			Memory:    b.MemoryTotal(),
			Available: b.IsAvailable(),
		})
	}
	return devices
}

// backendPriority returns the selection priority for a device type.
// Lower number = higher priority. CUDA > ROCm > MPS > OpenCL > CPU.
func backendPriority(dt DeviceType) int {
	switch dt {
	case CUDA:
		return 0
	case ROCm:
		return 1
	case MPS:
		return 2
	case OpenCL:
		return 3
	default:
		return 99
	}
}

// SelectBackend returns a Backend for the best available device.
// Priority: CUDA > ROCm > MPS > OpenCL > CPU.
func SelectBackend() Backend {
	registryMu.Lock()
	defer registryMu.Unlock()

	var best GPUBackend
	bestPri := 100

	for _, b := range registeredBackends {
		if !b.IsAvailable() {
			continue
		}
		pri := backendPriority(b.DeviceType())
		if pri < bestPri {
			bestPri = pri
			best = b
		}
	}
	if best != nil {
		return best
	}
	return NewCPUBackend()
}
