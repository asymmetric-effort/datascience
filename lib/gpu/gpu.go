package gpu

import "sync"

var (
	mu             sync.RWMutex
	defaultBackend Backend = NewCPUBackend()
)

// SetBackend sets the active compute backend.
func SetBackend(b Backend) {
	mu.Lock()
	defer mu.Unlock()
	defaultBackend = b
}

// GetBackend returns the active compute backend.
func GetBackend() Backend {
	mu.RLock()
	defer mu.RUnlock()
	return defaultBackend
}

// ResetBackend restores the default CPU backend and clears the registry.
func ResetBackend() {
	// Clear registry first (independent lock), then reset default backend.
	// Lock ordering: registryMu before mu is safe because no other code
	// path acquires mu while holding registryMu.
	registryMu.Lock()
	registeredBackends = nil
	registryMu.Unlock()

	mu.Lock()
	defaultBackend = NewCPUBackend()
	mu.Unlock()
}
