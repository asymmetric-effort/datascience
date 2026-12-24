//go:build metal && darwin && cgo

// Package metal provides an Apple Metal GPU backend implementing gpu.Backend.
//
// This package requires macOS with Metal-capable hardware (Apple Silicon or
// AMD GPU). It is only compiled when building with:
//
//	go build -tags metal
//
// The backend uses Metal Performance Shaders (MPS) for matrix multiplication
// and custom Metal compute shaders for element-wise operations. All internal
// computation uses float32; the Go interface converts float64 ↔ float32 at
// the boundary, giving approximately 7 decimal digits of precision.
//
// Usage:
//
//	backend, err := metal.New()
//	if err != nil {
//	    log.Fatal(err)
//	}
//	defer backend.Close()
//	gpu.SetBackend(backend)
package metal
