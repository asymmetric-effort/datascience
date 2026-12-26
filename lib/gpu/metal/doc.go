//go:build metal && darwin && cgo

// Package metal provides an Apple Metal GPU backend implementing gpu.Backend.
//
// This package requires macOS with Metal-capable hardware (Apple Silicon or
// AMD GPU). It is only compiled when building with:
//
//	go build -tags metal
//
// The backend uses Metal Performance Shaders (MPS) for matrix multiplication
// and custom Metal compute shaders for element-wise operations. Shaders compute
// in float32 (about 7 decimal digits), converting from and to float64 around
// each call.
//
// A call runs on the GPU only when its input is large enough to be faster
// there. Smaller calls run on the CPU in full float64 precision, so results can
// differ in the last digits on either side of a size limit.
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
