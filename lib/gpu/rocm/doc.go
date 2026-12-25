//go:build rocm && cgo

// Package rocm provides an AMD ROCm GPU backend implementing gpu.Backend.
//
// This is currently a stub that delegates all operations to the CPU backend.
// The CGO bridge structure and HIP kernel files are in place for future
// implementation.
//
// Build with:
//
//	go build -tags rocm
//
// Requires: AMD GPU, ROCm/HIP toolkit, CGO enabled.
package rocm
