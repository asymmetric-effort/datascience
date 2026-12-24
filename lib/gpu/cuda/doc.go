//go:build cuda && cgo

// Package cuda provides an NVIDIA CUDA GPU backend implementing gpu.Backend.
//
// This is currently a stub that delegates all operations to the CPU backend.
// The CGO bridge structure and CUDA kernel files are in place for future
// implementation.
//
// Build with:
//
//	go build -tags cuda
//
// Requires: NVIDIA GPU, CUDA toolkit (nvcc), CGO enabled.
package cuda
