//go:build cuda && cgo

// Package cuda provides an NVIDIA CUDA GPU backend implementing gpu.Backend
// and gpu.KernelBackend.
//
// This package requires an NVIDIA GPU with CUDA support and the CUDA toolkit
// installed. It is only compiled when building with:
//
//	go build -tags cuda
//
// # Requirements
//
//   - NVIDIA GPU with Compute Capability 3.5 or higher
//   - CUDA Toolkit (nvcc, libcudart, libcublas) installed at /usr/local/cuda
//     or equivalent path configured via CGO_CFLAGS/CGO_LDFLAGS
//   - CGO enabled (CGO_ENABLED=1)
//   - Linux or Windows (macOS is not supported by CUDA)
//
// # Architecture
//
// The backend follows the same architecture as the Metal backend:
//
//   - cuda_bridge.h: C header declaring all bridge functions
//   - cuda_bridge.c: C implementation with CPU fallbacks (TODO: CUDA dispatch)
//   - cuda_kernels.cu: CUDA __global__ kernel functions for all operations
//   - cuda_bridge.go: Go CGO wrappers calling the C bridge
//   - cuda_backend.go: gpu.Backend implementation
//   - cuda_kernel.go: gpu.KernelBackend implementation
//
// All computation uses native float64 (double) precision. Unlike the Metal
// backend which converts float64 <-> float32 at boundaries, the CUDA backend
// operates on float64 throughout, giving full double-precision accuracy.
//
// # Building
//
// To build with CUDA support:
//
//	CGO_ENABLED=1 go build -tags cuda ./...
//
// To run tests:
//
//	CGO_ENABLED=1 go test -tags 'cuda unit' ./lib/gpu/cuda/
//
// If CUDA is installed at a non-standard path, override with:
//
//	CGO_CFLAGS="-I/path/to/cuda/include" CGO_LDFLAGS="-L/path/to/cuda/lib64 -lcudart -lcublas" \
//	    go test -tags 'cuda unit' ./lib/gpu/cuda/
//
// # Wiring GPU Kernels
//
// The cuda_bridge.c functions currently use CPU fallback loops marked with
// TODO comments. To wire in real CUDA dispatch:
//
//  1. Add #include <cuda_runtime.h> and #include <cublas_v2.h> to cuda_bridge.c
//  2. Compile cuda_kernels.cu with nvcc: nvcc -c cuda_kernels.cu -o cuda_kernels.o
//  3. Replace each TODO loop with the corresponding launch_* call from cuda_kernels.cu
//  4. Update cuda_init() to call cudaGetDeviceCount and return NULL if no device
//
// # Usage
//
//	backend, err := cuda.New()
//	if err != nil {
//	    log.Fatal(err)
//	}
//	defer backend.Close()
//	gpu.SetBackend(backend)
//
// For development without NVIDIA hardware, use the software emulator:
//
//	import "github.com/asymmetric-effort/datascience/lib/gpu/software"
//	backend := software.NewCUDABackend() // float64 precision, no hardware needed
package cuda
