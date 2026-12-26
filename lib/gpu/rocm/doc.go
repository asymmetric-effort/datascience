//go:build rocm && cgo

// Package rocm provides an AMD ROCm/HIP GPU backend implementing gpu.Backend.
//
// This package requires an AMD GPU with ROCm/HIP toolkit installed (typically
// at /opt/rocm). It is only compiled when building with:
//
//	go build -tags rocm
//
// The backend uses rocBLAS (via the HIP runtime) for matrix multiplication and
// custom HIP compute kernels for element-wise, reduction, and activation
// operations. All internal computation uses float64 (double) natively on the
// GPU, giving full double precision without the float32 conversion overhead
// that Metal requires.
//
// HIP (Heterogeneous-Compute Interface for Portability) mirrors the CUDA API
// closely, making this backend architecturally similar to the CUDA backend but
// targeting AMD hardware. Key HIP functions used:
//
//   - hipGetDeviceCount, hipSetDevice, hipGetDeviceProperties — device management
//   - hipMalloc, hipFree, hipMemcpy — memory management
//   - hipLaunchKernelGGL — kernel dispatch (HIP equivalent of CUDA<<<>>>)
//   - hipStreamCreate, hipStreamSynchronize — asynchronous execution
//   - rocblas_dgemm — double-precision matrix multiplication via rocBLAS
//
// Prerequisites:
//
//   - AMD GPU (RDNA or CDNA architecture)
//   - ROCm toolkit >= 5.0 installed at /opt/rocm
//   - hipcc compiler for .hip kernel compilation
//   - CGO enabled (CGO_ENABLED=1)
//
// Build:
//
//	CGO_ENABLED=1 go build -tags rocm ./lib/gpu/rocm/
//
// Test:
//
//	CGO_ENABLED=1 go test -tags 'rocm unit' -v ./lib/gpu/rocm/
//
// If ROCm is installed at a non-standard path, override with:
//
//	CGO_CFLAGS="-I/path/to/rocm/include" CGO_LDFLAGS="-L/path/to/rocm/lib -lamdhip64 -lrocblas" \
//	    go test -tags 'rocm unit' ./lib/gpu/rocm/
//
// Usage:
//
//	backend, err := rocm.New()
//	if err != nil {
//	    log.Fatal(err)
//	}
//	defer backend.Close()
//	gpu.SetBackend(backend)
//
// For development without AMD hardware, use the software emulator:
//
//	import "github.com/asymmetric-effort/datascience/lib/gpu/software"
//	backend := software.NewROCmBackend() // float64 precision, no hardware needed
package rocm
