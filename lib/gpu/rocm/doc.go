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
// Usage:
//
//	backend, err := rocm.New()
//	if err != nil {
//	    log.Fatal(err)
//	}
//	defer backend.Close()
//	gpu.SetBackend(backend)
package rocm
