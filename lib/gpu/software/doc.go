// Package software provides pure-Go GPU backend emulators for Metal, CUDA,
// and ROCm. These software backends implement the full gpu.Backend and
// gpu.KernelBackend interfaces without requiring GPU hardware, enabling:
//
//   - Development and testing of GPU kernel code on any platform
//   - CI/CD pipelines without GPU hardware
//   - Precision-accurate simulation (float32 for Metal, float64 for CUDA/ROCm)
//   - Cross-backend correctness validation against the CPU reference
//
// Usage:
//
//	metal := software.NewMetalBackend()   // float32 precision, simulates Apple Metal
//	cuda := software.NewCUDABackend()     // float64 precision, simulates NVIDIA CUDA
//	rocm := software.NewROCmBackend()     // float64 precision, simulates AMD ROCm
//
// When real GPU hardware is available and the appropriate build tags are set
// (e.g. -tags metal), the real backends in lib/gpu/metal/, lib/gpu/cuda/, and
// lib/gpu/rocm/ are compiled instead. The software backends serve as
// development stand-ins with identical interfaces.
package software
