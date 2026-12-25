// Package gpu provides a compute backend abstraction for accelerated
// factor and tensor operations. The default implementation uses pure Go on CPU.
// GPU backends include Apple Metal (via CGO), with CUDA and ROCm stubs.
// Additional backends can be plugged in via the Backend and KernelBackend interfaces.
package gpu
