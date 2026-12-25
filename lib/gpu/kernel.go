package gpu

// KernelBackend extends Backend with GPU kernel operations commonly needed
// for machine learning workloads. These operations go beyond the base Backend
// interface and represent compute kernels that benefit from GPU acceleration.
//
// Backends that implement KernelBackend expose activation functions, fused
// operations, and other GPU-optimized primitives. The AsKernelBackend helper
// checks whether a Backend supports these operations.
type KernelBackend interface {
	Backend

	// --- Activation functions ---

	// ReLU returns max(0, x) for each element (Rectified Linear Unit).
	ReLU(a []float64) []float64

	// Sigmoid returns 1/(1+exp(-x)) for each element.
	Sigmoid(a []float64) []float64

	// Tanh returns the hyperbolic tangent of each element.
	Tanh(a []float64) []float64

	// Clamp clamps each element to the range [min, max].
	Clamp(a []float64, min, max float64) []float64

	// --- Fused operations ---

	// FusedMulAdd computes a * b + c element-wise in a single pass.
	// On GPU hardware this avoids intermediate buffer allocation.
	FusedMulAdd(a, b, c []float64) []float64

	// --- Reduction variants ---

	// SumSquares returns the sum of x*x for each element (L2 norm squared).
	SumSquares(a []float64) float64

	// Mean returns the arithmetic mean of all elements.
	Mean(a []float64) float64

	// Variance returns the population variance of all elements.
	Variance(a []float64) float64
}

// AsKernelBackend returns the KernelBackend interface if the backend supports
// kernel operations, and a boolean indicating whether the assertion succeeded.
func AsKernelBackend(b Backend) (KernelBackend, bool) {
	kb, ok := b.(KernelBackend)
	return kb, ok
}
