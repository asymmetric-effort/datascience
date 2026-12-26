package gpu

// KernelBackend extends Backend with GPU kernel operations commonly needed
// for machine learning workloads. These operations go beyond the base Backend
// interface and represent compute kernels that benefit from GPU acceleration.
//
// Backends that implement KernelBackend expose activation functions, fused
// operations, gradient helpers, and other GPU-optimized primitives. The
// AsKernelBackend helper checks whether a Backend supports these operations.
type KernelBackend interface {
	Backend

	// --- Activation functions ---

	// ReLU returns max(0, x) for each element (Rectified Linear Unit).
	ReLU(a []float64) []float64

	// LeakyReLU returns x if x > 0, else alpha*x for each element.
	LeakyReLU(a []float64, alpha float64) []float64

	// ELU returns x if x > 0, else alpha*(exp(x)-1) for each element
	// (Exponential Linear Unit).
	ELU(a []float64, alpha float64) []float64

	// GELU returns x * Phi(x) where Phi is the standard normal CDF
	// (Gaussian Error Linear Unit). Uses the tanh approximation.
	GELU(a []float64) []float64

	// Swish returns x * sigmoid(x) for each element (also called SiLU).
	Swish(a []float64) []float64

	// Sigmoid returns 1/(1+exp(-x)) for each element.
	Sigmoid(a []float64) []float64

	// Tanh returns the hyperbolic tangent of each element.
	Tanh(a []float64) []float64

	// Clamp clamps each element to the range [min, max].
	Clamp(a []float64, min, max float64) []float64

	// --- Gradient / backward kernels ---

	// ReLUGrad computes the gradient of ReLU: grad[i] if x[i] > 0, else 0.
	// x is the original input (pre-activation), grad is the upstream gradient.
	ReLUGrad(x, grad []float64) []float64

	// SigmoidGrad computes grad * out * (1 - out) where out is the sigmoid output.
	SigmoidGrad(out, grad []float64) []float64

	// TanhGrad computes grad * (1 - out*out) where out is the tanh output.
	TanhGrad(out, grad []float64) []float64

	// --- Fused operations ---

	// FusedMulAdd computes a * b + c element-wise in a single pass.
	// On GPU hardware this avoids intermediate buffer allocation.
	FusedMulAdd(a, b, c []float64) []float64

	// --- Element-wise math ---

	// Pow returns a[i]^exp for each element.
	Pow(a []float64, exp float64) []float64

	// Sign returns -1, 0, or 1 for each element depending on its sign.
	Sign(a []float64) []float64

	// --- Matrix operations ---

	// Transpose transposes a row-major matrix of shape (rows x cols)
	// to shape (cols x rows).
	Transpose(a []float64, rows, cols int) []float64

	// --- Reduction variants ---

	// SumSquares returns the sum of x*x for each element (L2 norm squared).
	SumSquares(a []float64) float64

	// Mean returns the arithmetic mean of all elements.
	Mean(a []float64) float64

	// Variance returns the population variance of all elements.
	Variance(a []float64) float64

	// L2Norm returns the Euclidean norm: sqrt(sum(x*x)).
	L2Norm(a []float64) float64

	// --- Memory initialization ---

	// Fill returns a slice of the given size with every element set to value.
	Fill(size int, value float64) []float64

	// Arange returns [start, start+step, start+2*step, ...] up to but not
	// including stop.
	Arange(start, stop, step float64) []float64

	// --- Conditional / selection ---

	// Threshold returns x if x > threshold, else value.
	Threshold(a []float64, threshold, value float64) []float64
}

// AsKernelBackend returns the KernelBackend interface if the backend supports
// kernel operations, and a boolean indicating whether the assertion succeeded.
func AsKernelBackend(b Backend) (KernelBackend, bool) {
	kb, ok := b.(KernelBackend)
	return kb, ok
}
