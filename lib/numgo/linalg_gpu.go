package numgo

import (
	"math"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// MatmulOn uses the GPU only for products that meet both limits. They were
// measured with Metal on an Apple M4 Max against the optimized CPU kernel that
// Matmul uses when every dimension is at least 64.
const (
	// minGPUWork is the fewest multiplications worth sending: 192x192x192,
	// where the GPU was about 3 times faster.
	minGPUWork = 192 * 192 * 192
	// minGPUWorkPerValue is the fewest multiplications per value copied to or
	// from the GPU. Below it, as for a matrix times a vector, copying dominates.
	minGPUWorkPerValue = 16
)

// MatmulOn computes the matrix product of two 2D arrays like Matmul, but may
// run large products on the given backend's GPU.
//
// GPU results can be less precise. Metal computes in float32, which keeps about
// 7 significant digits instead of 16. Use Matmul where that matters; it never
// uses a GPU.
//
// The product is computed by Matmul, in float64, if b is nil or is not an
// available GPU, if the product is too small to be faster on one, or if the
// GPU result is not finite, which happens when values exceed the float32 range.
func MatmulOn(b gpu.Backend, x, y *NDArray) (*NDArray, error) {
	device, ok := b.(gpu.GPUBackend)
	if !ok || x.Ndim() != 2 || y.Ndim() != 2 || x.shape[1] != y.shape[0] {
		return Matmul(x, y) // also reports shape errors
	}
	m, k, n := x.shape[0], x.shape[1], y.shape[1]
	if !worthGPU(m, k, n) || !device.IsAvailable() {
		return Matmul(x, y)
	}
	data := device.MatMul(x.data, y.data, m, k, n)
	for _, v := range data {
		if math.IsInf(v, 0) || math.IsNaN(v) {
			return Matmul(x, y)
		}
	}
	return NewNDArray([]int{m, n}, data), nil
}

// worthGPU reports whether an (m x k) by (k x n) product should run on a GPU.
func worthGPU(m, k, n int) bool {
	// Floating point, so that huge shapes cannot overflow.
	fm, fk, fn := float64(m), float64(k), float64(n)
	work := fm * fk * fn
	moved := fm*fk + fk*fn + fm*fn
	return work >= minGPUWork && work >= minGPUWorkPerValue*moved
}
