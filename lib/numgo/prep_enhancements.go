package numgo

import (
	"math"
)

// IsNaN returns a boolean NDArray where 1.0 indicates NaN and 0.0 indicates
// non-NaN in the corresponding position. Works on any-dimensional arrays.
// The output has the same shape as the input.
func IsNaN(a *NDArray) *NDArray {
	data := a.Data()
	out := make([]float64, len(data))
	for i, v := range data {
		if math.IsNaN(v) {
			out[i] = 1.0
		}
	}
	shape := make([]int, len(a.Shape()))
	copy(shape, a.Shape())
	return NewNDArray(shape, out)
}

// ClipByValue clips the values of an NDArray to the range [min, max].
// Values below min are set to min, values above max are set to max.
// min and max can be scalars (1-element NDArray) or per-element arrays
// with the same shape as a.
func ClipByValue(a, min, max *NDArray) *NDArray {
	data := a.Data()
	minData := min.Data()
	maxData := max.Data()
	out := make([]float64, len(data))

	minScalar := len(minData) == 1
	maxScalar := len(maxData) == 1

	for i, v := range data {
		lo := minData[0]
		if !minScalar {
			lo = minData[i]
		}
		hi := maxData[0]
		if !maxScalar {
			hi = maxData[i]
		}

		if v < lo {
			out[i] = lo
		} else if v > hi {
			out[i] = hi
		} else {
			out[i] = v
		}
	}

	shape := make([]int, len(a.Shape()))
	copy(shape, a.Shape())
	return NewNDArray(shape, out)
}

// Digitize returns bin indices for each element in a, based on sorted bin edges.
// For each element x in a, the returned index i satisfies:
//   - If right is false (default): bins[i-1] <= x < bins[i]
//   - If right is true: bins[i-1] < x <= bins[i]
//
// Elements below the first edge get index 0.
// Elements above the last edge get index len(bins).
// bins must be a 1D sorted NDArray of bin edges.
func Digitize(a, bins *NDArray, right bool) *NDArray {
	data := a.Data()
	binEdges := bins.Data()
	out := make([]float64, len(data))

	for i, v := range data {
		out[i] = float64(findBinIndex(v, binEdges, right))
	}

	shape := make([]int, len(a.Shape()))
	copy(shape, a.Shape())
	return NewNDArray(shape, out)
}

// findBinIndex returns the bin index for a single value using binary search.
func findBinIndex(value float64, edges []float64, right bool) int {
	n := len(edges)
	if n == 0 {
		return 0
	}

	// Binary search
	lo, hi := 0, n
	for lo < hi {
		mid := (lo + hi) / 2
		if right {
			if value > edges[mid] {
				lo = mid + 1
			} else {
				hi = mid
			}
		} else {
			if value >= edges[mid] {
				lo = mid + 1
			} else {
				hi = mid
			}
		}
	}
	return lo
}
