//go:build metal && darwin && cgo

package metal

// Every call to a MetalBackend method converts its arguments to float32,
// copies them to the GPU, submits a command buffer and waits. That costs about
// 0.15 ms plus time proportional to the input, so most calls are faster on the
// CPU. The limits below are the smallest inputs for which the whole call was
// measurably faster on the GPU; smaller inputs run on the CPU in float64.
//
// Measured on an Apple M4 Max against gpu.CPUBackend.
const (
	minPow     = 30_000
	minTanh    = 100_000
	minGELU    = 100_000
	minLog     = 300_000
	minSigmoid = 300_000
	minSoftmax = 300_000
	minExp     = 1_000_000
	minSwish   = 1_000_000
	minELU     = 1_000_000
	minClamp   = 1_000_000

	// minMatMul is in multiplications (rows*k*n), i.e. 128x128x128.
	minMatMul = 1 << 21

	// never marks operations too cheap to repay the copies at any size:
	// arithmetic, comparisons and reductions.
	never = -1
)

// useGPU reports whether a call of the given size should run on the GPU.
func (m *MetalBackend) useGPU(size, limit int) bool {
	return m.alwaysGPU || (limit != never && size >= limit)
}
