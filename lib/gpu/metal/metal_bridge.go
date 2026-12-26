//go:build metal && darwin && cgo

package metal

/*
#cgo CFLAGS: -x objective-c -fobjc-arc
#cgo LDFLAGS: -framework Metal -framework MetalPerformanceShaders -framework Foundation
#include "metal_bridge.h"
#include <stdlib.h>
*/
import "C"
import (
	"fmt"
	"unsafe"
)

// metalCtx wraps the C MetalContext pointer.
type metalCtx struct {
	ctx *C.MetalContext
}

// initMetal creates a new Metal context. Returns error if Metal unavailable.
func initMetal() (*metalCtx, error) {
	ctx := C.metal_init()
	if ctx == nil {
		return nil, fmt.Errorf("metal: no Metal device available")
	}
	return &metalCtx{ctx: ctx}, nil
}

// close releases all Metal resources.
func (m *metalCtx) close() {
	if m.ctx != nil {
		C.metal_destroy(m.ctx)
		m.ctx = nil
	}
}

// isAvailable returns true if Metal GPU is present.
func isMetalAvailable() bool {
	return C.metal_is_available() == 1
}

// deviceName returns the GPU name.
func (m *metalCtx) deviceName() string {
	cname := C.metal_device_name(m.ctx)
	defer C.free(unsafe.Pointer(cname))
	return C.GoString(cname)
}

// deviceCount returns number of Metal devices.
func metalDeviceCount() int {
	return int(C.metal_device_count())
}

// memoryTotal returns total GPU memory in bytes.
func (m *metalCtx) memoryTotal() int64 {
	return int64(C.metal_memory_total(m.ctx))
}

// memoryUsed returns approximate GPU memory in use.
func (m *metalCtx) memoryUsed() int64 {
	return int64(C.metal_memory_used(m.ctx))
}

// --- Memory management (float32 GPU buffers) ---

// gpuAlloc allocates a zeroed GPU buffer for count float32 elements.
func (m *metalCtx) gpuAlloc(count int) unsafe.Pointer {
	return C.metal_alloc(m.ctx, C.int(count))
}

// gpuFree releases a GPU buffer.
func gpuFree(buf unsafe.Pointer) {
	C.metal_free(buf)
}

// copyToGPU copies float32 data from host to GPU buffer.
func (m *metalCtx) copyToGPU(dst unsafe.Pointer, src []float32) {
	C.metal_copy_to_device(m.ctx, dst, (*C.float)(&src[0]), C.int(len(src)))
}

// copyFromGPU copies float32 data from GPU buffer to host.
func (m *metalCtx) copyFromGPU(dst []float32, src unsafe.Pointer) {
	C.metal_copy_from_device(m.ctx, (*C.float)(&dst[0]), src, C.int(len(dst)))
}

// --- Compute wrappers ---

func (m *metalCtx) matmul(a, b, result unsafe.Pointer, rows, inner, cols int) {
	C.metal_matmul(m.ctx, a, b, result, C.int(rows), C.int(inner), C.int(cols))
}

func (m *metalCtx) elementwiseAdd(a, b, result unsafe.Pointer, count int) {
	C.metal_elementwise_add(m.ctx, a, b, result, C.int(count))
}

func (m *metalCtx) elementwiseSub(a, b, result unsafe.Pointer, count int) {
	C.metal_elementwise_sub(m.ctx, a, b, result, C.int(count))
}

func (m *metalCtx) elementwiseMul(a, b, result unsafe.Pointer, count int) {
	C.metal_elementwise_mul(m.ctx, a, b, result, C.int(count))
}

func (m *metalCtx) elementwiseDiv(a, b, result unsafe.Pointer, count int) {
	C.metal_elementwise_div(m.ctx, a, b, result, C.int(count))
}

func (m *metalCtx) scalarMul(a unsafe.Pointer, s float32, result unsafe.Pointer, count int) {
	C.metal_scalar_mul(m.ctx, a, C.float(s), result, C.int(count))
}

func (m *metalCtx) scalarAdd(a unsafe.Pointer, s float32, result unsafe.Pointer, count int) {
	C.metal_scalar_add(m.ctx, a, C.float(s), result, C.int(count))
}

func (m *metalCtx) expGPU(a, result unsafe.Pointer, count int) {
	C.metal_exp(m.ctx, a, result, C.int(count))
}

func (m *metalCtx) logGPU(a, result unsafe.Pointer, count int) {
	C.metal_log(m.ctx, a, result, C.int(count))
}

func (m *metalCtx) sqrtGPU(a, result unsafe.Pointer, count int) {
	C.metal_sqrt(m.ctx, a, result, C.int(count))
}

func (m *metalCtx) absGPU(a, result unsafe.Pointer, count int) {
	C.metal_abs(m.ctx, a, result, C.int(count))
}

func (m *metalCtx) sumGPU(a, result unsafe.Pointer, count int) {
	C.metal_sum(m.ctx, a, result, C.int(count))
}

func (m *metalCtx) maxGPU(a, result unsafe.Pointer, count int) {
	C.metal_max(m.ctx, a, result, C.int(count))
}

func (m *metalCtx) minGPU(a, result unsafe.Pointer, count int) {
	C.metal_min(m.ctx, a, result, C.int(count))
}

func (m *metalCtx) normalizeGPU(a, result unsafe.Pointer, count int) {
	C.metal_normalize(m.ctx, a, result, C.int(count))
}

func (m *metalCtx) softmaxGPU(a, result unsafe.Pointer, count int) {
	C.metal_softmax(m.ctx, a, result, C.int(count))
}

// reductionsOnGPU reports whether every reduction shader compiled, i.e. that
// reductions do not use the CPU fallback.
func (m *metalCtx) reductionsOnGPU() bool {
	return C.metal_reductions_on_gpu(m.ctx) == 1
}

// --- Activation / ML kernel wrappers ---

func (m *metalCtx) reluGPU(a, result unsafe.Pointer, count int) {
	C.metal_relu(m.ctx, a, result, C.int(count))
}

func (m *metalCtx) sigmoidGPU(a, result unsafe.Pointer, count int) {
	C.metal_sigmoid(m.ctx, a, result, C.int(count))
}

func (m *metalCtx) tanhGPU(a, result unsafe.Pointer, count int) {
	C.metal_tanh(m.ctx, a, result, C.int(count))
}

func (m *metalCtx) clampGPU(a unsafe.Pointer, minVal, maxVal float32, result unsafe.Pointer, count int) {
	C.metal_clamp(m.ctx, a, C.float(minVal), C.float(maxVal), result, C.int(count))
}

func (m *metalCtx) fusedMulAddGPU(a, b, c, result unsafe.Pointer, count int) {
	C.metal_fused_mul_add(m.ctx, a, b, c, result, C.int(count))
}

func (m *metalCtx) sumSquaresGPU(a, result unsafe.Pointer, count int) {
	C.metal_sum_squares(m.ctx, a, result, C.int(count))
}

func (m *metalCtx) leakyReluGPU(a unsafe.Pointer, alpha float32, result unsafe.Pointer, count int) {
	C.metal_leaky_relu(m.ctx, a, C.float(alpha), result, C.int(count))
}

func (m *metalCtx) eluGPU(a unsafe.Pointer, alpha float32, result unsafe.Pointer, count int) {
	C.metal_elu(m.ctx, a, C.float(alpha), result, C.int(count))
}

func (m *metalCtx) geluGPU(a, result unsafe.Pointer, count int) {
	C.metal_gelu(m.ctx, a, result, C.int(count))
}

func (m *metalCtx) swishGPU(a, result unsafe.Pointer, count int) {
	C.metal_swish(m.ctx, a, result, C.int(count))
}

func (m *metalCtx) reluGradGPU(x, grad, result unsafe.Pointer, count int) {
	C.metal_relu_grad(m.ctx, x, grad, result, C.int(count))
}

func (m *metalCtx) sigmoidGradGPU(out, grad, result unsafe.Pointer, count int) {
	C.metal_sigmoid_grad(m.ctx, out, grad, result, C.int(count))
}

func (m *metalCtx) tanhGradGPU(out, grad, result unsafe.Pointer, count int) {
	C.metal_tanh_grad(m.ctx, out, grad, result, C.int(count))
}

func (m *metalCtx) powGPU(a unsafe.Pointer, exp float32, result unsafe.Pointer, count int) {
	C.metal_pow(m.ctx, a, C.float(exp), result, C.int(count))
}

func (m *metalCtx) signGPU(a, result unsafe.Pointer, count int) {
	C.metal_sign(m.ctx, a, result, C.int(count))
}

func (m *metalCtx) thresholdGPU(a unsafe.Pointer, threshold, value float32, result unsafe.Pointer, count int) {
	C.metal_threshold(m.ctx, a, C.float(threshold), C.float(value), result, C.int(count))
}

// --- float64 ↔ float32 conversion helpers ---

func float64ToFloat32(src []float64) []float32 {
	dst := make([]float32, len(src))
	for i, v := range src {
		dst[i] = float32(v)
	}
	return dst
}

func float32ToFloat64(src []float32) []float64 {
	dst := make([]float64, len(src))
	for i, v := range src {
		dst[i] = float64(v)
	}
	return dst
}
