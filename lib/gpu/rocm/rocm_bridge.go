//go:build rocm && cgo

package rocm

/*
#cgo CFLAGS: -I/opt/rocm/include
#cgo LDFLAGS: -L/opt/rocm/lib -lamdhip64 -lrocblas -lm
#include "rocm_bridge.h"
#include <stdlib.h>
*/
import "C"
import (
	"fmt"
	"unsafe"
)

// rocmCtx wraps the C ROCmContext pointer.
type rocmCtx struct {
	ctx *C.ROCmContext
}

// initROCm creates a new ROCm context. Returns error if ROCm/HIP unavailable.
func initROCm() (*rocmCtx, error) {
	ctx := C.rocm_init()
	if ctx == nil {
		return nil, fmt.Errorf("rocm: no ROCm/HIP device available")
	}
	return &rocmCtx{ctx: ctx}, nil
}

// close releases all ROCm resources.
func (r *rocmCtx) close() {
	if r.ctx != nil {
		C.rocm_destroy(r.ctx)
		r.ctx = nil
	}
}

// isROCmAvailable returns true if an AMD ROCm GPU is present.
func isROCmAvailable() bool {
	return C.rocm_is_available() == 1
}

// deviceName returns the GPU name.
func (r *rocmCtx) deviceName() string {
	cname := C.rocm_device_name(r.ctx)
	defer C.free(unsafe.Pointer(cname))
	return C.GoString(cname)
}

// rocmDeviceCount returns number of ROCm devices.
func rocmDeviceCount() int {
	return int(C.rocm_device_count())
}

// memoryTotal returns total GPU memory in bytes.
func (r *rocmCtx) memoryTotal() int64 {
	return int64(C.rocm_memory_total(r.ctx))
}

// memoryUsed returns approximate GPU memory in use.
func (r *rocmCtx) memoryUsed() int64 {
	return int64(C.rocm_memory_used(r.ctx))
}

// --- Memory management (float64 GPU buffers) ---

// gpuAlloc allocates a zeroed GPU buffer for count double elements.
func (r *rocmCtx) gpuAlloc(count int) unsafe.Pointer {
	return C.rocm_alloc(r.ctx, C.int(count))
}

// gpuFree releases a GPU buffer.
func gpuFree(buf unsafe.Pointer) {
	C.rocm_free(buf)
}

// copyToGPU copies float64 data from host to GPU buffer.
func (r *rocmCtx) copyToGPU(dst unsafe.Pointer, src []float64) {
	C.rocm_copy_to_device(r.ctx, dst, (*C.double)(&src[0]), C.int(len(src)))
}

// copyFromGPU copies float64 data from GPU buffer to host.
func (r *rocmCtx) copyFromGPU(dst []float64, src unsafe.Pointer) {
	C.rocm_copy_from_device(r.ctx, (*C.double)(&dst[0]), src, C.int(len(dst)))
}

// --- Compute wrappers ---

func (r *rocmCtx) matmul(a, b, result unsafe.Pointer, rows, inner, cols int) {
	C.rocm_matmul(r.ctx, a, b, result, C.int(rows), C.int(inner), C.int(cols))
}

func (r *rocmCtx) elementwiseAdd(a, b, result unsafe.Pointer, count int) {
	C.rocm_elementwise_add(r.ctx, a, b, result, C.int(count))
}

func (r *rocmCtx) elementwiseSub(a, b, result unsafe.Pointer, count int) {
	C.rocm_elementwise_sub(r.ctx, a, b, result, C.int(count))
}

func (r *rocmCtx) elementwiseMul(a, b, result unsafe.Pointer, count int) {
	C.rocm_elementwise_mul(r.ctx, a, b, result, C.int(count))
}

func (r *rocmCtx) elementwiseDiv(a, b, result unsafe.Pointer, count int) {
	C.rocm_elementwise_div(r.ctx, a, b, result, C.int(count))
}

func (r *rocmCtx) scalarMul(a unsafe.Pointer, s float64, result unsafe.Pointer, count int) {
	C.rocm_scalar_mul(r.ctx, a, C.double(s), result, C.int(count))
}

func (r *rocmCtx) scalarAdd(a unsafe.Pointer, s float64, result unsafe.Pointer, count int) {
	C.rocm_scalar_add(r.ctx, a, C.double(s), result, C.int(count))
}

func (r *rocmCtx) expGPU(a, result unsafe.Pointer, count int) {
	C.rocm_exp(r.ctx, a, result, C.int(count))
}

func (r *rocmCtx) logGPU(a, result unsafe.Pointer, count int) {
	C.rocm_log(r.ctx, a, result, C.int(count))
}

func (r *rocmCtx) sqrtGPU(a, result unsafe.Pointer, count int) {
	C.rocm_sqrt(r.ctx, a, result, C.int(count))
}

func (r *rocmCtx) absGPU(a, result unsafe.Pointer, count int) {
	C.rocm_abs(r.ctx, a, result, C.int(count))
}

func (r *rocmCtx) sumGPU(a, result unsafe.Pointer, count int) {
	C.rocm_sum(r.ctx, a, result, C.int(count))
}

func (r *rocmCtx) maxGPU(a, result unsafe.Pointer, count int) {
	C.rocm_max(r.ctx, a, result, C.int(count))
}

func (r *rocmCtx) minGPU(a, result unsafe.Pointer, count int) {
	C.rocm_min(r.ctx, a, result, C.int(count))
}

func (r *rocmCtx) normalizeGPU(a, result unsafe.Pointer, count int) {
	C.rocm_normalize(r.ctx, a, result, C.int(count))
}

func (r *rocmCtx) softmaxGPU(a, result unsafe.Pointer, count int) {
	C.rocm_softmax(r.ctx, a, result, C.int(count))
}

// --- Activation / ML kernel wrappers ---

func (r *rocmCtx) reluGPU(a, result unsafe.Pointer, count int) {
	C.rocm_relu(r.ctx, a, result, C.int(count))
}

func (r *rocmCtx) sigmoidGPU(a, result unsafe.Pointer, count int) {
	C.rocm_sigmoid(r.ctx, a, result, C.int(count))
}

func (r *rocmCtx) tanhGPU(a, result unsafe.Pointer, count int) {
	C.rocm_tanh(r.ctx, a, result, C.int(count))
}

func (r *rocmCtx) clampGPU(a unsafe.Pointer, minVal, maxVal float64, result unsafe.Pointer, count int) {
	C.rocm_clamp(r.ctx, a, C.double(minVal), C.double(maxVal), result, C.int(count))
}

func (r *rocmCtx) fusedMulAddGPU(a, b, c, result unsafe.Pointer, count int) {
	C.rocm_fused_mul_add(r.ctx, a, b, c, result, C.int(count))
}

func (r *rocmCtx) sumSquaresGPU(a, result unsafe.Pointer, count int) {
	C.rocm_sum_squares(r.ctx, a, result, C.int(count))
}

func (r *rocmCtx) leakyReluGPU(a unsafe.Pointer, alpha float64, result unsafe.Pointer, count int) {
	C.rocm_leaky_relu(r.ctx, a, C.double(alpha), result, C.int(count))
}

func (r *rocmCtx) eluGPU(a unsafe.Pointer, alpha float64, result unsafe.Pointer, count int) {
	C.rocm_elu(r.ctx, a, C.double(alpha), result, C.int(count))
}

func (r *rocmCtx) geluGPU(a, result unsafe.Pointer, count int) {
	C.rocm_gelu(r.ctx, a, result, C.int(count))
}

func (r *rocmCtx) swishGPU(a, result unsafe.Pointer, count int) {
	C.rocm_swish(r.ctx, a, result, C.int(count))
}

func (r *rocmCtx) reluGradGPU(x, grad, result unsafe.Pointer, count int) {
	C.rocm_relu_grad(r.ctx, x, grad, result, C.int(count))
}

func (r *rocmCtx) sigmoidGradGPU(out, grad, result unsafe.Pointer, count int) {
	C.rocm_sigmoid_grad(r.ctx, out, grad, result, C.int(count))
}

func (r *rocmCtx) tanhGradGPU(out, grad, result unsafe.Pointer, count int) {
	C.rocm_tanh_grad(r.ctx, out, grad, result, C.int(count))
}

func (r *rocmCtx) powGPU(a unsafe.Pointer, exp float64, result unsafe.Pointer, count int) {
	C.rocm_pow(r.ctx, a, C.double(exp), result, C.int(count))
}

func (r *rocmCtx) signGPU(a, result unsafe.Pointer, count int) {
	C.rocm_sign(r.ctx, a, result, C.int(count))
}

func (r *rocmCtx) thresholdGPU(a unsafe.Pointer, threshold, value float64, result unsafe.Pointer, count int) {
	C.rocm_threshold(r.ctx, a, C.double(threshold), C.double(value), result, C.int(count))
}
