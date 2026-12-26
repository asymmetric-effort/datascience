//go:build cuda && cgo

package cuda

/*
#cgo CFLAGS: -I/usr/local/cuda/include
#cgo LDFLAGS: -L/usr/local/cuda/lib64 -lcuda -lcudart -lcublas -lm
#include "cuda_bridge.h"
#include <stdlib.h>
*/
import "C"
import (
	"fmt"
	"unsafe"
)

// cudaCtx wraps the C CUDAContext pointer.
type cudaCtx struct {
	ctx *C.CUDAContext
}

// initCUDA creates a new CUDA context. Returns error if CUDA is unavailable.
func initCUDA() (*cudaCtx, error) {
	ctx := C.cuda_init()
	if ctx == nil {
		return nil, fmt.Errorf("cuda: no CUDA device available")
	}
	return &cudaCtx{ctx: ctx}, nil
}

// close releases all CUDA resources.
func (c *cudaCtx) close() {
	if c.ctx != nil {
		C.cuda_destroy(c.ctx)
		c.ctx = nil
	}
}

// isCUDAAvailable returns true if a CUDA GPU is present.
func isCUDAAvailable() bool {
	return C.cuda_is_available() == 1
}

// deviceName returns the GPU name.
func (c *cudaCtx) deviceName() string {
	cname := C.cuda_device_name(c.ctx)
	defer C.free(unsafe.Pointer(cname))
	return C.GoString(cname)
}

// cudaDeviceCount returns number of CUDA devices.
func cudaDeviceCount() int {
	return int(C.cuda_device_count())
}

// memoryTotal returns total GPU memory in bytes.
func (c *cudaCtx) memoryTotal() int64 {
	return int64(C.cuda_memory_total(c.ctx))
}

// memoryUsed returns approximate GPU memory in use.
func (c *cudaCtx) memoryUsed() int64 {
	return int64(C.cuda_memory_used(c.ctx))
}

// --- Memory management (float64 GPU buffers) ---

// gpuAlloc allocates a zeroed GPU buffer for count float64 elements.
func (c *cudaCtx) gpuAlloc(count int) unsafe.Pointer {
	return C.cuda_alloc(c.ctx, C.int(count))
}

// gpuFree releases a GPU buffer.
func gpuFree(buf unsafe.Pointer) {
	C.cuda_free(buf)
}

// copyToGPU copies float64 data from host to GPU buffer.
func (c *cudaCtx) copyToGPU(dst unsafe.Pointer, src []float64) {
	C.cuda_copy_to_device(c.ctx, dst, (*C.double)(&src[0]), C.int(len(src)))
}

// copyFromGPU copies float64 data from GPU buffer to host.
func (c *cudaCtx) copyFromGPU(dst []float64, src unsafe.Pointer) {
	C.cuda_copy_from_device(c.ctx, (*C.double)(&dst[0]), src, C.int(len(dst)))
}

// --- Compute wrappers ---

func (c *cudaCtx) matmul(a, b, result unsafe.Pointer, rows, inner, cols int) {
	C.cuda_matmul(c.ctx, a, b, result, C.int(rows), C.int(inner), C.int(cols))
}

func (c *cudaCtx) elementwiseAdd(a, b, result unsafe.Pointer, count int) {
	C.cuda_elementwise_add(c.ctx, a, b, result, C.int(count))
}

func (c *cudaCtx) elementwiseSub(a, b, result unsafe.Pointer, count int) {
	C.cuda_elementwise_sub(c.ctx, a, b, result, C.int(count))
}

func (c *cudaCtx) elementwiseMul(a, b, result unsafe.Pointer, count int) {
	C.cuda_elementwise_mul(c.ctx, a, b, result, C.int(count))
}

func (c *cudaCtx) elementwiseDiv(a, b, result unsafe.Pointer, count int) {
	C.cuda_elementwise_div(c.ctx, a, b, result, C.int(count))
}

func (c *cudaCtx) scalarMul(a unsafe.Pointer, s float64, result unsafe.Pointer, count int) {
	C.cuda_scalar_mul(c.ctx, a, C.double(s), result, C.int(count))
}

func (c *cudaCtx) scalarAdd(a unsafe.Pointer, s float64, result unsafe.Pointer, count int) {
	C.cuda_scalar_add(c.ctx, a, C.double(s), result, C.int(count))
}

func (c *cudaCtx) expGPU(a, result unsafe.Pointer, count int) {
	C.cuda_exp(c.ctx, a, result, C.int(count))
}

func (c *cudaCtx) logGPU(a, result unsafe.Pointer, count int) {
	C.cuda_log(c.ctx, a, result, C.int(count))
}

func (c *cudaCtx) sqrtGPU(a, result unsafe.Pointer, count int) {
	C.cuda_sqrt(c.ctx, a, result, C.int(count))
}

func (c *cudaCtx) absGPU(a, result unsafe.Pointer, count int) {
	C.cuda_abs(c.ctx, a, result, C.int(count))
}

func (c *cudaCtx) sumGPU(a, result unsafe.Pointer, count int) {
	C.cuda_sum(c.ctx, a, result, C.int(count))
}

func (c *cudaCtx) maxGPU(a, result unsafe.Pointer, count int) {
	C.cuda_max(c.ctx, a, result, C.int(count))
}

func (c *cudaCtx) minGPU(a, result unsafe.Pointer, count int) {
	C.cuda_min(c.ctx, a, result, C.int(count))
}

func (c *cudaCtx) normalizeGPU(a, result unsafe.Pointer, count int) {
	C.cuda_normalize(c.ctx, a, result, C.int(count))
}

func (c *cudaCtx) softmaxGPU(a, result unsafe.Pointer, count int) {
	C.cuda_softmax(c.ctx, a, result, C.int(count))
}

// --- Activation / ML kernel wrappers ---

func (c *cudaCtx) reluGPU(a, result unsafe.Pointer, count int) {
	C.cuda_relu(c.ctx, a, result, C.int(count))
}

func (c *cudaCtx) sigmoidGPU(a, result unsafe.Pointer, count int) {
	C.cuda_sigmoid(c.ctx, a, result, C.int(count))
}

func (c *cudaCtx) tanhGPU(a, result unsafe.Pointer, count int) {
	C.cuda_tanh(c.ctx, a, result, C.int(count))
}

func (c *cudaCtx) clampGPU(a unsafe.Pointer, minVal, maxVal float64, result unsafe.Pointer, count int) {
	C.cuda_clamp(c.ctx, a, C.double(minVal), C.double(maxVal), result, C.int(count))
}

func (c *cudaCtx) fusedMulAddGPU(a, b, cc, result unsafe.Pointer, count int) {
	C.cuda_fused_mul_add(c.ctx, a, b, cc, result, C.int(count))
}

func (c *cudaCtx) sumSquaresGPU(a, result unsafe.Pointer, count int) {
	C.cuda_sum_squares(c.ctx, a, result, C.int(count))
}

func (c *cudaCtx) leakyReluGPU(a unsafe.Pointer, alpha float64, result unsafe.Pointer, count int) {
	C.cuda_leaky_relu(c.ctx, a, C.double(alpha), result, C.int(count))
}

func (c *cudaCtx) eluGPU(a unsafe.Pointer, alpha float64, result unsafe.Pointer, count int) {
	C.cuda_elu(c.ctx, a, C.double(alpha), result, C.int(count))
}

func (c *cudaCtx) geluGPU(a, result unsafe.Pointer, count int) {
	C.cuda_gelu(c.ctx, a, result, C.int(count))
}

func (c *cudaCtx) swishGPU(a, result unsafe.Pointer, count int) {
	C.cuda_swish(c.ctx, a, result, C.int(count))
}

func (c *cudaCtx) reluGradGPU(x, grad, result unsafe.Pointer, count int) {
	C.cuda_relu_grad(c.ctx, x, grad, result, C.int(count))
}

func (c *cudaCtx) sigmoidGradGPU(out, grad, result unsafe.Pointer, count int) {
	C.cuda_sigmoid_grad(c.ctx, out, grad, result, C.int(count))
}

func (c *cudaCtx) tanhGradGPU(out, grad, result unsafe.Pointer, count int) {
	C.cuda_tanh_grad(c.ctx, out, grad, result, C.int(count))
}

func (c *cudaCtx) powGPU(a unsafe.Pointer, exp float64, result unsafe.Pointer, count int) {
	C.cuda_pow(c.ctx, a, C.double(exp), result, C.int(count))
}

func (c *cudaCtx) signGPU(a, result unsafe.Pointer, count int) {
	C.cuda_sign(c.ctx, a, result, C.int(count))
}

func (c *cudaCtx) thresholdGPU(a unsafe.Pointer, threshold, value float64, result unsafe.Pointer, count int) {
	C.cuda_threshold(c.ctx, a, C.double(threshold), C.double(value), result, C.int(count))
}
