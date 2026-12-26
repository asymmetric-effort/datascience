// cuda_bridge.h — C interface for the NVIDIA CUDA GPU backend.
// Called from Go via CGO; implemented in cuda_bridge.c with CUDA runtime API.

#ifndef CUDA_BRIDGE_H
#define CUDA_BRIDGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// --- Context lifecycle ---

// CUDAContext holds the CUDA device handle, stream, and cuBLAS handle.
typedef struct CUDAContext CUDAContext;

// cuda_init creates a CUDA context. Returns NULL if no CUDA device is available.
CUDAContext* cuda_init(void);

// cuda_destroy releases all CUDA resources.
void cuda_destroy(CUDAContext* ctx);

// cuda_is_available returns 1 if a CUDA GPU is available, 0 otherwise.
int cuda_is_available(void);

// --- Device info ---

// cuda_device_name returns the GPU name. Caller must free() the string.
char* cuda_device_name(CUDAContext* ctx);

// cuda_device_count returns the number of CUDA devices.
int cuda_device_count(void);

// cuda_memory_total returns total GPU memory in bytes.
uint64_t cuda_memory_total(CUDAContext* ctx);

// cuda_memory_used returns approximate GPU memory in use (bytes).
uint64_t cuda_memory_used(CUDAContext* ctx);

// --- Memory management ---
// All GPU buffers hold float64 (double) data.

// cuda_alloc allocates a zeroed GPU buffer for 'count' double elements.
// Returns a device pointer.
void* cuda_alloc(CUDAContext* ctx, int count);

// cuda_free releases a GPU buffer.
void cuda_free(void* buffer);

// cuda_copy_to_device copies count double values from host to GPU buffer.
void cuda_copy_to_device(CUDAContext* ctx, void* dst, const double* src, int count);

// cuda_copy_from_device copies count double values from GPU buffer to host.
void cuda_copy_from_device(CUDAContext* ctx, double* dst, const void* src, int count);

// --- Compute operations ---
// Input/output are GPU buffer handles. Caller manages allocation.

// Matrix multiply: result = a (m×k) × b (k×n). All row-major double.
void cuda_matmul(CUDAContext* ctx,
                 const void* a, const void* b, void* result,
                 int m, int k, int n);

// Element-wise: result[i] = a[i] OP b[i]
void cuda_elementwise_add(CUDAContext* ctx, const void* a, const void* b, void* result, int count);
void cuda_elementwise_sub(CUDAContext* ctx, const void* a, const void* b, void* result, int count);
void cuda_elementwise_mul(CUDAContext* ctx, const void* a, const void* b, void* result, int count);
void cuda_elementwise_div(CUDAContext* ctx, const void* a, const void* b, void* result, int count);

// Scalar: result[i] = a[i] * s, result[i] = a[i] + s
void cuda_scalar_mul(CUDAContext* ctx, const void* a, double s, void* result, int count);
void cuda_scalar_add(CUDAContext* ctx, const void* a, double s, void* result, int count);

// Transcendental: result[i] = f(a[i])
void cuda_exp(CUDAContext* ctx, const void* a, void* result, int count);
void cuda_log(CUDAContext* ctx, const void* a, void* result, int count);
void cuda_sqrt(CUDAContext* ctx, const void* a, void* result, int count);
void cuda_abs(CUDAContext* ctx, const void* a, void* result, int count);

// Reductions — write to a single-element result buffer
void cuda_sum(CUDAContext* ctx, const void* a, void* result, int count);
void cuda_max(CUDAContext* ctx, const void* a, void* result, int count);
void cuda_min(CUDAContext* ctx, const void* a, void* result, int count);

// Normalize: result[i] = a[i] / sum(a)
void cuda_normalize(CUDAContext* ctx, const void* a, void* result, int count);

// Softmax: result = softmax(a) with max-subtraction for stability
void cuda_softmax(CUDAContext* ctx, const void* a, void* result, int count);

// --- Activation / ML kernel operations ---

// ReLU: result[i] = max(0, a[i])
void cuda_relu(CUDAContext* ctx, const void* a, void* result, int count);

// Sigmoid: result[i] = 1 / (1 + exp(-a[i]))
void cuda_sigmoid(CUDAContext* ctx, const void* a, void* result, int count);

// Tanh: result[i] = tanh(a[i])
void cuda_tanh(CUDAContext* ctx, const void* a, void* result, int count);

// Clamp: result[i] = clamp(a[i], min, max)
void cuda_clamp(CUDAContext* ctx, const void* a, double min_val, double max_val, void* result, int count);

// Fused multiply-add: result[i] = a[i] * b[i] + c[i]
void cuda_fused_mul_add(CUDAContext* ctx, const void* a, const void* b, const void* c, void* result, int count);

// Sum of squares: result[0] = sum(a[i] * a[i])
void cuda_sum_squares(CUDAContext* ctx, const void* a, void* result, int count);

// LeakyReLU: result[i] = x > 0 ? x : alpha*x
void cuda_leaky_relu(CUDAContext* ctx, const void* a, double alpha, void* result, int count);

// ELU: result[i] = x > 0 ? x : alpha*(exp(x)-1)
void cuda_elu(CUDAContext* ctx, const void* a, double alpha, void* result, int count);

// GELU: result[i] = 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))
void cuda_gelu(CUDAContext* ctx, const void* a, void* result, int count);

// Swish: result[i] = x * sigmoid(x)
void cuda_swish(CUDAContext* ctx, const void* a, void* result, int count);

// Gradient kernels
void cuda_relu_grad(CUDAContext* ctx, const void* x, const void* grad, void* result, int count);
void cuda_sigmoid_grad(CUDAContext* ctx, const void* out, const void* grad, void* result, int count);
void cuda_tanh_grad(CUDAContext* ctx, const void* out, const void* grad, void* result, int count);

// Pow: result[i] = pow(a[i], exp)
void cuda_pow(CUDAContext* ctx, const void* a, double exp_val, void* result, int count);

// Sign: result[i] = sign(a[i])
void cuda_sign(CUDAContext* ctx, const void* a, void* result, int count);

// Threshold: result[i] = a[i] > threshold ? a[i] : value
void cuda_threshold(CUDAContext* ctx, const void* a, double threshold, double value, void* result, int count);

#ifdef __cplusplus
}
#endif

#endif // CUDA_BRIDGE_H
