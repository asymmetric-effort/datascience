// rocm_bridge.h — C interface for the AMD ROCm/HIP GPU backend.
// Called from Go via CGO; implemented in rocm_bridge.c (CPU fallback)
// and rocm_kernels.hip (GPU kernels).

#ifndef ROCM_BRIDGE_H
#define ROCM_BRIDGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// --- Context lifecycle ---

// ROCmContext holds the HIP device handle, stream, and rocBLAS handle.
typedef struct ROCmContext ROCmContext;

// rocm_init creates a ROCm context. Returns NULL if ROCm/HIP is unavailable.
ROCmContext* rocm_init(void);

// rocm_destroy releases all ROCm resources.
void rocm_destroy(ROCmContext* ctx);

// rocm_is_available returns 1 if an AMD ROCm GPU is available, 0 otherwise.
int rocm_is_available(void);

// --- Device info ---

// rocm_device_name returns the GPU name. Caller must free() the string.
char* rocm_device_name(ROCmContext* ctx);

// rocm_device_count returns the number of ROCm-capable devices.
int rocm_device_count(void);

// rocm_memory_total returns total GPU memory in bytes.
uint64_t rocm_memory_total(ROCmContext* ctx);

// rocm_memory_used returns approximate GPU memory in use (bytes).
uint64_t rocm_memory_used(ROCmContext* ctx);

// --- Memory management ---
// All GPU buffers hold float64 (double) data natively.

// rocm_alloc allocates a zeroed GPU buffer for 'count' double elements.
// Returns a device pointer (hipMalloc).
void* rocm_alloc(ROCmContext* ctx, int count);

// rocm_free releases a GPU buffer.
void rocm_free(void* buffer);

// rocm_copy_to_device copies count double values from host to GPU buffer.
void rocm_copy_to_device(ROCmContext* ctx, void* dst, const double* src, int count);

// rocm_copy_from_device copies count double values from GPU buffer to host.
void rocm_copy_from_device(ROCmContext* ctx, double* dst, const void* src, int count);

// --- Compute operations ---
// Input/output are GPU buffer handles (device pointers). Caller manages allocation.

// Matrix multiply: result = a (m x k) x b (k x n). All row-major double.
void rocm_matmul(ROCmContext* ctx,
                 const void* a, const void* b, void* result,
                 int m, int k, int n);

// Element-wise: result[i] = a[i] OP b[i]
void rocm_elementwise_add(ROCmContext* ctx, const void* a, const void* b, void* result, int count);
void rocm_elementwise_sub(ROCmContext* ctx, const void* a, const void* b, void* result, int count);
void rocm_elementwise_mul(ROCmContext* ctx, const void* a, const void* b, void* result, int count);
void rocm_elementwise_div(ROCmContext* ctx, const void* a, const void* b, void* result, int count);

// Scalar: result[i] = a[i] * s, result[i] = a[i] + s
void rocm_scalar_mul(ROCmContext* ctx, const void* a, double s, void* result, int count);
void rocm_scalar_add(ROCmContext* ctx, const void* a, double s, void* result, int count);

// Transcendental: result[i] = f(a[i])
void rocm_exp(ROCmContext* ctx, const void* a, void* result, int count);
void rocm_log(ROCmContext* ctx, const void* a, void* result, int count);
void rocm_sqrt(ROCmContext* ctx, const void* a, void* result, int count);
void rocm_abs(ROCmContext* ctx, const void* a, void* result, int count);

// Reductions — write to a single-element result buffer
void rocm_sum(ROCmContext* ctx, const void* a, void* result, int count);
void rocm_max(ROCmContext* ctx, const void* a, void* result, int count);
void rocm_min(ROCmContext* ctx, const void* a, void* result, int count);

// Normalize: result[i] = a[i] / sum(a)
void rocm_normalize(ROCmContext* ctx, const void* a, void* result, int count);

// Softmax: result = softmax(a) with max-subtraction for stability
void rocm_softmax(ROCmContext* ctx, const void* a, void* result, int count);

// --- Activation / ML kernel operations ---

// ReLU: result[i] = max(0, a[i])
void rocm_relu(ROCmContext* ctx, const void* a, void* result, int count);

// Sigmoid: result[i] = 1 / (1 + exp(-a[i]))
void rocm_sigmoid(ROCmContext* ctx, const void* a, void* result, int count);

// Tanh: result[i] = tanh(a[i])
void rocm_tanh(ROCmContext* ctx, const void* a, void* result, int count);

// Clamp: result[i] = clamp(a[i], min, max)
void rocm_clamp(ROCmContext* ctx, const void* a, double min_val, double max_val, void* result, int count);

// Fused multiply-add: result[i] = a[i] * b[i] + c[i]
void rocm_fused_mul_add(ROCmContext* ctx, const void* a, const void* b, const void* c, void* result, int count);

// Sum of squares: result[0] = sum(a[i] * a[i])
void rocm_sum_squares(ROCmContext* ctx, const void* a, void* result, int count);

// LeakyReLU: result[i] = x > 0 ? x : alpha*x
void rocm_leaky_relu(ROCmContext* ctx, const void* a, double alpha, void* result, int count);

// ELU: result[i] = x > 0 ? x : alpha*(exp(x)-1)
void rocm_elu(ROCmContext* ctx, const void* a, double alpha, void* result, int count);

// GELU: result[i] = 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))
void rocm_gelu(ROCmContext* ctx, const void* a, void* result, int count);

// Swish: result[i] = x * sigmoid(x)
void rocm_swish(ROCmContext* ctx, const void* a, void* result, int count);

// Gradient kernels
void rocm_relu_grad(ROCmContext* ctx, const void* x, const void* grad, void* result, int count);
void rocm_sigmoid_grad(ROCmContext* ctx, const void* out, const void* grad, void* result, int count);
void rocm_tanh_grad(ROCmContext* ctx, const void* out, const void* grad, void* result, int count);

// Pow: result[i] = pow(a[i], exp)
void rocm_pow(ROCmContext* ctx, const void* a, double exp_val, void* result, int count);

// Sign: result[i] = sign(a[i])
void rocm_sign(ROCmContext* ctx, const void* a, void* result, int count);

// Threshold: result[i] = a[i] > threshold ? a[i] : value
void rocm_threshold(ROCmContext* ctx, const void* a, double threshold, double value, void* result, int count);

#ifdef __cplusplus
}
#endif

#endif // ROCM_BRIDGE_H
