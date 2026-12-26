// metal_bridge.h — C interface for the Metal GPU backend.
// Called from Go via CGO; implemented in metal_bridge.m (Objective-C).

#ifndef METAL_BRIDGE_H
#define METAL_BRIDGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// --- Context lifecycle ---

// MetalContext holds the Metal device, command queue, and shader library.
typedef struct MetalContext MetalContext;

// metal_init creates a Metal context. Returns NULL if Metal is unavailable.
MetalContext* metal_init(void);

// metal_destroy releases all Metal resources.
void metal_destroy(MetalContext* ctx);

// metal_is_available returns 1 if Metal GPU is available, 0 otherwise.
int metal_is_available(void);

// --- Device info ---

// metal_device_name returns the GPU name. Caller must free() the string.
char* metal_device_name(MetalContext* ctx);

// metal_device_count returns the number of Metal devices.
int metal_device_count(void);

// metal_memory_total returns total GPU memory in bytes.
uint64_t metal_memory_total(MetalContext* ctx);

// metal_memory_used returns approximate GPU memory in use (bytes).
// Note: Metal doesn't expose precise usage; returns currentAllocatedSize.
uint64_t metal_memory_used(MetalContext* ctx);

// --- Memory management ---
// All GPU buffers hold float32 data internally.

// metal_alloc allocates a zeroed GPU buffer for 'count' float32 elements.
// Returns an opaque handle (MTLBuffer pointer).
void* metal_alloc(MetalContext* ctx, int count);

// metal_free releases a GPU buffer.
void metal_free(void* buffer);

// metal_copy_to_device copies count float32 values from host to GPU buffer.
void metal_copy_to_device(MetalContext* ctx, void* dst, const float* src, int count);

// metal_copy_from_device copies count float32 values from GPU buffer to host.
void metal_copy_from_device(MetalContext* ctx, float* dst, const void* src, int count);

// --- Compute operations ---
// Input/output are GPU buffer handles. Caller manages allocation.

// Matrix multiply: result = a (m×k) × b (k×n). All row-major float32.
void metal_matmul(MetalContext* ctx,
                  const void* a, const void* b, void* result,
                  int m, int k, int n);

// Element-wise: result[i] = a[i] OP b[i]
void metal_elementwise_add(MetalContext* ctx, const void* a, const void* b, void* result, int count);
void metal_elementwise_sub(MetalContext* ctx, const void* a, const void* b, void* result, int count);
void metal_elementwise_mul(MetalContext* ctx, const void* a, const void* b, void* result, int count);
void metal_elementwise_div(MetalContext* ctx, const void* a, const void* b, void* result, int count);

// Scalar: result[i] = a[i] * s, result[i] = a[i] + s
void metal_scalar_mul(MetalContext* ctx, const void* a, float s, void* result, int count);
void metal_scalar_add(MetalContext* ctx, const void* a, float s, void* result, int count);

// Transcendental: result[i] = f(a[i])
void metal_exp(MetalContext* ctx, const void* a, void* result, int count);
void metal_log(MetalContext* ctx, const void* a, void* result, int count);
void metal_sqrt(MetalContext* ctx, const void* a, void* result, int count);
void metal_abs(MetalContext* ctx, const void* a, void* result, int count);

// Reductions — write to a single-element result buffer
void metal_sum(MetalContext* ctx, const void* a, void* result, int count);
void metal_max(MetalContext* ctx, const void* a, void* result, int count);
void metal_min(MetalContext* ctx, const void* a, void* result, int count);

// Normalize: result[i] = a[i] / sum(a)
void metal_normalize(MetalContext* ctx, const void* a, void* result, int count);

// Softmax: result = softmax(a) with max-subtraction for stability
void metal_softmax(MetalContext* ctx, const void* a, void* result, int count);

// --- Activation / ML kernel operations ---

// ReLU: result[i] = max(0, a[i])
void metal_relu(MetalContext* ctx, const void* a, void* result, int count);

// Sigmoid: result[i] = 1 / (1 + exp(-a[i]))
void metal_sigmoid(MetalContext* ctx, const void* a, void* result, int count);

// Tanh: result[i] = tanh(a[i])
void metal_tanh(MetalContext* ctx, const void* a, void* result, int count);

// Clamp: result[i] = clamp(a[i], min, max)
void metal_clamp(MetalContext* ctx, const void* a, float min_val, float max_val, void* result, int count);

// Fused multiply-add: result[i] = a[i] * b[i] + c[i]
void metal_fused_mul_add(MetalContext* ctx, const void* a, const void* b, const void* c, void* result, int count);

// Sum of squares: result[0] = sum(a[i] * a[i])
void metal_sum_squares(MetalContext* ctx, const void* a, void* result, int count);

// LeakyReLU: result[i] = x > 0 ? x : alpha*x
void metal_leaky_relu(MetalContext* ctx, const void* a, float alpha, void* result, int count);

// ELU: result[i] = x > 0 ? x : alpha*(exp(x)-1)
void metal_elu(MetalContext* ctx, const void* a, float alpha, void* result, int count);

// GELU: result[i] = 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))
void metal_gelu(MetalContext* ctx, const void* a, void* result, int count);

// Swish: result[i] = x * sigmoid(x)
void metal_swish(MetalContext* ctx, const void* a, void* result, int count);

// Gradient kernels
void metal_relu_grad(MetalContext* ctx, const void* x, const void* grad, void* result, int count);
void metal_sigmoid_grad(MetalContext* ctx, const void* out, const void* grad, void* result, int count);
void metal_tanh_grad(MetalContext* ctx, const void* out, const void* grad, void* result, int count);

// Pow: result[i] = pow(a[i], exp)
void metal_pow(MetalContext* ctx, const void* a, float exp_val, void* result, int count);

// Sign: result[i] = sign(a[i])
void metal_sign(MetalContext* ctx, const void* a, void* result, int count);

// Threshold: result[i] = a[i] > threshold ? a[i] : value
void metal_threshold(MetalContext* ctx, const void* a, float threshold, float value, void* result, int count);

// Returns 1 if every reduction shader compiled, so reductions run on the GPU
// rather than falling back to the CPU.
int metal_reductions_on_gpu(MetalContext* ctx);

#ifdef __cplusplus
}
#endif

#endif // METAL_BRIDGE_H
