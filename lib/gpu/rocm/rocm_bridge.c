// rocm_bridge.c — CPU fallback implementation for the AMD ROCm/HIP GPU backend.
// Each function provides a correct CPU implementation with a TODO marker for
// replacement with actual HIP kernel launches.
//
// To enable real HIP dispatch:
//   1. Add: #include <hip/hip_runtime.h> and #include <rocblas/rocblas.h>
//   2. Compile kernels: hipcc -c rocm_kernels.hip -o rocm_kernels.o
//   3. Link: add rocm_kernels.o to CGO LDFLAGS
//   4. Replace each TODO body with hipLaunchKernelGGL dispatch
//   5. For reductions: implement two-pass (kernel → partials → CPU reduce)
//   6. Update rocm_init() to call hipGetDeviceCount (see TODO in rocm_init)
//
// When building with ROCm available, these will be replaced by hipLaunchKernelGGL
// dispatches to the kernels defined in rocm_kernels.hip.
//
// HIP runtime stubs (for reference):
//   hipError_t hipGetDeviceCount(int* count);
//   hipError_t hipSetDevice(int device);
//   hipError_t hipGetDeviceProperties(hipDeviceProp_t* prop, int device);
//   hipError_t hipMalloc(void** ptr, size_t size);
//   hipError_t hipFree(void* ptr);
//   hipError_t hipMemcpy(void* dst, const void* src, size_t count, hipMemcpyKind kind);
//   hipError_t hipMemset(void* ptr, int value, size_t count);
//   hipError_t hipStreamCreate(hipStream_t* stream);
//   hipError_t hipStreamSynchronize(hipStream_t stream);
//   hipLaunchKernelGGL(kernel, gridDim, blockDim, sharedMem, stream, args...);

#include "rocm_bridge.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

// --- Context ---

struct ROCmContext {
    int device_id;
    // TODO: add hipStream_t stream;
    // TODO: add rocblas_handle blas_handle;
    // TODO: add hipDeviceProp_t device_props;
};

// --- Context lifecycle ---

int rocm_is_available(void) {
    // TODO: replace with hipGetDeviceCount(&count); return count > 0 ? 1 : 0;
    return 0;
}

ROCmContext* rocm_init(void) {
    // TODO: replace with real HIP initialization:
    //   int count = 0;
    //   if (hipGetDeviceCount(&count) != hipSuccess || count == 0) return NULL;
    //   hipSetDevice(0);
    //   hipStreamCreate(&ctx->stream);
    //   rocblas_create_handle(&ctx->blas_handle);
    ROCmContext* ctx = (ROCmContext*)calloc(1, sizeof(ROCmContext));
    if (!ctx) return NULL;
    ctx->device_id = 0;
    return ctx;
}

void rocm_destroy(ROCmContext* ctx) {
    if (ctx) {
        // TODO: hipStreamDestroy(ctx->stream);
        // TODO: rocblas_destroy_handle(ctx->blas_handle);
        free(ctx);
    }
}

// --- Device info ---

char* rocm_device_name(ROCmContext* ctx) {
    // TODO: replace with hipGetDeviceProperties and return prop.name
    //   hipDeviceProp_t prop;
    //   hipGetDeviceProperties(&prop, ctx->device_id);
    //   return strdup(prop.name);
    (void)ctx;
    return strdup("AMD ROCm GPU (CPU fallback)");
}

int rocm_device_count(void) {
    // TODO: replace with hipGetDeviceCount
    //   int count = 0;
    //   hipGetDeviceCount(&count);
    //   return count;
    return 0;
}

uint64_t rocm_memory_total(ROCmContext* ctx) {
    // TODO: replace with hipGetDeviceProperties
    //   hipDeviceProp_t prop;
    //   hipGetDeviceProperties(&prop, ctx->device_id);
    //   return (uint64_t)prop.totalGlobalMem;
    (void)ctx;
    return 0;
}

uint64_t rocm_memory_used(ROCmContext* ctx) {
    // TODO: replace with hipMemGetInfo
    //   size_t free_mem, total_mem;
    //   hipMemGetInfo(&free_mem, &total_mem);
    //   return (uint64_t)(total_mem - free_mem);
    (void)ctx;
    return 0;
}

// --- Memory management ---

void* rocm_alloc(ROCmContext* ctx, int count) {
    // TODO: replace with hipMalloc + hipMemset
    //   void* ptr = NULL;
    //   hipMalloc(&ptr, (size_t)count * sizeof(double));
    //   hipMemset(ptr, 0, (size_t)count * sizeof(double));
    //   return ptr;
    (void)ctx;
    return calloc((size_t)count, sizeof(double));
}

void rocm_free(void* buffer) {
    // TODO: replace with hipFree(buffer);
    free(buffer);
}

void rocm_copy_to_device(ROCmContext* ctx, void* dst, const double* src, int count) {
    // TODO: replace with hipMemcpy(dst, src, count*sizeof(double), hipMemcpyHostToDevice);
    (void)ctx;
    memcpy(dst, src, (size_t)count * sizeof(double));
}

void rocm_copy_from_device(ROCmContext* ctx, double* dst, const void* src, int count) {
    // TODO: replace with hipMemcpy(dst, src, count*sizeof(double), hipMemcpyDeviceToHost);
    (void)ctx;
    memcpy(dst, src, (size_t)count * sizeof(double));
}

// --- Compute operations ---

void rocm_matmul(ROCmContext* ctx,
                 const void* a, const void* b, void* result,
                 int m, int k, int n) {
    // TODO: replace with rocblas_dgemm via ctx->blas_handle
    //   double alpha = 1.0, beta = 0.0;
    //   rocblas_dgemm(ctx->blas_handle, rocblas_operation_none, rocblas_operation_none,
    //                 n, m, k, &alpha, (const double*)b, n, (const double*)a, k,
    //                 &beta, (double*)result, n);
    //   hipStreamSynchronize(ctx->stream);
    (void)ctx;
    const double* A = (const double*)a;
    const double* B = (const double*)b;
    double* R = (double*)result;
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            double sum = 0.0;
            for (int p = 0; p < k; p++) {
                sum += A[i * k + p] * B[p * n + j];
            }
            R[i * n + j] = sum;
        }
    }
}

void rocm_elementwise_add(ROCmContext* ctx, const void* a, const void* b, void* result, int count) {
    // TODO: replace with HIP kernel launch
    //   hipLaunchKernelGGL(kernel_elementwise_add, grid, block, 0, ctx->stream,
    //                      (const double*)a, (const double*)b, (double*)result, count);
    (void)ctx;
    const double* A = (const double*)a;
    const double* B = (const double*)b;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) R[i] = A[i] + B[i];
}

void rocm_elementwise_sub(ROCmContext* ctx, const void* a, const void* b, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* A = (const double*)a;
    const double* B = (const double*)b;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) R[i] = A[i] - B[i];
}

void rocm_elementwise_mul(ROCmContext* ctx, const void* a, const void* b, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* A = (const double*)a;
    const double* B = (const double*)b;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) R[i] = A[i] * B[i];
}

void rocm_elementwise_div(ROCmContext* ctx, const void* a, const void* b, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* A = (const double*)a;
    const double* B = (const double*)b;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) R[i] = A[i] / B[i];
}

void rocm_scalar_mul(ROCmContext* ctx, const void* a, double s, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) R[i] = A[i] * s;
}

void rocm_scalar_add(ROCmContext* ctx, const void* a, double s, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) R[i] = A[i] + s;
}

void rocm_exp(ROCmContext* ctx, const void* a, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) R[i] = exp(A[i]);
}

void rocm_log(ROCmContext* ctx, const void* a, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) R[i] = log(A[i]);
}

void rocm_sqrt(ROCmContext* ctx, const void* a, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) R[i] = sqrt(A[i]);
}

void rocm_abs(ROCmContext* ctx, const void* a, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) R[i] = fabs(A[i]);
}

// --- Reductions ---

void rocm_sum(ROCmContext* ctx, const void* a, void* result, int count) {
    // TODO: replace with two-pass HIP reduction:
    //   1. Launch kernel_reduce_sum → writes partials[blockIdx.x] (one per block)
    //   2. CPU-side: sum the partials array
    // Note: kernel writes to partials[], not R[0] — cannot just replace this loop.
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    double s = 0.0;
    for (int i = 0; i < count; i++) s += A[i];
    R[0] = s;
}

void rocm_max(ROCmContext* ctx, const void* a, void* result, int count) {
    // TODO: replace with two-pass HIP reduction:
    //   1. Launch kernel_reduce_max → writes partials[blockIdx.x]
    //   2. CPU-side: find max of partials array
    // Note: kernel writes to partials[], not R[0].
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    double m = -DBL_MAX;
    for (int i = 0; i < count; i++) {
        if (A[i] > m) m = A[i];
    }
    R[0] = m;
}

void rocm_min(ROCmContext* ctx, const void* a, void* result, int count) {
    // TODO: replace with two-pass HIP reduction:
    //   1. Launch kernel_reduce_min → writes partials[blockIdx.x]
    //   2. CPU-side: find min of partials array
    // Note: kernel writes to partials[], not R[0].
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    double m = DBL_MAX;
    for (int i = 0; i < count; i++) {
        if (A[i] < m) m = A[i];
    }
    R[0] = m;
}

void rocm_normalize(ROCmContext* ctx, const void* a, void* result, int count) {
    // TODO: replace with HIP kernel launch (reduce_sum + scalar_div)
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    double s = 0.0;
    for (int i = 0; i < count; i++) s += A[i];
    if (s == 0.0) {
        memset(R, 0, (size_t)count * sizeof(double));
        return;
    }
    for (int i = 0; i < count; i++) R[i] = A[i] / s;
}

void rocm_softmax(ROCmContext* ctx, const void* a, void* result, int count) {
    // TODO: replace with HIP kernel launch (reduce_max + exp_sub + reduce_sum + scalar_div)
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    // Find max for numerical stability
    double max_val = -DBL_MAX;
    for (int i = 0; i < count; i++) {
        if (A[i] > max_val) max_val = A[i];
    }
    // Exponentiate and sum
    double sum = 0.0;
    for (int i = 0; i < count; i++) {
        R[i] = exp(A[i] - max_val);
        sum += R[i];
    }
    // Normalize
    for (int i = 0; i < count; i++) R[i] /= sum;
}

// --- Activation / ML kernel operations ---

void rocm_relu(ROCmContext* ctx, const void* a, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) R[i] = A[i] > 0.0 ? A[i] : 0.0;
}

void rocm_sigmoid(ROCmContext* ctx, const void* a, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) R[i] = 1.0 / (1.0 + exp(-A[i]));
}

void rocm_tanh(ROCmContext* ctx, const void* a, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) R[i] = tanh(A[i]);
}

void rocm_clamp(ROCmContext* ctx, const void* a, double min_val, double max_val, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) {
        double v = A[i];
        if (v < min_val) v = min_val;
        if (v > max_val) v = max_val;
        R[i] = v;
    }
}

void rocm_fused_mul_add(ROCmContext* ctx, const void* a, const void* b, const void* c, void* result, int count) {
    // TODO: replace with HIP kernel launch using fma()
    (void)ctx;
    const double* A = (const double*)a;
    const double* B = (const double*)b;
    const double* C = (const double*)c;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) R[i] = fma(A[i], B[i], C[i]);
}

void rocm_sum_squares(ROCmContext* ctx, const void* a, void* result, int count) {
    // TODO: replace with HIP parallel reduction kernel
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    double s = 0.0;
    for (int i = 0; i < count; i++) s += A[i] * A[i];
    R[0] = s;
}

void rocm_leaky_relu(ROCmContext* ctx, const void* a, double alpha, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) R[i] = A[i] > 0.0 ? A[i] : alpha * A[i];
}

void rocm_elu(ROCmContext* ctx, const void* a, double alpha, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) R[i] = A[i] > 0.0 ? A[i] : alpha * (exp(A[i]) - 1.0);
}

void rocm_gelu(ROCmContext* ctx, const void* a, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    const double k = 0.7978845608028654; // sqrt(2/pi)
    for (int i = 0; i < count; i++) {
        double x = A[i];
        R[i] = 0.5 * x * (1.0 + tanh(k * (x + 0.044715 * x * x * x)));
    }
}

void rocm_swish(ROCmContext* ctx, const void* a, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) R[i] = A[i] / (1.0 + exp(-A[i]));
}

void rocm_relu_grad(ROCmContext* ctx, const void* x, const void* grad, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* X = (const double*)x;
    const double* G = (const double*)grad;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) R[i] = X[i] > 0.0 ? G[i] : 0.0;
}

void rocm_sigmoid_grad(ROCmContext* ctx, const void* out, const void* grad, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* O = (const double*)out;
    const double* G = (const double*)grad;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) R[i] = G[i] * O[i] * (1.0 - O[i]);
}

void rocm_tanh_grad(ROCmContext* ctx, const void* out, const void* grad, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* O = (const double*)out;
    const double* G = (const double*)grad;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) R[i] = G[i] * (1.0 - O[i] * O[i]);
}

void rocm_pow(ROCmContext* ctx, const void* a, double exp_val, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) R[i] = pow(A[i], exp_val);
}

void rocm_sign(ROCmContext* ctx, const void* a, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) {
        if (A[i] > 0.0) R[i] = 1.0;
        else if (A[i] < 0.0) R[i] = -1.0;
        else R[i] = 0.0;
    }
}

void rocm_threshold(ROCmContext* ctx, const void* a, double threshold, double value, void* result, int count) {
    // TODO: replace with HIP kernel launch
    (void)ctx;
    const double* A = (const double*)a;
    double* R = (double*)result;
    for (int i = 0; i < count; i++) R[i] = A[i] > threshold ? A[i] : value;
}
