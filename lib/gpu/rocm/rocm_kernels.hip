// rocm_kernels.hip — HIP kernel implementations for the AMD ROCm GPU backend.
// Compile with: hipcc -c rocm_kernels.hip -o rocm_kernels.o
//
// All kernels operate on double* (float64) for full precision.
// HIP kernel syntax mirrors CUDA: __global__, threadIdx.x, blockIdx.x, blockDim.x.

#include <hip/hip_runtime.h>
#include <math.h>

extern "C" {

// --- Element-wise binary operations ---

__global__ void kernel_elementwise_add(const double* a, const double* b, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = a[idx] + b[idx];
}

__global__ void kernel_elementwise_sub(const double* a, const double* b, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = a[idx] - b[idx];
}

__global__ void kernel_elementwise_mul(const double* a, const double* b, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = a[idx] * b[idx];
}

__global__ void kernel_elementwise_div(const double* a, const double* b, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = a[idx] / b[idx];
}

// --- Scalar operations ---

__global__ void kernel_scalar_mul(const double* a, double s, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = a[idx] * s;
}

__global__ void kernel_scalar_add(const double* a, double s, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = a[idx] + s;
}

// --- Transcendental operations ---

__global__ void kernel_exp(const double* a, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = exp(a[idx]);
}

__global__ void kernel_log(const double* a, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = log(a[idx]);
}

__global__ void kernel_sqrt(const double* a, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = sqrt(a[idx]);
}

__global__ void kernel_abs(const double* a, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = fabs(a[idx]);
}

// --- Parallel reduction: sum ---

__global__ void kernel_reduce_sum(const double* input, double* partials, int count) {
    extern __shared__ double shared[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    shared[tid] = (gid < count) ? input[gid] : 0.0;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        __syncthreads();
    }
    if (tid == 0) partials[blockIdx.x] = shared[0];
}

// --- Parallel reduction: max ---

__global__ void kernel_reduce_max(const double* input, double* partials, int count) {
    extern __shared__ double shared[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    shared[tid] = (gid < count) ? input[gid] : -INFINITY;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && shared[tid + s] > shared[tid]) shared[tid] = shared[tid + s];
        __syncthreads();
    }
    if (tid == 0) partials[blockIdx.x] = shared[0];
}

// --- Parallel reduction: min ---

__global__ void kernel_reduce_min(const double* input, double* partials, int count) {
    extern __shared__ double shared[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    shared[tid] = (gid < count) ? input[gid] : INFINITY;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && shared[tid + s] < shared[tid]) shared[tid] = shared[tid + s];
        __syncthreads();
    }
    if (tid == 0) partials[blockIdx.x] = shared[0];
}

// --- Parallel reduction: sum of squares ---

__global__ void kernel_reduce_sum_squares(const double* input, double* partials, int count) {
    extern __shared__ double shared[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    double v = (gid < count) ? input[gid] : 0.0;
    shared[tid] = v * v;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        __syncthreads();
    }
    if (tid == 0) partials[blockIdx.x] = shared[0];
}

// --- Normalize: result[i] = a[i] / scalar ---

__global__ void kernel_scalar_div(const double* a, double scalar, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        result[idx] = (scalar == 0.0) ? 0.0 : a[idx] / scalar;
    }
}

// --- Softmax step: result[i] = exp(a[i] - max_val) ---

__global__ void kernel_softmax_exp(const double* a, double max_val, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = exp(a[idx] - max_val);
}

// --- Activation functions ---

__global__ void kernel_relu(const double* a, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = (a[idx] > 0.0) ? a[idx] : 0.0;
}

__global__ void kernel_sigmoid(const double* a, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = 1.0 / (1.0 + exp(-a[idx]));
}

__global__ void kernel_tanh(const double* a, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = tanh(a[idx]);
}

__global__ void kernel_clamp(const double* a, double min_val, double max_val, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        double v = a[idx];
        if (v < min_val) v = min_val;
        if (v > max_val) v = max_val;
        result[idx] = v;
    }
}

__global__ void kernel_fused_mul_add(const double* a, const double* b, const double* c, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = fma(a[idx], b[idx], c[idx]);
}

__global__ void kernel_leaky_relu(const double* a, double alpha, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = (a[idx] > 0.0) ? a[idx] : alpha * a[idx];
}

__global__ void kernel_elu(const double* a, double alpha, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = (a[idx] > 0.0) ? a[idx] : alpha * (exp(a[idx]) - 1.0);
}

__global__ void kernel_gelu(const double* a, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        double x = a[idx];
        const double k = 0.7978845608028654; // sqrt(2/pi)
        result[idx] = 0.5 * x * (1.0 + tanh(k * (x + 0.044715 * x * x * x)));
    }
}

__global__ void kernel_swish(const double* a, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = a[idx] / (1.0 + exp(-a[idx]));
}

// --- Gradient kernels ---

__global__ void kernel_relu_grad(const double* x, const double* grad, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = (x[idx] > 0.0) ? grad[idx] : 0.0;
}

__global__ void kernel_sigmoid_grad(const double* out, const double* grad, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = grad[idx] * out[idx] * (1.0 - out[idx]);
}

__global__ void kernel_tanh_grad(const double* out, const double* grad, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = grad[idx] * (1.0 - out[idx] * out[idx]);
}

// --- Math operations ---

__global__ void kernel_pow(const double* a, double exp_val, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = pow(a[idx], exp_val);
}

__global__ void kernel_sign(const double* a, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        if (a[idx] > 0.0) result[idx] = 1.0;
        else if (a[idx] < 0.0) result[idx] = -1.0;
        else result[idx] = 0.0;
    }
}

__global__ void kernel_threshold(const double* a, double threshold, double value, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) result[idx] = (a[idx] > threshold) ? a[idx] : value;
}

// --- Matrix multiplication kernel (naive, for reference) ---
// In production, use rocBLAS dgemm for optimal performance.

__global__ void kernel_matmul(const double* a, const double* b, double* result,
                               int m, int k, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m && col < n) {
        double sum = 0.0;
        for (int p = 0; p < k; p++) {
            sum += a[row * k + p] * b[p * n + col];
        }
        result[row * n + col] = sum;
    }
}

} // extern "C"
