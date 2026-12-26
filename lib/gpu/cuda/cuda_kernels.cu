// cuda_kernels.cu — CUDA __global__ kernel functions for all compute operations.
// All kernels operate on double* (float64) buffers.
// Compiled by nvcc; linked into the CUDA backend.

#include <math.h>
#include <float.h>

// Thread block size for 1D kernels.
#define BLOCK_SIZE 256

// Shared memory reduction block size.
#define REDUCE_BLOCK_SIZE 256

extern "C" {

// --- Element-wise binary kernels ---

__global__ void kernel_elementwise_add(const double* a, const double* b, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        result[idx] = a[idx] + b[idx];
    }
}

__global__ void kernel_elementwise_sub(const double* a, const double* b, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        result[idx] = a[idx] - b[idx];
    }
}

__global__ void kernel_elementwise_mul(const double* a, const double* b, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        result[idx] = a[idx] * b[idx];
    }
}

__global__ void kernel_elementwise_div(const double* a, const double* b, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        result[idx] = a[idx] / b[idx];
    }
}

// --- Element-wise scalar kernels ---

__global__ void kernel_scalar_mul(const double* a, double s, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        result[idx] = a[idx] * s;
    }
}

__global__ void kernel_scalar_add(const double* a, double s, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        result[idx] = a[idx] + s;
    }
}

// --- Transcendental kernels ---

__global__ void kernel_exp(const double* a, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        result[idx] = exp(a[idx]);
    }
}

__global__ void kernel_log(const double* a, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        result[idx] = log(a[idx]);
    }
}

__global__ void kernel_sqrt(const double* a, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        result[idx] = sqrt(a[idx]);
    }
}

__global__ void kernel_abs(const double* a, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        result[idx] = fabs(a[idx]);
    }
}

// --- Parallel reduction kernels ---

// reduce_sum: tree reduction in shared memory, final atomic add.
__global__ void kernel_reduce_sum(const double* a, double* result, int count) {
    __shared__ double sdata[REDUCE_BLOCK_SIZE];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load element or zero if out of bounds.
    sdata[tid] = (idx < count) ? a[idx] : 0.0;
    __syncthreads();

    // Tree reduction in shared memory.
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Block leader writes partial sum via CAS (works on CC 3.5+).
    if (tid == 0) {
        unsigned long long int* address = (unsigned long long int*)result;
        unsigned long long int old = *address;
        unsigned long long int assumed;
        do {
            assumed = old;
            double new_val = __longlong_as_double(assumed) + sdata[0];
            old = atomicCAS(address, assumed, __double_as_longlong(new_val));
        } while (assumed != old);
    }
}

// reduce_max: tree reduction with max.
__global__ void kernel_reduce_max(const double* a, double* result, int count) {
    __shared__ double sdata[REDUCE_BLOCK_SIZE];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    sdata[tid] = (idx < count) ? a[idx] : -DBL_MAX;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (sdata[tid + s] > sdata[tid]) {
                sdata[tid] = sdata[tid + s];
            }
        }
        __syncthreads();
    }

    // Use atomicMax workaround for doubles (not natively supported).
    // For multi-block reductions, write per-block results and reduce on host.
    if (tid == 0) {
        // Atomic max for doubles via CAS loop.
        unsigned long long int* address = (unsigned long long int*)result;
        unsigned long long int old = *address;
        unsigned long long int assumed;
        do {
            assumed = old;
            double old_val = __longlong_as_double(assumed);
            double new_val = fmax(old_val, sdata[0]);
            old = atomicCAS(address, assumed, __double_as_longlong(new_val));
        } while (assumed != old);
    }
}

// reduce_min: tree reduction with min.
__global__ void kernel_reduce_min(const double* a, double* result, int count) {
    __shared__ double sdata[REDUCE_BLOCK_SIZE];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    sdata[tid] = (idx < count) ? a[idx] : DBL_MAX;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (sdata[tid + s] < sdata[tid]) {
                sdata[tid] = sdata[tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        unsigned long long int* address = (unsigned long long int*)result;
        unsigned long long int old = *address;
        unsigned long long int assumed;
        do {
            assumed = old;
            double old_val = __longlong_as_double(assumed);
            double new_val = fmin(old_val, sdata[0]);
            old = atomicCAS(address, assumed, __double_as_longlong(new_val));
        } while (assumed != old);
    }
}

// reduce_sum_sq: sum of squares via tree reduction.
__global__ void kernel_reduce_sum_sq(const double* a, double* result, int count) {
    __shared__ double sdata[REDUCE_BLOCK_SIZE];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double val = (idx < count) ? a[idx] : 0.0;
    sdata[tid] = val * val;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        // CAS-based atomicAdd for double (CC 3.5+ compatible).
        unsigned long long int* address = (unsigned long long int*)result;
        unsigned long long int old = *address;
        unsigned long long int assumed;
        do {
            assumed = old;
            double new_val = __longlong_as_double(assumed) + sdata[0];
            old = atomicCAS(address, assumed, __double_as_longlong(new_val));
        } while (assumed != old);
    }
}

// --- Normalize kernel (requires sum computed separately) ---

__global__ void kernel_normalize(const double* a, double sum, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        result[idx] = (sum != 0.0) ? a[idx] / sum : 0.0;
    }
}

// --- Softmax kernels (multi-step: max, exp-shift, sum, normalize) ---

// Step 1: subtract max and compute exp.
__global__ void kernel_softmax_exp(const double* a, double max_val, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        result[idx] = exp(a[idx] - max_val);
    }
}

// Step 2: normalize by sum (reuse kernel_normalize with sum of exp values).

// --- Activation function kernels ---

__global__ void kernel_relu(const double* a, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        result[idx] = a[idx] > 0.0 ? a[idx] : 0.0;
    }
}

__global__ void kernel_leaky_relu(const double* a, double alpha, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        double x = a[idx];
        result[idx] = x > 0.0 ? x : alpha * x;
    }
}

__global__ void kernel_elu(const double* a, double alpha, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        double x = a[idx];
        result[idx] = x > 0.0 ? x : alpha * (exp(x) - 1.0);
    }
}

__global__ void kernel_gelu(const double* a, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        double x = a[idx];
        // GELU approximation: 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))
        const double c = 0.7978845608028654; // sqrt(2/pi)
        double inner = c * (x + 0.044715 * x * x * x);
        result[idx] = 0.5 * x * (1.0 + tanh(inner));
    }
}

__global__ void kernel_swish(const double* a, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        double x = a[idx];
        result[idx] = x / (1.0 + exp(-x));
    }
}

__global__ void kernel_sigmoid(const double* a, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        result[idx] = 1.0 / (1.0 + exp(-a[idx]));
    }
}

__global__ void kernel_tanh_activation(const double* a, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        result[idx] = tanh(a[idx]);
    }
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

// --- Gradient kernels ---

__global__ void kernel_relu_grad(const double* x, const double* grad, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        result[idx] = x[idx] > 0.0 ? grad[idx] : 0.0;
    }
}

__global__ void kernel_sigmoid_grad(const double* out, const double* grad, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        result[idx] = grad[idx] * out[idx] * (1.0 - out[idx]);
    }
}

__global__ void kernel_tanh_grad(const double* out, const double* grad, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        result[idx] = grad[idx] * (1.0 - out[idx] * out[idx]);
    }
}

// --- Fused and math kernels ---

__global__ void kernel_fused_mul_add(const double* a, const double* b, const double* c, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        result[idx] = fma(a[idx], b[idx], c[idx]);
    }
}

__global__ void kernel_pow(const double* a, double exp_val, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        result[idx] = pow(a[idx], exp_val);
    }
}

__global__ void kernel_sign(const double* a, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        double v = a[idx];
        if (v > 0.0) result[idx] = 1.0;
        else if (v < 0.0) result[idx] = -1.0;
        else result[idx] = 0.0;
    }
}

__global__ void kernel_threshold(const double* a, double threshold, double value, double* result, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        result[idx] = a[idx] > threshold ? a[idx] : value;
    }
}

// --- Host-callable launch wrappers ---
// These are extern "C" functions that Go/C code calls to launch kernels.

void launch_elementwise_add(const double* a, const double* b, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_elementwise_add<<<blocks, BLOCK_SIZE, 0, stream>>>(a, b, result, count);
}

void launch_elementwise_sub(const double* a, const double* b, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_elementwise_sub<<<blocks, BLOCK_SIZE, 0, stream>>>(a, b, result, count);
}

void launch_elementwise_mul(const double* a, const double* b, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_elementwise_mul<<<blocks, BLOCK_SIZE, 0, stream>>>(a, b, result, count);
}

void launch_elementwise_div(const double* a, const double* b, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_elementwise_div<<<blocks, BLOCK_SIZE, 0, stream>>>(a, b, result, count);
}

void launch_scalar_mul(const double* a, double s, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_scalar_mul<<<blocks, BLOCK_SIZE, 0, stream>>>(a, s, result, count);
}

void launch_scalar_add(const double* a, double s, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_scalar_add<<<blocks, BLOCK_SIZE, 0, stream>>>(a, s, result, count);
}

void launch_exp(const double* a, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_exp<<<blocks, BLOCK_SIZE, 0, stream>>>(a, result, count);
}

void launch_log(const double* a, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_log<<<blocks, BLOCK_SIZE, 0, stream>>>(a, result, count);
}

void launch_sqrt(const double* a, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_sqrt<<<blocks, BLOCK_SIZE, 0, stream>>>(a, result, count);
}

void launch_abs(const double* a, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_abs<<<blocks, BLOCK_SIZE, 0, stream>>>(a, result, count);
}

void launch_reduce_sum(const double* a, double* result, int count, cudaStream_t stream) {
    int blocks = (count + REDUCE_BLOCK_SIZE - 1) / REDUCE_BLOCK_SIZE;
    kernel_reduce_sum<<<blocks, REDUCE_BLOCK_SIZE, 0, stream>>>(a, result, count);
}

void launch_reduce_max(const double* a, double* result, int count, cudaStream_t stream) {
    // Initialize result to -DBL_MAX so CAS loop starts from correct identity.
    double neg_inf = -DBL_MAX;
    cudaMemcpyAsync(result, &neg_inf, sizeof(double), cudaMemcpyHostToDevice, stream);
    int blocks = (count + REDUCE_BLOCK_SIZE - 1) / REDUCE_BLOCK_SIZE;
    kernel_reduce_max<<<blocks, REDUCE_BLOCK_SIZE, 0, stream>>>(a, result, count);
}

void launch_reduce_min(const double* a, double* result, int count, cudaStream_t stream) {
    // Initialize result to +DBL_MAX so CAS loop starts from correct identity.
    double pos_inf = DBL_MAX;
    cudaMemcpyAsync(result, &pos_inf, sizeof(double), cudaMemcpyHostToDevice, stream);
    int blocks = (count + REDUCE_BLOCK_SIZE - 1) / REDUCE_BLOCK_SIZE;
    kernel_reduce_min<<<blocks, REDUCE_BLOCK_SIZE, 0, stream>>>(a, result, count);
}

void launch_reduce_sum_sq(const double* a, double* result, int count, cudaStream_t stream) {
    int blocks = (count + REDUCE_BLOCK_SIZE - 1) / REDUCE_BLOCK_SIZE;
    kernel_reduce_sum_sq<<<blocks, REDUCE_BLOCK_SIZE, 0, stream>>>(a, result, count);
}

void launch_normalize(const double* a, double sum, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_normalize<<<blocks, BLOCK_SIZE, 0, stream>>>(a, sum, result, count);
}

void launch_softmax_exp(const double* a, double max_val, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_softmax_exp<<<blocks, BLOCK_SIZE, 0, stream>>>(a, max_val, result, count);
}

void launch_relu(const double* a, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_relu<<<blocks, BLOCK_SIZE, 0, stream>>>(a, result, count);
}

void launch_leaky_relu(const double* a, double alpha, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_leaky_relu<<<blocks, BLOCK_SIZE, 0, stream>>>(a, alpha, result, count);
}

void launch_elu(const double* a, double alpha, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_elu<<<blocks, BLOCK_SIZE, 0, stream>>>(a, alpha, result, count);
}

void launch_gelu(const double* a, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_gelu<<<blocks, BLOCK_SIZE, 0, stream>>>(a, result, count);
}

void launch_swish(const double* a, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_swish<<<blocks, BLOCK_SIZE, 0, stream>>>(a, result, count);
}

void launch_sigmoid(const double* a, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_sigmoid<<<blocks, BLOCK_SIZE, 0, stream>>>(a, result, count);
}

void launch_tanh_activation(const double* a, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_tanh_activation<<<blocks, BLOCK_SIZE, 0, stream>>>(a, result, count);
}

void launch_clamp(const double* a, double min_val, double max_val, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_clamp<<<blocks, BLOCK_SIZE, 0, stream>>>(a, min_val, max_val, result, count);
}

void launch_relu_grad(const double* x, const double* grad, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_relu_grad<<<blocks, BLOCK_SIZE, 0, stream>>>(x, grad, result, count);
}

void launch_sigmoid_grad(const double* out, const double* grad, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_sigmoid_grad<<<blocks, BLOCK_SIZE, 0, stream>>>(out, grad, result, count);
}

void launch_tanh_grad(const double* out, const double* grad, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_tanh_grad<<<blocks, BLOCK_SIZE, 0, stream>>>(out, grad, result, count);
}

void launch_fused_mul_add(const double* a, const double* b, const double* c, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_fused_mul_add<<<blocks, BLOCK_SIZE, 0, stream>>>(a, b, c, result, count);
}

void launch_pow(const double* a, double exp_val, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_pow<<<blocks, BLOCK_SIZE, 0, stream>>>(a, exp_val, result, count);
}

void launch_sign(const double* a, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_sign<<<blocks, BLOCK_SIZE, 0, stream>>>(a, result, count);
}

void launch_threshold(const double* a, double threshold, double value, double* result, int count, cudaStream_t stream) {
    int blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    kernel_threshold<<<blocks, BLOCK_SIZE, 0, stream>>>(a, threshold, value, result, count);
}

} // extern "C"
