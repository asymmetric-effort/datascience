// metal_bridge.m — Objective-C implementation of the Metal GPU backend.
// Uses Metal Performance Shaders for MatMul; custom compute shaders for
// element-wise, reduction, and factor operations.

#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <Foundation/Foundation.h>
#include <stdlib.h>
#include <string.h>
#include "metal_bridge.h"

// --- Context ---

struct MetalContext {
    id<MTLDevice> device;
    id<MTLCommandQueue> commandQueue;
    id<MTLLibrary> library;
    // Pipeline states for compute shaders
    id<MTLComputePipelineState> addPipeline;
    id<MTLComputePipelineState> subPipeline;
    id<MTLComputePipelineState> mulPipeline;
    id<MTLComputePipelineState> divPipeline;
    id<MTLComputePipelineState> scalarMulPipeline;
    id<MTLComputePipelineState> scalarAddPipeline;
    id<MTLComputePipelineState> expPipeline;
    id<MTLComputePipelineState> logPipeline;
    id<MTLComputePipelineState> sqrtPipeline;
    id<MTLComputePipelineState> absPipeline;
    // ML activation kernels
    id<MTLComputePipelineState> reluPipeline;
    id<MTLComputePipelineState> sigmoidPipeline;
    id<MTLComputePipelineState> tanhPipeline;
    id<MTLComputePipelineState> clampPipeline;
    id<MTLComputePipelineState> fusedMulAddPipeline;
    // Extended ML kernels
    id<MTLComputePipelineState> leakyReluPipeline;
    id<MTLComputePipelineState> eluPipeline;
    id<MTLComputePipelineState> geluPipeline;
    id<MTLComputePipelineState> swishPipeline;
    id<MTLComputePipelineState> reluGradPipeline;
    id<MTLComputePipelineState> sigmoidGradPipeline;
    id<MTLComputePipelineState> tanhGradPipeline;
    id<MTLComputePipelineState> powPipeline;
    id<MTLComputePipelineState> signPipeline;
    id<MTLComputePipelineState> thresholdPipeline;
    // GPU reduction kernels
    id<MTLComputePipelineState> reduceSumPipeline;
    id<MTLComputePipelineState> reduceMaxPipeline;
    id<MTLComputePipelineState> reduceMinPipeline;
    id<MTLComputePipelineState> reduceSumSqPipeline;
    id<MTLComputePipelineState> normalizePipeline;
    id<MTLComputePipelineState> softmaxExpPipeline;
    id<MTLComputePipelineState> scalarDivPipeline;
};

// Helper: create a compute pipeline from a function name.
static id<MTLComputePipelineState> createPipeline(MetalContext* ctx, NSString* name) {
    id<MTLFunction> func = [ctx->library newFunctionWithName:name];
    if (!func) return nil;
    NSError* error = nil;
    id<MTLComputePipelineState> pipeline =
        [ctx->device newComputePipelineStateWithFunction:func error:&error];
    return pipeline;
}

// Helper: dispatch a simple element-wise compute shader.
static void dispatchElementwise(MetalContext* ctx,
                                 id<MTLComputePipelineState> pipeline,
                                 const void* a, const void* b,
                                 void* result, int count) {
    if (!pipeline || count == 0) return;

    id<MTLCommandBuffer> cmdBuf = [ctx->commandQueue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [cmdBuf computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:(__bridge id<MTLBuffer>)a offset:0 atIndex:0];
    if (b) {
        [encoder setBuffer:(__bridge id<MTLBuffer>)b offset:0 atIndex:1];
    }
    [encoder setBuffer:(__bridge id<MTLBuffer>)result offset:0 atIndex:2];

    // Encode count as bytes in buffer 3
    id<MTLBuffer> countBuf = [ctx->device newBufferWithBytes:&count
                                                      length:sizeof(int)
                                                     options:MTLResourceStorageModeShared];
    [encoder setBuffer:countBuf offset:0 atIndex:3];

    NSUInteger threadGroupSize = pipeline.maxTotalThreadsPerThreadgroup;
    if (threadGroupSize > (NSUInteger)count) threadGroupSize = (NSUInteger)count;
    MTLSize threads = MTLSizeMake((NSUInteger)count, 1, 1);
    MTLSize groups = MTLSizeMake(threadGroupSize, 1, 1);
    [encoder dispatchThreads:threads threadsPerThreadgroup:groups];
    [encoder endEncoding];
    [cmdBuf commit];
    [cmdBuf waitUntilCompleted];
}

// Helper: dispatch a scalar compute shader (a + scalar or a * scalar).
static void dispatchScalar(MetalContext* ctx,
                            id<MTLComputePipelineState> pipeline,
                            const void* a, float scalar,
                            void* result, int count) {
    if (!pipeline || count == 0) return;

    id<MTLCommandBuffer> cmdBuf = [ctx->commandQueue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [cmdBuf computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:(__bridge id<MTLBuffer>)a offset:0 atIndex:0];
    [encoder setBuffer:(__bridge id<MTLBuffer>)result offset:0 atIndex:1];

    id<MTLBuffer> scalarBuf = [ctx->device newBufferWithBytes:&scalar
                                                        length:sizeof(float)
                                                       options:MTLResourceStorageModeShared];
    [encoder setBuffer:scalarBuf offset:0 atIndex:2];

    id<MTLBuffer> countBuf = [ctx->device newBufferWithBytes:&count
                                                       length:sizeof(int)
                                                      options:MTLResourceStorageModeShared];
    [encoder setBuffer:countBuf offset:0 atIndex:3];

    NSUInteger threadGroupSize = pipeline.maxTotalThreadsPerThreadgroup;
    if (threadGroupSize > (NSUInteger)count) threadGroupSize = (NSUInteger)count;
    MTLSize threads = MTLSizeMake((NSUInteger)count, 1, 1);
    MTLSize groups = MTLSizeMake(threadGroupSize, 1, 1);
    [encoder dispatchThreads:threads threadsPerThreadgroup:groups];
    [encoder endEncoding];
    [cmdBuf commit];
    [cmdBuf waitUntilCompleted];
}

// Helper: dispatch a threadgroup parallel reduction.
// Each threadgroup produces one partial result. The partials buffer has
// ceil(count / threadGroupSize) elements. Returns the number of partials.
static int dispatchReduction(MetalContext* ctx,
                              id<MTLComputePipelineState> pipeline,
                              const void* input, void* partials, int count) {
    if (!pipeline || count == 0) return 0;

    NSUInteger tgSize = pipeline.maxTotalThreadsPerThreadgroup;
    if (tgSize > 256) tgSize = 256; // cap for shared memory
    int numGroups = (count + (int)tgSize - 1) / (int)tgSize;

    id<MTLCommandBuffer> cmdBuf = [ctx->commandQueue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [cmdBuf computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:(__bridge id<MTLBuffer>)input offset:0 atIndex:0];
    [encoder setBuffer:(__bridge id<MTLBuffer>)partials offset:0 atIndex:1];

    id<MTLBuffer> countBuf = [ctx->device newBufferWithBytes:&count
                                                       length:sizeof(int)
                                                      options:MTLResourceStorageModeShared];
    [encoder setBuffer:countBuf offset:0 atIndex:2];
    [encoder setThreadgroupMemoryLength:tgSize * sizeof(float) atIndex:0];

    MTLSize threads = MTLSizeMake((NSUInteger)count, 1, 1);
    MTLSize groups = MTLSizeMake(tgSize, 1, 1);
    [encoder dispatchThreads:threads threadsPerThreadgroup:groups];
    [encoder endEncoding];
    [cmdBuf commit];
    [cmdBuf waitUntilCompleted];
    return numGroups;
}

// --- Context lifecycle ---

int metal_is_available(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        return (device != nil) ? 1 : 0;
    }
}

MetalContext* metal_init(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return NULL;

        MetalContext* ctx = (MetalContext*)calloc(1, sizeof(MetalContext));
        ctx->device = device;
        ctx->commandQueue = [device newCommandQueue];

        // Load compute shaders from source embedded as a string.
        // In production, this would load from a .metallib file.
        // For now, we compile shaders at runtime from source.
        NSString* shaderPath = [[NSBundle mainBundle] pathForResource:@"metal_shaders"
                                                              ofType:@"metal"];
        NSError* error = nil;

        // Try loading from the .metal source file next to the binary
        NSString* execPath = [[NSProcessInfo processInfo] arguments][0];
        NSString* execDir = [execPath stringByDeletingLastPathComponent];
        NSString* metalSrc = [NSString stringWithContentsOfFile:
            [execDir stringByAppendingPathComponent:@"metal_shaders.metal"]
                                                      encoding:NSUTF8StringEncoding
                                                         error:&error];

        if (!metalSrc) {
            // Fallback: compile from embedded source
            metalSrc = @""
                "#include <metal_stdlib>\n"
                "using namespace metal;\n"
                "\n"
                "kernel void elementwise_add(device const float* a [[buffer(0)]],\n"
                "                            device const float* b [[buffer(1)]],\n"
                "                            device float* result [[buffer(2)]],\n"
                "                            device const int* count [[buffer(3)]],\n"
                "                            uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = a[id] + b[id];\n"
                "}\n"
                "\n"
                "kernel void elementwise_sub(device const float* a [[buffer(0)]],\n"
                "                            device const float* b [[buffer(1)]],\n"
                "                            device float* result [[buffer(2)]],\n"
                "                            device const int* count [[buffer(3)]],\n"
                "                            uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = a[id] - b[id];\n"
                "}\n"
                "\n"
                "kernel void elementwise_mul(device const float* a [[buffer(0)]],\n"
                "                            device const float* b [[buffer(1)]],\n"
                "                            device float* result [[buffer(2)]],\n"
                "                            device const int* count [[buffer(3)]],\n"
                "                            uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = a[id] * b[id];\n"
                "}\n"
                "\n"
                "kernel void elementwise_div(device const float* a [[buffer(0)]],\n"
                "                            device const float* b [[buffer(1)]],\n"
                "                            device float* result [[buffer(2)]],\n"
                "                            device const int* count [[buffer(3)]],\n"
                "                            uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = a[id] / b[id];\n"
                "}\n"
                "\n"
                "kernel void scalar_mul(device const float* a [[buffer(0)]],\n"
                "                       device float* result [[buffer(1)]],\n"
                "                       device const float* scalar [[buffer(2)]],\n"
                "                       device const int* count [[buffer(3)]],\n"
                "                       uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = a[id] * (*scalar);\n"
                "}\n"
                "\n"
                "kernel void scalar_add(device const float* a [[buffer(0)]],\n"
                "                       device float* result [[buffer(1)]],\n"
                "                       device const float* scalar [[buffer(2)]],\n"
                "                       device const int* count [[buffer(3)]],\n"
                "                       uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = a[id] + (*scalar);\n"
                "}\n"
                "\n"
                "kernel void metal_exp(device const float* a [[buffer(0)]],\n"
                "                      device const float* dummy [[buffer(1)]],\n"
                "                      device float* result [[buffer(2)]],\n"
                "                      device const int* count [[buffer(3)]],\n"
                "                      uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = exp(a[id]);\n"
                "}\n"
                "\n"
                "kernel void metal_log(device const float* a [[buffer(0)]],\n"
                "                      device const float* dummy [[buffer(1)]],\n"
                "                      device float* result [[buffer(2)]],\n"
                "                      device const int* count [[buffer(3)]],\n"
                "                      uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = log(a[id]);\n"
                "}\n"
                "\n"
                "kernel void metal_sqrt(device const float* a [[buffer(0)]],\n"
                "                       device const float* dummy [[buffer(1)]],\n"
                "                       device float* result [[buffer(2)]],\n"
                "                       device const int* count [[buffer(3)]],\n"
                "                       uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = sqrt(a[id]);\n"
                "}\n"
                "\n"
                "kernel void metal_abs(device const float* a [[buffer(0)]],\n"
                "                      device const float* dummy [[buffer(1)]],\n"
                "                      device float* result [[buffer(2)]],\n"
                "                      device const int* count [[buffer(3)]],\n"
                "                      uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = abs(a[id]);\n"
                "}\n"
                "\n"
                "kernel void metal_relu(device const float* a [[buffer(0)]],\n"
                "                       device const float* dummy [[buffer(1)]],\n"
                "                       device float* result [[buffer(2)]],\n"
                "                       device const int* count [[buffer(3)]],\n"
                "                       uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = max(a[id], 0.0f);\n"
                "}\n"
                "\n"
                "kernel void metal_sigmoid(device const float* a [[buffer(0)]],\n"
                "                          device const float* dummy [[buffer(1)]],\n"
                "                          device float* result [[buffer(2)]],\n"
                "                          device const int* count [[buffer(3)]],\n"
                "                          uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = 1.0f / (1.0f + exp(-a[id]));\n"
                "}\n"
                "\n"
                "kernel void metal_tanh(device const float* a [[buffer(0)]],\n"
                "                       device const float* dummy [[buffer(1)]],\n"
                "                       device float* result [[buffer(2)]],\n"
                "                       device const int* count [[buffer(3)]],\n"
                "                       uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = tanh(a[id]);\n"
                "}\n"
                "\n"
                "kernel void metal_clamp(device const float* a [[buffer(0)]],\n"
                "                        device float* result [[buffer(1)]],\n"
                "                        device const float* params [[buffer(2)]],\n"
                "                        device const int* count [[buffer(3)]],\n"
                "                        uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = clamp(a[id], params[0], params[1]);\n"
                "}\n"
                "\n"
                "kernel void metal_fused_mul_add(device const float* a [[buffer(0)]],\n"
                "                               device const float* b [[buffer(1)]],\n"
                "                               device float* result [[buffer(2)]],\n"
                "                               device const int* count [[buffer(3)]],\n"
                "                               uint id [[thread_position_in_grid]]) {\n"
                "    // c is packed after b: b has count elements, c starts at b+count\n"
                "    if ((int)id < *count) result[id] = fma(a[id], b[id], b[*count + id]);\n"
                "}\n"
                "\n"
                "kernel void metal_leaky_relu(device const float* a [[buffer(0)]],\n"
                "                             device float* result [[buffer(1)]],\n"
                "                             device const float* alpha [[buffer(2)]],\n"
                "                             device const int* count [[buffer(3)]],\n"
                "                             uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = a[id] > 0 ? a[id] : (*alpha) * a[id];\n"
                "}\n"
                "\n"
                "kernel void metal_elu(device const float* a [[buffer(0)]],\n"
                "                      device float* result [[buffer(1)]],\n"
                "                      device const float* alpha [[buffer(2)]],\n"
                "                      device const int* count [[buffer(3)]],\n"
                "                      uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = a[id] > 0 ? a[id] : (*alpha) * (exp(a[id]) - 1.0f);\n"
                "}\n"
                "\n"
                "kernel void metal_gelu(device const float* a [[buffer(0)]],\n"
                "                       device const float* dummy [[buffer(1)]],\n"
                "                       device float* result [[buffer(2)]],\n"
                "                       device const int* count [[buffer(3)]],\n"
                "                       uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) {\n"
                "        float x = a[id];\n"
                "        float k = 0.7978845608f;\n"  // sqrt(2/pi)
                "        result[id] = 0.5f * x * (1.0f + tanh(k * (x + 0.044715f * x * x * x)));\n"
                "    }\n"
                "}\n"
                "\n"
                "kernel void metal_swish(device const float* a [[buffer(0)]],\n"
                "                        device const float* dummy [[buffer(1)]],\n"
                "                        device float* result [[buffer(2)]],\n"
                "                        device const int* count [[buffer(3)]],\n"
                "                        uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = a[id] / (1.0f + exp(-a[id]));\n"
                "}\n"
                "\n"
                "kernel void metal_relu_grad(device const float* x [[buffer(0)]],\n"
                "                            device const float* grad [[buffer(1)]],\n"
                "                            device float* result [[buffer(2)]],\n"
                "                            device const int* count [[buffer(3)]],\n"
                "                            uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = x[id] > 0 ? grad[id] : 0.0f;\n"
                "}\n"
                "\n"
                "kernel void metal_sigmoid_grad(device const float* out [[buffer(0)]],\n"
                "                               device const float* grad [[buffer(1)]],\n"
                "                               device float* result [[buffer(2)]],\n"
                "                               device const int* count [[buffer(3)]],\n"
                "                               uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = grad[id] * out[id] * (1.0f - out[id]);\n"
                "}\n"
                "\n"
                "kernel void metal_tanh_grad(device const float* out [[buffer(0)]],\n"
                "                            device const float* grad [[buffer(1)]],\n"
                "                            device float* result [[buffer(2)]],\n"
                "                            device const int* count [[buffer(3)]],\n"
                "                            uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = grad[id] * (1.0f - out[id] * out[id]);\n"
                "}\n"
                "\n"
                "kernel void metal_pow(device const float* a [[buffer(0)]],\n"
                "                      device float* result [[buffer(1)]],\n"
                "                      device const float* exp_val [[buffer(2)]],\n"
                "                      device const int* count [[buffer(3)]],\n"
                "                      uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = pow(a[id], *exp_val);\n"
                "}\n"
                "\n"
                "kernel void metal_sign(device const float* a [[buffer(0)]],\n"
                "                       device const float* dummy [[buffer(1)]],\n"
                "                       device float* result [[buffer(2)]],\n"
                "                       device const int* count [[buffer(3)]],\n"
                "                       uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = a[id] > 0 ? 1.0f : (a[id] < 0 ? -1.0f : 0.0f);\n"
                "}\n"
                "\n"
                "kernel void metal_threshold(device const float* a [[buffer(0)]],\n"
                "                            device float* result [[buffer(1)]],\n"
                "                            device const float* params [[buffer(2)]],\n"
                "                            device const int* count [[buffer(3)]],\n"
                "                            uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = a[id] > params[0] ? a[id] : params[1];\n"
                "}\n"
                "\n"
                "// --- Parallel reduction kernels ---\n"
                "// Each threadgroup reduces to a single value using shared memory.\n"
                "// The result buffer has one element per threadgroup (partial results).\n"
                "\n"
                "kernel void reduce_sum(device const float* input [[buffer(0)]],\n"
                "                       device float* partials [[buffer(1)]],\n"
                "                       device const int* count [[buffer(2)]],\n"
                "                       threadgroup float* shared [[threadgroup(0)]],\n"
                "                       uint gid [[thread_position_in_grid]],\n"
                "                       uint lid [[thread_position_in_threadgroup]],\n"
                "                       uint tgSize [[threads_per_threadgroup]],\n"
                "                       uint tgid [[threadgroup_position_in_grid]]) {\n"
                "    shared[lid] = (int)gid < *count ? input[gid] : 0.0f;\n"
                "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "    for (uint s = tgSize / 2; s > 0; s >>= 1) {\n"
                "        if (lid < s) shared[lid] += shared[lid + s];\n"
                "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "    }\n"
                "    if (lid == 0) partials[tgid] = shared[0];\n"
                "}\n"
                "\n"
                "kernel void reduce_max(device const float* input [[buffer(0)]],\n"
                "                       device float* partials [[buffer(1)]],\n"
                "                       device const int* count [[buffer(2)]],\n"
                "                       threadgroup float* shared [[threadgroup(0)]],\n"
                "                       uint gid [[thread_position_in_grid]],\n"
                "                       uint lid [[thread_position_in_threadgroup]],\n"
                "                       uint tgSize [[threads_per_threadgroup]],\n"
                "                       uint tgid [[threadgroup_position_in_grid]]) {\n"
                "    shared[lid] = (int)gid < *count ? input[gid] : -INFINITY;\n"
                "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "    for (uint s = tgSize / 2; s > 0; s >>= 1) {\n"
                "        if (lid < s && shared[lid + s] > shared[lid]) shared[lid] = shared[lid + s];\n"
                "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "    }\n"
                "    if (lid == 0) partials[tgid] = shared[0];\n"
                "}\n"
                "\n"
                "kernel void reduce_min(device const float* input [[buffer(0)]],\n"
                "                       device float* partials [[buffer(1)]],\n"
                "                       device const int* count [[buffer(2)]],\n"
                "                       threadgroup float* shared [[threadgroup(0)]],\n"
                "                       uint gid [[thread_position_in_grid]],\n"
                "                       uint lid [[thread_position_in_threadgroup]],\n"
                "                       uint tgSize [[threads_per_threadgroup]],\n"
                "                       uint tgid [[threadgroup_position_in_grid]]) {\n"
                "    shared[lid] = (int)gid < *count ? input[gid] : INFINITY;\n"
                "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "    for (uint s = tgSize / 2; s > 0; s >>= 1) {\n"
                "        if (lid < s && shared[lid + s] < shared[lid]) shared[lid] = shared[lid + s];\n"
                "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "    }\n"
                "    if (lid == 0) partials[tgid] = shared[0];\n"
                "}\n"
                "\n"
                "kernel void reduce_sum_sq(device const float* input [[buffer(0)]],\n"
                "                          device float* partials [[buffer(1)]],\n"
                "                          device const int* count [[buffer(2)]],\n"
                "                          threadgroup float* shared [[threadgroup(0)]],\n"
                "                          uint gid [[thread_position_in_grid]],\n"
                "                          uint lid [[thread_position_in_threadgroup]],\n"
                "                          uint tgSize [[threads_per_threadgroup]],\n"
                "                          uint tgid [[threadgroup_position_in_grid]]) {\n"
                "    float v = (int)gid < *count ? input[gid] : 0.0f;\n"
                "    shared[lid] = v * v;\n"
                "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "    for (uint s = tgSize / 2; s > 0; s >>= 1) {\n"
                "        if (lid < s) shared[lid] += shared[lid + s];\n"
                "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "    }\n"
                "    if (lid == 0) partials[tgid] = shared[0];\n"
                "}\n"
                "\n"
                "// GPU normalize: result[i] = a[i] / scalar (buffer 2 holds the scalar)\n"
                "kernel void gpu_normalize(device const float* a [[buffer(0)]],\n"
                "                          device float* result [[buffer(1)]],\n"
                "                          device const float* scalar [[buffer(2)]],\n"
                "                          device const int* count [[buffer(3)]],\n"
                "                          uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) {\n"
                "        float s = *scalar;\n"
                "        result[id] = s == 0.0f ? 0.0f : a[id] / s;\n"
                "    }\n"
                "}\n"
                "\n"
                "// GPU softmax step 1: result[i] = exp(a[i] - scalar) where scalar = max(a)\n"
                "kernel void softmax_exp(device const float* a [[buffer(0)]],\n"
                "                        device float* result [[buffer(1)]],\n"
                "                        device const float* max_val [[buffer(2)]],\n"
                "                        device const int* count [[buffer(3)]],\n"
                "                        uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = exp(a[id] - *max_val);\n"
                "}\n"
                "\n"
                "// GPU scalar divide: result[i] = a[i] / scalar\n"
                "kernel void scalar_div(device const float* a [[buffer(0)]],\n"
                "                       device float* result [[buffer(1)]],\n"
                "                       device const float* scalar [[buffer(2)]],\n"
                "                       device const int* count [[buffer(3)]],\n"
                "                       uint id [[thread_position_in_grid]]) {\n"
                "    if ((int)id < *count) result[id] = a[id] / (*scalar);\n"
                "}\n";
        }

        ctx->library = [device newLibraryWithSource:metalSrc options:nil error:&error];
        if (!ctx->library) {
            free(ctx);
            return NULL;
        }

        // Create pipeline states
        ctx->addPipeline = createPipeline(ctx, @"elementwise_add");
        ctx->subPipeline = createPipeline(ctx, @"elementwise_sub");
        ctx->mulPipeline = createPipeline(ctx, @"elementwise_mul");
        ctx->divPipeline = createPipeline(ctx, @"elementwise_div");
        ctx->scalarMulPipeline = createPipeline(ctx, @"scalar_mul");
        ctx->scalarAddPipeline = createPipeline(ctx, @"scalar_add");
        ctx->expPipeline = createPipeline(ctx, @"metal_exp");
        ctx->logPipeline = createPipeline(ctx, @"metal_log");
        ctx->sqrtPipeline = createPipeline(ctx, @"metal_sqrt");
        ctx->absPipeline = createPipeline(ctx, @"metal_abs");
        ctx->reluPipeline = createPipeline(ctx, @"metal_relu");
        ctx->sigmoidPipeline = createPipeline(ctx, @"metal_sigmoid");
        ctx->tanhPipeline = createPipeline(ctx, @"metal_tanh");
        ctx->clampPipeline = createPipeline(ctx, @"metal_clamp");
        ctx->fusedMulAddPipeline = createPipeline(ctx, @"metal_fused_mul_add");
        ctx->leakyReluPipeline = createPipeline(ctx, @"metal_leaky_relu");
        ctx->eluPipeline = createPipeline(ctx, @"metal_elu");
        ctx->geluPipeline = createPipeline(ctx, @"metal_gelu");
        ctx->swishPipeline = createPipeline(ctx, @"metal_swish");
        ctx->reluGradPipeline = createPipeline(ctx, @"metal_relu_grad");
        ctx->sigmoidGradPipeline = createPipeline(ctx, @"metal_sigmoid_grad");
        ctx->tanhGradPipeline = createPipeline(ctx, @"metal_tanh_grad");
        ctx->powPipeline = createPipeline(ctx, @"metal_pow");
        ctx->signPipeline = createPipeline(ctx, @"metal_sign");
        ctx->thresholdPipeline = createPipeline(ctx, @"metal_threshold");
        ctx->reduceSumPipeline = createPipeline(ctx, @"reduce_sum");
        ctx->reduceMaxPipeline = createPipeline(ctx, @"reduce_max");
        ctx->reduceMinPipeline = createPipeline(ctx, @"reduce_min");
        ctx->reduceSumSqPipeline = createPipeline(ctx, @"reduce_sum_sq");
        ctx->normalizePipeline = createPipeline(ctx, @"gpu_normalize");
        ctx->softmaxExpPipeline = createPipeline(ctx, @"softmax_exp");
        ctx->scalarDivPipeline = createPipeline(ctx, @"scalar_div");

        return ctx;
    }
}

void metal_destroy(MetalContext* ctx) {
    if (ctx) {
        // ARC handles release of Objective-C objects.
        free(ctx);
    }
}

// --- Device info ---

char* metal_device_name(MetalContext* ctx) {
    @autoreleasepool {
        NSString* name = ctx->device.name;
        return strdup([name UTF8String]);
    }
}

int metal_device_count(void) {
    @autoreleasepool {
        // On macOS, we can enumerate Metal devices.
        NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices();
        if (devices) return (int)[devices count];
        // On iOS/tvOS, only the default device.
        return metal_is_available() ? 1 : 0;
    }
}

uint64_t metal_memory_total(MetalContext* ctx) {
    return (uint64_t)ctx->device.recommendedMaxWorkingSetSize;
}

uint64_t metal_memory_used(MetalContext* ctx) {
    return (uint64_t)ctx->device.currentAllocatedSize;
}

// --- Memory management ---

void* metal_alloc(MetalContext* ctx, int count) {
    NSUInteger bytes = (NSUInteger)count * sizeof(float);
    id<MTLBuffer> buffer = [ctx->device newBufferWithLength:bytes
                                                    options:MTLResourceStorageModeShared];
    // Zero the buffer
    memset(buffer.contents, 0, bytes);
    return (__bridge_retained void*)buffer;
}

void metal_free(void* buffer) {
    if (buffer) {
        // Transfer ownership back to ARC for release.
        id<MTLBuffer> mtlBuf = (__bridge_transfer id<MTLBuffer>)buffer;
        mtlBuf = nil; // ARC releases
    }
}

void metal_copy_to_device(MetalContext* ctx, void* dst, const float* src, int count) {
    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)dst;
    memcpy(buffer.contents, src, (size_t)count * sizeof(float));
}

void metal_copy_from_device(MetalContext* ctx, float* dst, const void* src, int count) {
    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)src;
    memcpy(dst, buffer.contents, (size_t)count * sizeof(float));
}

// --- Compute operations ---

void metal_matmul(MetalContext* ctx,
                  const void* a, const void* b, void* result,
                  int m, int k, int n) {
    @autoreleasepool {
        id<MTLBuffer> aBuf = (__bridge id<MTLBuffer>)a;
        id<MTLBuffer> bBuf = (__bridge id<MTLBuffer>)b;
        id<MTLBuffer> rBuf = (__bridge id<MTLBuffer>)result;

        // Use MPS for matrix multiplication
        MPSMatrixDescriptor* aDesc = [MPSMatrixDescriptor
            matrixDescriptorWithRows:m columns:k rowBytes:k * sizeof(float)
                           dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* bDesc = [MPSMatrixDescriptor
            matrixDescriptorWithRows:k columns:n rowBytes:n * sizeof(float)
                           dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor* rDesc = [MPSMatrixDescriptor
            matrixDescriptorWithRows:m columns:n rowBytes:n * sizeof(float)
                           dataType:MPSDataTypeFloat32];

        MPSMatrix* matA = [[MPSMatrix alloc] initWithBuffer:aBuf descriptor:aDesc];
        MPSMatrix* matB = [[MPSMatrix alloc] initWithBuffer:bBuf descriptor:bDesc];
        MPSMatrix* matR = [[MPSMatrix alloc] initWithBuffer:rBuf descriptor:rDesc];

        MPSMatrixMultiplication* mmul = [[MPSMatrixMultiplication alloc]
            initWithDevice:ctx->device
              transposeLeft:NO transposeRight:NO
                  resultRows:m resultColumns:n
                interiorColumns:k alpha:1.0 beta:0.0];

        id<MTLCommandBuffer> cmdBuf = [ctx->commandQueue commandBuffer];
        [mmul encodeToCommandBuffer:cmdBuf leftMatrix:matA rightMatrix:matB resultMatrix:matR];
        [cmdBuf commit];
        [cmdBuf waitUntilCompleted];
    }
}

void metal_elementwise_add(MetalContext* ctx, const void* a, const void* b, void* result, int count) {
    dispatchElementwise(ctx, ctx->addPipeline, a, b, result, count);
}

void metal_elementwise_sub(MetalContext* ctx, const void* a, const void* b, void* result, int count) {
    dispatchElementwise(ctx, ctx->subPipeline, a, b, result, count);
}

void metal_elementwise_mul(MetalContext* ctx, const void* a, const void* b, void* result, int count) {
    dispatchElementwise(ctx, ctx->mulPipeline, a, b, result, count);
}

void metal_elementwise_div(MetalContext* ctx, const void* a, const void* b, void* result, int count) {
    dispatchElementwise(ctx, ctx->divPipeline, a, b, result, count);
}

void metal_scalar_mul(MetalContext* ctx, const void* a, float s, void* result, int count) {
    dispatchScalar(ctx, ctx->scalarMulPipeline, a, s, result, count);
}

void metal_scalar_add(MetalContext* ctx, const void* a, float s, void* result, int count) {
    dispatchScalar(ctx, ctx->scalarAddPipeline, a, s, result, count);
}

void metal_exp(MetalContext* ctx, const void* a, void* result, int count) {
    dispatchElementwise(ctx, ctx->expPipeline, a, NULL, result, count);
}

void metal_log(MetalContext* ctx, const void* a, void* result, int count) {
    dispatchElementwise(ctx, ctx->logPipeline, a, NULL, result, count);
}

void metal_sqrt(MetalContext* ctx, const void* a, void* result, int count) {
    dispatchElementwise(ctx, ctx->sqrtPipeline, a, NULL, result, count);
}

void metal_abs(MetalContext* ctx, const void* a, void* result, int count) {
    dispatchElementwise(ctx, ctx->absPipeline, a, NULL, result, count);
}

// --- Reductions (GPU parallel reduction with threadgroup shared memory) ---

// Helper: perform GPU parallel reduction, then finalize partials on CPU.
static float reduceWithPipeline(MetalContext* ctx,
                                 id<MTLComputePipelineState> pipeline,
                                 const void* input, int count,
                                 float identity, int isMax) {
    if (count == 0) return identity;

    NSUInteger tgSize = pipeline.maxTotalThreadsPerThreadgroup;
    if (tgSize > 256) tgSize = 256;
    int numGroups = (count + (int)tgSize - 1) / (int)tgSize;

    // Allocate partials buffer (one float per threadgroup)
    id<MTLBuffer> partialsBuf = [ctx->device newBufferWithLength:numGroups * sizeof(float)
                                                          options:MTLResourceStorageModeShared];
    void* partialsPtr = (__bridge_retained void*)partialsBuf;

    dispatchReduction(ctx, pipeline, input, partialsPtr, count);

    // Final reduction over partials on CPU
    const float* partials = (const float*)partialsBuf.contents;
    float result = partials[0];
    for (int i = 1; i < numGroups; i++) {
        if (isMax == 1) {
            if (partials[i] > result) result = partials[i];
        } else if (isMax == -1) {
            if (partials[i] < result) result = partials[i];
        } else {
            result += partials[i];
        }
    }

    // Release partials buffer
    id<MTLBuffer> unused __attribute__((unused)) = (__bridge_transfer id<MTLBuffer>)partialsPtr;
    return result;
}

void metal_sum(MetalContext* ctx, const void* a, void* result, int count) {
    float val = reduceWithPipeline(ctx, ctx->reduceSumPipeline, a, count, 0.0f, 0);
    id<MTLBuffer> rBuf = (__bridge id<MTLBuffer>)result;
    *(float*)rBuf.contents = val;
}

void metal_max(MetalContext* ctx, const void* a, void* result, int count) {
    float val = reduceWithPipeline(ctx, ctx->reduceMaxPipeline, a, count, -INFINITY, 1);
    id<MTLBuffer> rBuf = (__bridge id<MTLBuffer>)result;
    *(float*)rBuf.contents = val;
}

void metal_min(MetalContext* ctx, const void* a, void* result, int count) {
    float val = reduceWithPipeline(ctx, ctx->reduceMinPipeline, a, count, INFINITY, -1);
    id<MTLBuffer> rBuf = (__bridge id<MTLBuffer>)result;
    *(float*)rBuf.contents = val;
}

void metal_normalize(MetalContext* ctx, const void* a, void* result, int count) {
    if (!ctx->normalizePipeline || count == 0) return;

    // Step 1: GPU reduce_sum to get the total
    float sum = reduceWithPipeline(ctx, ctx->reduceSumPipeline, a, count, 0.0f, 0);

    // Step 2: GPU scalar divide — result[i] = a[i] / sum
    id<MTLCommandBuffer> cmdBuf = [ctx->commandQueue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [cmdBuf computeCommandEncoder];
    [encoder setComputePipelineState:ctx->normalizePipeline];
    [encoder setBuffer:(__bridge id<MTLBuffer>)a offset:0 atIndex:0];
    [encoder setBuffer:(__bridge id<MTLBuffer>)result offset:0 atIndex:1];
    id<MTLBuffer> scalarBuf = [ctx->device newBufferWithBytes:&sum
                                                        length:sizeof(float)
                                                       options:MTLResourceStorageModeShared];
    [encoder setBuffer:scalarBuf offset:0 atIndex:2];
    id<MTLBuffer> countBuf = [ctx->device newBufferWithBytes:&count
                                                       length:sizeof(int)
                                                      options:MTLResourceStorageModeShared];
    [encoder setBuffer:countBuf offset:0 atIndex:3];
    NSUInteger tgSize = ctx->normalizePipeline.maxTotalThreadsPerThreadgroup;
    if (tgSize > (NSUInteger)count) tgSize = (NSUInteger)count;
    [encoder dispatchThreads:MTLSizeMake((NSUInteger)count, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
    [encoder endEncoding];
    [cmdBuf commit];
    [cmdBuf waitUntilCompleted];
}

void metal_softmax(MetalContext* ctx, const void* a, void* result, int count) {
    if (!ctx->softmaxExpPipeline || !ctx->scalarDivPipeline || count == 0) return;

    // Step 1: GPU reduce_max to get max(a)
    float maxVal = reduceWithPipeline(ctx, ctx->reduceMaxPipeline, a, count, -INFINITY, 1);

    // Step 2: GPU softmax_exp — result[i] = exp(a[i] - max)
    id<MTLCommandBuffer> cmdBuf1 = [ctx->commandQueue commandBuffer];
    id<MTLComputeCommandEncoder> enc1 = [cmdBuf1 computeCommandEncoder];
    [enc1 setComputePipelineState:ctx->softmaxExpPipeline];
    [enc1 setBuffer:(__bridge id<MTLBuffer>)a offset:0 atIndex:0];
    [enc1 setBuffer:(__bridge id<MTLBuffer>)result offset:0 atIndex:1];
    id<MTLBuffer> maxBuf = [ctx->device newBufferWithBytes:&maxVal
                                                     length:sizeof(float)
                                                    options:MTLResourceStorageModeShared];
    [enc1 setBuffer:maxBuf offset:0 atIndex:2];
    id<MTLBuffer> countBuf1 = [ctx->device newBufferWithBytes:&count
                                                        length:sizeof(int)
                                                       options:MTLResourceStorageModeShared];
    [enc1 setBuffer:countBuf1 offset:0 atIndex:3];
    NSUInteger tgSize = ctx->softmaxExpPipeline.maxTotalThreadsPerThreadgroup;
    if (tgSize > (NSUInteger)count) tgSize = (NSUInteger)count;
    [enc1 dispatchThreads:MTLSizeMake((NSUInteger)count, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
    [enc1 endEncoding];
    [cmdBuf1 commit];
    [cmdBuf1 waitUntilCompleted];

    // Step 3: GPU reduce_sum on result (the exp values)
    float expSum = reduceWithPipeline(ctx, ctx->reduceSumPipeline, result, count, 0.0f, 0);

    // Step 4: GPU scalar_div — result[i] = result[i] / expSum
    id<MTLCommandBuffer> cmdBuf2 = [ctx->commandQueue commandBuffer];
    id<MTLComputeCommandEncoder> enc2 = [cmdBuf2 computeCommandEncoder];
    [enc2 setComputePipelineState:ctx->scalarDivPipeline];
    [enc2 setBuffer:(__bridge id<MTLBuffer>)result offset:0 atIndex:0];
    [enc2 setBuffer:(__bridge id<MTLBuffer>)result offset:0 atIndex:1];
    id<MTLBuffer> sumBuf = [ctx->device newBufferWithBytes:&expSum
                                                     length:sizeof(float)
                                                    options:MTLResourceStorageModeShared];
    [enc2 setBuffer:sumBuf offset:0 atIndex:2];
    id<MTLBuffer> countBuf2 = [ctx->device newBufferWithBytes:&count
                                                        length:sizeof(int)
                                                       options:MTLResourceStorageModeShared];
    [enc2 setBuffer:countBuf2 offset:0 atIndex:3];
    tgSize = ctx->scalarDivPipeline.maxTotalThreadsPerThreadgroup;
    if (tgSize > (NSUInteger)count) tgSize = (NSUInteger)count;
    [enc2 dispatchThreads:MTLSizeMake((NSUInteger)count, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
    [enc2 endEncoding];
    [cmdBuf2 commit];
    [cmdBuf2 waitUntilCompleted];
}

// --- Activation / ML kernel operations ---

void metal_relu(MetalContext* ctx, const void* a, void* result, int count) {
    dispatchElementwise(ctx, ctx->reluPipeline, a, NULL, result, count);
}

void metal_sigmoid(MetalContext* ctx, const void* a, void* result, int count) {
    dispatchElementwise(ctx, ctx->sigmoidPipeline, a, NULL, result, count);
}

void metal_tanh(MetalContext* ctx, const void* a, void* result, int count) {
    dispatchElementwise(ctx, ctx->tanhPipeline, a, NULL, result, count);
}

void metal_clamp(MetalContext* ctx, const void* a, float min_val, float max_val, void* result, int count) {
    if (!ctx->clampPipeline || count == 0) return;

    float params[2] = {min_val, max_val};
    id<MTLCommandBuffer> cmdBuf = [ctx->commandQueue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [cmdBuf computeCommandEncoder];
    [encoder setComputePipelineState:ctx->clampPipeline];
    [encoder setBuffer:(__bridge id<MTLBuffer>)a offset:0 atIndex:0];
    [encoder setBuffer:(__bridge id<MTLBuffer>)result offset:0 atIndex:1];

    id<MTLBuffer> paramBuf = [ctx->device newBufferWithBytes:params
                                                       length:sizeof(params)
                                                      options:MTLResourceStorageModeShared];
    [encoder setBuffer:paramBuf offset:0 atIndex:2];

    id<MTLBuffer> countBuf = [ctx->device newBufferWithBytes:&count
                                                       length:sizeof(int)
                                                      options:MTLResourceStorageModeShared];
    [encoder setBuffer:countBuf offset:0 atIndex:3];

    NSUInteger threadGroupSize = ctx->clampPipeline.maxTotalThreadsPerThreadgroup;
    if (threadGroupSize > (NSUInteger)count) threadGroupSize = (NSUInteger)count;
    MTLSize threads = MTLSizeMake((NSUInteger)count, 1, 1);
    MTLSize groups = MTLSizeMake(threadGroupSize, 1, 1);
    [encoder dispatchThreads:threads threadsPerThreadgroup:groups];
    [encoder endEncoding];
    [cmdBuf commit];
    [cmdBuf waitUntilCompleted];
}

void metal_fused_mul_add(MetalContext* ctx, const void* a, const void* b, const void* c, void* result, int count) {
    if (!ctx->fusedMulAddPipeline || count == 0) return;

    // Pack b and c into a single buffer for the shader
    id<MTLBuffer> bBuf = (__bridge id<MTLBuffer>)b;
    id<MTLBuffer> cBuf = (__bridge id<MTLBuffer>)c;
    NSUInteger bytes = (NSUInteger)count * sizeof(float);
    id<MTLBuffer> bcBuf = [ctx->device newBufferWithLength:bytes * 2
                                                    options:MTLResourceStorageModeShared];
    memcpy(bcBuf.contents, bBuf.contents, bytes);
    memcpy((char*)bcBuf.contents + bytes, cBuf.contents, bytes);

    id<MTLCommandBuffer> cmdBuf = [ctx->commandQueue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [cmdBuf computeCommandEncoder];
    [encoder setComputePipelineState:ctx->fusedMulAddPipeline];
    [encoder setBuffer:(__bridge id<MTLBuffer>)a offset:0 atIndex:0];
    [encoder setBuffer:bcBuf offset:0 atIndex:1];
    [encoder setBuffer:(__bridge id<MTLBuffer>)result offset:0 atIndex:2];

    id<MTLBuffer> countBuf = [ctx->device newBufferWithBytes:&count
                                                       length:sizeof(int)
                                                      options:MTLResourceStorageModeShared];
    [encoder setBuffer:countBuf offset:0 atIndex:3];

    NSUInteger threadGroupSize = ctx->fusedMulAddPipeline.maxTotalThreadsPerThreadgroup;
    if (threadGroupSize > (NSUInteger)count) threadGroupSize = (NSUInteger)count;
    MTLSize threads = MTLSizeMake((NSUInteger)count, 1, 1);
    MTLSize groups = MTLSizeMake(threadGroupSize, 1, 1);
    [encoder dispatchThreads:threads threadsPerThreadgroup:groups];
    [encoder endEncoding];
    [cmdBuf commit];
    [cmdBuf waitUntilCompleted];
}

void metal_sum_squares(MetalContext* ctx, const void* a, void* result, int count) {
    float val = reduceWithPipeline(ctx, ctx->reduceSumSqPipeline, a, count, 0.0f, 0);
    id<MTLBuffer> rBuf = (__bridge id<MTLBuffer>)result;
    *(float*)rBuf.contents = val;
}

void metal_leaky_relu(MetalContext* ctx, const void* a, float alpha, void* result, int count) {
    dispatchScalar(ctx, ctx->leakyReluPipeline, a, alpha, result, count);
}

void metal_elu(MetalContext* ctx, const void* a, float alpha, void* result, int count) {
    dispatchScalar(ctx, ctx->eluPipeline, a, alpha, result, count);
}

void metal_gelu(MetalContext* ctx, const void* a, void* result, int count) {
    dispatchElementwise(ctx, ctx->geluPipeline, a, NULL, result, count);
}

void metal_swish(MetalContext* ctx, const void* a, void* result, int count) {
    dispatchElementwise(ctx, ctx->swishPipeline, a, NULL, result, count);
}

void metal_relu_grad(MetalContext* ctx, const void* x, const void* grad, void* result, int count) {
    dispatchElementwise(ctx, ctx->reluGradPipeline, x, grad, result, count);
}

void metal_sigmoid_grad(MetalContext* ctx, const void* out, const void* grad, void* result, int count) {
    dispatchElementwise(ctx, ctx->sigmoidGradPipeline, out, grad, result, count);
}

void metal_tanh_grad(MetalContext* ctx, const void* out, const void* grad, void* result, int count) {
    dispatchElementwise(ctx, ctx->tanhGradPipeline, out, grad, result, count);
}

void metal_pow(MetalContext* ctx, const void* a, float exp_val, void* result, int count) {
    dispatchScalar(ctx, ctx->powPipeline, a, exp_val, result, count);
}

void metal_sign(MetalContext* ctx, const void* a, void* result, int count) {
    dispatchElementwise(ctx, ctx->signPipeline, a, NULL, result, count);
}

void metal_threshold(MetalContext* ctx, const void* a, float threshold, float value, void* result, int count) {
    if (!ctx->thresholdPipeline || count == 0) return;

    float params[2] = {threshold, value};
    id<MTLCommandBuffer> cmdBuf = [ctx->commandQueue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [cmdBuf computeCommandEncoder];
    [encoder setComputePipelineState:ctx->thresholdPipeline];
    [encoder setBuffer:(__bridge id<MTLBuffer>)a offset:0 atIndex:0];
    [encoder setBuffer:(__bridge id<MTLBuffer>)result offset:0 atIndex:1];

    id<MTLBuffer> paramBuf = [ctx->device newBufferWithBytes:params
                                                       length:sizeof(params)
                                                      options:MTLResourceStorageModeShared];
    [encoder setBuffer:paramBuf offset:0 atIndex:2];

    id<MTLBuffer> countBuf = [ctx->device newBufferWithBytes:&count
                                                       length:sizeof(int)
                                                      options:MTLResourceStorageModeShared];
    [encoder setBuffer:countBuf offset:0 atIndex:3];

    NSUInteger threadGroupSize = ctx->thresholdPipeline.maxTotalThreadsPerThreadgroup;
    if (threadGroupSize > (NSUInteger)count) threadGroupSize = (NSUInteger)count;
    MTLSize threads = MTLSizeMake((NSUInteger)count, 1, 1);
    MTLSize groups = MTLSizeMake(threadGroupSize, 1, 1);
    [encoder dispatchThreads:threads threadsPerThreadgroup:groups];
    [encoder endEncoding];
    [cmdBuf commit];
    [cmdBuf waitUntilCompleted];
}
