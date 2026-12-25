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

// --- Reductions (CPU fallback for now — Metal reduction kernels are complex) ---

void metal_sum(MetalContext* ctx, const void* a, void* result, int count) {
    id<MTLBuffer> aBuf = (__bridge id<MTLBuffer>)a;
    id<MTLBuffer> rBuf = (__bridge id<MTLBuffer>)result;
    const float* data = (const float*)aBuf.contents;
    float sum = 0;
    for (int i = 0; i < count; i++) sum += data[i];
    float* out = (float*)rBuf.contents;
    *out = sum;
}

void metal_max(MetalContext* ctx, const void* a, void* result, int count) {
    id<MTLBuffer> aBuf = (__bridge id<MTLBuffer>)a;
    id<MTLBuffer> rBuf = (__bridge id<MTLBuffer>)result;
    const float* data = (const float*)aBuf.contents;
    float m = data[0];
    for (int i = 1; i < count; i++) if (data[i] > m) m = data[i];
    float* out = (float*)rBuf.contents;
    *out = m;
}

void metal_min(MetalContext* ctx, const void* a, void* result, int count) {
    id<MTLBuffer> aBuf = (__bridge id<MTLBuffer>)a;
    id<MTLBuffer> rBuf = (__bridge id<MTLBuffer>)result;
    const float* data = (const float*)aBuf.contents;
    float m = data[0];
    for (int i = 1; i < count; i++) if (data[i] < m) m = data[i];
    float* out = (float*)rBuf.contents;
    *out = m;
}

void metal_normalize(MetalContext* ctx, const void* a, void* result, int count) {
    id<MTLBuffer> aBuf = (__bridge id<MTLBuffer>)a;
    id<MTLBuffer> rBuf = (__bridge id<MTLBuffer>)result;
    const float* data = (const float*)aBuf.contents;
    float* out = (float*)rBuf.contents;
    float sum = 0;
    for (int i = 0; i < count; i++) sum += data[i];
    if (sum == 0) {
        memset(out, 0, (size_t)count * sizeof(float));
    } else {
        for (int i = 0; i < count; i++) out[i] = data[i] / sum;
    }
}

void metal_softmax(MetalContext* ctx, const void* a, void* result, int count) {
    id<MTLBuffer> aBuf = (__bridge id<MTLBuffer>)a;
    id<MTLBuffer> rBuf = (__bridge id<MTLBuffer>)result;
    const float* data = (const float*)aBuf.contents;
    float* out = (float*)rBuf.contents;
    // Find max for numerical stability
    float m = data[0];
    for (int i = 1; i < count; i++) if (data[i] > m) m = data[i];
    // Compute exp(x - max) and sum
    float sum = 0;
    for (int i = 0; i < count; i++) {
        out[i] = expf(data[i] - m);
        sum += out[i];
    }
    // Normalize
    for (int i = 0; i < count; i++) out[i] /= sum;
}
