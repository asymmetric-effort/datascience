// Metal stream implementation: operations are encoded into one command buffer
// and submitted together by mts_flush.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "stream_bridge.h"

#define MAX_DIMS 32

// These mirror the structs in stream.metal.
typedef struct { uint32_t op, aStep, bStep; float p0, p1; } MapArgs;
typedef struct { uint32_t op, count; } ReduceArgs;
typedef struct { uint32_t op, dim, inner; } AxisArgs;
typedef struct {
    uint32_t ndim, offset;
    uint32_t shape[MAX_DIMS], aStrides[MAX_DIMS], bStrides[MAX_DIMS];
} ViewArgs;

// Shared by all streams and immutable once mts_init succeeds.
static id<MTLDevice> gDevice;
static id<MTLCommandQueue> gQueue;
static id<MTLComputePipelineState> gUnary, gBinary, gReduce, gReduceAxis, gGather, gMulStrided;

@interface MTSStream : NSObject
@property(strong) id<MTLCommandBuffer> commands;
@property(strong) id<MTLComputeCommandEncoder> encoder;
@end
@implementation MTSStream
- (id<MTLCommandBuffer>)openCommands {
    if (!self.commands) self.commands = [gQueue commandBuffer];
    return self.commands;
}
// The encoder is serial: Metal runs its dispatches in order and tracks the
// dependencies between them.
- (id<MTLComputeCommandEncoder>)openEncoder {
    if (!self.encoder) self.encoder = [[self openCommands] computeCommandEncoder];
    return self.encoder;
}
- (void)endEncoder {
    [self.encoder endEncoding];
    self.encoder = nil;
}
@end

static char* message(NSString* text) { return strdup(text.UTF8String); }

static id<MTLBuffer> newBuffer(NSUInteger count) {
    return [gDevice newBufferWithLength:count * sizeof(float) options:MTLResourceStorageModeShared];
}

static void* handOver(id<MTLBuffer> buffer) { return (__bridge_retained void*)buffer; }

char* mts_init(const char* source) {
    @autoreleasepool {
        gDevice = MTLCreateSystemDefaultDevice();
        if (!gDevice) return message(@"no Metal device available");
        gQueue = [gDevice newCommandQueue];
        if (!gQueue) return message(@"cannot create a command queue");

        MTLCompileOptions* options = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        options.fastMathEnabled = NO; // superseded by mathMode in macOS 15
#pragma clang diagnostic pop
        NSError* error = nil;
        id<MTLLibrary> library = [gDevice newLibraryWithSource:@(source) options:options error:&error];
        if (!library) return message(error.localizedDescription ?: @"cannot compile kernels");

        NSArray<NSString*>* names = @[ @"map_unary", @"map_binary", @"reduce_groups",
                                       @"reduce_axis", @"gather", @"mul_strided" ];
        NSMutableArray<id<MTLComputePipelineState>>* built = [NSMutableArray array];
        for (NSString* name in names) {
            id<MTLFunction> function = [library newFunctionWithName:name];
            id<MTLComputePipelineState> pipeline =
                function ? [gDevice newComputePipelineStateWithFunction:function error:&error] : nil;
            if (!pipeline) return message([NSString stringWithFormat:@"cannot build kernel %@: %@", name, error]);
            [built addObject:pipeline];
        }
        gUnary = built[0]; gBinary = built[1]; gReduce = built[2];
        gReduceAxis = built[3]; gGather = built[4]; gMulStrided = built[5];
        return NULL;
    }
}

void* mts_open(void) { return (__bridge_retained void*)[MTSStream new]; }

void mts_close(void* stream) {
    @autoreleasepool {
        MTSStream* s = (__bridge_transfer MTSStream*)stream;
        [s endEncoder]; // Metal requires this even if the work is discarded.
        s.commands = nil;
    }
}

void* mts_upload(void* stream, const double* data, uint32_t count, int* overflow) {
    @autoreleasepool {
        id<MTLBuffer> buffer = newBuffer(count);
        if (!buffer) return NULL;
        float* out = (float*)buffer.contents;
        int bad = 0;
        for (uint32_t i = 0; i < count; i++) {
            out[i] = (float)data[i];
            bad |= isinf(out[i]) && !isinf(data[i]);
        }
        *overflow = bad;
        return handOver(buffer);
    }
}

void mts_download(const void* buffer, double* out, uint32_t count) {
    @autoreleasepool {
        const float* in = (const float*)((__bridge id<MTLBuffer>)buffer).contents;
        for (uint32_t i = 0; i < count; i++) out[i] = in[i];
    }
}

void mts_release(void* buffer) {
    // Command buffers retain what they use, so queued work is unaffected.
    if (buffer) CFRelease(buffer);
}

// Encodes one kernel over `count` threads: inputs, then the result, then args.
static void* encodeMap(void* stream, id<MTLComputePipelineState> pipeline, const void* a, const void* b,
                       const void* args, size_t argSize, uint32_t count) {
    @autoreleasepool {
        id<MTLBuffer> result = newBuffer(count);
        id<MTLComputeCommandEncoder> encoder = [(__bridge MTSStream*)stream openEncoder];
        if (!result || !encoder) return NULL;
        NSUInteger index = 0;
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:(__bridge id<MTLBuffer>)a offset:0 atIndex:index++];
        if (b) [encoder setBuffer:(__bridge id<MTLBuffer>)b offset:0 atIndex:index++];
        [encoder setBuffer:result offset:0 atIndex:index++];
        [encoder setBytes:args length:argSize atIndex:index];
        [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(MIN(pipeline.maxTotalThreadsPerThreadgroup, count), 1, 1)];
        return handOver(result);
    }
}

void* mts_unary(void* stream, const void* a, uint32_t count, uint32_t op, float p0, float p1) {
    MapArgs args = {op, 1, 1, p0, p1};
    return encodeMap(stream, gUnary, a, NULL, &args, sizeof(args), count);
}

void* mts_binary(void* stream, const void* a, uint32_t aCount, const void* b, uint32_t bCount, uint32_t op) {
    MapArgs args = {op, aCount > 1, bCount > 1, 0, 0};
    return encodeMap(stream, gBinary, a, b, &args, sizeof(args), MAX(aCount, bCount));
}

void* mts_reduce_axis(void* stream, const void* a, uint32_t outer, uint32_t dim, uint32_t inner, uint32_t op) {
    AxisArgs args = {op, dim, inner};
    return encodeMap(stream, gReduceAxis, a, NULL, &args, sizeof(args), outer * inner);
}

void* mts_gather(void* stream, const void* a, uint32_t offset, uint32_t ndim,
                 const uint32_t* shape, const uint32_t* strides, uint32_t count) {
    ViewArgs args = {.ndim = ndim, .offset = offset};
    memcpy(args.shape, shape, ndim * sizeof(uint32_t));
    memcpy(args.aStrides, strides, ndim * sizeof(uint32_t));
    return encodeMap(stream, gGather, a, NULL, &args, sizeof(args), count);
}

void* mts_mul_strided(void* stream, const void* a, const uint32_t* aStrides,
                      const void* b, const uint32_t* bStrides, uint32_t ndim,
                      const uint32_t* shape, uint32_t count) {
    ViewArgs args = {.ndim = ndim};
    memcpy(args.shape, shape, ndim * sizeof(uint32_t));
    memcpy(args.aStrides, aStrides, ndim * sizeof(uint32_t));
    memcpy(args.bStrides, bStrides, ndim * sizeof(uint32_t));
    return encodeMap(stream, gMulStrided, a, b, &args, sizeof(args), count);
}

void* mts_reduce(void* stream, const void* a, uint32_t count, uint32_t op) {
    @autoreleasepool {
        id<MTLComputeCommandEncoder> encoder = [(__bridge MTSStream*)stream openEncoder];
        if (!encoder) return NULL;
        uint32_t size = 256;
        while (size > gReduce.maxTotalThreadsPerThreadgroup) size >>= 1;

        // Each pass shrinks the data by a factor of `size` until one is left.
        id<MTLBuffer> input = (__bridge id<MTLBuffer>)a;
        do {
            uint32_t groups = (count + size - 1) / size;
            id<MTLBuffer> output = newBuffer(groups);
            if (!output) return NULL;
            ReduceArgs args = {op, count};
            [encoder setComputePipelineState:gReduce];
            [encoder setBuffer:input offset:0 atIndex:0];
            [encoder setBuffer:output offset:0 atIndex:1];
            [encoder setBytes:&args length:sizeof(args) atIndex:2];
            [encoder setThreadgroupMemoryLength:MAX(size * sizeof(float), 16) atIndex:0];
            [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(size, 1, 1)];
            input = output;
            count = groups;
            if (op == 3) op = 0; // squares are applied once, then summed
        } while (count > 1);
        return handOver(input);
    }
}

void* mts_matmul(void* stream, const void* a, const void* b, uint32_t m, uint32_t k, uint32_t n) {
    @autoreleasepool {
        MTSStream* s = (__bridge MTSStream*)stream;
        id<MTLBuffer> result = newBuffer((NSUInteger)m * n);
        if (!result) return NULL;
        [s endEncoder]; // MPS uses its own encoder.
        id<MTLCommandBuffer> commands = [s openCommands];
        if (!commands) return NULL;
        MPSMatrix* (^matrix)(id<MTLBuffer>, uint32_t, uint32_t) = ^(id<MTLBuffer> buffer, uint32_t rows, uint32_t cols) {
            return [[MPSMatrix alloc] initWithBuffer:buffer
                                          descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                                                                           columns:cols
                                                                                          rowBytes:cols * sizeof(float)
                                                                                          dataType:MPSDataTypeFloat32]];
        };
        MPSMatrixMultiplication* multiply = [[MPSMatrixMultiplication alloc]
            initWithDevice:gDevice transposeLeft:NO transposeRight:NO
                resultRows:m resultColumns:n interiorColumns:k alpha:1.0 beta:0.0];
        [multiply encodeToCommandBuffer:commands
                             leftMatrix:matrix((__bridge id<MTLBuffer>)a, m, k)
                            rightMatrix:matrix((__bridge id<MTLBuffer>)b, k, n)
                           resultMatrix:matrix(result, m, n)];
        return handOver(result);
    }
}

char* mts_flush(void* stream) {
    @autoreleasepool {
        MTSStream* s = (__bridge MTSStream*)stream;
        [s endEncoder];
        id<MTLCommandBuffer> commands = s.commands;
        if (!commands) return NULL;
        s.commands = nil;
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status == MTLCommandBufferStatusCompleted) return NULL;
        return message(commands.error.localizedDescription ?: @"command buffer failed");
    }
}
