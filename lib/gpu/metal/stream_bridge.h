// C interface to the Metal stream implementation in stream_bridge.m.
//
// Functions returning char* return NULL on success or a message the caller
// must free. Functions returning a buffer return NULL if it cannot be
// allocated or the operation cannot be encoded.
#ifndef METAL_STREAM_BRIDGE_H
#define METAL_STREAM_BRIDGE_H

#include <stdint.h>

// Compiles the kernels. Must succeed once before any other call.
char* mts_init(const char* source);

void* mts_open(void);
void mts_close(void* stream);

// Converts to float32. Sets *overflow if a finite value became infinite.
void* mts_upload(void* stream, const double* data, uint32_t count, int* overflow);
// The stream must have been flushed.
void mts_download(const void* buffer, double* out, uint32_t count);
void mts_release(void* buffer);

void* mts_unary(void* stream, const void* a, uint32_t count, uint32_t op, float p0, float p1);
void* mts_binary(void* stream, const void* a, uint32_t aCount, const void* b, uint32_t bCount, uint32_t op);
void* mts_matmul(void* stream, const void* a, const void* b, uint32_t m, uint32_t k, uint32_t n);
void* mts_reduce(void* stream, const void* a, uint32_t count, uint32_t op);
void* mts_reduce_axis(void* stream, const void* a, uint32_t outer, uint32_t dim, uint32_t inner, uint32_t op);
void* mts_gather(void* stream, const void* a, uint32_t offset, uint32_t ndim,
                 const uint32_t* shape, const uint32_t* strides, uint32_t count);
void* mts_mul_strided(void* stream, const void* a, const uint32_t* aStrides,
                      const void* b, const uint32_t* bStrides, uint32_t ndim,
                      const uint32_t* shape, uint32_t count);

// Submits queued work and waits for it.
char* mts_flush(void* stream);

#endif
