// Kernels for metal.Stream. Compiled at run time with fast math off, so that
// compensated summation and NaN/infinity handling behave as written.
// Op codes must match the constants in lib/gpu/stream.go.
#include <metal_stdlib>
using namespace metal;

struct MapArgs {
    uint op;
    uint aStep; // 0 repeats a single element
    uint bStep;
    float p0;
    float p1;
};

// Reciprocal logistic; exp overflows to infinity for very negative x, giving 0.
static float logistic(float x) { return 1.0f / (1.0f + exp(-x)); }

static float unaryOp(uint op, float x, float p0, float p1) {
    switch (op) {
        case 0:  return x * p0 + p1;
        case 1:  return exp(x);
        case 2:  return log(x);
        case 3:  return sqrt(x);
        case 4:  return fabs(x);
        case 5:  return x > 0 ? 1.0f : (x < 0 ? -1.0f : 0.0f);
        case 6:  return pow(x, p0);
        case 7:  return min(max(x, p0), p1);
        case 8:  return x > p0 ? x : p1;
        case 9:  return max(x, 0.0f);
        case 10: return x > 0 ? x : p0 * x;
        case 11: return x > 0 ? x : p0 * (exp(x) - 1.0f);
        case 12: return 0.5f * x * (1.0f + tanh(clamp(0.7978845608f * (x + 0.044715f * x * x * x), -20.0f, 20.0f)));
        case 13: return x * logistic(x);
        case 14: return logistic(x);
        case 15: return tanh(clamp(x, -20.0f, 20.0f));
    }
    return NAN;
}

static float binaryOp(uint op, float a, float b) {
    switch (op) {
        case 0: return a + b;
        case 1: return a - b;
        case 2: return a * b;
        case 3: return a / b;
        case 4: return b == 0 ? 0.0f : a / b;
        case 5: return a > 0 ? b : 0.0f;
        case 6: return b * a * (1.0f - a);
        case 7: return b * (1.0f - a * a);
    }
    return NAN;
}

kernel void map_unary(device const float* a [[buffer(0)]],
                      device float* result [[buffer(1)]],
                      constant MapArgs& args [[buffer(2)]],
                      uint id [[thread_position_in_grid]]) {
    result[id] = unaryOp(args.op, a[id], args.p0, args.p1);
}

kernel void map_binary(device const float* a [[buffer(0)]],
                       device const float* b [[buffer(1)]],
                       device float* result [[buffer(2)]],
                       constant MapArgs& args [[buffer(3)]],
                       uint id [[thread_position_in_grid]]) {
    result[id] = binaryOp(args.op, a[id * args.aStep], b[id * args.bStep]);
}

enum { SUM = 0, MAX = 1, MIN = 2, SUM_SQ = 3 };

struct ReduceArgs {
    uint op;
    uint count;
};

// Reduces each threadgroup to one value. Must be dispatched as whole
// threadgroups with a power-of-two size: the halving loop needs both.
kernel void reduce_groups(device const float* a [[buffer(0)]],
                          device float* result [[buffer(1)]],
                          constant ReduceArgs& args [[buffer(2)]],
                          threadgroup float* local [[threadgroup(0)]],
                          uint gid [[thread_position_in_grid]],
                          uint lid [[thread_position_in_threadgroup]],
                          uint size [[threads_per_threadgroup]],
                          uint group [[threadgroup_position_in_grid]]) {
    bool isSum = args.op == SUM || args.op == SUM_SQ;
    float v = gid < args.count ? a[gid] : (isSum ? 0.0f : a[0]);
    local[lid] = args.op == SUM_SQ ? v * v : v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = size / 2; s > 0; s >>= 1) {
        if (lid < s) {
            float x = local[lid], y = local[lid + s];
            local[lid] = isSum ? x + y : (args.op == MAX ? (y > x ? y : x) : (y < x ? y : x));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) result[group] = local[0];
}

struct AxisArgs {
    uint op;
    uint dim;
    uint inner;
};

// One thread per output element, using Neumaier summation for sums.
kernel void reduce_axis(device const float* a [[buffer(0)]],
                        device float* result [[buffer(1)]],
                        constant AxisArgs& args [[buffer(2)]],
                        uint id [[thread_position_in_grid]]) {
    uint at = id / args.inner * args.dim * args.inner + id % args.inner;
    float acc = a[at];
    if (args.op == SUM_SQ) acc *= acc;
    float lost = 0.0f;
    for (uint i = 1; i < args.dim; i++) {
        at += args.inner;
        float v = a[at];
        if (args.op == MAX) {
            if (v > acc) acc = v;
        } else if (args.op == MIN) {
            if (v < acc) acc = v;
        } else {
            if (args.op == SUM_SQ) v *= v;
            float t = acc + v;
            lost += fabs(acc) >= fabs(v) ? (acc - t) + v : (v - t) + acc;
            acc = t;
        }
    }
    // Skip the correction once the sum is infinite, where it would be NaN.
    result[id] = isinf(acc) ? acc : acc + lost;
}

struct ViewArgs {
    uint ndim;
    uint offset;
    uint shape[32];
    uint aStrides[32];
    uint bStrides[32];
};

kernel void gather(device const float* a [[buffer(0)]],
                   device float* result [[buffer(1)]],
                   constant ViewArgs& v [[buffer(2)]],
                   uint id [[thread_position_in_grid]]) {
    uint at = v.offset, rest = id;
    for (uint d = v.ndim; d-- > 0;) {
        at += rest % v.shape[d] * v.aStrides[d];
        rest /= v.shape[d];
    }
    result[id] = a[at];
}

kernel void mul_strided(device const float* a [[buffer(0)]],
                        device const float* b [[buffer(1)]],
                        device float* result [[buffer(2)]],
                        constant ViewArgs& v [[buffer(3)]],
                        uint id [[thread_position_in_grid]]) {
    uint ai = 0, bi = 0, rest = id;
    for (uint d = v.ndim; d-- > 0;) {
        uint c = rest % v.shape[d];
        ai += c * v.aStrides[d];
        bi += c * v.bStrides[d];
        rest /= v.shape[d];
    }
    result[id] = a[ai] * b[bi];
}
