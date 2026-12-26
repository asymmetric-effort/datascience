//go:build metal && darwin && cgo

package metal

/*
#include "stream_bridge.h"
#include <stdlib.h>
*/
import "C"
import (
	_ "embed"
	"errors"
	"fmt"
	"math"
	"sync"
	"unsafe"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

//go:embed stream.metal
var streamKernels string

// initStreams compiles the kernels once per process.
var initStreams = sync.OnceValue(func() error {
	src := C.CString(streamKernels)
	defer C.free(unsafe.Pointer(src))
	return takeError(C.mts_init(src))
})

var errEncode = errors.New("metal: cannot allocate a buffer or encode the operation")

func takeError(msg *C.char) error {
	if msg == nil {
		return nil
	}
	defer C.free(unsafe.Pointer(msg))
	return fmt.Errorf("metal: %s", C.GoString(msg))
}

// stream implements gpu.Stream in float32 on the default Metal device.
type stream struct {
	handle unsafe.Pointer
	live   map[*buffer]struct{}
	err    error // first device failure; returned by every later call
}

type buffer struct {
	ptr unsafe.Pointer
	n   int
}

func (b *buffer) Len() int { return b.n }

// NewStream opens a stream that keeps its buffers in GPU memory and submits
// operations in batches.
func (m *MetalBackend) NewStream() (gpu.Stream, error) {
	if m.ctx == nil {
		return nil, errors.New("metal: backend is closed")
	}
	if err := initStreams(); err != nil {
		return nil, err
	}
	return &stream{handle: C.mts_open(), live: map[*buffer]struct{}{}}, nil
}

// minStreamWork is where variable elimination on an Apple M4 Max became clearly
// faster on the GPU: 1.5x at 25,000 elements processed and 3x at 49,000.
const minStreamWork = 30_000

// MinStreamWork implements gpu.StreamBackend.
func (m *MetalBackend) MinStreamWork() int { return minStreamWork }

func (s *stream) Precision() gpu.Precision { return gpu.Float32 }

func (s *stream) check() error {
	if s.handle == nil {
		return gpu.ErrStreamClosed
	}
	return s.err
}

func (s *stream) get(b gpu.Buffer) (*buffer, error) {
	if err := s.check(); err != nil {
		return nil, err
	}
	mb, ok := b.(*buffer)
	if !ok {
		return nil, gpu.ErrForeignBuffer
	}
	if _, ok := s.live[mb]; !ok {
		return nil, gpu.ErrForeignBuffer
	}
	return mb, nil
}

func (s *stream) get2(a, b gpu.Buffer) (x, y *buffer, err error) {
	if x, err = s.get(a); err != nil {
		return nil, nil, err
	}
	y, err = s.get(b)
	return x, y, err
}

// own wraps a buffer returned by the bridge.
func (s *stream) own(ptr unsafe.Pointer, n int) (gpu.Buffer, error) {
	if ptr == nil {
		return nil, errEncode
	}
	b := &buffer{ptr: ptr, n: n}
	s.live[b] = struct{}{}
	return b, nil
}

func (s *stream) Upload(data []float64) (gpu.Buffer, error) {
	if err := s.check(); err != nil {
		return nil, err
	}
	if len(data) == 0 || len(data) > math.MaxInt32 {
		return nil, fmt.Errorf("%w: length %d", gpu.ErrShape, len(data))
	}
	var overflow C.int
	ptr := C.mts_upload(s.handle, (*C.double)(&data[0]), C.uint32_t(len(data)), &overflow)
	if overflow != 0 {
		C.mts_release(ptr)
		return nil, gpu.ErrRange
	}
	return s.own(ptr, len(data))
}

func (s *stream) Download(b gpu.Buffer) ([]float64, error) {
	x, err := s.get(b)
	if err != nil {
		return nil, err
	}
	if err := s.Flush(); err != nil {
		return nil, err
	}
	out := make([]float64, x.n)
	C.mts_download(x.ptr, (*C.double)(&out[0]), C.uint32_t(x.n))
	return out, nil
}

func (s *stream) Unary(op gpu.UnaryOp, a gpu.Buffer, params ...float64) (gpu.Buffer, error) {
	x, err := s.get(a)
	if err != nil {
		return nil, err
	}
	p0, p1, err := gpu.CheckUnary(op, params)
	if err != nil {
		return nil, err
	}
	for _, p := range params {
		if math.IsInf(float64(float32(p)), 0) && !math.IsInf(p, 0) {
			return nil, gpu.ErrRange
		}
	}
	return s.own(C.mts_unary(s.handle, x.ptr, C.uint32_t(x.n), C.uint32_t(op), C.float(p0), C.float(p1)), x.n)
}

func (s *stream) Binary(op gpu.BinaryOp, a, b gpu.Buffer) (gpu.Buffer, error) {
	x, y, err := s.get2(a, b)
	if err != nil {
		return nil, err
	}
	n, err := gpu.CheckBinary(op, x.n, y.n)
	if err != nil {
		return nil, err
	}
	return s.own(C.mts_binary(s.handle, x.ptr, C.uint32_t(x.n), y.ptr, C.uint32_t(y.n), C.uint32_t(op)), n)
}

func (s *stream) MatMul(a, b gpu.Buffer, m, k, n int) (gpu.Buffer, error) {
	x, y, err := s.get2(a, b)
	if err != nil {
		return nil, err
	}
	if err := gpu.CheckMatMul(x.n, y.n, m, k, n); err != nil {
		return nil, err
	}
	return s.own(C.mts_matmul(s.handle, x.ptr, y.ptr, C.uint32_t(m), C.uint32_t(k), C.uint32_t(n)), m*n)
}

func (s *stream) Reduce(op gpu.ReduceOp, a gpu.Buffer) (gpu.Buffer, error) {
	x, err := s.get(a)
	if err != nil {
		return nil, err
	}
	if err := gpu.CheckReduce(op); err != nil {
		return nil, err
	}
	return s.own(C.mts_reduce(s.handle, x.ptr, C.uint32_t(x.n), C.uint32_t(op)), 1)
}

func (s *stream) ReduceAxis(op gpu.ReduceOp, a gpu.Buffer, shape []int, axis int) (gpu.Buffer, error) {
	x, err := s.get(a)
	if err != nil {
		return nil, err
	}
	if err := gpu.CheckReduce(op); err != nil {
		return nil, err
	}
	outer, dim, inner, err := gpu.SplitAxis(x.n, shape, axis)
	if err != nil {
		return nil, err
	}
	if outer*inner == 1 {
		return s.Reduce(op, a) // parallel, unlike a one-output axis reduction
	}
	return s.own(C.mts_reduce_axis(s.handle, x.ptr, C.uint32_t(outer), C.uint32_t(dim), C.uint32_t(inner), C.uint32_t(op)), outer*inner)
}

// dims converts validated dimensions or strides to a fixed-size C array.
// Strides of length-1 axes are never used and may not fit, so they become 0.
func dims(v, shape []int) *[gpu.MaxStreamDims]C.uint32_t {
	var out [gpu.MaxStreamDims]C.uint32_t
	for i, d := range v {
		if shape[i] > 1 {
			out[i] = C.uint32_t(d)
		}
	}
	return &out
}

func shapeDims(shape []int) *[gpu.MaxStreamDims]C.uint32_t {
	var out [gpu.MaxStreamDims]C.uint32_t
	for i, d := range shape {
		out[i] = C.uint32_t(d)
	}
	return &out
}

func (s *stream) Gather(a gpu.Buffer, offset int, shape, strides []int) (gpu.Buffer, error) {
	x, err := s.get(a)
	if err != nil {
		return nil, err
	}
	n, err := gpu.CheckView(x.n, offset, shape, strides)
	if err != nil {
		return nil, err
	}
	cs, st := shapeDims(shape), dims(strides, shape)
	return s.own(C.mts_gather(s.handle, x.ptr, C.uint32_t(offset), C.uint32_t(len(shape)), &cs[0], &st[0], C.uint32_t(n)), n)
}

func (s *stream) MulStrided(a gpu.Buffer, aStrides []int, b gpu.Buffer, bStrides []int, shape []int) (gpu.Buffer, error) {
	x, y, err := s.get2(a, b)
	if err != nil {
		return nil, err
	}
	if _, err := gpu.CheckView(x.n, 0, shape, aStrides); err != nil {
		return nil, err
	}
	n, err := gpu.CheckView(y.n, 0, shape, bStrides)
	if err != nil {
		return nil, err
	}
	cs, as, bs := shapeDims(shape), dims(aStrides, shape), dims(bStrides, shape)
	return s.own(C.mts_mul_strided(s.handle, x.ptr, &as[0], y.ptr, &bs[0], C.uint32_t(len(shape)), &cs[0], C.uint32_t(n)), n)
}

func (s *stream) Release(b gpu.Buffer) {
	mb, ok := b.(*buffer)
	if !ok {
		return
	}
	if _, ok := s.live[mb]; ok {
		delete(s.live, mb)
		C.mts_release(mb.ptr)
	}
}

func (s *stream) Flush() error {
	if err := s.check(); err != nil {
		return err
	}
	s.err = takeError(C.mts_flush(s.handle))
	return s.err
}

func (s *stream) Close() error {
	if s.handle == nil {
		return nil
	}
	for b := range s.live {
		C.mts_release(b.ptr)
	}
	s.live = nil
	C.mts_close(s.handle)
	s.handle = nil
	return nil
}

var _ gpu.StreamBackend = (*MetalBackend)(nil)
