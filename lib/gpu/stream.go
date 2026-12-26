package gpu

import (
	"errors"
	"fmt"
	"math"
)

// Precision is the element type a Stream computes in.
type Precision int

const (
	// Float64 is IEEE double precision.
	Float64 Precision = iota
	// Float32 is IEEE single precision (Metal has no double support).
	Float32
)

// String returns the name of the precision.
func (p Precision) String() string {
	if p == Float32 {
		return "float32"
	}
	return "float64"
}

// Errors reported by Stream implementations.
var (
	ErrStreamClosed  = errors.New("gpu: stream is closed")
	ErrForeignBuffer = errors.New("gpu: buffer was released or belongs to another stream")
	ErrShape         = errors.New("gpu: invalid shape")
	ErrRange         = errors.New("gpu: value does not fit the stream's precision")
	ErrUnsupportedOp = errors.New("gpu: unsupported operation")
)

// MaxStreamDims is the largest number of dimensions Gather and MulStrided accept.
const MaxStreamDims = 32

// UnaryOp is an element-wise operation on one buffer. p0 and p1 are the
// optional parameters passed to Stream.Unary.
type UnaryOp int

// Unary operations.
const (
	OpAffine    UnaryOp = iota // x*p0 + p1
	OpExp                      // exp(x)
	OpLog                      // ln(x)
	OpSqrt                     // sqrt(x)
	OpAbs                      // |x|
	OpSign                     // -1, 0 or 1
	OpPow                      // x^p0
	OpClamp                    // min(max(x, p0), p1)
	OpThreshold                // x if x > p0, else p1
	OpReLU                     // max(x, 0)
	OpLeakyReLU                // x if x > 0, else p0*x
	OpELU                      // x if x > 0, else p0*(exp(x)-1)
	OpGELU                     // tanh approximation
	OpSwish                    // x*sigmoid(x)
	OpSigmoid                  // 1/(1+exp(-x))
	OpTanh                     // tanh(x)
	numUnaryOps
)

// BinaryOp is an element-wise operation on two buffers.
type BinaryOp int

// Binary operations.
const (
	OpAdd         BinaryOp = iota // a + b
	OpSub                         // a - b
	OpMul                         // a * b
	OpDiv                         // a / b
	OpDivOrZero                   // a / b, or 0 where b is 0
	OpReLUGrad                    // b where a > 0, else 0
	OpSigmoidGrad                 // b * a * (1-a)
	OpTanhGrad                    // b * (1 - a*a)
	numBinaryOps
)

// ReduceOp combines many elements into one.
type ReduceOp int

// Reductions.
const (
	ReduceSum ReduceOp = iota
	ReduceMax
	ReduceMin
	ReduceSumSquares
	numReduceOps
)

// Buffer is an array owned by a Stream. It may live in device memory, and its
// contents may not have been computed until the stream is flushed.
type Buffer interface {
	// Len returns the number of elements.
	Len() int
}

// Stream runs a sequence of operations on device-resident buffers.
//
// Unlike Backend, which copies its arguments to and from the device on every
// call, a Stream keeps intermediate results on the device and may batch
// operations. Only Upload and Download move data. Operations never modify
// their inputs.
//
// An operation may be queued rather than run, so device failures can surface
// later, from Flush or Download. After such a failure every call returns it.
//
// A Stream must not be used from several goroutines at once. Separate streams
// are independent, and a buffer can only be used with the stream it came from.
type Stream interface {
	// Precision returns the element type used for computation.
	Precision() Precision

	// Upload copies data to a new buffer. It returns ErrRange if a finite
	// value would overflow the stream's precision.
	Upload(data []float64) (Buffer, error)
	// Download flushes the stream and copies a buffer back to the host.
	Download(b Buffer) ([]float64, error)

	// Unary applies op to each element. Missing parameters are 0.
	Unary(op UnaryOp, a Buffer, params ...float64) (Buffer, error)
	// Binary applies op to each pair of elements. The buffers must have equal
	// length, or either may have length 1 and is then reused for every element.
	Binary(op BinaryOp, a, b Buffer) (Buffer, error)
	// MatMul multiplies row-major matrices a (m x k) and b (k x n).
	MatMul(a, b Buffer, m, k, n int) (Buffer, error)

	// Reduce combines all elements into a buffer of length 1.
	Reduce(op ReduceOp, a Buffer) (Buffer, error)
	// ReduceAxis reduces one axis of a row-major array, removing that axis.
	ReduceAxis(op ReduceOp, a Buffer, shape []int, axis int) (Buffer, error)

	// Gather builds a row-major array of the given shape whose element at
	// coordinates c is a[offset + sum(c[i]*strides[i])]. It expresses slices,
	// transposes and broadcasts.
	Gather(a Buffer, offset int, shape, strides []int) (Buffer, error)
	// MulStrided multiplies two strided views of the same shape. A stride of 0
	// broadcasts that axis, which makes this an aligned factor product.
	MulStrided(a Buffer, aStrides []int, b Buffer, bStrides []int, shape []int) (Buffer, error)

	// Release frees a buffer early. Queued operations that use it still run.
	Release(b Buffer)
	// Flush runs queued operations and waits for them.
	Flush() error
	// Close releases the stream and all of its buffers.
	Close() error
}

// StreamBackend is implemented by backends with native Stream support.
type StreamBackend interface {
	Backend
	NewStream() (Stream, error)
	// MinStreamWork returns the number of elements a job must process, summed
	// over its operations, before a native stream beats a host stream.
	MinStreamWork() int
}

// OpenStream opens the stream expected to finish a job soonest. work is the
// number of elements the job will process, summed over its operations. Small
// jobs, and backends without native streams, get a float64 host stream.
func OpenStream(b Backend, work int) (Stream, error) {
	if sb, ok := b.(StreamBackend); ok && work >= sb.MinStreamWork() {
		return sb.NewStream()
	}
	return NewHostStream(), nil
}

// --- Validation shared by Stream implementations ---

// CheckUnary validates the arguments of Stream.Unary and returns p0 and p1.
func CheckUnary(op UnaryOp, params []float64) (p0, p1 float64, err error) {
	if op < 0 || op >= numUnaryOps || len(params) > 2 {
		return 0, 0, fmt.Errorf("%w: unary %d with %d parameters", ErrUnsupportedOp, op, len(params))
	}
	if len(params) > 0 {
		p0 = params[0]
	}
	if len(params) > 1 {
		p1 = params[1]
	}
	return p0, p1, nil
}

// CheckBinary validates the arguments of Stream.Binary and returns the length
// of the result.
func CheckBinary(op BinaryOp, aLen, bLen int) (int, error) {
	if op < 0 || op >= numBinaryOps {
		return 0, fmt.Errorf("%w: binary %d", ErrUnsupportedOp, op)
	}
	if aLen != bLen && aLen != 1 && bLen != 1 {
		return 0, fmt.Errorf("%w: lengths %d and %d", ErrShape, aLen, bLen)
	}
	return max(aLen, bLen), nil
}

// CheckMatMul validates the arguments of Stream.MatMul.
func CheckMatMul(aLen, bLen, m, k, n int) error {
	if m <= 0 || k <= 0 || n <= 0 || !sizeIs(aLen, m, k) || !sizeIs(bLen, k, n) {
		return fmt.Errorf("%w: MatMul(%dx%d, %dx%d) with lengths %d and %d", ErrShape, m, k, k, n, aLen, bLen)
	}
	if _, err := shapeSize([]int{m, n}); err != nil {
		return err
	}
	return nil
}

// CheckReduce validates a reduction operation.
func CheckReduce(op ReduceOp) error {
	if op < 0 || op >= numReduceOps {
		return fmt.Errorf("%w: reduction %d", ErrUnsupportedOp, op)
	}
	return nil
}

// SplitAxis validates the arguments of Stream.ReduceAxis and returns the
// number of elements before, along and after the axis.
func SplitAxis(length int, shape []int, axis int) (outer, dim, inner int, err error) {
	size, err := shapeSize(shape)
	if err != nil {
		return 0, 0, 0, err
	}
	if size != length || axis < 0 || axis >= len(shape) {
		return 0, 0, 0, fmt.Errorf("%w: axis %d of %v with length %d", ErrShape, axis, shape, length)
	}
	outer, inner = 1, 1
	for _, d := range shape[:axis] {
		outer *= d
	}
	for _, d := range shape[axis+1:] {
		inner *= d
	}
	return outer, shape[axis], inner, nil
}

// CheckView validates a strided view over a buffer of the given length and
// returns the number of elements in the view.
func CheckView(length, offset int, shape, strides []int) (int, error) {
	size, err := shapeSize(shape)
	if err != nil {
		return 0, err
	}
	if len(shape) != len(strides) || len(shape) > MaxStreamDims || offset < 0 || offset >= length {
		return 0, fmt.Errorf("%w: view %v strides %v offset %d", ErrShape, shape, strides, offset)
	}
	last := offset
	for i, d := range shape {
		if d == 1 {
			continue
		}
		// Checked by division so that a huge stride cannot overflow.
		if strides[i] < 0 || strides[i] > (length-1-last)/(d-1) {
			return 0, fmt.Errorf("%w: view %v strides %v offset %d exceeds length %d", ErrShape, shape, strides, offset, length)
		}
		last += (d - 1) * strides[i]
	}
	return size, nil
}

// shapeSize returns the element count of a shape, rejecting empty dimensions
// and sizes that do not fit the 32-bit indices used by device kernels.
func shapeSize(shape []int) (int, error) {
	size := 1
	for _, d := range shape {
		if d <= 0 || d > math.MaxInt32/size {
			return 0, fmt.Errorf("%w: %v", ErrShape, shape)
		}
		size *= d
	}
	return size, nil
}

func sizeIs(length, rows, cols int) bool {
	return length%rows == 0 && length/rows == cols
}

// --- Operations composed from Stream primitives ---

// scope releases intermediate buffers and stops at the first error, so
// composed operations read as straight-line code.
type scope struct {
	s    Stream
	temp []Buffer
	err  error
}

func (c *scope) keep(b Buffer, err error) Buffer {
	if c.err == nil {
		c.err = err
	}
	if err == nil {
		c.temp = append(c.temp, b)
	}
	return b
}

func (c *scope) unary(op UnaryOp, a Buffer, p ...float64) Buffer {
	if c.err != nil {
		return nil
	}
	return c.keep(c.s.Unary(op, a, p...))
}

func (c *scope) binary(op BinaryOp, a, b Buffer) Buffer {
	if c.err != nil {
		return nil
	}
	return c.keep(c.s.Binary(op, a, b))
}

func (c *scope) reduce(op ReduceOp, a Buffer) Buffer {
	if c.err != nil {
		return nil
	}
	return c.keep(c.s.Reduce(op, a))
}

// result releases every intermediate except out.
func (c *scope) result(out Buffer) (Buffer, error) {
	for _, b := range c.temp {
		if c.err != nil || b != out {
			c.s.Release(b)
		}
	}
	if c.err != nil {
		return nil, c.err
	}
	return out, nil
}

// StreamDot returns the dot product of a and b as a buffer of length 1.
func StreamDot(s Stream, a, b Buffer) (Buffer, error) {
	c := &scope{s: s}
	return c.result(c.reduce(ReduceSum, c.binary(OpMul, a, b)))
}

// StreamNormalize scales a to sum to 1, or returns zeros if its sum is 0.
func StreamNormalize(s Stream, a Buffer) (Buffer, error) {
	c := &scope{s: s}
	return c.result(c.binary(OpDivOrZero, a, c.reduce(ReduceSum, a)))
}

// StreamSoftmax returns exp(a) / sum(exp(a)).
func StreamSoftmax(s Stream, a Buffer) (Buffer, error) {
	c := &scope{s: s}
	e := c.unary(OpExp, c.binary(OpSub, a, c.reduce(ReduceMax, a)))
	return c.result(c.binary(OpDiv, e, c.reduce(ReduceSum, e)))
}

// StreamLogSumExp returns log(sum(exp(a))) as a buffer of length 1.
func StreamLogSumExp(s Stream, a Buffer) (Buffer, error) {
	c := &scope{s: s}
	m := c.reduce(ReduceMax, a)
	e := c.unary(OpExp, c.binary(OpSub, a, m))
	return c.result(c.binary(OpAdd, m, c.unary(OpLog, c.reduce(ReduceSum, e))))
}

// StreamVariance returns the population variance as a buffer of length 1.
func StreamVariance(s Stream, a Buffer) (Buffer, error) {
	c := &scope{s: s}
	if a == nil || a.Len() == 0 {
		return nil, ErrForeignBuffer
	}
	inv := 1 / float64(a.Len())
	mean := c.unary(OpAffine, c.reduce(ReduceSum, a), inv)
	return c.result(c.unary(OpAffine, c.reduce(ReduceSumSquares, c.binary(OpSub, a, mean)), inv))
}

// StreamTranspose transposes a row-major (rows x cols) matrix.
func StreamTranspose(s Stream, a Buffer, rows, cols int) (Buffer, error) {
	if a == nil || rows <= 0 || cols <= 0 || !sizeIs(a.Len(), rows, cols) {
		return nil, fmt.Errorf("%w: transpose %dx%d", ErrShape, rows, cols)
	}
	return s.Gather(a, 0, []int{cols, rows}, []int{1, cols})
}
