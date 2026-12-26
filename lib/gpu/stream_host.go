package gpu

import "math"

// hostStream is the float64 reference implementation of Stream. It runs every
// operation immediately on the CPU.
type hostStream struct {
	live   map[*hostBuffer]struct{}
	closed bool
}

type hostBuffer struct{ data []float64 }

func (b *hostBuffer) Len() int { return len(b.data) }

// NewHostStream returns a Stream that computes in float64 on the CPU.
func NewHostStream() Stream {
	return &hostStream{live: map[*hostBuffer]struct{}{}}
}

func (h *hostStream) Precision() Precision { return Float64 }

func (h *hostStream) own(data []float64) Buffer {
	b := &hostBuffer{data: data}
	h.live[b] = struct{}{}
	return b
}

func (h *hostStream) get(b Buffer) ([]float64, error) {
	if h.closed {
		return nil, ErrStreamClosed
	}
	hb, ok := b.(*hostBuffer)
	if !ok {
		return nil, ErrForeignBuffer
	}
	if _, ok := h.live[hb]; !ok {
		return nil, ErrForeignBuffer
	}
	return hb.data, nil
}

func (h *hostStream) get2(a, b Buffer) (x, y []float64, err error) {
	if x, err = h.get(a); err != nil {
		return nil, nil, err
	}
	y, err = h.get(b)
	return x, y, err
}

func (h *hostStream) Upload(data []float64) (Buffer, error) {
	if h.closed {
		return nil, ErrStreamClosed
	}
	if _, err := shapeSize([]int{len(data)}); err != nil {
		return nil, err
	}
	return h.own(append([]float64(nil), data...)), nil
}

func (h *hostStream) Download(b Buffer) ([]float64, error) {
	x, err := h.get(b)
	if err != nil {
		return nil, err
	}
	return append([]float64(nil), x...), nil
}

func unaryFunc(op UnaryOp, p0, p1 float64) func(float64) float64 {
	switch op {
	case OpAffine:
		return func(x float64) float64 { return x*p0 + p1 }
	case OpExp:
		return math.Exp
	case OpLog:
		return math.Log
	case OpSqrt:
		return math.Sqrt
	case OpAbs:
		return math.Abs
	case OpSign:
		return func(x float64) float64 {
			switch {
			case x > 0:
				return 1
			case x < 0:
				return -1
			}
			return 0
		}
	case OpPow:
		return func(x float64) float64 { return math.Pow(x, p0) }
	case OpClamp:
		return func(x float64) float64 { return math.Min(math.Max(x, p0), p1) }
	case OpThreshold:
		return func(x float64) float64 {
			if x > p0 {
				return x
			}
			return p1
		}
	case OpReLU:
		return func(x float64) float64 { return math.Max(x, 0) }
	case OpLeakyReLU:
		return func(x float64) float64 {
			if x > 0 {
				return x
			}
			return p0 * x
		}
	case OpELU:
		return func(x float64) float64 {
			if x > 0 {
				return x
			}
			return p0 * (math.Exp(x) - 1)
		}
	case OpGELU:
		return func(x float64) float64 {
			return 0.5 * x * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(x+0.044715*x*x*x)))
		}
	case OpSwish:
		return func(x float64) float64 { return x / (1 + math.Exp(-x)) }
	case OpSigmoid:
		return func(x float64) float64 { return 1 / (1 + math.Exp(-x)) }
	default: // OpTanh; CheckUnary rejects anything else
		return math.Tanh
	}
}

func binaryFunc(op BinaryOp) func(a, b float64) float64 {
	switch op {
	case OpAdd:
		return func(a, b float64) float64 { return a + b }
	case OpSub:
		return func(a, b float64) float64 { return a - b }
	case OpMul:
		return func(a, b float64) float64 { return a * b }
	case OpDiv:
		return func(a, b float64) float64 { return a / b }
	case OpDivOrZero:
		return func(a, b float64) float64 {
			if b == 0 {
				return 0
			}
			return a / b
		}
	case OpReLUGrad:
		return func(a, b float64) float64 {
			if a > 0 {
				return b
			}
			return 0
		}
	case OpSigmoidGrad:
		return func(a, b float64) float64 { return b * a * (1 - a) }
	default: // OpTanhGrad; CheckBinary rejects anything else
		return func(a, b float64) float64 { return b * (1 - a*a) }
	}
}

func (h *hostStream) Unary(op UnaryOp, a Buffer, params ...float64) (Buffer, error) {
	x, err := h.get(a)
	if err != nil {
		return nil, err
	}
	p0, p1, err := CheckUnary(op, params)
	if err != nil {
		return nil, err
	}
	f := unaryFunc(op, p0, p1)
	r := make([]float64, len(x))
	for i, v := range x {
		r[i] = f(v)
	}
	return h.own(r), nil
}

func (h *hostStream) Binary(op BinaryOp, a, b Buffer) (Buffer, error) {
	x, y, err := h.get2(a, b)
	if err != nil {
		return nil, err
	}
	n, err := CheckBinary(op, len(x), len(y))
	if err != nil {
		return nil, err
	}
	f := binaryFunc(op)
	r := make([]float64, n)
	for i := range r {
		r[i] = f(x[min(i, len(x)-1)], y[min(i, len(y)-1)])
	}
	return h.own(r), nil
}

func (h *hostStream) MatMul(a, b Buffer, m, k, n int) (Buffer, error) {
	x, y, err := h.get2(a, b)
	if err != nil {
		return nil, err
	}
	if err := CheckMatMul(len(x), len(y), m, k, n); err != nil {
		return nil, err
	}
	r := make([]float64, m*n)
	for i := 0; i < m; i++ {
		row := r[i*n : (i+1)*n]
		for p := 0; p < k; p++ {
			v := x[i*k+p]
			for j, w := range y[p*n : (p+1)*n] {
				row[j] += v * w
			}
		}
	}
	return h.own(r), nil
}

// reduceStrided reduces n elements of x starting at start, step apart.
func reduceStrided(op ReduceOp, x []float64, start, step, n int) float64 {
	acc := x[start]
	if op == ReduceSumSquares {
		acc *= acc
	}
	for i := 1; i < n; i++ {
		v := x[start+i*step]
		switch op {
		case ReduceSum:
			acc += v
		case ReduceSumSquares:
			acc += v * v
		case ReduceMax:
			if v > acc {
				acc = v
			}
		case ReduceMin:
			if v < acc {
				acc = v
			}
		}
	}
	return acc
}

func (h *hostStream) Reduce(op ReduceOp, a Buffer) (Buffer, error) {
	x, err := h.get(a)
	if err != nil {
		return nil, err
	}
	if err := CheckReduce(op); err != nil {
		return nil, err
	}
	return h.own([]float64{reduceStrided(op, x, 0, 1, len(x))}), nil
}

func (h *hostStream) ReduceAxis(op ReduceOp, a Buffer, shape []int, axis int) (Buffer, error) {
	x, err := h.get(a)
	if err != nil {
		return nil, err
	}
	if err := CheckReduce(op); err != nil {
		return nil, err
	}
	outer, dim, inner, err := SplitAxis(len(x), shape, axis)
	if err != nil {
		return nil, err
	}
	r := make([]float64, outer*inner)
	for i := range r {
		r[i] = reduceStrided(op, x, i/inner*dim*inner+i%inner, inner, dim)
	}
	return h.own(r), nil
}

// viewIndex maps a row-major index in shape to an index in a strided view.
func viewIndex(i int, shape, strides []int) int {
	at := 0
	for d := len(shape) - 1; d >= 0; d-- {
		at += i % shape[d] * strides[d]
		i /= shape[d]
	}
	return at
}

func (h *hostStream) Gather(a Buffer, offset int, shape, strides []int) (Buffer, error) {
	x, err := h.get(a)
	if err != nil {
		return nil, err
	}
	n, err := CheckView(len(x), offset, shape, strides)
	if err != nil {
		return nil, err
	}
	r := make([]float64, n)
	for i := range r {
		r[i] = x[offset+viewIndex(i, shape, strides)]
	}
	return h.own(r), nil
}

func (h *hostStream) MulStrided(a Buffer, aStrides []int, b Buffer, bStrides []int, shape []int) (Buffer, error) {
	x, y, err := h.get2(a, b)
	if err != nil {
		return nil, err
	}
	if _, err := CheckView(len(x), 0, shape, aStrides); err != nil {
		return nil, err
	}
	n, err := CheckView(len(y), 0, shape, bStrides)
	if err != nil {
		return nil, err
	}
	r := make([]float64, n)
	for i := range r {
		r[i] = x[viewIndex(i, shape, aStrides)] * y[viewIndex(i, shape, bStrides)]
	}
	return h.own(r), nil
}

func (h *hostStream) Release(b Buffer) {
	if hb, ok := b.(*hostBuffer); ok {
		delete(h.live, hb)
	}
}

func (h *hostStream) Flush() error {
	if h.closed {
		return ErrStreamClosed
	}
	return nil
}

func (h *hostStream) Close() error {
	h.closed = true
	h.live = nil
	return nil
}
