package gputest

import (
	"errors"
	"fmt"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// StreamSizes covers partial, exact and just-over threadgroups at one and two
// reduction levels (256 and 65536).
var StreamSizes = []int{1, 2, 3, 5, 7, 100, 255, 256, 257, 1000, 65535, 65536, 65537, 1000003}

// streamCase runs the same operations on the stream under test and on the
// float64 host stream, and compares the results.
type streamCase struct {
	t         *testing.T
	got, want gpu.Stream
	tol       float64
}

func (c streamCase) compare(name string, f func(s gpu.Stream, up func([]float64) gpu.Buffer) (gpu.Buffer, error)) {
	c.t.Helper()
	run := func(s gpu.Stream) []float64 {
		c.t.Helper()
		var used []gpu.Buffer
		up := func(x []float64) gpu.Buffer {
			b, err := s.Upload(x)
			if err != nil {
				c.t.Fatalf("%s: upload: %v", name, err)
			}
			used = append(used, b)
			return b
		}
		r, err := f(s, up)
		if err != nil {
			c.t.Fatalf("%s: %v", name, err)
		}
		out, err := s.Download(r)
		if err != nil {
			c.t.Fatalf("%s: download: %v", name, err)
		}
		for _, b := range append(used, r) {
			s.Release(b)
		}
		return out
	}
	got, want := run(c.got), run(c.want)
	if len(got) != len(want) {
		c.t.Fatalf("%s: got %d values, want %d", name, len(got), len(want))
	}
	for i := range want {
		if !closeTo(got[i], want[i], c.tol) {
			c.t.Fatalf("%s[%d of %d]: got %v, want %v", name, i, len(want), got[i], want[i])
		}
	}
}

func closeTo(got, want, tol float64) bool {
	if math.IsNaN(want) || math.IsInf(want, 0) {
		return math.IsNaN(got) == math.IsNaN(want) && (math.IsNaN(want) || got == want)
	}
	return math.Abs(got-want) <= tol*math.Max(1, math.Abs(want))
}

// ramp returns n fractional values cycling through [lo, hi).
func ramp(n int, lo, hi float64) []float64 {
	x := make([]float64, n)
	for i := range x {
		x[i] = lo + (hi-lo)*float64(i*37%101)/101
	}
	return x
}

// RunStreamSuite checks a Stream implementation against the host stream. tol
// is relative for results above 1 and absolute below.
func RunStreamSuite(t *testing.T, open func() (gpu.Stream, error), tol float64) {
	setup := func(t *testing.T) streamCase {
		t.Helper()
		s, err := open()
		if err != nil {
			t.Fatalf("open: %v", err)
		}
		host := gpu.NewHostStream()
		t.Cleanup(func() { s.Close(); host.Close() })
		return streamCase{t, s, host, tol}
	}

	unary := []struct {
		name   string
		op     gpu.UnaryOp
		lo, hi float64
		params []float64
	}{
		{"Affine", gpu.OpAffine, -5, 5, []float64{2.5, -1}},
		{"Exp", gpu.OpExp, -5, 3, nil},
		{"Log", gpu.OpLog, 0.1, 9, nil},
		{"Sqrt", gpu.OpSqrt, 0, 9, nil},
		{"Abs", gpu.OpAbs, -5, 5, nil},
		{"Sign", gpu.OpSign, -5, 5, nil},
		{"Pow", gpu.OpPow, 0.1, 5, []float64{2.5}},
		{"PowNegativeBase", gpu.OpPow, -5, 5, []float64{3}},
		{"Clamp", gpu.OpClamp, -5, 5, []float64{-1, 2}},
		{"Threshold", gpu.OpThreshold, -5, 5, []float64{0.5, -7}},
		{"ReLU", gpu.OpReLU, -5, 5, nil},
		{"LeakyReLU", gpu.OpLeakyReLU, -5, 5, []float64{0.1}},
		{"ELU", gpu.OpELU, -5, 5, []float64{1.5}},
		{"GELU", gpu.OpGELU, -5, 5, nil},
		{"Swish", gpu.OpSwish, -5, 5, nil},
		{"Sigmoid", gpu.OpSigmoid, -5, 5, nil},
		{"Tanh", gpu.OpTanh, -5, 5, nil},
	}
	for _, u := range unary {
		t.Run("Unary/"+u.name, func(t *testing.T) {
			setup(t).compare(u.name, func(s gpu.Stream, up func([]float64) gpu.Buffer) (gpu.Buffer, error) {
				return s.Unary(u.op, up(append(ramp(1000, u.lo, u.hi), u.lo)), u.params...)
			})
		})
	}
	t.Run("Unary/LargeInputs", func(t *testing.T) {
		c := setup(t)
		for _, op := range []gpu.UnaryOp{gpu.OpTanh, gpu.OpSigmoid, gpu.OpGELU, gpu.OpSwish, gpu.OpReLU} {
			c.compare(fmt.Sprint("op ", op), func(s gpu.Stream, up func([]float64) gpu.Buffer) (gpu.Buffer, error) {
				return s.Unary(op, up([]float64{-1e4, -500, -90, 0, 90, 500, 1e4}))
			})
		}
	})

	binary := []struct {
		name string
		op   gpu.BinaryOp
	}{
		{"Add", gpu.OpAdd}, {"Sub", gpu.OpSub}, {"Mul", gpu.OpMul}, {"Div", gpu.OpDiv}, {"DivOrZero", gpu.OpDivOrZero},
		{"ReLUGrad", gpu.OpReLUGrad}, {"SigmoidGrad", gpu.OpSigmoidGrad}, {"TanhGrad", gpu.OpTanhGrad},
	}
	for _, b := range binary {
		t.Run("Binary/"+b.name, func(t *testing.T) {
			c := setup(t)
			for _, n := range [][2]int{{999, 999}, {999, 1}, {1, 999}, {1, 1}} {
				c.compare(fmt.Sprint(n), func(s gpu.Stream, up func([]float64) gpu.Buffer) (gpu.Buffer, error) {
					return s.Binary(b.op, up(ramp(n[0], -2, 3)), up(ramp(n[1], 0.5, 4)))
				})
			}
		})
	}
	t.Run("Binary/DivOrZeroByZero", func(t *testing.T) {
		setup(t).compare("0", func(s gpu.Stream, up func([]float64) gpu.Buffer) (gpu.Buffer, error) {
			return s.Binary(gpu.OpDivOrZero, up([]float64{1, 2, -3}), up([]float64{0, 4, 0}))
		})
	})

	reductions := map[string]gpu.ReduceOp{"Sum": gpu.ReduceSum, "Max": gpu.ReduceMax, "Min": gpu.ReduceMin, "SumSquares": gpu.ReduceSumSquares}
	for name, op := range reductions {
		t.Run("Reduce/"+name, func(t *testing.T) {
			c := setup(t)
			for _, n := range StreamSizes {
				for _, r := range [][2]float64{{0.1, 9}, {-9, -0.1}} {
					c.compare(fmt.Sprint(n, r), func(s gpu.Stream, up func([]float64) gpu.Buffer) (gpu.Buffer, error) {
						return s.Reduce(op, up(ramp(n, r[0], r[1])))
					})
				}
			}
		})
		t.Run("ReduceAxis/"+name, func(t *testing.T) {
			c := setup(t)
			for _, shape := range [][]int{{7}, {1, 5}, {5, 1}, {3, 4, 5}, {2, 3, 1, 4, 5}, {300, 7}, {3, 20011}} {
				size := 1
				for _, d := range shape {
					size *= d
				}
				for axis := range shape {
					c.compare(fmt.Sprint(shape, axis), func(s gpu.Stream, up func([]float64) gpu.Buffer) (gpu.Buffer, error) {
						return s.ReduceAxis(op, up(ramp(size, -3, 5)), shape, axis)
					})
				}
			}
		})
	}
	t.Run("Reduce/Infinities", func(t *testing.T) {
		c := setup(t)
		inf := math.Inf(1)
		for _, op := range reductions {
			for _, x := range [][]float64{{inf, 1, 2}, {-inf, -inf, -inf}, {1, inf, 3, 4, 5}} {
				c.compare(fmt.Sprint(op, x), func(s gpu.Stream, up func([]float64) gpu.Buffer) (gpu.Buffer, error) {
					return s.Reduce(op, up(x))
				})
				c.compare(fmt.Sprint("axis", op, x), func(s gpu.Stream, up func([]float64) gpu.Buffer) (gpu.Buffer, error) {
					return s.ReduceAxis(op, up(append(x, x...)), []int{2, len(x)}, 1)
				})
			}
		}
	})

	t.Run("MatMul", func(t *testing.T) {
		c := setup(t)
		for _, d := range [][3]int{{1, 1, 1}, {1, 5, 1}, {5, 1, 3}, {2, 3, 4}, {17, 31, 9}, {64, 64, 64}, {101, 67, 129}} {
			c.compare(fmt.Sprint(d), func(s gpu.Stream, up func([]float64) gpu.Buffer) (gpu.Buffer, error) {
				return s.MatMul(up(ramp(d[0]*d[1], 0, 1)), up(ramp(d[1]*d[2], -1, 2)), d[0], d[1], d[2])
			})
		}
	})

	t.Run("Views", func(t *testing.T) {
		c := setup(t)
		x := ramp(60, -3, 5) // 3 x 4 x 5
		views := []struct {
			name           string
			offset         int
			shape, strides []int
		}{
			{"Identity", 0, []int{3, 4, 5}, []int{20, 5, 1}},
			{"Permute", 0, []int{5, 3, 4}, []int{1, 20, 5}},
			{"Slice", 2 * 5, []int{3, 5}, []int{20, 1}},
			{"Broadcast", 7, []int{4, 3}, []int{0, 1}},
			{"Scalar", 59, nil, nil},
			{"UnusedStride", 0, []int{1, 5}, []int{1 << 40, 1}},
		}
		for _, v := range views {
			c.compare(v.name, func(s gpu.Stream, up func([]float64) gpu.Buffer) (gpu.Buffer, error) {
				return s.Gather(up(x), v.offset, v.shape, v.strides)
			})
		}
		c.compare("Transpose", func(s gpu.Stream, up func([]float64) gpu.Buffer) (gpu.Buffer, error) {
			return gpu.StreamTranspose(s, up(x), 12, 5)
		})
		c.compare("AlignedProduct", func(s gpu.Stream, up func([]float64) gpu.Buffer) (gpu.Buffer, error) {
			// f(A,B) * g(B,C) over (A,B,C) = 3 x 4 x 5
			return s.MulStrided(up(x[:12]), []int{4, 1, 0}, up(x[:20]), []int{0, 5, 1}, []int{3, 4, 5})
		})
	})

	composed := map[string]func(gpu.Stream, gpu.Buffer) (gpu.Buffer, error){
		"Normalize": gpu.StreamNormalize, "Softmax": gpu.StreamSoftmax, "LogSumExp": gpu.StreamLogSumExp, "Variance": gpu.StreamVariance,
		"Dot": func(s gpu.Stream, a gpu.Buffer) (gpu.Buffer, error) { return gpu.StreamDot(s, a, a) },
	}
	for name, f := range composed {
		t.Run("Composed/"+name, func(t *testing.T) {
			c := setup(t)
			for _, n := range []int{1, 3, 257, 100003} {
				c.compare(fmt.Sprint(n), func(s gpu.Stream, up func([]float64) gpu.Buffer) (gpu.Buffer, error) {
					return f(s, up(ramp(n, 0.5, 6)))
				})
			}
		})
	}

	t.Run("VariableElimination", func(t *testing.T) {
		c := setup(t)
		// A -> B -> C, plus A -> C.
		factors := []gpu.FactorData{
			{Variables: []string{"A"}, Shape: []int{2}, Values: []float64{0.6, 0.4}},
			{Variables: []string{"A", "B"}, Shape: []int{2, 2}, Values: []float64{0.9, 0.1, 0.2, 0.8}},
			{Variables: []string{"C", "B", "A"}, Shape: []int{3, 2, 2}, Values: []float64{0.1, 0.3, 0.5, 0.2, 0.2, 0.3, 0.4, 0.1, 0.7, 0.4, 0.1, 0.7}},
		}
		check := func(query, elim []string, ev map[string]int, want []float64) {
			t.Helper()
			got, err := gpu.StreamVE(c.got, factors, query, elim, ev)
			if err != nil {
				t.Fatal(err)
			}
			if !FloatsNear(got, want, tol) {
				t.Errorf("P(%v | %v) = %v, want %v", query, ev, got, want)
			}
		}
		// Expected values are enumerated by hand from the joint distribution.
		joint := func(a, b, cc int) float64 {
			return factors[0].Values[a] * factors[1].Values[a*2+b] * factors[2].Values[cc*4+b*2+a]
		}
		pB, pCA, pAgivenC := make([]float64, 2), make([]float64, 6), make([]float64, 2)
		for a := 0; a < 2; a++ {
			for b := 0; b < 2; b++ {
				for k := 0; k < 3; k++ {
					pB[b] += joint(a, b, k)
					pCA[k*2+a] += joint(a, b, k)
				}
				pAgivenC[a] += joint(a, b, 1)
			}
		}
		evidence := pAgivenC[0] + pAgivenC[1]
		pAgivenC[0] /= evidence
		pAgivenC[1] /= evidence
		check([]string{"B"}, []string{"A", "C"}, nil, pB)
		check([]string{"C", "A"}, []string{"B"}, nil, pCA)
		check([]string{"A"}, []string{"B"}, map[string]int{"C": 1}, pAgivenC)
		if !FloatsNear(pB, []float64{0.62, 0.38}, 1e-12) {
			t.Fatalf("test setup: P(B) = %v", pB)
		}
	})

	t.Run("BuffersAreIndependent", func(t *testing.T) {
		s := setup(t).got
		src := []float64{1, 2, 3}
		a, _ := s.Upload(src)
		src[0] = 99
		doubled, err := s.Unary(gpu.OpAffine, a, 2)
		if err != nil {
			t.Fatal(err)
		}
		s.Release(a) // queued work must still see it
		got, err := s.Download(doubled)
		if err != nil || !FloatsNear(got, []float64{2, 4, 6}, 0) {
			t.Errorf("got %v, %v", got, err)
		}
	})

	t.Run("Errors", func(t *testing.T) {
		s := setup(t).got
		other, _ := open()
		defer other.Close()
		a, _ := s.Upload([]float64{1, 2, 3, 4, 5, 6})
		foreign, _ := other.Upload([]float64{1})
		released, _ := s.Upload([]float64{1})
		s.Release(released)
		s.Release(released) // no-op

		expect := func(name string, want error, f func() (gpu.Buffer, error)) {
			t.Helper()
			if _, err := f(); !errors.Is(err, want) {
				t.Errorf("%s: got %v, want %v", name, err, want)
			}
		}
		expect("empty", gpu.ErrShape, func() (gpu.Buffer, error) { return s.Upload(nil) })
		expect("foreign", gpu.ErrForeignBuffer, func() (gpu.Buffer, error) { return s.Binary(gpu.OpAdd, a, foreign) })
		expect("released", gpu.ErrForeignBuffer, func() (gpu.Buffer, error) { return s.Reduce(gpu.ReduceSum, released) })
		expect("nil", gpu.ErrForeignBuffer, func() (gpu.Buffer, error) { return s.Unary(gpu.OpExp, nil) })
		expect("unary op", gpu.ErrUnsupportedOp, func() (gpu.Buffer, error) { return s.Unary(-1, a) })
		expect("binary op", gpu.ErrUnsupportedOp, func() (gpu.Buffer, error) { return s.Binary(99, a, a) })
		expect("reduce op", gpu.ErrUnsupportedOp, func() (gpu.Buffer, error) { return s.Reduce(99, a) })
		expect("axis op", gpu.ErrUnsupportedOp, func() (gpu.Buffer, error) { return s.ReduceAxis(99, a, []int{6}, 0) })
		expect("matmul", gpu.ErrShape, func() (gpu.Buffer, error) { return s.MatMul(a, a, 2, 3, 3) })
		expect("axis", gpu.ErrShape, func() (gpu.Buffer, error) { return s.ReduceAxis(gpu.ReduceSum, a, []int{2, 3}, 2) })
		expect("shape", gpu.ErrShape, func() (gpu.Buffer, error) { return s.ReduceAxis(gpu.ReduceSum, a, []int{2, 2}, 0) })
		expect("view", gpu.ErrShape, func() (gpu.Buffer, error) { return s.Gather(a, 1, []int{6}, []int{1}) })
		expect("overflow", gpu.ErrShape, func() (gpu.Buffer, error) { return s.Gather(a, 0, []int{3}, []int{math.MaxInt}) })
		expect("negative", gpu.ErrShape, func() (gpu.Buffer, error) { return s.Gather(a, 5, []int{2}, []int{-1}) })
		expect("product", gpu.ErrShape, func() (gpu.Buffer, error) { return s.MulStrided(a, []int{1}, a, []int{2}, []int{6}) })
		if s.Precision() == gpu.Float32 {
			expect("range", gpu.ErrRange, func() (gpu.Buffer, error) { return s.Upload([]float64{1, 1e300}) })
			expect("range param", gpu.ErrRange, func() (gpu.Buffer, error) { return s.Unary(gpu.OpAffine, a, 1e300) })
		}

		if _, err := s.Download(a); err != nil {
			t.Errorf("stream unusable after rejected calls: %v", err)
		}
		if err := s.Close(); err != nil {
			t.Errorf("close: %v", err)
		}
		expect("closed", gpu.ErrStreamClosed, func() (gpu.Buffer, error) { return s.Upload([]float64{1}) })
		if err := s.Flush(); !errors.Is(err, gpu.ErrStreamClosed) {
			t.Errorf("flush after close: %v", err)
		}
		if err := s.Close(); err != nil {
			t.Errorf("second close: %v", err)
		}
	})
}
