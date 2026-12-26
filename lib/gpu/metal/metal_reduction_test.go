//go:build metal && darwin && cgo && unit

package metal

import (
	"fmt"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// reductionSizes covers partial, exact and just-over threadgroups (256), and
// inputs long enough to expose float32 accumulation error.
var reductionSizes = []int{1, 2, 3, 4, 5, 6, 7, 8, 100, 255, 256, 257, 259, 300, 511, 513, 1000, 1024, 100003, 1000003}

const minNormalFloat32 = 0x1p-126

func relErr(got, want float64) float64 {
	return math.Abs(got-want) / math.Max(1, math.Abs(want))
}

func TestMetalReductionsRunOnGPU(t *testing.T) {
	m := getBackend(t)
	defer m.Close()
	if !m.ctx.reductionsOnGPU() {
		t.Fatal("reduction shaders did not compile; reductions are using the CPU fallback")
	}
}

func TestMetalReductionsVsCPU(t *testing.T) {
	m := getBackend(t)
	defer m.Close()
	cpu := gpu.NewCPUBackend()
	const tol = 1e-6

	inputs := []struct {
		name string
		at   func(i int) float64
	}{
		{"integers", func(i int) float64 { return float64(i%97) + 1 }},
		{"fractions", func(i int) float64 { return float64(i%89)*0.1 + 0.1 }},
		{"negative", func(i int) float64 { return -float64(i%83)*0.3 - 0.7 }},
	}
	for _, in := range inputs {
		for _, n := range reductionSizes {
			t.Run(fmt.Sprintf("%s/%d", in.name, n), func(t *testing.T) {
				a := make([]float64, n)
				for i := range a {
					a[i] = in.at(i)
				}
				scalars := []struct {
					name      string
					got, want float64
				}{
					{"Sum", m.Sum(a), cpu.Sum(a)},
					{"Max", m.Max(a), cpu.Max(a)},
					{"Min", m.Min(a), cpu.Min(a)},
					{"SumSquares", m.SumSquares(a), cpu.SumSquares(a)},
					{"Mean", m.Mean(a), cpu.Mean(a)},
					{"Variance", m.Variance(a), cpu.Variance(a)},
					{"L2Norm", m.L2Norm(a), cpu.L2Norm(a)},
				}
				for _, s := range scalars {
					if !(relErr(s.got, s.want) <= tol) {
						t.Errorf("%s: metal=%v cpu=%v", s.name, s.got, s.want)
					}
				}
				vectors := []struct {
					name      string
					got, want []float64
				}{
					{"Normalize", m.Normalize(a), cpu.Normalize(a)},
					{"Softmax", m.Softmax(a), cpu.Softmax(a)},
				}
				for _, v := range vectors {
					var sum float64
					for i := range v.want {
						sum += v.got[i]
						// Relative to the element: these are tiny for large n.
						// Below the smallest normal float32 the GPU flushes to 0.
						if !(math.Abs(v.got[i]-v.want[i]) <= 1e-5*math.Abs(v.want[i])+minNormalFloat32) {
							t.Fatalf("%s[%d]: metal=%v cpu=%v", v.name, i, v.got[i], v.want[i])
						}
					}
					if !(math.Abs(sum-1) <= tol) {
						t.Errorf("%s sums to %v", v.name, sum)
					}
				}
			})
		}
	}
}

// TestMetalReductionsSeeEveryElement puts the only distinctive value at each
// position in turn, so a dropped element cannot go unnoticed.
func TestMetalReductionsSeeEveryElement(t *testing.T) {
	m := getBackend(t)
	defer m.Close()
	for _, n := range []int{3, 7, 255, 259, 300} {
		a := make([]float64, n)
		for i := range a {
			a[i] = 5
			if got := m.Max(a); got != 5 {
				t.Fatalf("n=%d: Max missed index %d: got %v", n, i, got)
			}
			if got := m.Sum(a); got != 5 {
				t.Fatalf("n=%d: Sum missed index %d: got %v", n, i, got)
			}
			a[i] = -5
			if got := m.Min(a); got != -5 {
				t.Fatalf("n=%d: Min missed index %d: got %v", n, i, got)
			}
			a[i] = 0
		}
	}
}

func TestMetalNormalizeZeroSum(t *testing.T) {
	m := getBackend(t)
	defer m.Close()
	for i, v := range m.Normalize([]float64{1, -1, 2, -2, 0}) {
		if v != 0 {
			t.Errorf("index %d: got %v, want 0", i, v)
		}
	}
}

func BenchmarkMetalSum(b *testing.B) {
	m, err := New()
	if err != nil {
		b.Skipf("Metal not available: %v", err)
	}
	m.alwaysGPU = true
	defer m.Close()
	cpu := gpu.NewCPUBackend()
	for _, n := range []int{1000, 100000, 10000000} {
		a := make([]float64, n)
		for i := range a {
			a[i] = 0.1
		}
		b.Run(fmt.Sprintf("metal/%d", n), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				m.Sum(a)
			}
		})
		b.Run(fmt.Sprintf("cpu/%d", n), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				cpu.Sum(a)
			}
		})
	}
}
