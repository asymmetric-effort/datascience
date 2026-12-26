//go:build unit

package numgo

import (
	"fmt"
	"math"
	"math/big"
	"math/rand"
	"testing"
)

// textbookMatmul is the definition of the product, one element at a time.
func textbookMatmul(a, b *NDArray) []float64 {
	m, k, n := a.shape[0], a.shape[1], b.shape[1]
	out := make([]float64, m*n)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			sum := 0.0
			for l := 0; l < k; l++ {
				sum += a.Get(i, l) * b.Get(l, j)
			}
			out[i*n+j] = sum
		}
	}
	return out
}

// mixed returns values of both signs spanning many magnitudes, so that sums
// round and cancel.
func mixed(r *rand.Rand, rows, cols int) *NDArray {
	x := make([]float64, rows*cols)
	for i := range x {
		x[i] = (r.Float64()*2 - 1) * math.Pow(10, float64(r.Intn(13)-6))
	}
	return NewNDArray([]int{rows, cols}, x)
}

// TestMatmulThinIsBitIdentical covers products with a dimension below the
// optimized kernel's threshold, which must match the textbook loop exactly.
func TestMatmulThinIsBitIdentical(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	shapes := [][3]int{{1, 1, 1}, {1, 7, 1}, {7, 1, 5}, {2, 3, 4}, {63, 63, 63}, {500, 50, 50}, {50, 500, 50}, {50, 50, 500}, {300, 300, 1}, {1, 300, 300}, {300, 2, 300}, {63, 1000, 70}}
	for _, d := range shapes {
		a, b := mixed(r, d[0], d[1]), mixed(r, d[1], d[2])
		checkBits(t, fmt.Sprint(d), a, b)
	}

	inf, nan := math.Inf(1), math.NaN()
	special := NewNDArray([]int{3, 3}, []float64{0, inf, 1, nan, 0, -1, math.Copysign(0, -1), 1e308, 5e-324})
	checkBits(t, "special values", special, special)
	checkBits(t, "special values times zero", special, Zeros(3, 3))
}

func checkBits(t *testing.T, name string, a, b *NDArray) {
	t.Helper()
	got, err := Matmul(a, b)
	if err != nil {
		t.Fatal(err)
	}
	for i, w := range textbookMatmul(a, b) {
		g := got.data[i]
		if math.Float64bits(g) != math.Float64bits(w) && !(math.IsNaN(g) && math.IsNaN(w)) {
			t.Fatalf("%s [%d]: got %v, want exactly %v", name, i, g, w)
		}
	}
}

// TestMatmulAgainstExactArithmetic checks both the thin path and the optimized
// kernel, including sizes around its 4-element tiles and 256-element blocks,
// against the standard error bound for float64 dot products.
func TestMatmulAgainstExactArithmetic(t *testing.T) {
	r := rand.New(rand.NewSource(2))
	const unit = 0x1p-53
	shapes := [][3]int{{5, 300, 6}, {64, 64, 64}, {65, 67, 66}, {71, 255, 69}, {66, 256, 65}, {67, 257, 70}, {64, 600, 65}, {257, 65, 67}, {65, 66, 258}, {259, 70, 261}}
	for _, d := range shapes {
		m, k, n := d[0], d[1], d[2]
		a, b := mixed(r, m, k), mixed(r, k, n)
		got, err := Matmul(a, b)
		if err != nil {
			t.Fatal(err)
		}
		check := func(i, j int) {
			// 200 bits hold these sums exactly enough to act as the true value.
			exact := new(big.Float).SetPrec(200)
			size := 0.0
			for l := 0; l < k; l++ {
				x, y := a.data[i*k+l], b.data[l*n+j]
				term := new(big.Float).SetPrec(200).Mul(big.NewFloat(x), big.NewFloat(y))
				exact.Add(exact, term)
				size += math.Abs(x * y)
			}
			diff := new(big.Float).SetPrec(200).Sub(big.NewFloat(got.data[i*n+j]), exact)
			e, _ := diff.Float64()
			if !(math.Abs(e) <= float64(k+2)*unit*size) {
				t.Fatalf("%v [%d,%d]: got %v, off by %v", d, i, j, got.data[i*n+j], e)
			}
		}
		// Corners and edges, where tiling mistakes show, plus a random sample.
		for i := 0; i < m; i++ {
			check(i, 0)
			check(i, n-1)
		}
		for j := 0; j < n; j++ {
			check(0, j)
			check(m-1, j)
		}
		for s := 0; s < 500; s++ {
			check(r.Intn(m), r.Intn(n))
		}
	}
}

// TestMatmulIntegersAreExact checks every element: products of small integers
// have no rounding, so any difference is a wrong answer.
func TestMatmulIntegersAreExact(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	ints := func(rows, cols int) *NDArray {
		x := make([]float64, rows*cols)
		for i := range x {
			x[i] = float64(r.Intn(2001) - 1000)
		}
		return NewNDArray([]int{rows, cols}, x)
	}
	for _, d := range [][3]int{{64, 64, 64}, {67, 259, 66}, {257, 66, 67}, {66, 67, 261}, {300, 40, 300}} {
		a, b := ints(d[0], d[1]), ints(d[1], d[2])
		got, err := Matmul(a, b)
		if err != nil {
			t.Fatal(err)
		}
		for i, w := range textbookMatmul(a, b) {
			if got.data[i] != w {
				t.Fatalf("%v [%d]: got %v, want %v", d, i, got.data[i], w)
			}
		}
	}
}

func BenchmarkMatmulThin(b *testing.B) {
	r := rand.New(rand.NewSource(4))
	for _, d := range [][3]int{{4, 4, 4}, {10000, 50, 50}, {1000, 10, 1000}, {1000, 1000, 1}} {
		x, y := mixed(r, d[0], d[1]), mixed(r, d[1], d[2])
		b.Run(fmt.Sprint(d), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				if _, err := Matmul(x, y); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
