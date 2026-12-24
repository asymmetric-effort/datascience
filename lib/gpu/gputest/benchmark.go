package gputest

import (
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// RunBenchmarkSuite benchmarks key Backend operations at various sizes.
func RunBenchmarkSuite(b *testing.B, backend gpu.Backend) {
	b.Helper()

	b.Run("MatMul_10x10", func(b *testing.B) {
		a := make([]float64, 10*10)
		bm := make([]float64, 10*10)
		for i := range a {
			a[i] = float64(i)
			bm[i] = float64(i)
		}
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			backend.MatMul(a, bm, 10, 10, 10)
		}
	})

	b.Run("MatMul_100x100", func(b *testing.B) {
		a := make([]float64, 100*100)
		bm := make([]float64, 100*100)
		for i := range a {
			a[i] = float64(i % 100)
			bm[i] = float64(i % 100)
		}
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			backend.MatMul(a, bm, 100, 100, 100)
		}
	})

	b.Run("MatMul_1000x1000", func(b *testing.B) {
		a := make([]float64, 1000*1000)
		bm := make([]float64, 1000*1000)
		for i := range a {
			a[i] = float64(i % 1000)
			bm[i] = float64(i % 1000)
		}
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			backend.MatMul(a, bm, 1000, 1000, 1000)
		}
	})

	b.Run("BatchMatMul_100x10x10", func(b *testing.B) {
		a := make([]float64, 100*10*10)
		bm := make([]float64, 100*10*10)
		for i := range a {
			a[i] = float64(i % 100)
			bm[i] = float64(i % 100)
		}
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			backend.BatchMatMul(a, bm, 100, 10, 10, 10)
		}
	})

	b.Run("ElementWiseMul_10000", func(b *testing.B) {
		a := make([]float64, 10000)
		bv := make([]float64, 10000)
		for i := range a {
			a[i] = float64(i)
			bv[i] = float64(i)
		}
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			backend.ElementWiseMul(a, bv)
		}
	})

	b.Run("Softmax_1000", func(b *testing.B) {
		a := make([]float64, 1000)
		for i := range a {
			a[i] = float64(i) / 1000
		}
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			backend.Softmax(a)
		}
	})
}
