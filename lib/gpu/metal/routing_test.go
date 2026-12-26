//go:build metal && darwin && cgo && unit

package metal

import (
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// isFloat32 reports whether every value survives a float32 round trip, which
// shows that it was computed by a shader rather than in float64.
func isFloat32(x []float64) bool {
	for _, v := range x {
		if float64(float32(v)) != v {
			return false
		}
	}
	return true
}

func TestRoutingBySize(t *testing.T) {
	m, err := New()
	if err != nil {
		t.Skipf("Metal not available: %v", err)
	}
	defer m.Close()
	cpu := gpu.NewCPUBackend()

	thirds := func(n int) []float64 {
		x := make([]float64, n)
		for i := range x {
			x[i] = float64(i%50+1) / 3
		}
		return x
	}
	square := func(b gpu.Backend, side int) []float64 {
		return b.MatMul(thirds(side*side), thirds(side*side), side, side, side)
	}
	tests := []struct {
		name string
		run  func(b gpu.KernelBackend) []float64
		gpu  bool
	}{
		{"small Pow", func(b gpu.KernelBackend) []float64 { return b.Pow(thirds(minPow-1), 1.5) }, false},
		{"large Pow", func(b gpu.KernelBackend) []float64 { return b.Pow(thirds(minPow), 1.5) }, true},
		{"small MatMul", func(b gpu.KernelBackend) []float64 { return square(b, 127) }, false},
		{"large MatMul", func(b gpu.KernelBackend) []float64 { return square(b, 128) }, true},
		{"large Add", func(b gpu.KernelBackend) []float64 { x := thirds(2_000_001); return b.ElementWiseAdd(x, x) }, false},
		{"large Sum", func(b gpu.KernelBackend) []float64 { return []float64{b.Sum(thirds(2_000_001))} }, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, want := tt.run(m), tt.run(cpu)
			if isFloat32(got) != tt.gpu {
				t.Errorf("ran on GPU: %v, want %v", !tt.gpu, tt.gpu)
			}
			for i := range want {
				if tt.gpu && relErr(got[i], want[i]) > 1e-5 || !tt.gpu && got[i] != want[i] {
					t.Fatalf("[%d]: got %v, want %v", i, got[i], want[i])
				}
			}
		})
	}
}
