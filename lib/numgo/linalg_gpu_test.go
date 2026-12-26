//go:build unit

package numgo

import (
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
	"github.com/asymmetric-effort/datascience/lib/gpu/software"
)

// fakeGPU is a float32 GPU that counts products.
type fakeGPU struct {
	*software.MetalBackend
	offline bool
	calls   int
}

func (f *fakeGPU) IsAvailable() bool { return !f.offline }
func (f *fakeGPU) MatMul(a, b []float64, m, k, n int) []float64 {
	f.calls++
	return f.MetalBackend.MatMul(a, b, m, k, n)
}

func filled(rows, cols int, scale float64) *NDArray {
	x := make([]float64, rows*cols)
	for i := range x {
		x[i] = float64(i%13+1) * scale
	}
	return NewNDArray([]int{rows, cols}, x)
}

func assertSame(t *testing.T, got, want *NDArray, tol float64) {
	t.Helper()
	if got.shape[0] != want.shape[0] || got.shape[1] != want.shape[1] {
		t.Fatalf("shape %v, want %v", got.shape, want.shape)
	}
	for i, w := range want.data {
		if !(math.Abs(got.data[i]-w) <= tol*math.Abs(w)) {
			t.Fatalf("[%d]: got %v, want %v", i, got.data[i], w)
		}
	}
}

func TestMatmulOnRouting(t *testing.T) {
	tests := []struct {
		name    string
		m, k, n int
		offline bool
		onGPU   bool
	}{
		{"large", 192, 192, 192, false, true},
		{"rectangular", 300, 200, 150, false, true},
		{"just too small", 192, 192, 191, false, false},
		{"small", 3, 4, 5, false, false},
		{"mostly copying", 1000, 8, 1000, false, false},
		{"unavailable", 192, 192, 192, true, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dev := &fakeGPU{MetalBackend: software.NewMetalBackend(), offline: tt.offline}
			x, y := filled(tt.m, tt.k, 0.1), filled(tt.k, tt.n, 0.3)
			got, err := MatmulOn(dev, x, y)
			if err != nil {
				t.Fatal(err)
			}
			if (dev.calls > 0) != tt.onGPU {
				t.Errorf("used GPU: %v, want %v", dev.calls > 0, tt.onGPU)
			}
			want, _ := Matmul(x, y)
			tol := 0.0
			if tt.onGPU {
				tol = 1e-5
			}
			assertSame(t, got, want, tol)
		})
	}
}

func TestMatmulOnWithoutGPU(t *testing.T) {
	x, y := filled(192, 192, 0.1), filled(192, 192, 0.3)
	want, _ := Matmul(x, y)
	for name, b := range map[string]gpu.Backend{"nil": nil, "cpu": gpu.NewCPUBackend()} {
		got, err := MatmulOn(b, x, y)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		assertSame(t, got, want, 0)
	}
}

func TestMatmulOnFloat32Overflow(t *testing.T) {
	dev := &fakeGPU{MetalBackend: software.NewMetalBackend()}
	x, y := filled(192, 192, 1e30), filled(192, 192, 1e30)
	got, err := MatmulOn(dev, x, y)
	if err != nil {
		t.Fatal(err)
	}
	if dev.calls != 1 {
		t.Errorf("GPU calls = %d, want 1", dev.calls)
	}
	want, _ := Matmul(x, y)
	assertSame(t, got, want, 0)
}

func TestMatmulOnShapeErrors(t *testing.T) {
	dev := &fakeGPU{MetalBackend: software.NewMetalBackend()}
	if _, err := MatmulOn(dev, filled(200, 200, 1), filled(201, 200, 1)); err == nil {
		t.Error("no error for mismatched inner dimensions")
	}
	if _, err := MatmulOn(dev, NewNDArray([]int{3}, nil), filled(3, 3, 1)); err == nil {
		t.Error("no error for a 1D input")
	}
}
