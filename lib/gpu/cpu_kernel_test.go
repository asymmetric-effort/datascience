//go:build unit

package gpu

import (
	"math"
	"testing"
)

func TestCPUKernel_ReLU(t *testing.T) {
	b := NewCPUBackend()
	got := b.ReLU([]float64{-2, -1, 0, 1, 2})
	want := []float64{0, 0, 0, 1, 2}
	for i := range got {
		if got[i] != want[i] {
			t.Errorf("[%d]: got %v, want %v", i, got[i], want[i])
		}
	}
}

func TestCPUKernel_Sigmoid(t *testing.T) {
	b := NewCPUBackend()
	got := b.Sigmoid([]float64{0})
	if got[0] != 0.5 {
		t.Errorf("sigmoid(0) = %v, want 0.5", got[0])
	}
}

func TestCPUKernel_Tanh(t *testing.T) {
	b := NewCPUBackend()
	got := b.Tanh([]float64{0})
	if got[0] != 0 {
		t.Errorf("tanh(0) = %v, want 0", got[0])
	}
}

func TestCPUKernel_Clamp(t *testing.T) {
	b := NewCPUBackend()
	got := b.Clamp([]float64{-10, 0.5, 10}, -1, 1)
	want := []float64{-1, 0.5, 1}
	for i := range got {
		if got[i] != want[i] {
			t.Errorf("[%d]: got %v, want %v", i, got[i], want[i])
		}
	}
}

func TestCPUKernel_FusedMulAdd(t *testing.T) {
	b := NewCPUBackend()
	got := b.FusedMulAdd([]float64{2, 3}, []float64{4, 5}, []float64{6, 7})
	want := []float64{14, 22} // 2*4+6, 3*5+7
	for i := range got {
		if got[i] != want[i] {
			t.Errorf("[%d]: got %v, want %v", i, got[i], want[i])
		}
	}
}

func TestCPUKernel_SumSquares(t *testing.T) {
	b := NewCPUBackend()
	got := b.SumSquares([]float64{3, 4})
	if got != 25 {
		t.Errorf("got %v, want 25", got)
	}
}

func TestCPUKernel_Mean(t *testing.T) {
	b := NewCPUBackend()
	got := b.Mean([]float64{1, 2, 3, 4, 5})
	if got != 3.0 {
		t.Errorf("got %v, want 3", got)
	}
}

func TestCPUKernel_Variance(t *testing.T) {
	b := NewCPUBackend()
	got := b.Variance([]float64{1, 2, 3, 4, 5})
	if math.Abs(got-2.0) > 1e-12 {
		t.Errorf("got %v, want 2", got)
	}
}

func TestCPUKernel_InterfaceAssertion(t *testing.T) {
	var b Backend = NewCPUBackend()
	kb, ok := AsKernelBackend(b)
	if !ok {
		t.Fatal("CPUBackend should implement KernelBackend")
	}
	if kb.Name() != "cpu" {
		t.Errorf("got %q, want cpu", kb.Name())
	}
}
