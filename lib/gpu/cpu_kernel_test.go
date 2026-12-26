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

func TestCPUKernel_LeakyReLU(t *testing.T) {
	b := NewCPUBackend()
	got := b.LeakyReLU([]float64{-10, 0, 5}, 0.1)
	if got[0] != -1.0 || got[1] != 0 || got[2] != 5 {
		t.Errorf("got %v", got)
	}
}

func TestCPUKernel_ELU(t *testing.T) {
	b := NewCPUBackend()
	got := b.ELU([]float64{1, 0, -1}, 1.0)
	if got[0] != 1 || got[1] != 0 || math.Abs(got[2]-(math.Exp(-1)-1)) > 1e-12 {
		t.Errorf("got %v", got)
	}
}

func TestCPUKernel_GELU(t *testing.T) {
	b := NewCPUBackend()
	got := b.GELU([]float64{0})
	if got[0] != 0 {
		t.Errorf("gelu(0) = %v, want 0", got[0])
	}
}

func TestCPUKernel_Swish(t *testing.T) {
	b := NewCPUBackend()
	got := b.Swish([]float64{0})
	if got[0] != 0 {
		t.Errorf("swish(0) = %v, want 0", got[0])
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

func TestCPUKernel_ReLUGrad(t *testing.T) {
	b := NewCPUBackend()
	got := b.ReLUGrad([]float64{-1, 2, 0}, []float64{10, 20, 30})
	if got[0] != 0 || got[1] != 20 || got[2] != 0 {
		t.Errorf("got %v", got)
	}
}

func TestCPUKernel_SigmoidGrad(t *testing.T) {
	b := NewCPUBackend()
	got := b.SigmoidGrad([]float64{0.5}, []float64{1.0})
	if math.Abs(got[0]-0.25) > 1e-12 {
		t.Errorf("got %v, want 0.25", got[0])
	}
}

func TestCPUKernel_TanhGrad(t *testing.T) {
	b := NewCPUBackend()
	got := b.TanhGrad([]float64{0}, []float64{1.0})
	if got[0] != 1.0 {
		t.Errorf("got %v, want 1", got[0])
	}
}

func TestCPUKernel_FusedMulAdd(t *testing.T) {
	b := NewCPUBackend()
	got := b.FusedMulAdd([]float64{2, 3}, []float64{4, 5}, []float64{6, 7})
	if got[0] != 14 || got[1] != 22 {
		t.Errorf("got %v", got)
	}
}

func TestCPUKernel_Pow(t *testing.T) {
	b := NewCPUBackend()
	got := b.Pow([]float64{2, 3}, 2)
	if got[0] != 4 || got[1] != 9 {
		t.Errorf("got %v", got)
	}
}

func TestCPUKernel_Sign(t *testing.T) {
	b := NewCPUBackend()
	got := b.Sign([]float64{-5, 0, 3})
	if got[0] != -1 || got[1] != 0 || got[2] != 1 {
		t.Errorf("got %v", got)
	}
}

func TestCPUKernel_Transpose(t *testing.T) {
	b := NewCPUBackend()
	got := b.Transpose([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
	want := []float64{1, 4, 2, 5, 3, 6}
	for i := range got {
		if got[i] != want[i] {
			t.Errorf("[%d]: got %v, want %v", i, got[i], want[i])
		}
	}
}

func TestCPUKernel_SumSquares(t *testing.T) {
	b := NewCPUBackend()
	if b.SumSquares([]float64{3, 4}) != 25 {
		t.Error("expected 25")
	}
}

func TestCPUKernel_Mean(t *testing.T) {
	b := NewCPUBackend()
	if b.Mean([]float64{1, 2, 3, 4, 5}) != 3.0 {
		t.Error("expected 3")
	}
}

func TestCPUKernel_Variance(t *testing.T) {
	b := NewCPUBackend()
	if math.Abs(b.Variance([]float64{1, 2, 3, 4, 5})-2.0) > 1e-12 {
		t.Error("expected 2")
	}
}

func TestCPUKernel_L2Norm(t *testing.T) {
	b := NewCPUBackend()
	if b.L2Norm([]float64{3, 4}) != 5 {
		t.Error("expected 5")
	}
}

func TestCPUKernel_Fill(t *testing.T) {
	b := NewCPUBackend()
	got := b.Fill(3, 7.5)
	if len(got) != 3 || got[0] != 7.5 || got[1] != 7.5 || got[2] != 7.5 {
		t.Errorf("got %v", got)
	}
}

func TestCPUKernel_Arange(t *testing.T) {
	b := NewCPUBackend()
	got := b.Arange(0, 5, 1)
	if len(got) != 5 || got[0] != 0 || got[4] != 4 {
		t.Errorf("got %v", got)
	}
}

func TestCPUKernel_Threshold(t *testing.T) {
	b := NewCPUBackend()
	got := b.Threshold([]float64{-1, 0, 1, 2}, 0, -99)
	if got[0] != -99 || got[1] != -99 || got[2] != 1 || got[3] != 2 {
		t.Errorf("got %v", got)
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
