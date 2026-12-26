//go:build unit

package software

import (
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

// Note: compliance suite tests (RunComplianceSuite, RunKernelComplianceSuite) run
// in gputest/ which imports this package. Tests here validate cross-backend
// correctness directly against CPUBackend without the gputest dependency.

// --- Interface assertions ---

func TestInterfaceAssertions(t *testing.T) {
	tests := []struct {
		name string
		b    gpu.Backend
	}{
		{"Metal", NewMetalBackend()},
		{"CUDA", NewCUDABackend()},
		{"ROCm", NewROCmBackend()},
	}
	for _, tt := range tests {
		t.Run(tt.name+"/Backend", func(t *testing.T) {
			_ = tt.b // compiles = implements Backend
		})
		t.Run(tt.name+"/GPUBackend", func(t *testing.T) {
			gb, ok := tt.b.(gpu.GPUBackend)
			if !ok {
				t.Fatal("should implement GPUBackend")
			}
			_ = gb.DeviceType()
		})
		t.Run(tt.name+"/KernelBackend", func(t *testing.T) {
			kb, ok := gpu.AsKernelBackend(tt.b)
			if !ok {
				t.Fatal("should implement KernelBackend")
			}
			_ = kb.ReLU([]float64{1})
		})
	}
}

// --- Cross-backend correctness: every op vs CPU ---

func TestCrossBackend_AllOps(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	backends := []struct {
		name string
		b    gpu.KernelBackend
		tol  float64
	}{
		{"Metal", NewMetalBackend(), 1e-5},
		{"CUDA", NewCUDABackend(), 1e-12},
		{"ROCm", NewROCmBackend(), 1e-12},
	}

	a := []float64{1.1, 2.2, 3.3, 4.4, 5.5}
	b := []float64{0.5, 1.5, 2.5, 3.5, 4.5}

	for _, cb := range backends {
		t.Run(cb.name, func(t *testing.T) {
			tol := cb.tol
			kb := cb.b

			// Backend methods
			assertNear(t, "sum", kb.Sum(a), cpu.Sum(a), tol)
			assertNear(t, "max", kb.Max(a), cpu.Max(a), tol)
			assertNear(t, "min", kb.Min(a), cpu.Min(a), tol)
			assertEqual(t, "argmax", kb.ArgMax(a), cpu.ArgMax(a))
			assertEqual(t, "argmin", kb.ArgMin(a), cpu.ArgMin(a))
			assertNear(t, "dot", kb.Dot(a, b), cpu.Dot(a, b), tol)
			assertFloatsNear(t, "add", kb.ElementWiseAdd(a, b), cpu.ElementWiseAdd(a, b), tol)
			assertFloatsNear(t, "sub", kb.ElementWiseSub(a, b), cpu.ElementWiseSub(a, b), tol)
			assertFloatsNear(t, "mul", kb.ElementWiseMul(a, b), cpu.ElementWiseMul(a, b), tol)
			assertFloatsNear(t, "div", kb.ElementWiseDiv(a, b), cpu.ElementWiseDiv(a, b), tol)
			assertFloatsNear(t, "smul", kb.ScalarMul(a, 2.5), cpu.ScalarMul(a, 2.5), tol)
			assertFloatsNear(t, "sadd", kb.ScalarAdd(a, 2.5), cpu.ScalarAdd(a, 2.5), tol)
			assertFloatsNear(t, "exp", kb.Exp(a), cpu.Exp(a), tol)
			assertFloatsNear(t, "log", kb.Log(a), cpu.Log(a), tol)
			assertFloatsNear(t, "sqrt", kb.Sqrt(a), cpu.Sqrt(a), tol)
			assertFloatsNear(t, "abs", kb.Abs([]float64{-3, -1, 0, 1, 3}), cpu.Abs([]float64{-3, -1, 0, 1, 3}), tol)
			assertFloatsNear(t, "norm", kb.Normalize(a), cpu.Normalize(a), tol)
			assertFloatsNear(t, "softmax", kb.Softmax(a), cpu.Softmax(a), tol)
			assertNear(t, "lse", kb.LogSumExp(a), cpu.LogSumExp(a), tol)
			assertFloatsNear(t, "matmul", kb.MatMul([]float64{1, 2, 3, 4}, []float64{5, 6, 7, 8}, 2, 2, 2),
				cpu.MatMul([]float64{1, 2, 3, 4}, []float64{5, 6, 7, 8}, 2, 2, 2), tol)
			assertFloatsNear(t, "bmm", kb.BatchMatMul([]float64{1, 2, 3, 4, 5, 6, 7, 8}, []float64{1, 0, 0, 1, 2, 0, 0, 2}, 2, 2, 2, 2),
				cpu.BatchMatMul([]float64{1, 2, 3, 4, 5, 6, 7, 8}, []float64{1, 0, 0, 1, 2, 0, 0, 2}, 2, 2, 2, 2), tol)
			assertFloatsNear(t, "bnorm", kb.BatchNormalize([]float64{1, 2, 3, 4}, 2, 2),
				cpu.BatchNormalize([]float64{1, 2, 3, 4}, 2, 2), tol)

			// KernelBackend methods
			inputs := []float64{-2, -1, 0, 1, 2}
			assertFloatsNear(t, "relu", kb.ReLU(inputs), cpu.ReLU(inputs), tol)
			assertFloatsNear(t, "lrelu", kb.LeakyReLU(inputs, 0.01), cpu.LeakyReLU(inputs, 0.01), tol)
			assertFloatsNear(t, "elu", kb.ELU(inputs, 1.0), cpu.ELU(inputs, 1.0), tol)
			assertFloatsNear(t, "gelu", kb.GELU(inputs), cpu.GELU(inputs), tol)
			assertFloatsNear(t, "swish", kb.Swish(inputs), cpu.Swish(inputs), tol)
			assertFloatsNear(t, "sig", kb.Sigmoid(inputs), cpu.Sigmoid(inputs), tol)
			assertFloatsNear(t, "tanh", kb.Tanh(inputs), cpu.Tanh(inputs), tol)
			assertFloatsNear(t, "clamp", kb.Clamp(inputs, -1, 1), cpu.Clamp(inputs, -1, 1), tol)

			grad := []float64{1, 1, 1, 1, 1}
			assertFloatsNear(t, "relu_grad", kb.ReLUGrad(inputs, grad), cpu.ReLUGrad(inputs, grad), tol)
			sigOut := cpu.Sigmoid(inputs)
			assertFloatsNear(t, "sig_grad", kb.SigmoidGrad(sigOut, grad), cpu.SigmoidGrad(sigOut, grad), tol)
			tanhOut := cpu.Tanh(inputs)
			assertFloatsNear(t, "tanh_grad", kb.TanhGrad(tanhOut, grad), cpu.TanhGrad(tanhOut, grad), tol)

			assertFloatsNear(t, "fma", kb.FusedMulAdd(a, b, a), cpu.FusedMulAdd(a, b, a), tol)
			assertFloatsNear(t, "pow", kb.Pow(a, 2), cpu.Pow(a, 2), tol)
			assertFloatsNear(t, "sign", kb.Sign([]float64{-5, 0, 5}), cpu.Sign([]float64{-5, 0, 5}), tol)
			assertFloatsNear(t, "trans", kb.Transpose([]float64{1, 2, 3, 4, 5, 6}, 2, 3),
				cpu.Transpose([]float64{1, 2, 3, 4, 5, 6}, 2, 3), tol)
			assertNear(t, "ss", kb.SumSquares(a), cpu.SumSquares(a), tol)
			assertNear(t, "mean", kb.Mean(a), cpu.Mean(a), tol)
			assertNear(t, "var", kb.Variance(a), cpu.Variance(a), tol)
			assertNear(t, "l2", kb.L2Norm(a), cpu.L2Norm(a), tol)
			assertFloatsNear(t, "fill", kb.Fill(5, 3.14), cpu.Fill(5, 3.14), tol)
			assertFloatsNear(t, "arange", kb.Arange(0, 5, 1), cpu.Arange(0, 5, 1), tol)
			assertFloatsNear(t, "thresh", kb.Threshold(inputs, 0, -99), cpu.Threshold(inputs, 0, -99), tol)
		})
	}
}

// --- Device identity ---

func TestMetalIdentity(t *testing.T) {
	b := NewMetalBackend()
	assertEqual(t, "name", b.Name(), "software-metal")
	assertEqual(t, "type", b.DeviceType(), gpu.MPS)
	assertEqual(t, "count", b.DeviceCount(), 1)
	assertTrue(t, "avail", b.IsAvailable())
	b.Close()
	assertTrue(t, "closed", !b.IsAvailable())
}

func TestCUDAIdentity(t *testing.T) {
	b := NewCUDABackend()
	assertEqual(t, "name", b.Name(), "software-cuda")
	assertEqual(t, "type", b.DeviceType(), gpu.CUDA)
	assertEqual(t, "count", b.DeviceCount(), 1)
	assertTrue(t, "avail", b.IsAvailable())
}

func TestROCmIdentity(t *testing.T) {
	b := NewROCmBackend()
	assertEqual(t, "name", b.Name(), "software-rocm")
	assertEqual(t, "type", b.DeviceType(), gpu.ROCm)
	assertEqual(t, "count", b.DeviceCount(), 1)
}

// --- CUDA memory tracking ---

func TestCUDAMemoryTracking(t *testing.T) {
	b := NewCUDABackend()
	assertEqual(t, "init", b.MemoryUsed(), int64(0))
	data := b.Alloc(100)
	assertEqual(t, "alloc", b.MemoryUsed(), int64(800))
	b.Free(data)
	assertEqual(t, "free", b.MemoryUsed(), int64(0))
}

// --- Registration with backend registry ---

func TestRegistration(t *testing.T) {
	gpu.ResetBackend()
	defer gpu.ResetBackend()

	metal := NewMetalBackend()
	cuda := NewCUDABackend()
	gpu.RegisterBackend(metal)
	gpu.RegisterBackend(cuda)

	selected := gpu.SelectBackend()
	assertEqual(t, "priority", selected.Name(), "software-cuda") // CUDA > MPS
}

// --- Utility / lifecycle coverage ---

func TestMetalUtility(t *testing.T) {
	b := NewMetalBackend()
	data := b.Alloc(10)
	assertEqual(t, "alloc len", len(data), 10)
	b.Free(data)
	d := b.CopyToDevice([]float64{1, 2})
	assertEqual(t, "copy2dev", d[0], 1.0)
	h := b.CopyFromDevice([]float64{3, 4})
	assertEqual(t, "copyfromdev", h[0], 3.0)
	assertEqual(t, "devname", b.DeviceName(0), "Software Metal (Apple M1 simulator)")
	assertEqual(t, "devname1", b.DeviceName(1), "")
	assertTrue(t, "memused>=0", b.MemoryUsed() >= 0)
	assertTrue(t, "memtotal>0", b.MemoryTotal() > 0)
	b.Close()
	b.Close() // double close safe
}

func TestCUDAUtility(t *testing.T) {
	b := NewCUDABackend()
	b.Close()
	assertTrue(t, "closed", !b.IsAvailable())
	d := b.CopyToDevice([]float64{1, 2})
	assertEqual(t, "copy2dev", d[0], 1.0)
	h := b.CopyFromDevice([]float64{3, 4})
	assertEqual(t, "copyfromdev", h[0], 3.0)
	assertEqual(t, "devname", b.DeviceName(0), "Software CUDA (NVIDIA GPU simulator)")
	assertEqual(t, "devname1", b.DeviceName(1), "")
	assertTrue(t, "memtotal>0", b.MemoryTotal() > 0)
	// Free more than allocated clamps to 0
	b2 := NewCUDABackend()
	b2.Free(make([]float64, 100))
	assertEqual(t, "overfree", b2.MemoryUsed(), int64(0))
}

func TestROCmUtility(t *testing.T) {
	b := NewROCmBackend()
	assertTrue(t, "avail", b.IsAvailable())
	b.Close()
	assertTrue(t, "closed", !b.IsAvailable())
	assertEqual(t, "devname", b.DeviceName(0), "Software ROCm (AMD GPU simulator)")
	assertEqual(t, "devname1", b.DeviceName(1), "")
	assertTrue(t, "memtotal>0", b.MemoryTotal() > 0)
}

func TestFactorOps(t *testing.T) {
	cpu := gpu.NewCPUBackend()
	backends := []struct {
		name string
		b    gpu.Backend
		tol  float64
	}{
		{"Metal", NewMetalBackend(), 1e-5},
		{"CUDA", NewCUDABackend(), 1e-12},
		{"ROCm", NewROCmBackend(), 1e-12},
	}
	aV := []float64{0.3, 0.7}
	bV := []float64{0.2, 0.5, 0.3}
	vals := []float64{1, 2, 3, 4, 5, 6}
	shape := []int{2, 3}

	for _, cb := range backends {
		t.Run(cb.name, func(t *testing.T) {
			assertFloatsNear(t, "fprod", cb.b.FactorProduct(aV, []int{2}, bV, []int{3}, []int{2, 3}),
				cpu.FactorProduct(aV, []int{2}, bV, []int{3}, []int{2, 3}), cb.tol)
			gotV, _ := cb.b.Marginalize(vals, shape, 0)
			wantV, _ := cpu.Marginalize(vals, shape, 0)
			assertFloatsNear(t, "marg", gotV, wantV, cb.tol)
			gotV2, _ := cb.b.FactorReduce(vals, shape, 1, 2)
			wantV2, _ := cpu.FactorReduce(vals, shape, 1, 2)
			assertFloatsNear(t, "fred", gotV2, wantV2, cb.tol)
			gotV3, _ := cb.b.FactorMaximize(vals, shape, 1)
			wantV3, _ := cpu.FactorMaximize(vals, shape, 1)
			assertFloatsNear(t, "fmax", gotV3, wantV3, cb.tol)
		})
	}
}

func TestNormalizeZero(t *testing.T) {
	for _, b := range []gpu.Backend{NewMetalBackend(), NewCUDABackend(), NewROCmBackend()} {
		got := b.Normalize([]float64{0, 0, 0})
		for i, v := range got {
			if v != 0 {
				t.Errorf("%s norm zero[%d]=%v", b.Name(), i, v)
			}
		}
	}
}

func TestMinSingleElement(t *testing.T) {
	for _, b := range []gpu.Backend{NewMetalBackend(), NewCUDABackend()} {
		assertEqual(t, b.Name()+" min", b.Min([]float64{42}), 42.0)
	}
}

func TestArgMinSingleElement(t *testing.T) {
	for _, b := range []gpu.Backend{NewMetalBackend(), NewCUDABackend()} {
		assertEqual(t, b.Name()+" argmin", b.ArgMin([]float64{42}), 0)
	}
}

// --- Assert helpers (local to this package's tests) ---

func assertNear(t *testing.T, label string, got, want, tol float64) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Errorf("%s: got %v, want %v", label, got, want)
	}
}

func assertFloatsNear(t *testing.T, label string, got, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Errorf("%s: len %d != %d", label, len(got), len(want))
		return
	}
	for i := range got {
		if math.Abs(got[i]-want[i]) > tol {
			t.Errorf("%s[%d]: got %v, want %v", label, i, got[i], want[i])
			return
		}
	}
}

func assertEqual[T comparable](t *testing.T, label string, got, want T) {
	t.Helper()
	if got != want {
		t.Errorf("%s: got %v, want %v", label, got, want)
	}
}

func assertTrue(t *testing.T, label string, cond bool) {
	t.Helper()
	if !cond {
		t.Errorf("%s: expected true", label)
	}
}
