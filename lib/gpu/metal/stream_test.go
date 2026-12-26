//go:build metal && darwin && cgo && unit

package metal

import (
	"fmt"
	"sync"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
	"github.com/asymmetric-effort/datascience/lib/gpu/gputest"
)

func TestMetalStreamSuite(t *testing.T) {
	m := getBackend(t)
	defer m.Close()
	gputest.RunStreamSuite(t, m.NewStream, 2e-6)
}

func TestMetalStreamsInParallel(t *testing.T) {
	m := getBackend(t)
	defer m.Close()
	var wg sync.WaitGroup
	for g := 1; g <= 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			s, err := m.NewStream()
			if err != nil {
				t.Error(err)
				return
			}
			defer s.Close()
			x := make([]float64, 1000)
			for i := range x {
				x[i] = float64(g)
			}
			for i := 0; i < 50; i++ {
				a, _ := s.Upload(x)
				sum, err := s.Reduce(gpu.ReduceSum, a)
				if err != nil {
					t.Error(err)
					return
				}
				got, err := s.Download(sum)
				if err != nil || got[0] != float64(1000*g) {
					t.Errorf("stream %d: got %v, %v", g, got, err)
					return
				}
				s.Release(a)
				s.Release(sum)
			}
		}()
	}
	wg.Wait()
}

func TestMetalStreamAfterBackendClose(t *testing.T) {
	m := getBackend(t)
	s, err := m.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	m.Close()
	if _, err := m.NewStream(); err == nil {
		t.Error("NewStream succeeded on a closed backend")
	}
	a, err := s.Upload([]float64{1, 2})
	if err != nil {
		t.Fatal(err)
	}
	if got, err := s.Download(a); err != nil || got[1] != 2 {
		t.Errorf("open stream broke when its backend closed: %v, %v", got, err)
	}
}

func BenchmarkVariableElimination(b *testing.B) {
	m, err := New()
	if err != nil {
		b.Skipf("Metal not available: %v", err)
	}
	defer m.Close()
	for _, k := range []int{8, 14, 18} {
		factor := func(first int) gpu.FactorData {
			f := gpu.FactorData{Values: make([]float64, 1<<k)}
			for i := 0; i < k; i++ {
				f.Variables = append(f.Variables, string(rune('A'+first+i)))
				f.Shape = append(f.Shape, 2)
			}
			for i := range f.Values {
				f.Values[i] = float64(i%7) + 1
			}
			return f
		}
		factors := []gpu.FactorData{factor(0), factor(1)}
		for name, backend := range map[string]gpu.Backend{"cpu": gpu.NewCPUBackend(), "auto": m} {
			b.Run(fmt.Sprintf("%dvars/%s", k+1, name), func(b *testing.B) {
				for i := 0; i < b.N; i++ {
					if _, err := gpu.VariableElimination(backend, factors, []string{"A"}, factors[1].Variables, nil); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
