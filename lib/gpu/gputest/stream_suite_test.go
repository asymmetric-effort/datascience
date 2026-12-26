//go:build unit

package gputest

import (
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

func TestHostStreamSuite(t *testing.T) {
	RunStreamSuite(t, func() (gpu.Stream, error) { return gpu.NewHostStream(), nil }, 1e-12)
}

type countingBackend struct {
	*gpu.CPUBackend
	opened int
}

func (c *countingBackend) MinStreamWork() int { return 1000 }
func (c *countingBackend) NewStream() (gpu.Stream, error) {
	c.opened++
	return gpu.NewHostStream(), nil
}

func TestVariableEliminationRoutesByWork(t *testing.T) {
	uniform := func(vars []string, n int) gpu.FactorData {
		f := gpu.FactorData{Variables: vars, Values: make([]float64, n*n)}
		f.Shape = []int{n, n}
		for i := range f.Values {
			f.Values[i] = 1
		}
		return f
	}
	for _, tt := range []struct{ n, opened int }{{3, 0}, {20, 1}} {
		b := &countingBackend{CPUBackend: gpu.NewCPUBackend()}
		factors := []gpu.FactorData{uniform([]string{"A", "B"}, tt.n), uniform([]string{"B", "C"}, tt.n)}
		got, err := gpu.VariableElimination(b, factors, []string{"A"}, []string{"B", "C"}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if b.opened != tt.opened {
			t.Errorf("n=%d: opened %d native streams, want %d", tt.n, b.opened, tt.opened)
		}
		if len(got) != tt.n || math.Abs(got[0]-1/float64(tt.n)) > 1e-12 {
			t.Errorf("n=%d: got %v", tt.n, got)
		}
	}
	if _, err := gpu.VariableElimination(gpu.NewCPUBackend(), nil, nil, nil, nil); err == nil {
		t.Error("no error for an empty model")
	}
}
