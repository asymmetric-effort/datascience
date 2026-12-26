//go:build metal && darwin && cgo && unit

package metal

import (
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// TestNumgoMatmulOnMetal checks numgo.MatmulOn end to end on real hardware.
func TestNumgoMatmulOnMetal(t *testing.T) {
	m, err := New()
	if err != nil {
		t.Skipf("Metal not available: %v", err)
	}
	defer m.Close()

	for _, d := range [][3]int{{192, 192, 192}, {301, 257, 203}, {4096, 64, 65}} {
		x, y := make([]float64, d[0]*d[1]), make([]float64, d[1]*d[2])
		for i := range x {
			x[i] = float64(i%17)/3 + 0.1
		}
		for i := range y {
			y[i] = float64(i%19)/7 + 0.1
		}
		a, b := numgo.NewNDArray(d[:2], x), numgo.NewNDArray(d[1:], y)
		got, err := numgo.MatmulOn(m, a, b)
		if err != nil {
			t.Fatal(err)
		}
		want, err := numgo.Matmul(a, b)
		if err != nil {
			t.Fatal(err)
		}
		g, w := got.Data(), want.Data()
		if !isFloat32(g) {
			t.Errorf("%v: did not run on the GPU", d)
		}
		for i := range w {
			if !(math.Abs(g[i]-w[i]) <= 1e-5*math.Abs(w[i])) {
				t.Fatalf("%v[%d]: metal=%v cpu=%v", d, i, g[i], w[i])
			}
		}
	}
}
