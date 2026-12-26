//go:build rocm && cgo

package rocm

import "github.com/asymmetric-effort/datascience/lib/gpu"

func init() {
	if b, err := New(); err == nil {
		gpu.RegisterBackend(b)
	}
}
