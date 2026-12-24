//go:build rocm && cgo

package gpu

import "github.com/asymmetric-effort/datascience/lib/gpu/rocm"

func init() {
	if b, err := rocm.New(); err == nil {
		RegisterBackend(b)
	}
}
