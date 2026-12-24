//go:build cuda && cgo

package gpu

import "github.com/asymmetric-effort/datascience/lib/gpu/cuda"

func init() {
	if b, err := cuda.New(); err == nil {
		RegisterBackend(b)
	}
}
