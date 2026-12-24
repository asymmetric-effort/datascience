//go:build metal && darwin && cgo

package gpu

import "github.com/asymmetric-effort/datascience/lib/gpu/metal"

func init() {
	if b, err := metal.New(); err == nil {
		RegisterBackend(b)
	}
}
