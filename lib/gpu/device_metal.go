//go:build metal && darwin && cgo

package gpu

// This file is compiled only with: go build -tags metal (on macOS with CGO).
// It registers the Metal backend via init() when the metal sub-package
// is implemented in Phase 2.
//
// import "github.com/asymmetric-effort/datascience/lib/gpu/metal"
//
// func init() {
//     if b, err := metal.New(); err == nil {
//         RegisterBackend(b)
//     }
// }
