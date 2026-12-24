//go:build cuda && cgo

package gpu

// This file is compiled only with: go build -tags cuda (with CGO enabled).
// It will register the CUDA backend via init() when the cuda sub-package
// is implemented.
//
// import "github.com/asymmetric-effort/datascience/lib/gpu/cuda"
//
// func init() {
//     if b, err := cuda.New(); err == nil {
//         RegisterBackend(b)
//     }
// }
