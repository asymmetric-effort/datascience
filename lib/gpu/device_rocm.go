//go:build rocm && cgo

package gpu

// This file is compiled only with: go build -tags rocm (with CGO enabled).
// It will register the ROCm backend via init() when the rocm sub-package
// is implemented.
//
// import "github.com/asymmetric-effort/datascience/lib/gpu/rocm"
//
// func init() {
//     if b, err := rocm.New(); err == nil {
//         RegisterBackend(b)
//     }
// }
