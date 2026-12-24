//go:build unit

package gputest

import (
	"testing"

	"github.com/asymmetric-effort/datascience/lib/gpu"
)

func TestComplianceSuiteCPU(t *testing.T) {
	b := gpu.NewCPUBackend()
	RunComplianceSuite(t, b, 1e-12)
}
