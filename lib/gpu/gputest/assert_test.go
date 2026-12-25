//go:build unit

package gputest

import (
	"math"
	"testing"
)

// mockT captures whether a test helper reported a failure.
type mockT struct {
	failed bool
	msg    string
}

func (m *mockT) Helper()                        {}
func (m *mockT) Errorf(format string, a ...any) { m.failed = true }

// --- assertNear ---

func TestAssertNear_Pass(t *testing.T) {
	assertNear(t, "pass", 1.0, 1.0, 1e-12)
}

func TestAssertNear_Fail(t *testing.T) {
	m := &mockT{}
	assertNear(m, "fail", 1.0, 2.0, 0.5)
	if !m.failed {
		t.Error("should have failed")
	}
}

// --- assertFloatsNear ---

func TestAssertFloatsNear_Pass(t *testing.T) {
	assertFloatsNear(t, "pass", []float64{1, 2}, []float64{1, 2}, 1e-12)
}

func TestAssertFloatsNear_Fail(t *testing.T) {
	m := &mockT{}
	assertFloatsNear(m, "fail", []float64{1}, []float64{2}, 0.5)
	if !m.failed {
		t.Error("should have failed")
	}
}

// --- assertIntsEqual ---

func TestAssertIntsEqual_Pass(t *testing.T) {
	assertIntsEqual(t, "pass", []int{1, 2}, []int{1, 2})
}

func TestAssertIntsEqual_Fail(t *testing.T) {
	m := &mockT{}
	assertIntsEqual(m, "fail", []int{1}, []int{2})
	if !m.failed {
		t.Error("should have failed")
	}
}

// --- assertEqual ---

func TestAssertEqual_Pass(t *testing.T) {
	assertEqual(t, "pass", 42, 42)
}

func TestAssertEqual_Fail(t *testing.T) {
	m := &mockT{}
	assertEqual(m, "fail", 1, 2)
	if !m.failed {
		t.Error("should have failed")
	}
}

// --- assertTrue ---

func TestAssertTrue_Pass(t *testing.T) {
	assertTrue(t, "pass", true)
}

func TestAssertTrue_Fail(t *testing.T) {
	m := &mockT{}
	assertTrue(m, "fail", false)
	if !m.failed {
		t.Error("should have failed")
	}
}

// --- assertNonNegative ---

func TestAssertNonNegative_Pass(t *testing.T) {
	assertNonNegative(t, "pass", 0)
}

func TestAssertNonNegative_Fail(t *testing.T) {
	m := &mockT{}
	assertNonNegative(m, "fail", -1)
	if !m.failed {
		t.Error("should have failed")
	}
}

// --- assertLenEqual ---

func TestAssertLenEqual_Pass(t *testing.T) {
	assertLenEqual(t, "pass", make([]float64, 5), 5)
}

func TestAssertLenEqual_Fail(t *testing.T) {
	m := &mockT{}
	assertLenEqual(m, "fail", make([]float64, 3), 5)
	if !m.failed {
		t.Error("should have failed")
	}
}

// --- assertZeroed ---

func TestAssertZeroed_Pass(t *testing.T) {
	assertZeroed(t, "pass", make([]float64, 5))
}

func TestAssertZeroed_Fail(t *testing.T) {
	m := &mockT{}
	assertZeroed(m, "fail", []float64{0, 1, 0})
	if !m.failed {
		t.Error("should have failed")
	}
}

// --- assertNotShared ---

func TestAssertNotShared_Pass(t *testing.T) {
	a := []float64{1, 2}
	b := []float64{1, 2}
	assertNotShared(t, "pass", a, b)
}

func TestAssertNotShared_Empty(t *testing.T) {
	assertNotShared(t, "empty", []float64{}, []float64{})
}

func TestAssertNotShared_Fail(t *testing.T) {
	m := &mockT{}
	a := []float64{1, 2}
	assertNotShared(m, "fail", a, a) // same slice
	if !m.failed {
		t.Error("should have failed for shared slices")
	}
}

// --- assertSumsToOne ---

func TestAssertSumsToOne_Pass(t *testing.T) {
	assertSumsToOne(t, "pass", []float64{0.25, 0.25, 0.5}, 1e-12)
}

func TestAssertSumsToOne_Fail(t *testing.T) {
	m := &mockT{}
	assertSumsToOne(m, "fail", []float64{1, 2, 3}, 1e-12)
	if !m.failed {
		t.Error("should have failed")
	}
}

// --- assertInRange ---

func TestAssertInRange_Pass(t *testing.T) {
	assertInRange(t, "pass", 0.5, 0, 1)
}

func TestAssertInRange_Fail(t *testing.T) {
	m := &mockT{}
	assertInRange(m, "fail", 2.0, 0, 1)
	if !m.failed {
		t.Error("should have failed")
	}
}

// --- assertMonotonic ---

func TestAssertMonotonic_Pass(t *testing.T) {
	assertMonotonic(t, "pass", []float64{1, 2, 3})
}

func TestAssertMonotonic_Fail(t *testing.T) {
	m := &mockT{}
	assertMonotonic(m, "fail", []float64{1, 3, 2})
	if !m.failed {
		t.Error("should have failed")
	}
}

// --- assertEmpty ---

func TestAssertEmpty_Pass(t *testing.T) {
	assertEmpty(t, "pass", []float64{})
}

func TestAssertEmpty_Fail(t *testing.T) {
	m := &mockT{}
	assertEmpty(m, "fail", []float64{1})
	if !m.failed {
		t.Error("should have failed")
	}
}

// --- assertPosInf ---

func TestAssertPosInf_Pass(t *testing.T) {
	assertPosInf(t, "pass", math.Inf(1))
}

func TestAssertPosInf_Fail(t *testing.T) {
	m := &mockT{}
	assertPosInf(m, "fail", 42.0)
	if !m.failed {
		t.Error("should have failed")
	}
}

// --- formatIdx ---

func TestFormatIdx(t *testing.T) {
	got := formatIdx("relu", 3)
	if got != "relu[3]" {
		t.Errorf("got %q, want relu[3]", got)
	}
}
