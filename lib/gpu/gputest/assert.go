package gputest

import (
	"fmt"
	"math"
)

// testingT is the subset of *testing.T used by assert helpers.
// This allows testing the helpers themselves with a mock.
type testingT interface {
	Helper()
	Errorf(format string, args ...any)
}

// assertNear fails the test if got and want differ by more than tol.
func assertNear(t testingT, label string, got, want, tol float64) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Errorf("%s: got %v, want %v (tol %v)", label, got, want, tol)
	}
}

// assertFloatsNear fails the test if got and want slices are not element-wise near.
func assertFloatsNear(t testingT, label string, got, want []float64, tol float64) {
	t.Helper()
	if !FloatsNear(got, want, tol) {
		t.Errorf("%s: got %v, want %v", label, got, want)
	}
}

// assertIntsEqual fails the test if got and want int slices are not equal.
func assertIntsEqual(t testingT, label string, got, want []int) {
	t.Helper()
	if !IntsEqual(got, want) {
		t.Errorf("%s: got %v, want %v", label, got, want)
	}
}

// assertEqual fails the test if got != want.
func assertEqual[T comparable](t testingT, label string, got, want T) {
	t.Helper()
	if got != want {
		t.Errorf("%s: got %v, want %v", label, got, want)
	}
}

// assertTrue fails the test if cond is false.
func assertTrue(t testingT, label string, cond bool) {
	t.Helper()
	if !cond {
		t.Errorf("%s: expected true", label)
	}
}

// assertNonNegative fails if v < 0.
func assertNonNegative(t testingT, label string, v int64) {
	t.Helper()
	if v < 0 {
		t.Errorf("%s: got %d, want >= 0", label, v)
	}
}

// assertLenEqual fails if len(s) != want.
func assertLenEqual(t testingT, label string, s []float64, want int) {
	t.Helper()
	if len(s) != want {
		t.Errorf("%s: len=%d, want %d", label, len(s), want)
	}
}

// assertZeroed fails if any element is non-zero.
func assertZeroed(t testingT, label string, s []float64) {
	t.Helper()
	for i, v := range s {
		if v != 0 {
			t.Errorf("%s: index %d is %v, want 0", label, i, v)
			return
		}
	}
}

// assertNotShared fails if modifying dst[0] changes orig[0].
func assertNotShared(t testingT, label string, orig, dst []float64) {
	t.Helper()
	if len(orig) == 0 || len(dst) == 0 {
		return
	}
	save := dst[0]
	dst[0] = -9.99e99
	if orig[0] == -9.99e99 {
		t.Errorf("%s: slices share memory", label)
	}
	dst[0] = save
}

// assertSumsToOne fails if the sum of elements is not near 1.
func assertSumsToOne(t testingT, label string, s []float64, tol float64) {
	t.Helper()
	var sum float64
	for _, v := range s {
		sum += v
	}
	if math.Abs(sum-1.0) > tol {
		t.Errorf("%s: sum=%v, want 1.0", label, sum)
	}
}

// assertInRange fails if v is outside [lo, hi].
func assertInRange(t testingT, label string, v, lo, hi float64) {
	t.Helper()
	if v < lo || v > hi {
		t.Errorf("%s: %v not in [%v, %v]", label, v, lo, hi)
	}
}

// assertMonotonic fails if s is not strictly increasing.
func assertMonotonic(t testingT, label string, s []float64) {
	t.Helper()
	for i := 1; i < len(s); i++ {
		if s[i] <= s[i-1] {
			t.Errorf("%s: not monotonic at index %d: %v >= %v", label, i, s[i-1], s[i])
			return
		}
	}
}

// assertEmpty fails if the message is returned for a non-empty label context.
func assertEmpty(t testingT, label string, s []float64) {
	t.Helper()
	if len(s) != 0 {
		t.Errorf("%s: expected empty, got len %d", label, len(s))
	}
}

// assertPosInf fails if v is not +Inf.
func assertPosInf(t testingT, label string, v float64) {
	t.Helper()
	if !math.IsInf(v, 1) {
		t.Errorf("%s: got %v, want +Inf", label, v)
	}
}

// formatIdx returns "label[i]" for error messages.
func formatIdx(label string, i int) string {
	return fmt.Sprintf("%s[%d]", label, i)
}
