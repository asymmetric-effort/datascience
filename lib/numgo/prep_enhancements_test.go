package numgo

import (
	"math"
	"testing"
)

func assertNearN(t *testing.T, got, want float64, msg string) {
	t.Helper()
	if math.Abs(got-want) > 1e-10 {
		t.Errorf("%s: got %f, want %f", msg, got, want)
	}
}

// ==================== IsNaN ====================

func TestIsNaN(t *testing.T) {
	a := NewNDArray([]int{4}, []float64{1, math.NaN(), 3, math.NaN()})
	result := IsNaN(a)
	data := result.Data()
	assertNearN(t, data[0], 0, "1 is not NaN")
	assertNearN(t, data[1], 1, "NaN detected")
	assertNearN(t, data[2], 0, "3 is not NaN")
	assertNearN(t, data[3], 1, "NaN detected")
}

func TestIsNaNNoNaN(t *testing.T) {
	a := NewNDArray([]int{3}, []float64{1, 2, 3})
	result := IsNaN(a)
	for i, v := range result.Data() {
		assertNearN(t, v, 0, "no NaN at "+string(rune('0'+i)))
	}
}

func TestIsNaNAllNaN(t *testing.T) {
	a := NewNDArray([]int{2}, []float64{math.NaN(), math.NaN()})
	result := IsNaN(a)
	for i, v := range result.Data() {
		assertNearN(t, v, 1, "all NaN at "+string(rune('0'+i)))
	}
}

func TestIsNaN2D(t *testing.T) {
	a := NewNDArray([]int{2, 3}, []float64{1, math.NaN(), 3, math.NaN(), 5, 6})
	result := IsNaN(a)
	if result.Shape()[0] != 2 || result.Shape()[1] != 3 {
		t.Fatalf("expected (2,3), got %v", result.Shape())
	}
	data := result.Data()
	assertNearN(t, data[0], 0, "not NaN")
	assertNearN(t, data[1], 1, "NaN")
	assertNearN(t, data[3], 1, "NaN")
	assertNearN(t, data[4], 0, "not NaN")
}

func TestIsNaNPreservesShape(t *testing.T) {
	a := NewNDArray([]int{2, 2, 2}, []float64{1, 2, 3, 4, 5, 6, 7, math.NaN()})
	result := IsNaN(a)
	shape := result.Shape()
	if shape[0] != 2 || shape[1] != 2 || shape[2] != 2 {
		t.Errorf("expected (2,2,2), got %v", shape)
	}
}

// ==================== ClipByValue ====================

func TestClipScalar(t *testing.T) {
	a := NewNDArray([]int{3}, []float64{1, 5, 10})
	lo := NewNDArray([]int{1}, []float64{2})
	hi := NewNDArray([]int{1}, []float64{8})
	result := ClipByValue(a, lo, hi)
	data := result.Data()
	assertNearN(t, data[0], 2, "1 clipped to 2")
	assertNearN(t, data[1], 5, "5 unchanged")
	assertNearN(t, data[2], 8, "10 clipped to 8")
}

func TestClipNoClip(t *testing.T) {
	a := NewNDArray([]int{3}, []float64{3, 5, 7})
	lo := NewNDArray([]int{1}, []float64{1})
	hi := NewNDArray([]int{1}, []float64{10})
	result := ClipByValue(a, lo, hi)
	data := result.Data()
	assertNearN(t, data[0], 3, "unchanged")
	assertNearN(t, data[1], 5, "unchanged")
	assertNearN(t, data[2], 7, "unchanged")
}

func TestClipAllBelow(t *testing.T) {
	a := NewNDArray([]int{3}, []float64{-5, -3, -1})
	lo := NewNDArray([]int{1}, []float64{0})
	hi := NewNDArray([]int{1}, []float64{10})
	result := ClipByValue(a, lo, hi)
	for _, v := range result.Data() {
		assertNearN(t, v, 0, "all clipped to 0")
	}
}

func TestClipAllAbove(t *testing.T) {
	a := NewNDArray([]int{3}, []float64{15, 20, 25})
	lo := NewNDArray([]int{1}, []float64{0})
	hi := NewNDArray([]int{1}, []float64{10})
	result := ClipByValue(a, lo, hi)
	for _, v := range result.Data() {
		assertNearN(t, v, 10, "all clipped to 10")
	}
}

func TestClipPerElement(t *testing.T) {
	a := NewNDArray([]int{3}, []float64{1, 5, 10})
	lo := NewNDArray([]int{3}, []float64{2, 2, 2})
	hi := NewNDArray([]int{3}, []float64{3, 6, 8})
	result := ClipByValue(a, lo, hi)
	data := result.Data()
	assertNearN(t, data[0], 2, "1 → clipped to per-element min 2")
	assertNearN(t, data[1], 5, "5 in [2,6] → unchanged")
	assertNearN(t, data[2], 8, "10 → clipped to per-element max 8")
}

func TestClip2D(t *testing.T) {
	a := NewNDArray([]int{2, 2}, []float64{-1, 5, 15, 7})
	lo := NewNDArray([]int{1}, []float64{0})
	hi := NewNDArray([]int{1}, []float64{10})
	result := ClipByValue(a, lo, hi)
	data := result.Data()
	assertNearN(t, data[0], 0, "clipped")
	assertNearN(t, data[1], 5, "in range")
	assertNearN(t, data[2], 10, "clipped")
	assertNearN(t, data[3], 7, "in range")
	if result.Shape()[0] != 2 || result.Shape()[1] != 2 {
		t.Error("shape should be preserved")
	}
}

func TestClipInputNotMutated(t *testing.T) {
	data := []float64{1, 5, 10}
	a := NewNDArray([]int{3}, data)
	orig := make([]float64, len(data))
	copy(orig, a.Data())
	lo := NewNDArray([]int{1}, []float64{3})
	hi := NewNDArray([]int{1}, []float64{8})
	_ = ClipByValue(a, lo, hi)
	for i, v := range a.Data() {
		assertNearN(t, v, orig[i], "not mutated")
	}
}

// ==================== Digitize ====================

func TestDigitize(t *testing.T) {
	a := NewNDArray([]int{4}, []float64{5, 15, 25, 35})
	bins := NewNDArray([]int{3}, []float64{10, 20, 30})
	result := Digitize(a, bins, false)
	data := result.Data()
	// 5 < 10 → bin 0
	assertNearN(t, data[0], 0, "5 → bin 0")
	// 10 <= 15 < 20 → bin 1 (after edge 10)
	assertNearN(t, data[1], 1, "15 → bin 1")
	// 20 <= 25 < 30 → bin 2
	assertNearN(t, data[2], 2, "25 → bin 2")
	// 35 >= 30 → bin 3 (beyond all edges)
	assertNearN(t, data[3], 3, "35 → bin 3")
}

func TestDigitizeRight(t *testing.T) {
	a := NewNDArray([]int{4}, []float64{10, 15, 20, 25})
	bins := NewNDArray([]int{2}, []float64{10, 20})
	// right=true: bins[i-1] < x <= bins[i]
	result := Digitize(a, bins, true)
	data := result.Data()
	// 10 <= bins[0]=10 → bin 0 (closed on right)
	assertNearN(t, data[0], 0, "10 → bin 0 (right-closed)")
	// 10 < 15 <= 20 → bin 1
	assertNearN(t, data[1], 1, "15 → bin 1")
	// 20 <= bins[1]=20 → bin 1 (closed on right)
	assertNearN(t, data[2], 1, "20 → bin 1 (right-closed)")
	// 25 > 20 → bin 2
	assertNearN(t, data[3], 2, "25 → bin 2")
}

func TestDigitizeRightExactEdge(t *testing.T) {
	// Verify exact edge behavior differs between right=false and right=true
	a := NewNDArray([]int{1}, []float64{10})
	bins := NewNDArray([]int{1}, []float64{10})
	// right=false: 10 >= 10 → bin 1 (past the edge)
	resultL := Digitize(a, bins, false)
	assertNearN(t, resultL.Data()[0], 1, "right=false: 10 → bin 1")
	// right=true: 10 <= 10 → bin 0 (at the edge, included)
	resultR := Digitize(a, bins, true)
	assertNearN(t, resultR.Data()[0], 0, "right=true: 10 → bin 0")
}

func TestDigitizeEmpty(t *testing.T) {
	a := NewNDArray([]int{3}, []float64{1, 2, 3})
	bins := NewNDArray([]int{0}, []float64{})
	result := Digitize(a, bins, false)
	data := result.Data()
	// No bin edges → all go to bin 0
	for i, v := range data {
		assertNearN(t, v, 0, "empty bins at "+string(rune('0'+i)))
	}
}

func TestDigitize2D(t *testing.T) {
	a := NewNDArray([]int{2, 2}, []float64{5, 15, 25, 35})
	bins := NewNDArray([]int{3}, []float64{10, 20, 30})
	result := Digitize(a, bins, false)
	if result.Shape()[0] != 2 || result.Shape()[1] != 2 {
		t.Errorf("expected (2,2), got %v", result.Shape())
	}
	data := result.Data()
	assertNearN(t, data[0], 0, "5 → bin 0")
	assertNearN(t, data[3], 3, "35 → bin 3")
}

func TestDigitizeInputNotMutated(t *testing.T) {
	data := []float64{5, 15, 25}
	a := NewNDArray([]int{3}, data)
	orig := make([]float64, len(data))
	copy(orig, a.Data())
	bins := NewNDArray([]int{2}, []float64{10, 20})
	_ = Digitize(a, bins, false)
	for i, v := range a.Data() {
		assertNearN(t, v, orig[i], "not mutated")
	}
}

func TestDigitizeDeterministic(t *testing.T) {
	a := NewNDArray([]int{4}, []float64{5, 15, 25, 35})
	bins := NewNDArray([]int{3}, []float64{10, 20, 30})
	r1 := Digitize(a, bins, false)
	r2 := Digitize(a, bins, false)
	for i := range r1.Data() {
		assertNearN(t, r1.Data()[i], r2.Data()[i], "deterministic")
	}
}

func TestIsNaNInputNotMutated(t *testing.T) {
	data := []float64{1, math.NaN(), 3}
	a := NewNDArray([]int{3}, data)
	_ = IsNaN(a)
	assertNearN(t, a.Data()[0], 1.0, "not mutated")
	if !math.IsNaN(a.Data()[1]) {
		t.Error("NaN should be preserved")
	}
}

func TestIsNaNDeterministic(t *testing.T) {
	a := NewNDArray([]int{3}, []float64{1, math.NaN(), 3})
	r1 := IsNaN(a)
	r2 := IsNaN(a)
	for i := range r1.Data() {
		assertNearN(t, r1.Data()[i], r2.Data()[i], "deterministic")
	}
}

func TestClipDeterministic(t *testing.T) {
	a := NewNDArray([]int{3}, []float64{1, 5, 10})
	lo := NewNDArray([]int{1}, []float64{2})
	hi := NewNDArray([]int{1}, []float64{8})
	r1 := ClipByValue(a, lo, hi)
	r2 := ClipByValue(a, lo, hi)
	for i := range r1.Data() {
		assertNearN(t, r1.Data()[i], r2.Data()[i], "deterministic")
	}
}
