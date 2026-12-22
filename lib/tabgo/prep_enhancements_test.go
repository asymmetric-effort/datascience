package tabgo

import (
	"math"
	"testing"
)

func assertFloatNear(t *testing.T, got, want float64, msg string) {
	t.Helper()
	if math.Abs(got-want) > 1e-10 {
		t.Errorf("%s: got %f, want %f", msg, got, want)
	}
}

// ==================== FillNAForward ====================

func TestFillNAForward(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", []any{1.0, nil, nil, 4.0}),
	})
	result := df.FillNAForward()
	vals := result.Column("x").Values()
	assertFloatNear(t, vals[0].(float64), 1.0, "row 0")
	assertFloatNear(t, vals[1].(float64), 1.0, "row 1 forward filled")
	assertFloatNear(t, vals[2].(float64), 1.0, "row 2 forward filled")
	assertFloatNear(t, vals[3].(float64), 4.0, "row 3")
}

func TestFillNAForwardLeadingNaN(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", []any{nil, nil, 3.0}),
	})
	result := df.FillNAForward()
	vals := result.Column("x").Values()
	if vals[0] != nil {
		t.Error("leading NaN should remain nil")
	}
	if vals[1] != nil {
		t.Error("second NaN should remain nil (no value to forward-fill)")
	}
	assertFloatNear(t, vals[2].(float64), 3.0, "row 2")
}

func TestFillNAForwardNaN(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", []any{1.0, math.NaN(), 3.0}),
	})
	result := df.FillNAForward()
	vals := result.Column("x").Values()
	assertFloatNear(t, vals[1].(float64), 1.0, "NaN forward filled")
}

// ==================== FillNABackward ====================

func TestFillNABackward(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", []any{1.0, nil, nil, 4.0}),
	})
	result := df.FillNABackward()
	vals := result.Column("x").Values()
	assertFloatNear(t, vals[0].(float64), 1.0, "row 0")
	assertFloatNear(t, vals[1].(float64), 4.0, "row 1 backward filled")
	assertFloatNear(t, vals[2].(float64), 4.0, "row 2 backward filled")
	assertFloatNear(t, vals[3].(float64), 4.0, "row 3")
}

func TestFillNABackwardTrailingNaN(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", []any{1.0, nil, nil}),
	})
	result := df.FillNABackward()
	vals := result.Column("x").Values()
	assertFloatNear(t, vals[0].(float64), 1.0, "row 0")
	if vals[1] != nil {
		t.Error("trailing NaN should remain nil")
	}
}

// ==================== Interpolate ====================

func TestInterpolateLinear(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", []any{1.0, math.NaN(), 3.0}),
	})
	result := df.Interpolate("linear")
	vals := result.Column("x").Float64()
	assertFloatNear(t, vals[1], 2.0, "linear interpolation")
}

func TestInterpolateLinearMultiGap(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", []any{0.0, math.NaN(), math.NaN(), 6.0}),
	})
	result := df.Interpolate("linear")
	vals := result.Column("x").Float64()
	assertFloatNear(t, vals[1], 2.0, "gap pos 1")
	assertFloatNear(t, vals[2], 4.0, "gap pos 2")
}

func TestInterpolateNearest(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", []any{1.0, math.NaN(), math.NaN(), 4.0}),
	})
	result := df.Interpolate("nearest")
	vals := result.Column("x").Float64()
	// Position 1: nearest is pos 0 (dist 1) vs pos 3 (dist 2) → 1.0
	assertFloatNear(t, vals[1], 1.0, "nearest pos 1")
	// Position 2: nearest is pos 3 (dist 1) vs pos 0 (dist 2) → 4.0
	assertFloatNear(t, vals[2], 4.0, "nearest pos 2")
}

func TestInterpolateDefault(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", []any{1.0, math.NaN(), 3.0}),
	})
	result := df.Interpolate("") // default = linear
	vals := result.Column("x").Float64()
	assertFloatNear(t, vals[1], 2.0, "default interpolation = linear")
}

func TestInterpolateLeadingNaN(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", []any{math.NaN(), 2.0, 3.0}),
	})
	result := df.Interpolate("linear")
	vals := result.Column("x").Float64()
	// Leading NaN: no previous value → backward fill from next
	assertFloatNear(t, vals[0], 2.0, "leading NaN → next value")
}

func TestInterpolateAllNaN(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", []any{math.NaN(), math.NaN()}),
	})
	result := df.Interpolate("linear")
	vals := result.Column("x").Float64()
	// All NaN → stays NaN
	if !math.IsNaN(vals[0]) {
		t.Error("all-NaN should remain NaN")
	}
}

// ==================== GetDummies ====================

func TestGetDummies(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"color": NewSeries("color", []any{"red", "blue", "red"}),
	})
	result := df.GetDummies([]string{"color"})
	// Should have 2 binary columns: color_blue, color_red
	blueSeries := result.Column("color_blue")
	redSeries := result.Column("color_red")
	if blueSeries == nil || redSeries == nil {
		t.Fatal("missing dummy columns")
	}
	blueVals := blueSeries.Float64()
	redVals := redSeries.Float64()
	assertFloatNear(t, redVals[0], 1.0, "row 0 red")
	assertFloatNear(t, blueVals[0], 0.0, "row 0 blue")
	assertFloatNear(t, redVals[1], 0.0, "row 1 red")
	assertFloatNear(t, blueVals[1], 1.0, "row 1 blue")
}

func TestGetDummiesMultiColumn(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"color": NewSeries("color", []any{"red", "blue"}),
		"size":  NewSeries("size", []any{"big", "small"}),
	})
	result := df.GetDummies([]string{"color", "size"})
	// 4 dummy columns: color_blue, color_red, size_big, size_small
	if result.Column("color_red") == nil || result.Column("size_big") == nil {
		t.Fatal("missing multi-column dummy columns")
	}
}

func TestGetDummiesPreservesOtherColumns(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"age":   NewSeries("age", []any{25.0, 30.0}),
		"color": NewSeries("color", []any{"red", "blue"}),
	})
	result := df.GetDummies([]string{"color"})
	ageSeries := result.Column("age")
	if ageSeries == nil {
		t.Fatal("non-dummy column 'age' should be preserved")
	}
}

// ==================== Cut ====================

func TestCutEqualWidth(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", []any{0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0}),
	})
	result := df.Cut("x", 3)
	vals := result.Column("x").Float64()
	// Bins: [0,10), [10,20), [20,30]. Edges at 10, 20
	assertFloatNear(t, vals[0], 0, "0 → bin 0")
	assertFloatNear(t, vals[1], 0, "5 → bin 0")
	assertFloatNear(t, vals[3], 1, "15 → bin 1")
	assertFloatNear(t, vals[5], 2, "25 → bin 2")
	assertFloatNear(t, vals[6], 2, "30 → bin 2 (last bin)")
}

// ==================== Qcut ====================

func TestQcutEqualFrequency(t *testing.T) {
	vals := make([]any, 100)
	for i := range vals {
		vals[i] = float64(i)
	}
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", vals),
	})
	result := df.Qcut("x", 4)
	qvals := result.Column("x").Float64()
	// Count per bin
	counts := make(map[int]int)
	for _, v := range qvals {
		counts[int(v)]++
	}
	// Each of 4 bins should have ~25 values
	for bin, count := range counts {
		if count < 20 || count > 30 {
			t.Errorf("bin %d has %d values, expected ~25", bin, count)
		}
	}
}

func TestCutNaN(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", []any{1.0, math.NaN(), 3.0}),
	})
	result := df.Cut("x", 2)
	vals := result.Column("x").Values()
	if vals[1] != nil {
		t.Error("NaN should map to nil")
	}
	// Non-NaN values should have bin indices
	if vals[0] == nil || vals[2] == nil {
		t.Error("non-NaN values should have bin indices")
	}
}

func TestCutConstant(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", []any{5.0, 5.0, 5.0}),
	})
	result := df.Cut("x", 3)
	vals := result.Column("x").Float64()
	// All identical → step=0 → all bin 0, no division by zero
	for i, v := range vals {
		assertFloatNear(t, v, 0.0, "constant cut row "+string(rune('0'+i)))
	}
}

func TestCutOneBin(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", []any{1.0, 2.0, 3.0}),
	})
	result := df.Cut("x", 1)
	vals := result.Column("x").Float64()
	for i, v := range vals {
		assertFloatNear(t, v, 0.0, "1 bin → all bin 0 at "+string(rune('0'+i)))
	}
}

func TestQcutNaN(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", []any{1.0, math.NaN(), 3.0, 4.0}),
	})
	result := df.Qcut("x", 2)
	vals := result.Column("x").Values()
	if vals[1] != nil {
		t.Error("NaN should map to nil")
	}
}

func TestQcutSingleQuantile(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", []any{1.0, 2.0, 3.0}),
	})
	result := df.Qcut("x", 1)
	vals := result.Column("x").Float64()
	for i, v := range vals {
		assertFloatNear(t, v, 0.0, "q=1 → all bin 0 at "+string(rune('0'+i)))
	}
}

func TestQcutSmallDataset(t *testing.T) {
	// 2 values into 4 quantiles → handles gracefully
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", []any{1.0, 2.0}),
	})
	result := df.Qcut("x", 4)
	vals := result.Column("x").Values()
	// Should not panic, values should be valid bin indices
	for i, v := range vals {
		if v == nil {
			t.Errorf("row %d should have a bin index", i)
		}
	}
}

// ==================== SortValuesMulti ====================

func TestSortValuesMultiColumn(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"a": NewSeries("a", []any{2.0, 1.0, 1.0, 2.0}),
		"b": NewSeries("b", []any{20.0, 30.0, 10.0, 40.0}),
	})
	result := df.SortValuesMulti([]string{"a", "b"}, []bool{true, true})
	aVals := result.Column("a").Float64()
	bVals := result.Column("b").Float64()
	// Sorted by a asc, then b asc: (1,10), (1,30), (2,20), (2,40)
	assertFloatNear(t, aVals[0], 1.0, "sorted a[0]")
	assertFloatNear(t, bVals[0], 10.0, "sorted b[0]")
	assertFloatNear(t, aVals[1], 1.0, "sorted a[1]")
	assertFloatNear(t, bVals[1], 30.0, "sorted b[1]")
	assertFloatNear(t, aVals[2], 2.0, "sorted a[2]")
	assertFloatNear(t, bVals[2], 20.0, "sorted b[2]")
}

func TestSortValuesDescending(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"a": NewSeries("a", []any{1.0, 3.0, 2.0}),
	})
	result := df.SortValuesMulti([]string{"a"}, []bool{false})
	vals := result.Column("a").Float64()
	assertFloatNear(t, vals[0], 3.0, "desc[0]")
	assertFloatNear(t, vals[1], 2.0, "desc[1]")
	assertFloatNear(t, vals[2], 1.0, "desc[2]")
}

// ==================== Series.Mode ====================

func TestSeriesMode(t *testing.T) {
	s := NewSeries("x", []any{1.0, 2.0, 2.0, 3.0})
	mode := s.Mode()
	if mode.(float64) != 2.0 {
		t.Errorf("expected mode 2.0, got %v", mode)
	}
}

func TestSeriesModeMultiple(t *testing.T) {
	// Two values tied: 1.0 and 2.0 each appear twice → smallest wins
	s := NewSeries("x", []any{1.0, 1.0, 2.0, 2.0})
	mode := s.Mode()
	if mode.(float64) != 1.0 {
		t.Errorf("expected mode 1.0 (tiebreaker: smaller), got %v", mode)
	}
}

func TestSeriesModeString(t *testing.T) {
	s := NewSeries("x", []any{"a", "b", "b", "a", "b"})
	mode := s.Mode()
	if mode.(string) != "b" {
		t.Errorf("expected mode 'b', got %v", mode)
	}
}

func TestSeriesModeEmpty(t *testing.T) {
	s := NewSeries("x", []any{})
	mode := s.Mode()
	if mode != nil {
		t.Error("expected nil for empty series")
	}
}

func TestSeriesModeAllNil(t *testing.T) {
	s := NewSeries("x", []any{nil, nil, nil})
	mode := s.Mode()
	if mode != nil {
		t.Error("expected nil for all-nil series")
	}
}

func TestSeriesModeInt(t *testing.T) {
	s := NewSeries("x", []any{3, 1, 1, 2, 2, 1})
	mode := s.Mode()
	if mode.(int) != 1 {
		t.Errorf("expected mode 1, got %v", mode)
	}
}

func TestSeriesModeIntTie(t *testing.T) {
	s := NewSeries("x", []any{3, 3, 1, 1})
	mode := s.Mode()
	if mode.(int) != 1 {
		t.Errorf("expected mode 1 (tiebreaker: smaller), got %v", mode)
	}
}

func TestSeriesModeStringTie(t *testing.T) {
	s := NewSeries("x", []any{"b", "b", "a", "a"})
	mode := s.Mode()
	if mode.(string) != "a" {
		t.Errorf("expected mode 'a' (tiebreaker: alphabetical), got %v", mode)
	}
}

// ==================== Input not mutated ====================

func TestFillNAForwardNotMutated(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", []any{1.0, nil, 3.0}),
	})
	_ = df.FillNAForward()
	if df.Column("x").Values()[1] != nil {
		t.Error("original should not be mutated")
	}
}

func TestFillNABackwardNotMutated(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", []any{1.0, nil, 3.0}),
	})
	_ = df.FillNABackward()
	if df.Column("x").Values()[1] != nil {
		t.Error("original should not be mutated")
	}
}

// ==================== Empty DataFrame ====================

func TestFillNAForwardEmpty(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", []any{}),
	})
	result := df.FillNAForward()
	if result.Len() != 0 {
		t.Error("expected empty result")
	}
}

func TestSortValuesMultiEmpty(t *testing.T) {
	df := NewDataFrame(map[string]*Series{
		"x": NewSeries("x", []any{}),
	})
	result := df.SortValuesMulti([]string{"x"}, []bool{true})
	if result.Len() != 0 {
		t.Error("expected empty result")
	}
}

// ==================== valToString / isNA helpers ====================

func TestValToStringNil(t *testing.T) {
	s := valToString(nil)
	if s != "<nil>" {
		t.Errorf("expected '<nil>', got '%s'", s)
	}
}

func TestValToStringFloat(t *testing.T) {
	s := valToString(42.0)
	if s != "42" {
		t.Errorf("expected '42', got '%s'", s)
	}
}

func TestValToStringString(t *testing.T) {
	s := valToString("hello")
	if s != "hello" {
		t.Errorf("expected 'hello', got '%s'", s)
	}
}

func TestValToStringInt(t *testing.T) {
	s := valToString(42)
	if s != "42" {
		t.Errorf("expected '42', got '%s'", s)
	}
}

func TestValToStringUnknown(t *testing.T) {
	s := valToString([]byte{1})
	if s != "<unknown>" {
		t.Errorf("expected '<unknown>', got '%s'", s)
	}
}

func TestValToStringFloatDecimal(t *testing.T) {
	s := valToString(3.14)
	if s == "" {
		t.Error("should produce a string")
	}
}

func TestIsNANil(t *testing.T) {
	if !isNA(nil) {
		t.Error("nil should be NA")
	}
}

func TestIsNANaN(t *testing.T) {
	if !isNA(math.NaN()) {
		t.Error("NaN should be NA")
	}
}

func TestIsNAValid(t *testing.T) {
	if isNA(42.0) {
		t.Error("42.0 should not be NA")
	}
}

func TestIsNAString(t *testing.T) {
	if isNA("hello") {
		t.Error("string should not be NA")
	}
}
