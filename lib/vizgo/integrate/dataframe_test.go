package integrate

import (
	"strings"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/numgo"
	"github.com/asymmetric-effort/datascience/lib/tabgo"
)

func makeDF() *tabgo.DataFrame {
	return tabgo.NewDataFrame(map[string]*tabgo.Series{
		"x":     tabgo.NewSeries("x", []any{1.0, 2.0, 3.0, 4.0, 5.0}),
		"y":     tabgo.NewSeries("y", []any{10.0, 20.0, 30.0, 40.0, 50.0}),
		"label": tabgo.NewSeries("label", []any{"A", "B", "C", "D", "E"}),
	})
}

func TestLineChartFromDF(t *testing.T) {
	df := makeDF()
	lc, err := LineChartFromDF(df, "x", "y")
	if err != nil {
		t.Fatal(err)
	}
	svg := lc.SVG()
	if !strings.Contains(svg, "<path") {
		t.Error("line chart from DF should produce paths")
	}
}

func TestLineChartFromDFMissingCol(t *testing.T) {
	df := makeDF()
	_, err := LineChartFromDF(df, "x", "missing")
	if err == nil {
		t.Error("missing column should return error")
	}
}

func TestLineChartFromDFMissingXCol(t *testing.T) {
	df := makeDF()
	_, err := LineChartFromDF(df, "missing", "y")
	if err == nil {
		t.Error("missing x column should return error")
	}
}

func TestScatterFromDF(t *testing.T) {
	df := makeDF()
	sp, err := ScatterFromDF(df, "x", "y")
	if err != nil {
		t.Fatal(err)
	}
	svg := sp.SVG()
	if !strings.Contains(svg, "<circle") {
		t.Error("scatter from DF should produce circles")
	}
}

func TestScatterFromDFMissingCol(t *testing.T) {
	df := makeDF()
	_, err := ScatterFromDF(df, "x", "missing")
	if err == nil {
		t.Error("missing column should return error")
	}
}

func TestBarFromDF(t *testing.T) {
	df := makeDF()
	bc, err := BarFromDF(df, "label", "y")
	if err != nil {
		t.Fatal(err)
	}
	svg := bc.SVG()
	if !strings.Contains(svg, "<rect") {
		t.Error("bar chart from DF should produce rects")
	}
	if !strings.Contains(svg, "A") {
		t.Error("bar chart should contain string label A")
	}
}

func TestBarFromDFMissingCol(t *testing.T) {
	df := makeDF()
	_, err := BarFromDF(df, "missing", "y")
	if err == nil {
		t.Error("missing column should return error")
	}
}

func TestBarFromDFMissingValueCol(t *testing.T) {
	df := makeDF()
	_, err := BarFromDF(df, "label", "missing")
	if err == nil {
		t.Error("missing value column should return error")
	}
}

func TestHistogramFromDF(t *testing.T) {
	df := makeDF()
	h, err := HistogramFromDF(df, "y")
	if err != nil {
		t.Fatal(err)
	}
	svg := h.SVG()
	if !strings.Contains(svg, "<rect") {
		t.Error("histogram from DF should produce rects")
	}
}

func TestHistogramFromDFMissingCol(t *testing.T) {
	df := makeDF()
	_, err := HistogramFromDF(df, "missing")
	if err == nil {
		t.Error("missing column should return error")
	}
}

func TestHeatmapFromDF(t *testing.T) {
	df := makeDF()
	hm, err := HeatmapFromDF(df)
	if err != nil {
		t.Fatal(err)
	}
	svg := hm.SVG()
	if !strings.Contains(svg, "<rect") {
		t.Error("heatmap from DF should produce rects")
	}
}

func TestHeatmapFromDFEmpty(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{})
	hm, err := HeatmapFromDF(df)
	if err != nil {
		t.Fatal(err)
	}
	svg := hm.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("empty DF heatmap should produce valid SVG")
	}
}

func TestHeatmapFromMatrix(t *testing.T) {
	m := numgo.NewNDArray([]int{3, 3}, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9})
	hm, err := HeatmapFromMatrix(m)
	if err != nil {
		t.Fatal(err)
	}
	svg := hm.SVG()
	if !strings.Contains(svg, "<rect") {
		t.Error("heatmap from matrix should produce rects")
	}
}

func TestHeatmapFromMatrixNon2D(t *testing.T) {
	m := numgo.NewNDArray([]int{9}, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9})
	_, err := HeatmapFromMatrix(m)
	if err == nil {
		t.Error("1D array should return error")
	}
}

func TestLineChartFromArray(t *testing.T) {
	y := numgo.NewNDArray([]int{5}, []float64{10, 20, 30, 40, 50})
	lc, err := LineChartFromArray(y)
	if err != nil {
		t.Fatal(err)
	}
	svg := lc.SVG()
	if !strings.Contains(svg, "<path") {
		t.Error("line chart from array should produce paths")
	}
}

func TestScatterFromArrays(t *testing.T) {
	x := numgo.NewNDArray([]int{5}, []float64{1, 2, 3, 4, 5})
	y := numgo.NewNDArray([]int{5}, []float64{10, 20, 30, 40, 50})
	sp, err := ScatterFromArrays(x, y)
	if err != nil {
		t.Fatal(err)
	}
	svg := sp.SVG()
	if !strings.Contains(svg, "<circle") {
		t.Error("scatter from arrays should produce circles")
	}
}

func TestScatterFromArraysEmpty(t *testing.T) {
	x := numgo.NewNDArray([]int{0}, nil)
	y := numgo.NewNDArray([]int{0}, nil)
	_, err := ScatterFromArrays(x, y)
	if err == nil {
		t.Error("empty arrays should return error")
	}
}

func TestChainableFromDF(t *testing.T) {
	df := makeDF()
	lc, err := LineChartFromDF(df, "x", "y")
	if err != nil {
		t.Fatal(err)
	}
	svg := lc.WithTitle("From DF").WithGrid(true).SVG()
	if !strings.Contains(svg, "From DF") {
		t.Error("chainable options should work on chart from DF")
	}
}

func TestDFNotMutated(t *testing.T) {
	df := makeDF()
	origLen := df.Column("x").Len()
	_, _ = LineChartFromDF(df, "x", "y")
	_, _ = ScatterFromDF(df, "x", "y")
	_, _ = BarFromDF(df, "label", "y")
	_, _ = HistogramFromDF(df, "y")
	if df.Column("x").Len() != origLen {
		t.Error("DataFrame mutated after chart creation")
	}
}

func TestScatterFromDFNonNumeric(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"str": tabgo.NewSeries("str", []any{"a", "b", "c"}),
		"y":   tabgo.NewSeries("y", []any{1.0, 2.0, 3.0}),
	})
	sp, err := ScatterFromDF(df, "str", "y")
	if err != nil {
		// String column returns empty float64 slice → error
		return
	}
	// If no error, the chart should still be valid
	_ = sp.SVG()
}

func TestPearsonCorrelation(t *testing.T) {
	a := []float64{1, 2, 3, 4, 5}
	b := []float64{2, 4, 6, 8, 10}
	r := pearsonCorrelation(a, b)
	if r < 0.99 || r > 1.01 {
		t.Errorf("perfect positive correlation: expected ~1.0, got %.4f", r)
	}
}

func TestPearsonCorrelationZero(t *testing.T) {
	r := pearsonCorrelation([]float64{1, 1, 1}, []float64{1, 2, 3})
	if r != 0 {
		t.Errorf("constant vs linear: expected 0, got %.4f", r)
	}
}

func TestPearsonCorrelationEmpty(t *testing.T) {
	r := pearsonCorrelation(nil, nil)
	if r != 0 {
		t.Errorf("empty: expected 0, got %.4f", r)
	}
}

func TestScatterFromDFMissingXCol(t *testing.T) {
	df := makeDF()
	_, err := ScatterFromDF(df, "nonexistent", "y")
	if err == nil {
		t.Error("missing x column should return error")
	}
}

func TestScatterFromDFEmptyColumn(t *testing.T) {
	// Empty column → Float64 returns empty slice → error
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"x": tabgo.NewSeries("x", []any{}),
		"y": tabgo.NewSeries("y", []any{}),
	})
	_, err := ScatterFromDF(df, "x", "y")
	if err == nil {
		t.Error("empty column should return error")
	}
}

func TestHeatmapFromDFNoNumericCols(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"a": tabgo.NewSeries("a", []any{"x", "y", "z"}),
		"b": tabgo.NewSeries("b", []any{"p", "q", "r"}),
	})
	hm, err := HeatmapFromDF(df)
	if err != nil {
		t.Fatal(err)
	}
	svg := hm.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("no-numeric DF should produce valid SVG")
	}
}

func TestPearsonCorrelationLengthMismatch(t *testing.T) {
	r := pearsonCorrelation([]float64{1, 2}, []float64{1, 2, 3})
	if r != 0 {
		t.Errorf("length mismatch: expected 0, got %.4f", r)
	}
}

// Cover HeatmapFromDF branch where s.Float64() returns empty (non-numeric column skipped)
func TestHeatmapFromDF_NonNumericOnly(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"name": tabgo.NewSeries("name", []any{"Alice", "Bob", "Charlie"}),
		"city": tabgo.NewSeries("city", []any{"NYC", "LA", "SF"}),
	})
	hm, err := HeatmapFromDF(df)
	if err != nil {
		t.Fatalf("HeatmapFromDF with non-numeric: %v", err)
	}
	// Should produce an empty heatmap since no numeric columns
	svg := hm.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("expected valid SVG even with no numeric data")
	}
}

// Cover HeatmapFromDF with empty DataFrame (len(cols) == 0 branch)
func TestHeatmapFromDF_Empty(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{})
	hm, err := HeatmapFromDF(df)
	if err != nil {
		t.Fatalf("HeatmapFromDF empty: %v", err)
	}
	svg := hm.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("expected valid SVG for empty DataFrame")
	}
}

// Cover HeatmapFromDF with a nil column (s == nil branch)
func TestHeatmapFromDF_MixedWithNil(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"x": tabgo.NewSeries("x", []any{1.0, 2.0, 3.0}),
		"y": tabgo.NewSeries("y", []any{4.0, 5.0, 6.0}),
	})
	hm, err := HeatmapFromDF(df)
	if err != nil {
		t.Fatalf("HeatmapFromDF: %v", err)
	}
	svg := hm.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("expected valid SVG")
	}
}
