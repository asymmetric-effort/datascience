package chart

import (
	"encoding/xml"
	"math"
	"strings"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

func TestBarVertical(t *testing.T) {
	c := NewBarChart([]string{"A", "B", "C"}, BarSeries{
		Values: []float64{10, 20, 30},
	})
	svg := c.SVG()
	rectCount := strings.Count(svg, "<rect")
	// 1 background + 3 bars = 4 rects
	if rectCount < 4 {
		t.Errorf("expected ≥4 rects, got %d", rectCount)
	}
}

func TestBarHorizontal(t *testing.T) {
	c := NewBarChart([]string{"A", "B", "C"}, BarSeries{
		Values: []float64{10, 20, 30},
	}).WithHorizontal(true)
	svg := c.SVG()
	if !strings.Contains(svg, "<rect") {
		t.Error("horizontal bars should produce rects")
	}
}

func TestBarGrouped(t *testing.T) {
	c := NewBarChart([]string{"A", "B"},
		BarSeries{Name: "S1", Values: []float64{10, 20}},
		BarSeries{Name: "S2", Values: []float64{15, 25}},
	)
	svg := c.SVG()
	// 1 bg + 4 bars (2 cats × 2 series) = 5 rects
	rectCount := strings.Count(svg, "<rect")
	if rectCount < 5 {
		t.Errorf("grouped: expected ≥5 rects, got %d", rectCount)
	}
}

func TestBarStacked(t *testing.T) {
	c := NewBarChart([]string{"A", "B"},
		BarSeries{Name: "S1", Values: []float64{10, 20}},
		BarSeries{Name: "S2", Values: []float64{15, 25}},
	).WithMode(BarStacked)
	svg := c.SVG()
	// 1 bg + 4 stacked bars
	rectCount := strings.Count(svg, "<rect")
	if rectCount < 5 {
		t.Errorf("stacked: expected ≥5 rects, got %d", rectCount)
	}
}

func TestBarCategoryLabels(t *testing.T) {
	c := NewBarChart([]string{"Alpha", "Beta", "Gamma"}, BarSeries{
		Values: []float64{10, 20, 30},
	})
	svg := c.SVG()
	if !strings.Contains(svg, "Alpha") || !strings.Contains(svg, "Beta") || !strings.Contains(svg, "Gamma") {
		t.Error("category labels missing")
	}
}

func TestBarValueLabels(t *testing.T) {
	c := NewBarChart([]string{"A", "B"}, BarSeries{
		Values: []float64{10, 20},
	}).WithValueLabels(true)
	svg := c.SVG()
	if !strings.Contains(svg, "10") || !strings.Contains(svg, "20") {
		t.Error("value labels missing")
	}
}

func TestBarValueLabelsHorizontal(t *testing.T) {
	c := NewBarChart([]string{"A"}, BarSeries{
		Values: []float64{42},
	}).WithValueLabels(true).WithHorizontal(true)
	svg := c.SVG()
	if !strings.Contains(svg, "42") {
		t.Error("horizontal value label missing")
	}
}

func TestBarBarWidth(t *testing.T) {
	c := NewBarChart([]string{"A"}, BarSeries{Values: []float64{10}}).WithBarWidth(0.5)
	svg := c.SVG()
	if !strings.Contains(svg, "<rect") {
		t.Error("custom bar width should still produce rects")
	}
}

func TestBarTitle(t *testing.T) {
	c := NewBarChart([]string{"A"}, BarSeries{Values: []float64{10}}).WithTitle("My Bar")
	svg := c.SVG()
	if !strings.Contains(svg, "My Bar") {
		t.Error("title missing")
	}
}

func TestBarGrid(t *testing.T) {
	c := NewBarChart([]string{"A"}, BarSeries{Values: []float64{10}}).WithGrid(true)
	svg := c.SVG()
	if !strings.Contains(svg, "stroke-dasharray") {
		t.Error("grid missing")
	}
}

func TestBarEmpty(t *testing.T) {
	c := NewBarChart([]string{})
	svg := c.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("empty should produce valid SVG")
	}
}

func TestBarNegativeValues(t *testing.T) {
	c := NewBarChart([]string{"A", "B"}, BarSeries{
		Values: []float64{-10, 20},
	})
	svg := c.SVG()
	rectCount := strings.Count(svg, "<rect")
	if rectCount < 3 { // bg + 2 bars
		t.Errorf("negative values: expected ≥3 rects, got %d", rectCount)
	}
}

func TestBarNegativeStacked(t *testing.T) {
	c := NewBarChart([]string{"A"},
		BarSeries{Values: []float64{10}},
		BarSeries{Values: []float64{-5}},
	).WithMode(BarStacked)
	svg := c.SVG()
	if !strings.Contains(svg, "<rect") {
		t.Error("stacked negative should produce rects")
	}
}

func TestBarSingleCategory(t *testing.T) {
	c := NewBarChart([]string{"Only"}, BarSeries{Values: []float64{42}})
	svg := c.SVG()
	if !strings.Contains(svg, "Only") {
		t.Error("single category label missing")
	}
}

func TestBarNaN(t *testing.T) {
	c := NewBarChart([]string{"A", "B"}, BarSeries{
		Values: []float64{10, math.NaN()},
	})
	svg := c.SVG()
	if strings.Contains(svg, "NaN") {
		t.Error("NaN should not appear")
	}
}

func TestBarChainable(t *testing.T) {
	c := NewBarChart([]string{"A"}, BarSeries{Values: []float64{10}}).
		WithTitle("T").WithXLabel("X").WithYLabel("Y").
		WithGrid(true).WithTheme(theme.Light).
		WithWidth(800).WithHeight(600).
		WithHorizontal(false).WithMode(BarGrouped).
		WithBarWidth(0.7).WithValueLabels(true)
	svg := c.SVG()
	if !strings.Contains(svg, "T") {
		t.Error("chained config should work")
	}
}

func TestBarDeterminism(t *testing.T) {
	make := func() string {
		return NewBarChart([]string{"A", "B", "C"}, BarSeries{Values: []float64{10, 20, 30}}).
			WithTitle("Test").WithGrid(true).SVG()
	}
	first := make()
	for i := 0; i < 50; i++ {
		if make() != first {
			t.Fatal("not deterministic")
		}
	}
}

func TestBarXMLValidity(t *testing.T) {
	c := NewBarChart([]string{"A & B", "<C>"},
		BarSeries{Name: "S1", Values: []float64{10, 20}},
		BarSeries{Name: "S2", Values: []float64{15, 25}},
	).WithTitle("Test & <Bar>").WithGrid(true).WithValueLabels(true)
	svg := c.SVG()
	decoder := xml.NewDecoder(strings.NewReader(svg))
	for {
		_, err := decoder.Token()
		if err != nil {
			if err.Error() == "EOF" {
				break
			}
			t.Fatalf("not valid XML: %v", err)
		}
	}
}

func TestBarSaveSVG(t *testing.T) {
	c := NewBarChart([]string{"A"}, BarSeries{Values: []float64{10}})
	err := c.SaveSVG("/tmp/vizgo_bar_test.svg")
	if err != nil {
		t.Fatal(err)
	}
}

func TestBarMissingValues(t *testing.T) {
	// Series with fewer values than categories
	c := NewBarChart([]string{"A", "B", "C"}, BarSeries{Values: []float64{10}})
	svg := c.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("should handle missing values")
	}
}

func TestBarStackedMultiCategory(t *testing.T) {
	// 3 categories, 3 series with mixed positive/negative
	c := NewBarChart([]string{"A", "B", "C"},
		BarSeries{Name: "S1", Values: []float64{10, 20, 30}},
		BarSeries{Name: "S2", Values: []float64{15, -5, 25}},
		BarSeries{Name: "S3", Values: []float64{5, 10, -10}},
	).WithMode(BarStacked).WithGrid(true).WithValueLabels(true)
	svg := c.SVG()
	rectCount := strings.Count(svg, "<rect")
	if rectCount < 10 { // bg + 9 bars
		t.Errorf("stacked multi: expected ≥10 rects, got %d", rectCount)
	}
}

func TestBarHorizontalGrouped(t *testing.T) {
	c := NewBarChart([]string{"A", "B"},
		BarSeries{Name: "S1", Values: []float64{10, 20}},
		BarSeries{Name: "S2", Values: []float64{15, 25}},
	).WithHorizontal(true)
	svg := c.SVG()
	if !strings.Contains(svg, "<rect") {
		t.Error("horizontal grouped should produce rects")
	}
}

func TestBarHorizontalStacked(t *testing.T) {
	c := NewBarChart([]string{"A", "B"},
		BarSeries{Name: "S1", Values: []float64{10, 20}},
		BarSeries{Name: "S2", Values: []float64{15, 25}},
	).WithHorizontal(true).WithMode(BarStacked)
	svg := c.SVG()
	if !strings.Contains(svg, "<rect") {
		t.Error("horizontal stacked should produce rects")
	}
}
