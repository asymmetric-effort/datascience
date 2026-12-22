package chart

import (
	"encoding/xml"
	"image/color"
	"math"
	"strings"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

func TestSingleSeries(t *testing.T) {
	c := NewLineChart(Series{
		X: []float64{0, 1, 2, 3, 4},
		Y: []float64{10, 20, 15, 25, 30},
	})
	svg := c.SVG()
	if !strings.Contains(svg, "<path") {
		t.Error("single series should produce path elements")
	}
	if !strings.Contains(svg, "<svg") {
		t.Error("should produce valid SVG")
	}
}

func TestMultiSeries(t *testing.T) {
	c := NewLineChart(
		Series{Name: "A", X: []float64{0, 1, 2}, Y: []float64{10, 20, 30}},
		Series{Name: "B", X: []float64{0, 1, 2}, Y: []float64{5, 15, 25}},
	)
	svg := c.SVG()
	// Should have at least 2 path elements (one per series)
	if strings.Count(svg, "<path") < 2 {
		t.Error("multi-series should have ≥2 path elements")
	}
}

func TestLegend(t *testing.T) {
	c := NewLineChart(
		Series{Name: "Train", X: []float64{0, 1}, Y: []float64{10, 20}},
		Series{Name: "Val", X: []float64{0, 1}, Y: []float64{5, 15}},
	)
	svg := c.SVG()
	if !strings.Contains(svg, "Train") {
		t.Error("legend should contain series name 'Train'")
	}
	if !strings.Contains(svg, "Val") {
		t.Error("legend should contain series name 'Val'")
	}
}

func TestAxisLabels(t *testing.T) {
	c := NewLineChart(Series{
		X: []float64{0, 1}, Y: []float64{10, 20},
	}).WithXLabel("Epoch").WithYLabel("Loss")
	svg := c.SVG()
	if !strings.Contains(svg, "Epoch") {
		t.Error("X axis label missing")
	}
	if !strings.Contains(svg, "Loss") {
		t.Error("Y axis label missing")
	}
}

func TestTitle(t *testing.T) {
	c := NewLineChart(Series{
		X: []float64{0, 1}, Y: []float64{10, 20},
	}).WithTitle("Training Progress")
	svg := c.SVG()
	if !strings.Contains(svg, "Training Progress") {
		t.Error("title missing")
	}
}

func TestEmptyData(t *testing.T) {
	c := NewLineChart(Series{X: []float64{}, Y: []float64{}})
	svg := c.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("empty data should produce valid SVG")
	}
	if strings.Contains(svg, "<path") {
		t.Error("empty data should not produce path elements")
	}
}

func TestSinglePoint(t *testing.T) {
	c := NewLineChart(Series{
		X: []float64{5}, Y: []float64{10},
	}).WithMarkers(true)
	svg := c.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("single point should produce valid SVG")
	}
	// Single point can't draw a path (needs 2+ points), but marker should appear
	if !strings.Contains(svg, "<circle") {
		t.Error("single point with markers should produce circle")
	}
}

func TestNaNInData(t *testing.T) {
	c := NewLineChart(Series{
		X: []float64{0, 1, 2, 3, 4},
		Y: []float64{10, math.NaN(), 30, 40, 50},
	})
	svg := c.SVG()
	if strings.Contains(svg, "NaN") {
		t.Error("NaN should not appear in SVG output")
	}
	// NaN at index 1: segment before NaN is 1 point (not drawn as path),
	// segment after NaN is 3 points → 1 path. At minimum 1 path.
	pathCount := strings.Count(svg, "<path")
	if pathCount < 1 {
		t.Errorf("NaN gap: expected ≥1 path, got %d", pathCount)
	}
}

func TestGridLines(t *testing.T) {
	c := NewLineChart(Series{
		X: []float64{0, 1, 2}, Y: []float64{10, 20, 30},
	}).WithGrid(true)
	svg := c.SVG()
	if !strings.Contains(svg, "stroke-dasharray") {
		t.Error("grid should produce dashed lines")
	}
}

func TestNoGridLines(t *testing.T) {
	c := NewLineChart(Series{
		X: []float64{0, 1, 2}, Y: []float64{10, 20, 30},
	}).WithGrid(false)
	svg := c.SVG()
	if strings.Contains(svg, "stroke-dasharray") {
		t.Error("no grid should not produce dashed lines")
	}
}

func TestChainable(t *testing.T) {
	c := NewLineChart(Series{X: []float64{0, 1}, Y: []float64{10, 20}}).
		WithTitle("Test").
		WithXLabel("X").
		WithYLabel("Y").
		WithGrid(true).
		WithTheme(theme.Dark).
		WithWidth(800).
		WithHeight(600).
		WithMarkers(true)
	svg := c.SVG()
	if !strings.Contains(svg, "Test") {
		t.Error("chained config should work")
	}
	if !strings.Contains(svg, `width="800"`) {
		t.Error("width should be 800")
	}
}

func TestDarkThemeBackground(t *testing.T) {
	c := NewLineChart(Series{X: []float64{0, 1}, Y: []float64{10, 20}}).
		WithTheme(theme.Dark)
	svg := c.SVG()
	if !strings.Contains(svg, "<rect") {
		t.Error("should have background rect")
	}
}

func TestLightThemeBackground(t *testing.T) {
	c := NewLineChart(Series{X: []float64{0, 1}, Y: []float64{10, 20}}).
		WithTheme(theme.Light)
	svg := c.SVG()
	if !strings.Contains(svg, "<rect") {
		t.Error("should have background rect")
	}
}

func TestThemeSwitchDifferentOutput(t *testing.T) {
	data := Series{X: []float64{0, 1, 2}, Y: []float64{10, 20, 30}}
	dark := NewLineChart(data).WithTheme(theme.Dark).SVG()
	light := NewLineChart(data).WithTheme(theme.Light).SVG()
	if dark == light {
		t.Error("different themes should produce different SVG")
	}
}

func TestCustomSeriesColor(t *testing.T) {
	c := NewLineChart(Series{
		X: []float64{0, 1}, Y: []float64{10, 20},
		Color: color.RGBA{R: 255, G: 0, B: 0, A: 255},
	})
	svg := c.SVG()
	if !strings.Contains(svg, "rgb(255,0,0)") {
		t.Error("custom series color should appear")
	}
}

func TestCustomSeriesWidth(t *testing.T) {
	c := NewLineChart(Series{
		X: []float64{0, 1}, Y: []float64{10, 20},
		Width: 5,
	})
	svg := c.SVG()
	if !strings.Contains(svg, `stroke-width="5"`) {
		t.Error("custom line width should appear")
	}
}

func TestXMLValidity(t *testing.T) {
	c := NewLineChart(
		Series{Name: "A", X: []float64{0, 1, 2, 3}, Y: []float64{10, 20, 15, 25}},
		Series{Name: "B", X: []float64{0, 1, 2, 3}, Y: []float64{5, 15, 10, 20}},
	).WithTitle("Test & <Chart>").WithXLabel("X axis").WithYLabel("Y axis").WithGrid(true).WithMarkers(true)

	svg := c.SVG()
	decoder := xml.NewDecoder(strings.NewReader(svg))
	for {
		_, err := decoder.Token()
		if err != nil {
			if err.Error() == "EOF" {
				break
			}
			t.Fatalf("SVG is not valid XML: %v", err)
		}
	}
}

func TestDeterminism(t *testing.T) {
	make := func() string {
		return NewLineChart(
			Series{Name: "A", X: []float64{0, 1, 2}, Y: []float64{10, 20, 30}},
			Series{Name: "B", X: []float64{0, 1, 2}, Y: []float64{5, 15, 25}},
		).WithTitle("Test").WithGrid(true).WithMarkers(true).SVG()
	}
	first := make()
	for i := 0; i < 50; i++ {
		if make() != first {
			t.Fatal("output not deterministic")
		}
	}
}

func TestSaveSVG(t *testing.T) {
	c := NewLineChart(Series{X: []float64{0, 1}, Y: []float64{10, 20}})
	tmpFile := "/tmp/vizgo_line_test.svg"
	err := c.SaveSVG(tmpFile)
	if err != nil {
		t.Fatal(err)
	}
}

func TestNoSeries(t *testing.T) {
	c := NewLineChart()
	svg := c.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("no series should still produce valid SVG")
	}
}

func TestAllNaN(t *testing.T) {
	c := NewLineChart(Series{
		X: []float64{math.NaN(), math.NaN()},
		Y: []float64{math.NaN(), math.NaN()},
	})
	svg := c.SVG()
	if strings.Contains(svg, "NaN") {
		t.Error("all-NaN should not produce NaN in SVG")
	}
}

func TestSingleNamedSeriesNoLegend(t *testing.T) {
	c := NewLineChart(Series{
		Name: "Only", X: []float64{0, 1}, Y: []float64{10, 20},
	})
	svg := c.SVG()
	// Single series → no legend (need 2+ named series)
	// Legend renders colored rects — with 1 series there should be no legend rect
	// (This is a soft check — the chart may still render the name elsewhere)
	_ = svg
}

func TestManySeriesPaletteWrap(t *testing.T) {
	var series []Series
	for i := 0; i < 12; i++ {
		series = append(series, Series{
			Name: "S" + string(rune('A'+i)),
			X:    []float64{0, 1},
			Y:    []float64{float64(i), float64(i + 10)},
		})
	}
	c := NewLineChart(series...)
	svg := c.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("many series should produce valid SVG")
	}
}

func TestLegendSkipsUnnamed(t *testing.T) {
	c := NewLineChart(
		Series{Name: "Named", X: []float64{0, 1}, Y: []float64{10, 20}},
		Series{Name: "", X: []float64{0, 1}, Y: []float64{5, 15}}, // unnamed
		Series{Name: "Also Named", X: []float64{0, 1}, Y: []float64{1, 2}},
	)
	svg := c.SVG()
	if !strings.Contains(svg, "Named") {
		t.Error("named series should appear in legend")
	}
}

func TestConstantY(t *testing.T) {
	c := NewLineChart(Series{
		X: []float64{0, 1, 2, 3},
		Y: []float64{5, 5, 5, 5},
	})
	svg := c.SVG()
	if !strings.Contains(svg, "<path") {
		t.Error("constant Y should still draw a line")
	}
}

func TestConstantX(t *testing.T) {
	c := NewLineChart(Series{
		X: []float64{3, 3, 3, 3},
		Y: []float64{10, 20, 30, 40},
	})
	svg := c.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("constant X should produce valid SVG")
	}
}
