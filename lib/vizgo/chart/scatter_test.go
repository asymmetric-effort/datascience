package chart

import (
	"encoding/xml"
	"image/color"
	"math"
	"strings"
	"testing"

	vizcolor "github.com/asymmetric-effort/datascience/lib/vizgo/color"
	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

func TestScatterBasic(t *testing.T) {
	s := NewScatterPlot(
		[]float64{1, 2, 3, 4, 5},
		[]float64{10, 20, 15, 25, 30},
	)
	svg := s.SVG()
	// Should have 5 circle elements
	circleCount := strings.Count(svg, "<circle")
	if circleCount != 5 {
		t.Errorf("expected 5 circles, got %d", circleCount)
	}
}

func TestScatterPointSize(t *testing.T) {
	s := NewScatterPlot([]float64{1, 2}, []float64{10, 20}).WithPointSize(8)
	svg := s.SVG()
	if !strings.Contains(svg, `r="8"`) {
		t.Error("custom point size should appear")
	}
}

func TestScatterSizeMapping(t *testing.T) {
	s := NewScatterPlot([]float64{1, 2, 3}, []float64{10, 20, 30}).
		WithSizeVar([]float64{1, 5, 10})
	svg := s.SVG()
	circles := strings.Count(svg, "<circle")
	if circles != 3 {
		t.Errorf("expected 3 circles, got %d", circles)
	}
	// Different sizes should produce different r attributes
}

func TestScatterColorMapping(t *testing.T) {
	s := NewScatterPlot([]float64{1, 2, 3}, []float64{10, 20, 30}).
		WithColorVar([]float64{0, 0.5, 1.0})
	svg := s.SVG()
	// Should have different fill colors for different color values
	if !strings.Contains(svg, "rgb(") {
		t.Error("color mapping should produce rgb fills")
	}
}

func TestScatterColorScale(t *testing.T) {
	cs := vizcolor.NewLinearScale(vizcolor.RdBu)
	s := NewScatterPlot([]float64{1, 2}, []float64{10, 20}).
		WithColorVar([]float64{0, 1}).
		WithColorScale(cs)
	svg := s.SVG()
	if !strings.Contains(svg, "<circle") {
		t.Error("should produce circles")
	}
}

func TestScatterAxisLabels(t *testing.T) {
	s := NewScatterPlot([]float64{1, 2}, []float64{10, 20}).
		WithXLabel("Feature 1").WithYLabel("Feature 2")
	svg := s.SVG()
	if !strings.Contains(svg, "Feature 1") || !strings.Contains(svg, "Feature 2") {
		t.Error("axis labels missing")
	}
}

func TestScatterTitle(t *testing.T) {
	s := NewScatterPlot([]float64{1, 2}, []float64{10, 20}).WithTitle("Scatter")
	svg := s.SVG()
	if !strings.Contains(svg, "Scatter") {
		t.Error("title missing")
	}
}

func TestScatterGrid(t *testing.T) {
	s := NewScatterPlot([]float64{1, 2}, []float64{10, 20}).WithGrid(true)
	svg := s.SVG()
	if !strings.Contains(svg, "stroke-dasharray") {
		t.Error("grid should produce dashed lines")
	}
}

func TestScatterEmpty(t *testing.T) {
	s := NewScatterPlot([]float64{}, []float64{})
	svg := s.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("empty should produce valid SVG")
	}
	if strings.Contains(svg, "<circle") {
		t.Error("empty should not produce circles")
	}
}

func TestScatterNaN(t *testing.T) {
	s := NewScatterPlot(
		[]float64{1, math.NaN(), 3},
		[]float64{10, 20, math.NaN()},
	)
	svg := s.SVG()
	if strings.Contains(svg, "NaN") {
		t.Error("NaN should not appear")
	}
	// Only point (1,10) should render (others have NaN in x or y)
	circles := strings.Count(svg, "<circle")
	if circles != 1 {
		t.Errorf("expected 1 circle (NaN skipped), got %d", circles)
	}
}

func TestScatterCustomColor(t *testing.T) {
	s := NewScatterPlot([]float64{1}, []float64{10}).
		WithColor(color.RGBA{R: 255, G: 0, B: 0, A: 255})
	svg := s.SVG()
	if !strings.Contains(svg, "rgb(255,0,0)") {
		t.Error("custom color should appear")
	}
}

func TestScatterChainable(t *testing.T) {
	s := NewScatterPlot([]float64{1, 2}, []float64{10, 20}).
		WithTitle("Test").WithXLabel("X").WithYLabel("Y").
		WithGrid(true).WithTheme(theme.Light).
		WithWidth(800).WithHeight(600).WithPointSize(6)
	svg := s.SVG()
	if !strings.Contains(svg, "Test") {
		t.Error("chained config should work")
	}
}

func TestScatterDeterminism(t *testing.T) {
	make := func() string {
		return NewScatterPlot([]float64{1, 2, 3}, []float64{10, 20, 30}).
			WithTitle("Test").WithGrid(true).SVG()
	}
	first := make()
	for i := 0; i < 50; i++ {
		if make() != first {
			t.Fatal("not deterministic")
		}
	}
}

func TestScatterXMLValidity(t *testing.T) {
	s := NewScatterPlot([]float64{1, 2, 3}, []float64{10, 20, 30}).
		WithTitle("Test & <Chart>").WithGrid(true).
		WithSizeVar([]float64{1, 5, 10}).
		WithColorVar([]float64{0, 0.5, 1})
	svg := s.SVG()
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

func TestScatterSaveSVG(t *testing.T) {
	s := NewScatterPlot([]float64{1, 2}, []float64{10, 20})
	err := s.SaveSVG("/tmp/vizgo_scatter_test.svg")
	if err != nil {
		t.Fatal(err)
	}
}

func TestScatterSinglePoint(t *testing.T) {
	s := NewScatterPlot([]float64{5}, []float64{10})
	svg := s.SVG()
	if strings.Count(svg, "<circle") != 1 {
		t.Error("single point should produce 1 circle")
	}
}

func TestScatterConstantData(t *testing.T) {
	s := NewScatterPlot([]float64{5, 5, 5}, []float64{10, 10, 10})
	svg := s.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("constant data should produce valid SVG")
	}
}

func TestScatterColorVarConstant(t *testing.T) {
	s := NewScatterPlot([]float64{1, 2}, []float64{10, 20}).
		WithColorVar([]float64{5, 5})
	svg := s.SVG()
	if !strings.Contains(svg, "<circle") {
		t.Error("constant color var should still produce circles")
	}
}

func TestScatterSizeVarConstant(t *testing.T) {
	s := NewScatterPlot([]float64{1, 2}, []float64{10, 20}).
		WithSizeVar([]float64{5, 5})
	svg := s.SVG()
	if !strings.Contains(svg, "<circle") {
		t.Error("constant size var should still produce circles")
	}
}

func TestDataBounds1DEmpty(t *testing.T) {
	min, max := dataBounds1D([]float64{})
	if min != 0 || max != 1 {
		t.Errorf("empty → [0,1], got [%f,%f]", min, max)
	}
}

func TestDataBounds1DAllNaN(t *testing.T) {
	min, max := dataBounds1D([]float64{math.NaN(), math.NaN()})
	if min != 0 || max != 1 {
		t.Errorf("all NaN → [0,1], got [%f,%f]", min, max)
	}
}
