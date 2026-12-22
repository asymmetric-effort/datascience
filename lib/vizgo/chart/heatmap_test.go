package chart

import (
	"encoding/xml"
	"math"
	"strings"
	"testing"

	vizcolor "github.com/asymmetric-effort/datascience/lib/vizgo/color"
	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

func TestHeatmap3x3(t *testing.T) {
	data := [][]float64{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}
	h := NewHeatmap(data)
	svg := h.SVG()
	// 1 bg + 9 cells + color bar rects
	rectCount := strings.Count(svg, "<rect")
	if rectCount < 10 {
		t.Errorf("3x3: expected ≥10 rects, got %d", rectCount)
	}
}

func TestHeatmapColorScale(t *testing.T) {
	data := [][]float64{{0, 1}, {0.5, 0}}
	h := NewHeatmap(data)
	svg := h.SVG()
	if !strings.Contains(svg, "fill=") {
		t.Error("cells should have fill colors")
	}
}

func TestHeatmapRowColLabels(t *testing.T) {
	data := [][]float64{{1, 2}, {3, 4}}
	h := NewHeatmap(data).WithRowLabels([]string{"A", "B"}).WithColLabels([]string{"X", "Y"})
	svg := h.SVG()
	if !strings.Contains(svg, "A") || !strings.Contains(svg, "B") {
		t.Error("row labels missing")
	}
	if !strings.Contains(svg, "X") || !strings.Contains(svg, "Y") {
		t.Error("column labels missing")
	}
}

func TestHeatmapColorBar(t *testing.T) {
	data := [][]float64{{1, 2}, {3, 4}}
	h := NewHeatmap(data)
	svg := h.SVG()
	// Color bar produces many small rects
	rectCount := strings.Count(svg, "<rect")
	if rectCount < 50 {
		t.Errorf("color bar should produce many rects, got %d", rectCount)
	}
}

func TestHeatmapAnnotations(t *testing.T) {
	data := [][]float64{{10, 20}, {30, 40}}
	h := NewHeatmap(data).WithAnnotations(true)
	svg := h.SVG()
	if !strings.Contains(svg, "10") || !strings.Contains(svg, "40") {
		t.Error("annotations should show values")
	}
}

func TestHeatmapCustomColorScale(t *testing.T) {
	cs := vizcolor.NewLinearScale(vizcolor.RdBu)
	data := [][]float64{{-1, 0, 1}}
	h := NewHeatmap(data).WithColorScale(cs)
	svg := h.SVG()
	if !strings.Contains(svg, "<rect") {
		t.Error("custom color scale should render")
	}
}

func TestHeatmapExplicitRange(t *testing.T) {
	data := [][]float64{{5}}
	h := NewHeatmap(data).WithVMin(-1).WithVMax(1)
	svg := h.SVG()
	if !strings.Contains(svg, "<rect") {
		t.Error("explicit range should render")
	}
}

func TestHeatmapNaN(t *testing.T) {
	data := [][]float64{{1, math.NaN()}, {math.NaN(), 4}}
	h := NewHeatmap(data)
	svg := h.SVG()
	if strings.Contains(svg, "NaN") {
		t.Error("NaN should not appear in SVG")
	}
	// NaN cells should use missing color (different from data-mapped colors)
}

func TestHeatmapEmpty(t *testing.T) {
	h := NewHeatmap([][]float64{})
	svg := h.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("empty should produce valid SVG")
	}
}

func TestHeatmapEmptyCols(t *testing.T) {
	h := NewHeatmap([][]float64{{}})
	svg := h.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("empty cols should produce valid SVG")
	}
}

func TestHeatmap1x1(t *testing.T) {
	h := NewHeatmap([][]float64{{42}})
	svg := h.SVG()
	rectCount := strings.Count(svg, "<rect")
	if rectCount < 2 { // bg + 1 cell
		t.Errorf("1x1: expected ≥2 rects, got %d", rectCount)
	}
}

func TestHeatmapTitle(t *testing.T) {
	h := NewHeatmap([][]float64{{1}}).WithTitle("Correlation")
	svg := h.SVG()
	if !strings.Contains(svg, "Correlation") {
		t.Error("title missing")
	}
}

func TestHeatmapEmptyTitle(t *testing.T) {
	h := NewHeatmap([][]float64{}).WithTitle("Empty")
	svg := h.SVG()
	if !strings.Contains(svg, "Empty") {
		t.Error("title should appear on empty heatmap")
	}
}

func TestHeatmapChainable(t *testing.T) {
	h := NewHeatmap([][]float64{{1, 2}, {3, 4}}).
		WithTitle("T").WithTheme(theme.Light).
		WithWidth(800).WithHeight(600).
		WithRowLabels([]string{"R1", "R2"}).WithColLabels([]string{"C1", "C2"}).
		WithAnnotations(true).WithVMin(0).WithVMax(10)
	svg := h.SVG()
	if !strings.Contains(svg, "T") {
		t.Error("chained config should work")
	}
}

func TestHeatmapDeterminism(t *testing.T) {
	make := func() string {
		return NewHeatmap([][]float64{{1, 2, 3}, {4, 5, 6}}).
			WithTitle("Test").WithAnnotations(true).SVG()
	}
	first := make()
	for i := 0; i < 50; i++ {
		if make() != first {
			t.Fatal("not deterministic")
		}
	}
}

func TestHeatmapXMLValidity(t *testing.T) {
	h := NewHeatmap([][]float64{{1, 2}, {3, 4}}).
		WithTitle("Test & <Heatmap>").WithAnnotations(true).
		WithRowLabels([]string{"A", "B"}).WithColLabels([]string{"X", "Y"})
	svg := h.SVG()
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

func TestHeatmapSaveSVG(t *testing.T) {
	h := NewHeatmap([][]float64{{1, 2}, {3, 4}})
	err := h.SaveSVG("/tmp/vizgo_heatmap_test.svg")
	if err != nil {
		t.Fatal(err)
	}
}

func TestHeatmapAllNaN(t *testing.T) {
	h := NewHeatmap([][]float64{{math.NaN(), math.NaN()}})
	svg := h.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("all-NaN should produce valid SVG")
	}
}

func TestHeatmapConstant(t *testing.T) {
	h := NewHeatmap([][]float64{{5, 5}, {5, 5}})
	svg := h.SVG()
	if !strings.Contains(svg, "<rect") {
		t.Error("constant should produce rects")
	}
}

func TestHeatmapExtraLabels(t *testing.T) {
	// More labels than rows/cols → extra labels ignored
	h := NewHeatmap([][]float64{{1}}).
		WithRowLabels([]string{"A", "B", "C"}).
		WithColLabels([]string{"X", "Y", "Z"})
	svg := h.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("extra labels should not cause issues")
	}
}
