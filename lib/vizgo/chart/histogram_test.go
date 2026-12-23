package chart

import (
	"encoding/xml"
	"math"
	"strings"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

func TestHistSturgesBins(t *testing.T) {
	// 100 data points → ceil(log2(100)+1) = ceil(7.64) = 8
	data := make([]float64, 100)
	for i := range data {
		data[i] = float64(i)
	}
	h := NewHistogram(data)
	svg := h.SVG()
	// Should have ~8 bars (rects) + 1 background
	rectCount := strings.Count(svg, "<rect")
	if rectCount < 5 || rectCount > 15 {
		t.Errorf("Sturges: expected ~8 bars, got %d rects", rectCount)
	}
}

func TestHistScottBins(t *testing.T) {
	data := make([]float64, 100)
	for i := range data {
		data[i] = float64(i)
	}
	h := NewHistogram(data).WithBinRule(BinScott)
	svg := h.SVG()
	if !strings.Contains(svg, "<rect") {
		t.Error("Scott should produce bars")
	}
}

func TestHistFreedmanDiaconisBins(t *testing.T) {
	data := make([]float64, 100)
	for i := range data {
		data[i] = float64(i)
	}
	h := NewHistogram(data).WithBinRule(BinFreedmanDiaconis)
	svg := h.SVG()
	if !strings.Contains(svg, "<rect") {
		t.Error("FD should produce bars")
	}
}

func TestHistCustomBinCount(t *testing.T) {
	data := []float64{1, 2, 3, 4, 5, 6}
	h := NewHistogram(data).WithBins(3)
	svg := h.SVG()
	// 1 bg + 3 bars = 4 rects
	rectCount := strings.Count(svg, "<rect")
	if rectCount < 4 {
		t.Errorf("custom bins=3: expected ≥4 rects, got %d", rectCount)
	}
}

func TestHistDensityMode(t *testing.T) {
	data := make([]float64, 100)
	for i := range data {
		data[i] = float64(i)
	}
	h := NewHistogram(data).WithDensity(true).WithBins(5)
	svg := h.SVG()
	if !strings.Contains(svg, "<rect") {
		t.Error("density mode should produce bars")
	}
}

func TestHistEmpty(t *testing.T) {
	h := NewHistogram([]float64{})
	svg := h.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("empty should produce valid SVG")
	}
	// Should not have histogram bars (only bg rect + axes)
}

func TestHistSingleValue(t *testing.T) {
	h := NewHistogram([]float64{5, 5, 5})
	svg := h.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("constant data should produce valid SVG")
	}
}

func TestHistNaN(t *testing.T) {
	data := []float64{1, math.NaN(), 3, math.NaN(), 5}
	h := NewHistogram(data).WithBins(3)
	svg := h.SVG()
	if strings.Contains(svg, "NaN") {
		t.Error("NaN should not appear")
	}
}

func TestHistTitle(t *testing.T) {
	h := NewHistogram([]float64{1, 2, 3}).WithTitle("Distribution")
	svg := h.SVG()
	if !strings.Contains(svg, "Distribution") {
		t.Error("title missing")
	}
}

func TestHistAxisLabels(t *testing.T) {
	h := NewHistogram([]float64{1, 2, 3}).WithXLabel("Value").WithYLabel("Frequency")
	svg := h.SVG()
	if !strings.Contains(svg, "Value") || !strings.Contains(svg, "Frequency") {
		t.Error("axis labels missing")
	}
}

func TestHistGrid(t *testing.T) {
	h := NewHistogram([]float64{1, 2, 3}).WithGrid(true)
	svg := h.SVG()
	if !strings.Contains(svg, "stroke-dasharray") {
		t.Error("grid missing")
	}
}

func TestHistChainable(t *testing.T) {
	h := NewHistogram([]float64{1, 2, 3}).
		WithTitle("T").WithXLabel("X").WithYLabel("Y").
		WithGrid(true).WithTheme(theme.Light).
		WithWidth(800).WithHeight(600).
		WithBins(5).WithDensity(true).
		WithBinRule(BinSturges)
	svg := h.SVG()
	if !strings.Contains(svg, "T") {
		t.Error("chained config should work")
	}
}

func TestHistDeterminism(t *testing.T) {
	make := func() string {
		return NewHistogram([]float64{1, 2, 2, 3, 3, 3, 4, 4, 5}).
			WithTitle("Test").WithBins(5).SVG()
	}
	first := make()
	for i := 0; i < 50; i++ {
		if make() != first {
			t.Fatal("not deterministic")
		}
	}
}

func TestHistXMLValidity(t *testing.T) {
	h := NewHistogram([]float64{1, 2, 3, 4, 5}).
		WithTitle("Test & <Hist>").WithGrid(true).WithBins(3)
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

func TestHistSaveSVG(t *testing.T) {
	h := NewHistogram([]float64{1, 2, 3})
	err := h.SaveSVG("/tmp/vizgo_hist_test.svg")
	if err != nil {
		t.Fatal(err)
	}
}

func TestHistScottConstant(t *testing.T) {
	// All same values → std=0 → returns 1 bin
	h := NewHistogram([]float64{5, 5, 5}).WithBinRule(BinScott)
	svg := h.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("constant data with Scott should produce valid SVG")
	}
}

func TestHistFDConstant(t *testing.T) {
	// All same values → IQR=0 → returns 1 bin
	h := NewHistogram([]float64{5, 5, 5}).WithBinRule(BinFreedmanDiaconis)
	svg := h.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("constant data with FD should produce valid SVG")
	}
}

func TestHistAllNaN(t *testing.T) {
	h := NewHistogram([]float64{math.NaN(), math.NaN()})
	svg := h.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("all-NaN should produce valid SVG")
	}
}

func TestHistFDVariedData(t *testing.T) {
	// Varied data to exercise insertionSort and percentileFromSorted fully
	data := []float64{10, 2, 7, 15, 3, 8, 1, 20, 5, 12, 6, 9, 4, 11, 14, 13, 18, 17, 16, 19}
	h := NewHistogram(data).WithBinRule(BinFreedmanDiaconis)
	svg := h.SVG()
	if !strings.Contains(svg, "<rect") {
		t.Error("FD with varied data should produce bars")
	}
}

func TestHistScottVariedData(t *testing.T) {
	data := []float64{10, 2, 7, 15, 3, 8, 1, 20, 5, 12}
	h := NewHistogram(data).WithBinRule(BinScott)
	svg := h.SVG()
	if !strings.Contains(svg, "<rect") {
		t.Error("Scott with varied data should produce bars")
	}
}

func TestHistEmptyTitle(t *testing.T) {
	h := NewHistogram([]float64{}).WithTitle("Empty")
	svg := h.SVG()
	if !strings.Contains(svg, "Empty") {
		t.Error("title should appear on empty histogram")
	}
}
