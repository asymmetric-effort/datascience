package chart

import (
	"encoding/xml"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

func TestPieEqualSlices(t *testing.T) {
	p := NewPieChart([]string{"A", "B", "C"}, []float64{1, 1, 1})
	if p.Err() != nil {
		t.Fatal(p.Err())
	}
	svg := p.SVG()
	// 3 equal slices → 3 sector paths
	pathCount := strings.Count(svg, "<path")
	if pathCount != 3 {
		t.Errorf("equal slices: expected 3 paths, got %d", pathCount)
	}
	// Each should be 33% (largest-remainder: one gets 34%)
	if !strings.Contains(svg, "33%") {
		t.Error("missing 33% label")
	}
}

func TestPieUnequalSlices(t *testing.T) {
	p := NewPieChart([]string{"A", "B", "C"}, []float64{1, 2, 3})
	if p.Err() != nil {
		t.Fatal(p.Err())
	}
	svg := p.SVG()
	pathCount := strings.Count(svg, "<path")
	if pathCount != 3 {
		t.Errorf("unequal slices: expected 3 paths, got %d", pathCount)
	}
	// 1/6=17%, 2/6=33%, 3/6=50%
	if !strings.Contains(svg, "17%") {
		t.Error("missing 17% label")
	}
	if !strings.Contains(svg, "33%") {
		t.Error("missing 33% label")
	}
	if !strings.Contains(svg, "50%") {
		t.Error("missing 50% label")
	}
}

func TestPieArcCommands(t *testing.T) {
	p := NewPieChart([]string{"A", "B"}, []float64{1, 1})
	svg := p.SVG()
	// Wedge paths should contain SVG arc command 'A'
	if !strings.Contains(svg, " A") {
		t.Error("wedge paths should contain arc commands")
	}
}

func TestPieDonut(t *testing.T) {
	p := NewPieChart([]string{"A", "B", "C"}, []float64{1, 2, 3}).WithDonutHole(0.5)
	svg := p.SVG()
	pathCount := strings.Count(svg, "<path")
	if pathCount != 3 {
		t.Errorf("donut: expected 3 paths, got %d", pathCount)
	}
	// Donut sectors have two arc commands per path (outer and inner)
	for _, line := range strings.Split(svg, "\n") {
		if strings.Contains(line, "<path") && strings.Contains(line, " A") {
			arcCount := strings.Count(line, " A")
			if arcCount < 2 {
				t.Errorf("donut path should have ≥2 arc commands, got %d in: %s", arcCount, line[:min(80, len(line))])
			}
		}
	}
}

func TestPieDonutClamp(t *testing.T) {
	// Ratio > 0.95 clamped
	p := NewPieChart([]string{"A"}, []float64{1}).WithDonutHole(1.5)
	if p.config.DonutHole != 0.95 {
		t.Errorf("donut hole should be clamped to 0.95, got %f", p.config.DonutHole)
	}
	// Ratio <= 0 → 0 (standard pie)
	p2 := NewPieChart([]string{"A"}, []float64{1}).WithDonutHole(-0.5)
	if p2.config.DonutHole != 0 {
		t.Errorf("negative donut hole should be 0, got %f", p2.config.DonutHole)
	}
}

func TestPieExplode(t *testing.T) {
	p := NewPieChart([]string{"A", "B", "C"}, []float64{1, 1, 1}).WithExplode(0, 10)
	svg := p.SVG()
	if p.Err() != nil {
		t.Fatal(p.Err())
	}
	// Just verify it renders without error and has paths
	pathCount := strings.Count(svg, "<path")
	if pathCount != 3 {
		t.Errorf("explode: expected 3 paths, got %d", pathCount)
	}
}

func TestPieLabels(t *testing.T) {
	p := NewPieChart([]string{"Alpha", "Beta"}, []float64{1, 3})
	svg := p.SVG()
	if !strings.Contains(svg, "Alpha") {
		t.Error("missing Alpha label")
	}
	if !strings.Contains(svg, "Beta") {
		t.Error("missing Beta label")
	}
	// Should contain percentage
	if !strings.Contains(svg, "%") {
		t.Error("missing percentage labels")
	}
}

func TestPiePercentageSum(t *testing.T) {
	values := []float64{1, 2, 3, 4, 5, 6, 7}
	total := 0.0
	for _, v := range values {
		total += v
	}
	pcts := computePercentages(values, total)
	sum := 0
	for _, p := range pcts {
		var v int
		fmt.Sscanf(p, "%d%%", &v)
		sum += v
	}
	if sum != 100 {
		t.Errorf("percentages should sum to 100, got %d (pcts: %v)", sum, pcts)
	}
}

func TestPiePercentageSumOdd(t *testing.T) {
	// 3 equal → 33+33+34 = 100
	pcts := computePercentages([]float64{1, 1, 1}, 3)
	sum := 0
	for _, p := range pcts {
		var v int
		fmt.Sscanf(p, "%d%%", &v)
		sum += v
	}
	if sum != 100 {
		t.Errorf("3 equal: percentages should sum to 100, got %d (pcts: %v)", sum, pcts)
	}
}

func TestPieZeroValue(t *testing.T) {
	p := NewPieChart([]string{"A", "B", "C", "D"}, []float64{25, 0, 50, 25})
	if p.Err() != nil {
		t.Fatal(p.Err())
	}
	svg := p.SVG()
	pathCount := strings.Count(svg, "<path")
	if pathCount != 3 {
		t.Errorf("zero value: expected 3 paths (zero omitted), got %d", pathCount)
	}
}

func TestPieNegativeValue(t *testing.T) {
	p := NewPieChart([]string{"A", "B"}, []float64{-5, 10})
	if p.Err() == nil {
		t.Error("negative value should return error")
	}
	if !strings.Contains(p.Err().Error(), "negative") {
		t.Errorf("error should mention 'negative', got: %s", p.Err().Error())
	}
}

func TestPieNaNValue(t *testing.T) {
	p := NewPieChart([]string{"A", "B"}, []float64{math.NaN(), 10})
	if p.Err() == nil {
		t.Error("NaN value should return error")
	}
	if !strings.Contains(p.Err().Error(), "NaN") {
		t.Errorf("error should mention 'NaN', got: %s", p.Err().Error())
	}
}

func TestPieSingleSlice(t *testing.T) {
	p := NewPieChart([]string{"Only"}, []float64{100})
	if p.Err() != nil {
		t.Fatal(p.Err())
	}
	svg := p.SVG()
	// Single slice → full circle
	if !strings.Contains(svg, "<circle") {
		t.Error("single slice should render as circle")
	}
	if !strings.Contains(svg, "Only") {
		t.Error("single slice label missing")
	}
	if !strings.Contains(svg, "100%") {
		t.Error("single slice should show 100%")
	}
}

func TestPieSingleSliceDonut(t *testing.T) {
	p := NewPieChart([]string{"Only"}, []float64{100}).WithDonutHole(0.5)
	svg := p.SVG()
	// Donut with single slice → outer circle + inner circle (hole)
	circleCount := strings.Count(svg, "<circle")
	if circleCount < 2 {
		t.Errorf("single donut slice should have ≥2 circles (outer+inner), got %d", circleCount)
	}
}

func TestPieMinSliceGrouping(t *testing.T) {
	labels := make([]string, 15)
	values := make([]float64, 15)
	// 1 large category and 14 small ones
	values[0] = 100
	labels[0] = "Big"
	for i := 1; i < 15; i++ {
		values[i] = 1
		labels[i] = "small"
	}
	// 14 small = 14/114 ≈ 12.3% each at ~0.9%
	p := NewPieChart(labels, values).WithMinSlice(0.03)
	svg := p.SVG()
	if !strings.Contains(svg, "Other") {
		t.Error("small slices should be grouped into 'Other'")
	}
	// Should have Big + Other = 2 paths
	pathCount := strings.Count(svg, "<path")
	if pathCount != 2 {
		t.Errorf("min-slice grouping: expected 2 paths, got %d", pathCount)
	}
}

func TestPieStartAngle(t *testing.T) {
	// Default start angle is π/2 (12 o'clock)
	// WithStartAngle(0) → 3 o'clock
	p := NewPieChart([]string{"A", "B"}, []float64{1, 1}).WithStartAngle(0)
	svg := p.SVG()
	if !strings.Contains(svg, "<path") {
		t.Error("start angle should produce paths")
	}
}

func TestPieLegend(t *testing.T) {
	p := NewPieChart([]string{"A", "B", "C"}, []float64{1, 2, 3}).WithLegend(true)
	svg := p.SVG()
	// Legend should have colored rects + labels
	rectCount := strings.Count(svg, "<rect")
	if rectCount < 4 { // 1 bg + 3 legend rects
		t.Errorf("legend: expected ≥4 rects, got %d", rectCount)
	}
	if !strings.Contains(svg, "A (") {
		t.Error("legend should contain label A")
	}
}

func TestPieDeterminism(t *testing.T) {
	make := func() string {
		return NewPieChart([]string{"A", "B", "C"}, []float64{10, 20, 30}).
			WithTitle("Test").WithLegend(true).SVG()
	}
	first := make()
	for i := 0; i < 100; i++ {
		if make() != first {
			t.Fatal("not deterministic")
		}
	}
}

func TestPieEmptyData(t *testing.T) {
	p := NewPieChart([]string{}, []float64{})
	if p.Err() == nil {
		t.Error("empty data should return error")
	}
	svg := p.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("error chart should still produce valid SVG shell")
	}
}

func TestPieTitle(t *testing.T) {
	p := NewPieChart([]string{"A"}, []float64{1}).WithTitle("My Pie")
	svg := p.SVG()
	if !strings.Contains(svg, "My Pie") {
		t.Error("title missing")
	}
}

func TestPieErrorTitle(t *testing.T) {
	// Error chart should still render title
	p := NewPieChart([]string{}, []float64{}).WithTitle("Empty")
	svg := p.SVG()
	if !strings.Contains(svg, "Empty") {
		t.Error("title should appear on error chart")
	}
}

func TestPieChainable(t *testing.T) {
	p := NewPieChart([]string{"A", "B"}, []float64{1, 2}).
		WithTitle("T").WithTheme(theme.Light).
		WithWidth(800).WithHeight(600).
		WithDonutHole(0.3).WithExplode(0, 5).
		WithStartAngle(0).WithLegend(true).
		WithMinSlice(0.01)
	svg := p.SVG()
	if !strings.Contains(svg, "T") {
		t.Error("chained config should work")
	}
}

func TestPieXMLValidity(t *testing.T) {
	p := NewPieChart([]string{"A & B", "<C>"}, []float64{10, 20}).
		WithTitle("Test & <Pie>").WithLegend(true)
	svg := p.SVG()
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

func TestPieSaveSVG(t *testing.T) {
	p := NewPieChart([]string{"A", "B"}, []float64{10, 20})
	err := p.SaveSVG("/tmp/vizgo_pie_test.svg")
	if err != nil {
		t.Fatal(err)
	}
}

func TestPieAllZeros(t *testing.T) {
	p := NewPieChart([]string{"A", "B"}, []float64{0, 0})
	svg := p.SVG()
	// All zeros → no slices but valid SVG
	if !strings.Contains(svg, "<svg") {
		t.Error("all zeros should produce valid SVG")
	}
}

func TestPieInputNotMutated(t *testing.T) {
	labels := []string{"A", "B"}
	values := []float64{10, 20}
	origLabels := make([]string, len(labels))
	copy(origLabels, labels)
	origValues := make([]float64, len(values))
	copy(origValues, values)

	p := NewPieChart(labels, values)
	_ = p.SVG()

	for i := range labels {
		if labels[i] != origLabels[i] {
			t.Error("labels mutated")
		}
	}
	for i := range values {
		if values[i] != origValues[i] {
			t.Error("values mutated")
		}
	}
}

func TestPieManySlices(t *testing.T) {
	n := 20
	labels := make([]string, n)
	values := make([]float64, n)
	for i := 0; i < n; i++ {
		labels[i] = string(rune('A' + i%26))
		values[i] = float64(i + 1)
	}
	p := NewPieChart(labels, values)
	if p.Err() != nil {
		t.Fatal(p.Err())
	}
	svg := p.SVG()
	pathCount := strings.Count(svg, "<path")
	if pathCount != n {
		t.Errorf("many slices: expected %d paths, got %d", n, pathCount)
	}
}

func TestPieFewerLabelsThanValues(t *testing.T) {
	p := NewPieChart([]string{"A"}, []float64{10, 20, 30})
	if p.Err() != nil {
		t.Fatal(p.Err())
	}
	svg := p.SVG()
	pathCount := strings.Count(svg, "<path")
	if pathCount != 3 {
		t.Errorf("fewer labels: expected 3 paths, got %d", pathCount)
	}
}

func TestPieNoLabels(t *testing.T) {
	p := NewPieChart(nil, []float64{1, 2, 3})
	if p.Err() != nil {
		t.Fatal(p.Err())
	}
	svg := p.SVG()
	if !strings.Contains(svg, "%") {
		t.Error("should still show percentage labels even without category names")
	}
}

func TestPieTinyDimensions(t *testing.T) {
	// Very small chart → maxR < 20 guard
	p := NewPieChart([]string{"A", "B"}, []float64{1, 2}).
		WithWidth(60).WithHeight(60)
	svg := p.SVG()
	if !strings.Contains(svg, "<path") {
		t.Error("tiny chart should still render paths")
	}
}

func TestPieLegendManyColors(t *testing.T) {
	// More legend items than theme palette length → falls back to Default8
	n := 12
	labels := make([]string, n)
	values := make([]float64, n)
	for i := 0; i < n; i++ {
		labels[i] = fmt.Sprintf("Cat%d", i)
		values[i] = float64(i + 1)
	}
	p := NewPieChart(labels, values).WithLegend(true)
	svg := p.SVG()
	// Should render all 12 legend items without error
	for i := 0; i < n; i++ {
		if !strings.Contains(svg, fmt.Sprintf("Cat%d", i)) {
			t.Errorf("missing legend label Cat%d", i)
		}
	}
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func TestPiePercentageSumMany(t *testing.T) {
	// Many small values that require careful rounding
	values := []float64{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}
	total := 0.0
	for _, v := range values {
		total += v
	}
	pcts := computePercentages(values, total)
	sum := 0
	for _, p := range pcts {
		var v int
		fmt.Sscanf(p, "%d%%", &v)
		sum += v
	}
	if sum != 100 {
		t.Errorf("11 equal: percentages should sum to 100, got %d (pcts: %v)", sum, pcts)
	}
}

func TestSectorRendererPie(t *testing.T) {
	// Directly test that Sector method produces valid SVG path
	p := NewPieChart([]string{"A", "B"}, []float64{3, 1})
	svg := p.SVG()
	// Should contain path elements with arc commands
	pathLines := 0
	for _, line := range strings.Split(svg, "\n") {
		if strings.Contains(line, "<path") {
			pathLines++
			if !strings.Contains(line, " A") {
				t.Errorf("path should have arc command: %s", line[:min(80, len(line))])
			}
		}
	}
	if pathLines != 2 {
		t.Errorf("expected 2 path elements, got %d", pathLines)
	}
}

func TestSectorRendererDonut(t *testing.T) {
	p := NewPieChart([]string{"A", "B"}, []float64{1, 1}).WithDonutHole(0.4)
	svg := p.SVG()
	pathLines := 0
	for _, line := range strings.Split(svg, "\n") {
		if strings.Contains(line, "<path") {
			pathLines++
			// Donut paths should have 2 arc commands (outer + inner)
			arcCount := strings.Count(line, " A")
			if arcCount < 2 {
				t.Errorf("donut path should have ≥2 arc commands, got %d", arcCount)
			}
		}
	}
	if pathLines != 2 {
		t.Errorf("expected 2 donut paths, got %d", pathLines)
	}
}
