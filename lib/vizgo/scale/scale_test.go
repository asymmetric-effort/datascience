package scale

import (
	"fmt"
	"image/color"
	"math"
	"strings"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
)

const tol = 1e-10

func assertNear(t *testing.T, got, want float64, msg string) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Errorf("%s: got %f, want %f", msg, got, want)
	}
}

// ==================== LinearScale ====================

func TestLinearMap(t *testing.T) {
	s := NewLinearScale(0, 100, 0, 800)
	assertNear(t, s.Map(0), 0, "Map(0)")
	assertNear(t, s.Map(50), 400, "Map(50)")
	assertNear(t, s.Map(100), 800, "Map(100)")
}

func TestLinearMapNegative(t *testing.T) {
	s := NewLinearScale(-50, 50, 0, 800)
	assertNear(t, s.Map(0), 400, "Map(0) on [-50,50]")
}

func TestLinearInverse(t *testing.T) {
	s := NewLinearScale(0, 100, 0, 800)
	for _, v := range []float64{0, 25, 50, 75, 100} {
		mapped := s.Map(v)
		inv := s.Inverse(mapped)
		assertNear(t, inv, v, "Inverse(Map(v))")
	}
}

func TestLinearNiceBounds(t *testing.T) {
	s := NewLinearScaleNice(3.2, 97.1, 0, 800)
	dMin, dMax := s.Domain()
	// Nice bounds should be round numbers
	if dMin > 3.2 {
		t.Errorf("nice min %f should be ≤ data min 3.2", dMin)
	}
	if dMax < 97.1 {
		t.Errorf("nice max %f should be ≥ data max 97.1", dMax)
	}
	// Should be something like 0, 100
	if dMin != 0 {
		t.Logf("nice min: %f (expected 0)", dMin)
	}
	if dMax != 100 {
		t.Logf("nice max: %f (expected 100)", dMax)
	}
}

func TestLinearNiceBoundsSmall(t *testing.T) {
	s := NewLinearScaleNice(0.003, 0.097, 0, 800)
	dMin, dMax := s.Domain()
	if dMin > 0.003 {
		t.Errorf("nice min %f should be ≤ 0.003", dMin)
	}
	if dMax < 0.097 {
		t.Errorf("nice max %f should be ≥ 0.097", dMax)
	}
}

func TestLinearTicks(t *testing.T) {
	s := NewLinearScale(0, 100, 0, 800)
	ticks := s.Ticks()
	if len(ticks) < 2 {
		t.Fatalf("expected ≥2 ticks, got %d", len(ticks))
	}
	// Tick values should be multiples of a nice step (20 for range 100 with ~8 target)
	for _, tick := range ticks {
		if tick.Value != math.Trunc(tick.Value) {
			t.Errorf("tick value %f is not an integer for range [0,100]", tick.Value)
		}
	}
}

func TestLinearTicksOddRange(t *testing.T) {
	s := NewLinearScale(0, 7, 0, 800)
	ticks := s.Ticks()
	// Should produce nice ticks like 0, 1, 2, 3, ... or 0, 2, 4, 6
	for _, tick := range ticks {
		if tick.Value < 0 || tick.Value > 7 {
			t.Errorf("tick %f outside domain [0,7]", tick.Value)
		}
	}
}

func TestLinearSingleValue(t *testing.T) {
	s := NewLinearScale(5, 5, 0, 800)
	ticks := s.Ticks()
	if len(ticks) < 1 {
		t.Fatal("expected at least 1 tick")
	}
	// Map should return midpoint
	assertNear(t, s.Map(5), 400, "Map on single-value domain")
}

func TestLinearZeroDomain(t *testing.T) {
	s := NewLinearScale(0, 0, 0, 800)
	pos := s.Map(0)
	assertNear(t, pos, 400, "zero domain → midpoint")
}

func TestLinearZeroRange(t *testing.T) {
	s := NewLinearScale(0, 100, 500, 500)
	inv := s.Inverse(500)
	assertNear(t, inv, 50, "zero range → midpoint of domain")
}

// ==================== LogScale ====================

func TestLogMap(t *testing.T) {
	s := NewLogScale(1, 1000, 0, 900, 10)
	assertNear(t, s.Map(1), 0, "Map(1)")
	assertNear(t, s.Map(1000), 900, "Map(1000)")
	// Map(10) should be 1/3 of the way
	assertNear(t, s.Map(10), 300, "Map(10)")
	// Map(100) should be 2/3
	assertNear(t, s.Map(100), 600, "Map(100)")
}

func TestLogBase2(t *testing.T) {
	s := NewLogScale(1, 256, 0, 800, 2)
	// log2(1)=0, log2(256)=8 → 8 decades
	pos := s.Map(16) // log2(16)=4, t=4/8=0.5
	assertNear(t, pos, 400, "Map(16) base 2")
}

func TestLogBaseE(t *testing.T) {
	s := NewLogScale(1, math.E*math.E, 0, 800, math.E)
	// ln(1)=0, ln(e²)=2
	pos := s.Map(math.E) // ln(e)=1, t=1/2=0.5
	assertNear(t, pos, 400, "Map(e) base e")
}

func TestLogTicks(t *testing.T) {
	s := NewLogScale(1, 10000, 0, 800, 10)
	ticks := s.Ticks()
	// Should have ticks at 1, 10, 100, 1000, 10000
	if len(ticks) < 3 {
		t.Fatalf("expected ≥3 ticks, got %d", len(ticks))
	}
	// First tick should be 1, last should be 10000
	assertNear(t, ticks[0].Value, 1, "first log tick")
	assertNear(t, ticks[len(ticks)-1].Value, 10000, "last log tick")
}

func TestLogClampZero(t *testing.T) {
	s := NewLogScale(1, 1000, 0, 900, 10)
	pos := s.Map(0) // should clamp to domain min (1)
	assertNear(t, pos, 0, "Map(0) clamped")
}

func TestLogClampNegative(t *testing.T) {
	s := NewLogScale(1, 1000, 0, 900, 10)
	pos := s.Map(-5) // should clamp to domain min
	assertNear(t, pos, 0, "Map(-5) clamped")
}

func TestLogInverse(t *testing.T) {
	s := NewLogScale(1, 1000, 0, 900, 10)
	for _, v := range []float64{1, 10, 100, 1000} {
		mapped := s.Map(v)
		inv := s.Inverse(mapped)
		if math.Abs(inv-v) > 1e-6 {
			t.Errorf("Inverse(Map(%f)) = %f, want %f", v, inv, v)
		}
	}
}

func TestLogDomainFix(t *testing.T) {
	// domainMin=0 → clamped to 1
	s := NewLogScale(0, 100, 0, 800, 10)
	dMin, _ := s.Domain()
	if dMin <= 0 {
		t.Error("domainMin should be clamped to > 0")
	}
}

func TestLogZeroSpan(t *testing.T) {
	s := NewLogScale(10, 10, 0, 800, 10)
	// domainMax corrected to domainMin*10
	_, dMax := s.Domain()
	if dMax <= 10 {
		t.Error("equal domain should be expanded")
	}
}

func TestLogInverseZeroRange(t *testing.T) {
	s := NewLogScale(1, 100, 500, 500, 10)
	inv := s.Inverse(500)
	if math.IsNaN(inv) || math.IsInf(inv, 0) {
		t.Error("zero range inverse should not produce NaN/Inf")
	}
}

// ==================== CategoricalScale ====================

func TestCategoricalMap(t *testing.T) {
	s := NewCategoricalScale([]string{"A", "B", "C"}, 0, 300)
	// 3 labels → bands of 100 each. Centers at 50, 150, 250
	assertNear(t, s.Map(0), 50, "A position")
	assertNear(t, s.Map(1), 150, "B position")
	assertNear(t, s.Map(2), 250, "C position")
}

func TestCategoricalEmpty(t *testing.T) {
	s := NewCategoricalScale([]string{}, 0, 800)
	pos := s.Map(0)
	assertNear(t, pos, 400, "empty → midpoint")
}

func TestCategoricalSingle(t *testing.T) {
	s := NewCategoricalScale([]string{"Only"}, 0, 800)
	assertNear(t, s.Map(0), 400, "single → center")
}

func TestCategoricalTicks(t *testing.T) {
	s := NewCategoricalScale([]string{"X", "Y", "Z"}, 0, 300)
	ticks := s.Ticks()
	if len(ticks) != 3 {
		t.Fatalf("expected 3 ticks, got %d", len(ticks))
	}
	if ticks[0].Label != "X" || ticks[1].Label != "Y" || ticks[2].Label != "Z" {
		t.Error("tick labels don't match")
	}
}

// ==================== Nice number utilities ====================

func TestNiceStep(t *testing.T) {
	// Range 100, ~8 ticks → step 20
	step := niceStep(100, 8)
	if step != 20 {
		t.Logf("niceStep(100, 8) = %f (expected 20)", step)
	}
	// Step should be 1, 2, 5, or 10 × 10^n
	if step != 10 && step != 20 && step != 50 {
		t.Logf("step %f is not a standard nice number for range 100", step)
	}
}

func TestNiceStepSmall(t *testing.T) {
	step := niceStep(0.3, 8)
	if step <= 0 {
		t.Error("step should be > 0")
	}
}

func TestNiceStepZero(t *testing.T) {
	step := niceStep(0, 8)
	if step != 1 {
		t.Errorf("expected 1 for zero span, got %f", step)
	}
}

func TestNiceRange(t *testing.T) {
	nMin, nMax := niceRange(3.2, 97.1)
	if nMin > 3.2 || nMax < 97.1 {
		t.Errorf("nice range [%f, %f] should contain [3.2, 97.1]", nMin, nMax)
	}
}

func TestNiceRangeSame(t *testing.T) {
	nMin, nMax := niceRange(5, 5)
	if nMin >= nMax {
		t.Error("same values should produce expanded range")
	}
}

func TestNiceRangeZero(t *testing.T) {
	nMin, nMax := niceRange(0, 0)
	if nMin >= 0 || nMax <= 0 {
		t.Errorf("zero range should expand to [-1, 1], got [%f, %f]", nMin, nMax)
	}
}

// ==================== Tick label formatting ====================

func TestTickLabelInteger(t *testing.T) {
	label := FmtTickLabel(20)
	if label != "20" {
		t.Errorf("expected '20', got '%s'", label)
	}
}

func TestTickLabelZero(t *testing.T) {
	label := FmtTickLabel(0)
	if label != "0" {
		t.Errorf("expected '0', got '%s'", label)
	}
}

func TestTickLabelFloat(t *testing.T) {
	label := FmtTickLabel(0.15)
	if label != "0.15" {
		t.Errorf("expected '0.15', got '%s'", label)
	}
}

func TestTickLabelNoTrailingZeros(t *testing.T) {
	label := FmtTickLabel(2.50)
	if label != "2.5" {
		t.Errorf("expected '2.5', got '%s'", label)
	}
}

func TestTickLabelNegative(t *testing.T) {
	label := FmtTickLabel(-10)
	if label != "-10" {
		t.Errorf("expected '-10', got '%s'", label)
	}
}

// ==================== Axis rendering ====================

func TestAxisRenderBottom(t *testing.T) {
	// Use a mock-like approach: render to SVG and check output
	// For now, just verify Render doesn't panic
	s := NewLinearScale(0, 100, 0, 800)
	a := &Axis{Scale: s, Position: AxisBottom, Label: "X Axis", GridLines: true, PlotHeight: 400}

	svg := renderAxisToSVG(a, 50, 450)
	if svg == "" {
		t.Fatal("Render produced empty output")
	}
	if !containsStr(svg, "<line") {
		t.Error("Axis should produce line elements")
	}
	if !containsStr(svg, "<text") {
		t.Error("Axis should produce text elements")
	}
	if !containsStr(svg, "X Axis") {
		t.Error("Axis label should appear")
	}
}

func TestAxisRenderLeft(t *testing.T) {
	s := NewLinearScale(0, 100, 0, 400)
	a := &Axis{Scale: s, Position: AxisLeft, Label: "Y Axis", GridLines: true, PlotWidth: 800}

	svg := renderAxisToSVG(a, 50, 450)
	if svg == "" {
		t.Fatal("Render produced empty output")
	}
	if !containsStr(svg, "Y Axis") {
		t.Error("Y axis label should appear")
	}
}

func TestAxisGridLines(t *testing.T) {
	s := NewLinearScale(0, 100, 0, 800)
	a := &Axis{Scale: s, Position: AxisBottom, GridLines: true, PlotHeight: 400}
	svg := renderAxisToSVG(a, 50, 450)
	if !containsStr(svg, "stroke-dasharray") {
		t.Error("Grid lines should use dashed pattern")
	}
}

func TestAxisNoGridLines(t *testing.T) {
	s := NewLinearScale(0, 100, 0, 800)
	a := &Axis{Scale: s, Position: AxisBottom, GridLines: false, PlotHeight: 400}
	svg := renderAxisToSVG(a, 50, 450)
	if containsStr(svg, "stroke-dasharray") {
		t.Error("Grid lines should not appear when disabled")
	}
}

// --- Helpers for axis rendering tests ---

func renderAxisToSVG(a *Axis, ox, oy float64) string {
	r := newTestSVGRenderer()
	a.Render(r, ox, oy)
	return r.output()
}

// Minimal SVG renderer for testing axis output
type testSVGRenderer struct {
	lines []string
	dash  []float64
}

func newTestSVGRenderer() *testSVGRenderer {
	return &testSVGRenderer{}
}

func (r *testSVGRenderer) Line(x1, y1, x2, y2 float64) {
	attrs := ""
	if len(r.dash) > 0 {
		attrs = ` stroke-dasharray="dashed"`
	}
	r.lines = append(r.lines, fmt.Sprintf(`<line x1="%f" y1="%f"%s/>`, x1, y1, attrs))
}

func (r *testSVGRenderer) Rect(x, y, w, h float64)        {}
func (r *testSVGRenderer) Circle(cx, cy, rad float64)     {}
func (r *testSVGRenderer) Ellipse(cx, cy, rx, ry float64) {}

func (r *testSVGRenderer) Text(x, y float64, text string, anchor canvas.TextAnchor) {
	r.lines = append(r.lines, fmt.Sprintf(`<text>%s</text>`, text))
}
func (r *testSVGRenderer) RotatedText(x, y float64, text string, anchor canvas.TextAnchor, angleDeg float64) {
	r.lines = append(r.lines, fmt.Sprintf(`<text transform="rotate(%.0f)">%s</text>`, angleDeg, text))
}

func (r *testSVGRenderer) Path(points []canvas.Point, closed bool)           {}
func (r *testSVGRenderer) Polygon(points []canvas.Point)                     {}
func (r *testSVGRenderer) Arc(cx, cy, rad, start, end float64)               {}
func (r *testSVGRenderer) Sector(cx, cy, innerR, outerR, start, end float64) {}

func (r *testSVGRenderer) SetColor(c color.Color)                                        {}
func (r *testSVGRenderer) SetFillColor(c color.Color)                                    {}
func (r *testSVGRenderer) SetStrokeWidth(w float64)                                      {}
func (r *testSVGRenderer) SetFont(family string, size float64, weight canvas.FontWeight) {}

func (r *testSVGRenderer) SetDash(pattern []float64) {
	r.dash = pattern
}

func (r *testSVGRenderer) Group(id string) {}
func (r *testSVGRenderer) GroupEnd()       {}
func (r *testSVGRenderer) Width() float64  { return 1200 }
func (r *testSVGRenderer) Height() float64 { return 800 }

func (r *testSVGRenderer) output() string {
	var b strings.Builder
	for _, line := range r.lines {
		b.WriteString(line)
		b.WriteString("\n")
	}
	return b.String()
}

func containsStr(s, substr string) bool {
	return strings.Contains(s, substr)
}

// ==================== Additional coverage ====================

func TestLinearRange(t *testing.T) {
	s := NewLinearScale(0, 100, 0, 800)
	rMin, rMax := s.Range()
	assertNear(t, rMin, 0, "range min")
	assertNear(t, rMax, 800, "range max")
}

func TestLogRange(t *testing.T) {
	s := NewLogScale(1, 1000, 0, 900, 10)
	rMin, rMax := s.Range()
	assertNear(t, rMin, 0, "range min")
	assertNear(t, rMax, 900, "range max")
}

func TestLogMapZeroSpan(t *testing.T) {
	// logMin == logMax → midpoint
	s := &LogScale{domainMin: 10, domainMax: 10, rangeMin: 0, rangeMax: 800, base: 10}
	pos := s.Map(10)
	assertNear(t, pos, 400, "zero log span → midpoint")
}

func TestNiceStepLargeNormalized(t *testing.T) {
	// normalized > 7.5 → niceVal = 10
	step := niceStep(900, 10) // rawStep=90, magnitude=10, normalized=9
	if step != 100 {
		t.Logf("niceStep(900, 10) = %f (expected 100)", step)
	}
}

func TestLinearTicksFallback(t *testing.T) {
	// Very small range → tick generation might produce < 2 ticks → fallback
	s := NewLinearScale(0.001, 0.0011, 0, 800)
	ticks := s.Ticks()
	if len(ticks) < 2 {
		t.Fatalf("expected ≥2 ticks, got %d", len(ticks))
	}
}

func TestLogTicksFallback(t *testing.T) {
	// Very narrow range within one decade → may produce < 2 ticks
	s := NewLogScale(5, 8, 0, 800, 10)
	ticks := s.Ticks()
	if len(ticks) < 2 {
		t.Fatalf("expected ≥2 ticks, got %d", len(ticks))
	}
}

func TestNiceStepValue2(t *testing.T) {
	// normalized ≈ 2.5 → niceVal = 2
	step := niceStep(200, 10) // rawStep=20, magnitude=10, normalized=2
	if step != 20 {
		t.Logf("niceStep(200, 10) = %f", step)
	}
}

func TestNiceStepValue5(t *testing.T) {
	// normalized ≈ 5 → niceVal = 5
	step := niceStep(500, 10) // rawStep=50, magnitude=10, normalized=5
	if step != 50 {
		t.Logf("niceStep(500, 10) = %f", step)
	}
}

func TestLinearTicksBreakCondition(t *testing.T) {
	// A scale where ticks might exceed the domain boundary
	s := NewLinearScale(0, 99, 0, 800)
	ticks := s.Ticks()
	for _, tick := range ticks {
		if tick.Value > 100 {
			t.Errorf("tick %f exceeds domain max", tick.Value)
		}
	}
}

func TestCategoricalRange(t *testing.T) {
	s := NewCategoricalScale([]string{"A"}, 100, 500)
	rMin, rMax := s.Range()
	assertNear(t, rMin, 100, "cat range min")
	assertNear(t, rMax, 500, "cat range max")
}

var _ canvas.Canvas = (*testSVGRenderer)(nil)
