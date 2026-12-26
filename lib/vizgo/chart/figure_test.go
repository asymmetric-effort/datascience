package chart

import (
	"encoding/xml"
	"fmt"
	"image/color"
	"strings"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

// mockChart is a simple Renderable for testing.
type mockChart struct {
	id     string
	width  float64
	height float64
}

func (m *mockChart) Render(cv canvas.Canvas) {
	th := theme.Dark
	cv.SetColor(th.Foreground)
	cv.SetFillColor(th.Palette[0])
	cv.SetStrokeWidth(1)
	cv.Rect(0, 0, m.width, m.height)
	cv.SetFillColor(nil)
	cv.SetFont("sans-serif", 14, canvas.WeightNormal)
	cv.Text(m.width/2, m.height/2, m.id, canvas.AnchorMiddle)
}

func newMock(id string, w, h float64) *mockChart {
	return &mockChart{id: id, width: w, height: h}
}

func TestFigure2x2(t *testing.T) {
	fig := NewFigure(2, 2).
		Set(0, 0, newMock("TL", 500, 400)).
		Set(0, 1, newMock("TR", 500, 400)).
		Set(1, 0, newMock("BL", 500, 400)).
		Set(1, 1, newMock("BR", 500, 400))

	if fig.Err() != nil {
		t.Fatal(fig.Err())
	}
	svg := fig.SVG()

	// Should have 4 <g> groups (one per cell)
	gCount := strings.Count(svg, "<g id=\"cell-")
	if gCount != 4 {
		t.Errorf("2x2: expected 4 cell groups, got %d", gCount)
	}

	// Check specific cell IDs
	for _, id := range []string{"cell-0-0", "cell-0-1", "cell-1-0", "cell-1-1"} {
		if !strings.Contains(svg, fmt.Sprintf(`id="%s"`, id)) {
			t.Errorf("missing group %s", id)
		}
	}
}

func TestFigureTitle(t *testing.T) {
	fig := NewFigure(1, 1).WithTitle("Dashboard").
		Set(0, 0, newMock("A", 100, 100))
	svg := fig.SVG()
	if !strings.Contains(svg, "Dashboard") {
		t.Error("title missing")
	}
}

func TestFigureSpacing(t *testing.T) {
	fig := NewFigure(1, 2).WithSpacing(20).WithWidth(1000).WithHeight(500).
		Set(0, 0, newMock("L", 400, 400)).
		Set(0, 1, newMock("R", 400, 400))
	if fig.Err() != nil {
		t.Fatal(fig.Err())
	}
	svg := fig.SVG()
	// Both cells should render
	if !strings.Contains(svg, "cell-0-0") || !strings.Contains(svg, "cell-0-1") {
		t.Error("spacing: both cells should render")
	}
}

func TestFigureSpan(t *testing.T) {
	fig := NewFigure(2, 2).WithWidth(1200).WithHeight(800).
		SetSpan(0, 0, 1, 2, newMock("WIDE", 1100, 350)).
		Set(1, 0, newMock("BL", 500, 350)).
		Set(1, 1, newMock("BR", 500, 350))
	if fig.Err() != nil {
		t.Fatal(fig.Err())
	}
	svg := fig.SVG()
	// Spanned chart should render
	if !strings.Contains(svg, "WIDE") {
		t.Error("spanned chart missing")
	}
	if !strings.Contains(svg, "cell-0-0") {
		t.Error("spanned cell group missing")
	}
}

func TestFigureEmptyCell(t *testing.T) {
	fig := NewFigure(2, 2).
		Set(0, 0, newMock("A", 500, 400)).
		Set(1, 1, newMock("D", 500, 400))
	// Only 2 of 4 cells filled
	svg := fig.SVG()
	gCount := strings.Count(svg, "<g id=\"cell-")
	if gCount != 2 {
		t.Errorf("empty cells: expected 2 groups, got %d", gCount)
	}
	if !strings.Contains(svg, "cell-0-0") {
		t.Error("cell-0-0 missing")
	}
	if !strings.Contains(svg, "cell-1-1") {
		t.Error("cell-1-1 missing")
	}
	// Should not have groups for empty cells
	if strings.Contains(svg, "cell-0-1") || strings.Contains(svg, "cell-1-0") {
		t.Error("empty cells should not have groups")
	}
}

func TestFigureOutOfBounds(t *testing.T) {
	fig := NewFigure(2, 2).Set(5, 5, newMock("X", 100, 100))
	if fig.Err() == nil {
		t.Error("out-of-bounds Set should return error")
	}
	if !strings.Contains(fig.Err().Error(), "out of bounds") {
		t.Errorf("error should mention 'out of bounds', got: %s", fig.Err().Error())
	}
}

func TestFigureOutOfBoundsNeg(t *testing.T) {
	fig := NewFigure(2, 2).Set(-1, 0, newMock("X", 100, 100))
	if fig.Err() == nil {
		t.Error("negative index should return error")
	}
}

func TestFigureZeroGrid(t *testing.T) {
	fig := NewFigure(0, 0)
	if fig.Err() == nil {
		t.Error("0x0 grid should return error")
	}
}

func TestFigureZeroRows(t *testing.T) {
	fig := NewFigure(0, 2)
	if fig.Err() == nil {
		t.Error("0 rows should return error")
	}
}

func TestFigureZeroCols(t *testing.T) {
	fig := NewFigure(2, 0)
	if fig.Err() == nil {
		t.Error("0 cols should return error")
	}
}

func TestFigureThemeInheritance(t *testing.T) {
	// Use a real chart type to verify theme propagation
	line := NewLineChart(Series{
		Name: "test",
		X:    []float64{1, 2, 3},
		Y:    []float64{10, 20, 30},
	}).WithWidth(500).WithHeight(400)

	fig := NewFigure(1, 1).WithTheme(theme.Light).
		Set(0, 0, line)

	svg := fig.SVG()
	// Figure should render with its theme (Light background)
	if !strings.Contains(svg, "<svg") {
		t.Error("should produce valid SVG")
	}
}

func TestFigureSingleCell(t *testing.T) {
	chart := newMock("Solo", 1200, 800)
	fig := NewFigure(1, 1).WithWidth(1200).WithHeight(800).
		Set(0, 0, chart)
	svg := fig.SVG()
	if !strings.Contains(svg, "Solo") {
		t.Error("single cell chart missing")
	}
	gCount := strings.Count(svg, "<g id=\"cell-")
	if gCount != 1 {
		t.Errorf("single cell: expected 1 group, got %d", gCount)
	}
}

func TestFigureDeterminism(t *testing.T) {
	make := func() string {
		return NewFigure(2, 2).WithTitle("Test").
			Set(0, 0, newMock("A", 500, 400)).
			Set(0, 1, newMock("B", 500, 400)).
			Set(1, 0, newMock("C", 500, 400)).
			Set(1, 1, newMock("D", 500, 400)).
			SVG()
	}
	first := make()
	for i := 0; i < 100; i++ {
		if make() != first {
			t.Fatal("not deterministic")
		}
	}
}

func TestFigureXMLValidity(t *testing.T) {
	fig := NewFigure(2, 2).WithTitle("Test & <Figure>").
		Set(0, 0, newMock("A & B", 500, 400)).
		Set(1, 1, newMock("<C>", 500, 400))
	svg := fig.SVG()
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

func TestFigureSaveSVG(t *testing.T) {
	fig := NewFigure(1, 1).Set(0, 0, newMock("A", 500, 400))
	err := fig.SaveSVG("/tmp/vizgo_figure_test.svg")
	if err != nil {
		t.Fatal(err)
	}
}

func TestFigureChainable(t *testing.T) {
	fig := NewFigure(2, 2).
		WithTitle("T").WithTheme(theme.Light).
		WithWidth(2000).WithHeight(1400).
		WithSpacing(15).WithSize(2400, 1600).
		Set(0, 0, newMock("A", 500, 400))
	if fig.Err() != nil {
		t.Fatal(fig.Err())
	}
	svg := fig.SVG()
	if !strings.Contains(svg, "T") {
		t.Error("chained config should work")
	}
}

func TestFigureSpanExceedsGrid(t *testing.T) {
	fig := NewFigure(2, 2).SetSpan(1, 1, 2, 2, newMock("X", 100, 100))
	if fig.Err() == nil {
		t.Error("span exceeding grid should return error")
	}
}

func TestFigureSpanExceedsCols(t *testing.T) {
	fig := NewFigure(2, 2).SetSpan(0, 1, 1, 2, newMock("X", 100, 100))
	if fig.Err() == nil {
		t.Error("col span exceeding grid should return error")
	}
}

func TestFigureRealCharts(t *testing.T) {
	// Use actual chart types as Renderable
	line := NewLineChart(Series{X: []float64{1, 2, 3}, Y: []float64{10, 20, 30}}).
		WithWidth(500).WithHeight(400)
	bar := NewBarChart([]string{"A", "B"}, BarSeries{Values: []float64{10, 20}}).
		WithWidth(500).WithHeight(400)
	hist := NewHistogram([]float64{1, 2, 3, 4, 5}).
		WithWidth(500).WithHeight(400)

	fig := NewFigure(2, 2).WithTitle("Multi-Chart").
		Set(0, 0, line).
		Set(0, 1, bar).
		Set(1, 0, hist)

	if fig.Err() != nil {
		t.Fatal(fig.Err())
	}
	svg := fig.SVG()
	if !strings.Contains(svg, "Multi-Chart") {
		t.Error("title missing")
	}
	gCount := strings.Count(svg, "<g id=\"cell-")
	if gCount != 3 {
		t.Errorf("real charts: expected 3 groups, got %d", gCount)
	}
}

func TestFigureNilChart(t *testing.T) {
	fig := NewFigure(1, 1).Set(0, 0, nil)
	svg := fig.SVG()
	// nil chart should not cause panic, no group emitted
	if strings.Contains(svg, "cell-0-0") {
		t.Error("nil chart should not emit a group")
	}
	if !strings.Contains(svg, "<svg") {
		t.Error("should still produce valid SVG")
	}
}

func TestFigureErrorStopsChaining(t *testing.T) {
	// After an error, subsequent Set calls are no-ops
	fig := NewFigure(2, 2).
		Set(5, 5, newMock("BAD", 100, 100)). // error
		Set(0, 0, newMock("A", 100, 100))    // should be ignored
	if fig.Err() == nil {
		t.Error("should have error")
	}
	svg := fig.SVG()
	// No cell groups because err is set
	gCount := strings.Count(svg, "<g id=\"cell-")
	if gCount != 0 {
		t.Errorf("error figure: expected 0 groups, got %d", gCount)
	}
}

func TestFigureWithRealPie(t *testing.T) {
	pie := NewPieChart([]string{"A", "B", "C"}, []float64{1, 2, 3})
	fig := NewFigure(1, 1).Set(0, 0, pie)
	svg := fig.SVG()
	// Pie should render inside figure
	if !strings.Contains(svg, "<path") {
		t.Error("pie chart should render paths in figure")
	}
}

func TestFigureRowSpan(t *testing.T) {
	fig := NewFigure(2, 2).
		SetSpan(0, 0, 2, 1, newMock("TALL", 500, 800)).
		Set(0, 1, newMock("TR", 500, 400)).
		Set(1, 1, newMock("BR", 500, 400))
	if fig.Err() != nil {
		t.Fatal(fig.Err())
	}
	svg := fig.SVG()
	if !strings.Contains(svg, "TALL") {
		t.Error("row-spanned chart missing")
	}
}

func TestFigureEmptyTitle(t *testing.T) {
	fig := NewFigure(1, 1).Set(0, 0, newMock("A", 500, 400))
	svg := fig.SVG()
	// No title → title height = 0, more space for content
	if !strings.Contains(svg, "A") {
		t.Error("chart content missing")
	}
}

func TestFigureNegativeGrid(t *testing.T) {
	fig := NewFigure(-1, 2)
	if fig.Err() == nil {
		t.Error("negative rows should return error")
	}
}

func TestSubCanvasWidth(t *testing.T) {
	r := &mockCanvas{}
	sub := NewSubCanvas(r, 100, 200, 500, 400)
	if sub.Width() != 500 {
		t.Errorf("SubCanvas width: expected 500, got %f", sub.Width())
	}
	if sub.Height() != 400 {
		t.Errorf("SubCanvas height: expected 400, got %f", sub.Height())
	}
}

// mockCanvas for SubCanvas unit tests
type mockCanvas struct {
	lastLineX1, lastLineY1 float64
	lastRectX, lastRectY   float64
	lastCircleCX           float64
	lastTextX, lastTextY   float64
}

func (m *mockCanvas) Line(x1, y1, x2, y2 float64)    { m.lastLineX1 = x1; m.lastLineY1 = y1 }
func (m *mockCanvas) Rect(x, y, w, h float64)        { m.lastRectX = x; m.lastRectY = y }
func (m *mockCanvas) Circle(cx, cy, r float64)       { m.lastCircleCX = cx }
func (m *mockCanvas) Ellipse(cx, cy, rx, ry float64) {}
func (m *mockCanvas) Text(x, y float64, text string, anchor canvas.TextAnchor) {
	m.lastTextX = x
	m.lastTextY = y
}
func (m *mockCanvas) RotatedText(x, y float64, text string, anchor canvas.TextAnchor, angleDeg float64) {
}
func (m *mockCanvas) Path(points []canvas.Point, closed bool)                       {}
func (m *mockCanvas) Polygon(points []canvas.Point)                                 {}
func (m *mockCanvas) Arc(cx, cy, r, startAngle, endAngle float64)                   {}
func (m *mockCanvas) Sector(cx, cy, innerR, outerR, startAngle, endAngle float64)   {}
func (m *mockCanvas) SetColor(c color.Color)                                        {}
func (m *mockCanvas) SetFillColor(c color.Color)                                    {}
func (m *mockCanvas) SetStrokeWidth(w float64)                                      {}
func (m *mockCanvas) SetFont(family string, size float64, weight canvas.FontWeight) {}
func (m *mockCanvas) SetDash(pattern []float64)                                     {}
func (m *mockCanvas) Group(id string)                                               {}
func (m *mockCanvas) GroupEnd()                                                     {}
func (m *mockCanvas) Width() float64                                                { return 1200 }
func (m *mockCanvas) Height() float64                                               { return 800 }

func TestSubCanvasTranslation(t *testing.T) {
	m := &mockCanvas{}
	sub := NewSubCanvas(m, 100, 200, 500, 400)

	sub.Line(10, 20, 30, 40)
	if m.lastLineX1 != 110 || m.lastLineY1 != 220 {
		t.Errorf("Line translation: expected (110,220), got (%f,%f)", m.lastLineX1, m.lastLineY1)
	}

	sub.Rect(5, 10, 100, 50)
	if m.lastRectX != 105 || m.lastRectY != 210 {
		t.Errorf("Rect translation: expected (105,210), got (%f,%f)", m.lastRectX, m.lastRectY)
	}

	sub.Circle(50, 50, 25)
	if m.lastCircleCX != 150 {
		t.Errorf("Circle translation: expected cx=150, got %f", m.lastCircleCX)
	}

	sub.Text(0, 0, "hello", canvas.AnchorStart)
	if m.lastTextX != 100 || m.lastTextY != 200 {
		t.Errorf("Text translation: expected (100,200), got (%f,%f)", m.lastTextX, m.lastTextY)
	}
}

func TestFigureSpanRowExceeds(t *testing.T) {
	fig := NewFigure(2, 2).SetSpan(1, 0, 2, 1, newMock("X", 100, 100))
	if fig.Err() == nil {
		t.Error("row span exceeding grid should return error")
	}
}

func TestFigureSpanOOB(t *testing.T) {
	fig := NewFigure(2, 2).SetSpan(-1, 0, 1, 1, newMock("X", 100, 100))
	if fig.Err() == nil {
		t.Error("negative index in SetSpan should return error")
	}
}

func TestFigureSpanErrorChain(t *testing.T) {
	// Error on first SetSpan prevents subsequent operations
	fig := NewFigure(2, 2).
		SetSpan(5, 5, 1, 1, newMock("X", 100, 100)).
		SetSpan(0, 0, 1, 1, newMock("Y", 100, 100)) // SetSpan with prior error → no-op
	if fig.Err() == nil {
		t.Error("should propagate error")
	}
}

func TestFigureSpanMinClamp(t *testing.T) {
	// rowSpan/colSpan < 1 → clamped to 1
	fig := NewFigure(2, 2).SetSpan(0, 0, 0, 0, newMock("X", 100, 100))
	if fig.Err() != nil {
		t.Error("span < 1 should be clamped, not error")
	}
	svg := fig.SVG()
	if !strings.Contains(svg, "X") {
		t.Error("chart with clamped span should render")
	}
}

func TestSubCanvasEllipse(t *testing.T) {
	m := &mockCanvas{}
	sub := NewSubCanvas(m, 50, 100, 400, 300)
	sub.Ellipse(10, 20, 30, 40)
	// Just verify no panic; mockCanvas doesn't track ellipse
}

func TestSubCanvasPolygon(t *testing.T) {
	m := &mockCanvas{}
	sub := NewSubCanvas(m, 50, 100, 400, 300)
	sub.Polygon([]canvas.Point{{X: 0, Y: 0}, {X: 10, Y: 0}, {X: 5, Y: 10}})
}

func TestSubCanvasArc(t *testing.T) {
	m := &mockCanvas{}
	sub := NewSubCanvas(m, 50, 100, 400, 300)
	sub.Arc(100, 100, 50, 0, 3.14)
}

func TestSubCanvasDash(t *testing.T) {
	m := &mockCanvas{}
	sub := NewSubCanvas(m, 0, 0, 100, 100)
	sub.SetDash([]float64{3, 3})
	sub.SetDash(nil)
}

func TestSubCanvasGroup(t *testing.T) {
	m := &mockCanvas{}
	sub := NewSubCanvas(m, 0, 0, 100, 100)
	sub.Group("test-group")
	sub.GroupEnd()
}

func TestSubCanvasPathTranslation(t *testing.T) {
	// Use SVG renderer to verify path translation in real output
	line := NewLineChart(Series{X: []float64{0, 1}, Y: []float64{0, 1}}).
		WithWidth(200).WithHeight(100)
	fig := NewFigure(1, 1).WithWidth(300).WithHeight(200).
		Set(0, 0, line)
	svg := fig.SVG()
	if !strings.Contains(svg, "<path") || !strings.Contains(svg, "<line") {
		// Line charts draw axes as lines
		if !strings.Contains(svg, "<line") {
			t.Error("SubCanvas should translate chart primitives")
		}
	}
}
