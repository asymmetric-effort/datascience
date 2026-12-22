package chart

import (
	"encoding/xml"
	"image/color"
	"strings"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

func TestAnnotationText(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddAnnotation("Peak", 50, 100)
	svg := ac.SVG()
	if !strings.Contains(svg, "Peak") {
		t.Error("annotation text missing")
	}
	// Should be a <text> element
	if !strings.Contains(svg, "<text") {
		t.Error("annotation should produce <text> element")
	}
}

func TestAnnotationOffset(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddAnnotation("Shifted", 50, 50, WithOffset(5, -10))
	svg := ac.SVG()
	if !strings.Contains(svg, "Shifted") {
		t.Error("offset annotation text missing")
	}
}

func TestAnnotationBackground(t *testing.T) {
	base := newMock("chart", 1200, 800)
	white := color.RGBA{R: 255, G: 255, B: 255, A: 255}
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddAnnotation("Label", 50, 50, WithBackground(white))
	svg := ac.SVG()
	// Should have a rect behind the text (background box)
	if !strings.Contains(svg, "Label") {
		t.Error("annotation with background missing text")
	}
	// Background rect should appear before text
	rectIdx := strings.Index(svg, `fill="rgb(255,255,255)"`)
	textIdx := strings.Index(svg, "Label")
	if rectIdx < 0 || textIdx < 0 || rectIdx > textIdx {
		t.Error("background rect should appear before text")
	}
}

func TestAnnotationEscape(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddAnnotation("x < 5 & y > 3", 50, 50)
	svg := ac.SVG()
	// XML special chars should be escaped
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

func TestHLine(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddHLine(50)
	svg := ac.SVG()
	// Should have a horizontal line element
	lineCount := strings.Count(svg, "<line")
	if lineCount < 1 {
		t.Error("HLine should produce a <line> element")
	}
}

func TestVLine(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddVLine(25)
	svg := ac.SVG()
	lineCount := strings.Count(svg, "<line")
	if lineCount < 1 {
		t.Error("VLine should produce a <line> element")
	}
}

func TestHLineDashed(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddHLine(50, WithLineDash([]float64{5, 3}))
	svg := ac.SVG()
	if !strings.Contains(svg, "stroke-dasharray") {
		t.Error("dashed HLine should have stroke-dasharray")
	}
}

func TestHLineLabel(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddHLine(50, WithLineLabel("threshold"))
	svg := ac.SVG()
	if !strings.Contains(svg, "threshold") {
		t.Error("HLine label missing")
	}
}

func TestVLineLabel(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddVLine(25, WithVLineLabel("cutoff"))
	svg := ac.SVG()
	if !strings.Contains(svg, "cutoff") {
		t.Error("VLine label missing")
	}
}

func TestArrow(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddArrow(10, 20, 50, 80)
	svg := ac.SVG()
	// Arrow should produce a line + polygon (arrowhead)
	if !strings.Contains(svg, "<line") {
		t.Error("arrow should produce a <line>")
	}
	if !strings.Contains(svg, "<polygon") {
		t.Error("arrow should produce a <polygon> arrowhead")
	}
}

func TestBand(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddBand(40, 60)
	svg := ac.SVG()
	// Band should produce a rect
	rectCount := strings.Count(svg, "<rect")
	if rectCount < 2 { // base chart bg + band
		t.Errorf("band: expected ≥2 rects, got %d", rectCount)
	}
}

func TestBandLabel(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddBand(40, 60, WithBandLabel("confidence"))
	svg := ac.SVG()
	if !strings.Contains(svg, "confidence") {
		t.Error("band label missing")
	}
}

func TestLegendTopRight(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		WithLegend(LegendConfig{
			Position: LegendTopRight,
			Entries: []LegendEntry{
				{Label: "Series A", Color: color.RGBA{R: 255, A: 255}},
				{Label: "Series B", Color: color.RGBA{B: 255, A: 255}},
			},
		})
	svg := ac.SVG()
	if !strings.Contains(svg, "Series A") || !strings.Contains(svg, "Series B") {
		t.Error("legend entries missing")
	}
	if !strings.Contains(svg, `id="legend"`) {
		t.Error("legend group missing")
	}
}

func TestLegendTopLeft(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		WithLegend(LegendConfig{
			Position: LegendTopLeft,
			Entries:  []LegendEntry{{Label: "A", Color: color.RGBA{R: 255, A: 255}}},
		})
	svg := ac.SVG()
	if !strings.Contains(svg, "A") {
		t.Error("legend entry missing")
	}
}

func TestLegendBottomRight(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		WithLegend(LegendConfig{
			Position: LegendBottomRight,
			Entries:  []LegendEntry{{Label: "A", Color: color.RGBA{R: 255, A: 255}}},
		})
	svg := ac.SVG()
	if !strings.Contains(svg, `id="legend"`) {
		t.Error("legend group missing")
	}
}

func TestLegendBottomLeft(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		WithLegend(LegendConfig{
			Position: LegendBottomLeft,
			Entries:  []LegendEntry{{Label: "A", Color: color.RGBA{R: 255, A: 255}}},
		})
	svg := ac.SVG()
	if !strings.Contains(svg, `id="legend"`) {
		t.Error("legend group missing")
	}
}

func TestLegendOutsideRight(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		WithLegend(LegendConfig{
			Position: LegendOutsideRight,
			Entries:  []LegendEntry{{Label: "A", Color: color.RGBA{R: 255, A: 255}}},
		})
	svg := ac.SVG()
	if !strings.Contains(svg, `id="legend"`) {
		t.Error("outside-right legend missing")
	}
}

func TestLegendOutsideBottom(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		WithLegend(LegendConfig{
			Position: LegendOutsideBottom,
			Entries:  []LegendEntry{{Label: "A", Color: color.RGBA{R: 255, A: 255}}},
		})
	svg := ac.SVG()
	if !strings.Contains(svg, `id="legend"`) {
		t.Error("outside-bottom legend missing")
	}
}

func TestLegendAt(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		WithLegend(LegendConfig{
			Entries: []LegendEntry{{Label: "A", Color: color.RGBA{R: 255, A: 255}}},
		}).
		LegendAt(100, 50)
	svg := ac.SVG()
	if !strings.Contains(svg, `id="legend"`) {
		t.Error("positioned legend missing")
	}
}

func TestLegendAuto(t *testing.T) {
	base := newMock("chart", 1200, 800)
	// Annotations clustered in top-right → legend should go elsewhere
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddAnnotation("A", 80, 90).
		AddAnnotation("B", 90, 95).
		AddAnnotation("C", 85, 85).
		WithLegend(LegendConfig{
			Position: LegendAuto,
			Entries:  []LegendEntry{{Label: "Series", Color: color.RGBA{R: 255, A: 255}}},
		})
	svg := ac.SVG()
	if !strings.Contains(svg, `id="legend"`) {
		t.Error("auto legend missing")
	}
	if !strings.Contains(svg, "Series") {
		t.Error("auto legend entry missing")
	}
}

func TestLegendContents(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		WithLegend(LegendConfig{
			Position: LegendTopRight,
			Entries: []LegendEntry{
				{Label: "Alpha", Color: color.RGBA{R: 255, A: 255}},
				{Label: "Beta", Color: color.RGBA{G: 255, A: 255}},
				{Label: "Gamma", Color: color.RGBA{B: 255, A: 255}},
			},
		})
	svg := ac.SVG()
	for _, label := range []string{"Alpha", "Beta", "Gamma"} {
		if !strings.Contains(svg, label) {
			t.Errorf("legend entry %s missing", label)
		}
	}
	// 3 colored rects + bg rect + base chart rect
	rectCount := strings.Count(svg, "<rect")
	if rectCount < 5 {
		t.Errorf("legend should have colored rects, got %d total rects", rectCount)
	}
}

func TestMultipleAnnotations(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddAnnotation("A", 10, 20).
		AddAnnotation("B", 50, 60).
		AddAnnotation("C", 80, 90).
		AddHLine(50).
		AddHLine(75)
	svg := ac.SVG()
	for _, text := range []string{"A", "B", "C"} {
		if !strings.Contains(svg, text) {
			t.Errorf("annotation %s missing", text)
		}
	}
	lineCount := strings.Count(svg, "<line")
	if lineCount < 2 {
		t.Errorf("expected ≥2 HLines, got %d lines", lineCount)
	}
}

func TestAnnotationDataCoords(t *testing.T) {
	// Annotation at data (50,50) on domain [0,100] should map near center
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddAnnotation("Center", 50, 50)
	svg := ac.SVG()
	if !strings.Contains(svg, "Center") {
		t.Error("center annotation missing")
	}
}

func TestAnnotationOptions(t *testing.T) {
	base := newMock("chart", 1200, 800)
	red := color.RGBA{R: 255, A: 255}
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddAnnotation("Styled", 50, 50,
			WithAnnotationColor(red),
			WithAnnotationFontSize(18),
			WithAnnotationAnchor(canvas.AnchorMiddle),
		)
	svg := ac.SVG()
	if !strings.Contains(svg, "Styled") {
		t.Error("styled annotation missing")
	}
}

func TestHLineOptions(t *testing.T) {
	base := newMock("chart", 1200, 800)
	green := color.RGBA{G: 255, A: 255}
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddHLine(50, WithLineColor(green), WithLineWidth(2))
	svg := ac.SVG()
	if !strings.Contains(svg, "<line") {
		t.Error("styled HLine missing")
	}
}

func TestVLineOptions(t *testing.T) {
	base := newMock("chart", 1200, 800)
	blue := color.RGBA{B: 255, A: 255}
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddVLine(25, WithVLineColor(blue), WithVLineWidth(2), WithVLineDash([]float64{3, 3}))
	svg := ac.SVG()
	if !strings.Contains(svg, "<line") {
		t.Error("styled VLine missing")
	}
	if !strings.Contains(svg, "stroke-dasharray") {
		t.Error("VLine dash missing")
	}
}

func TestArrowOptions(t *testing.T) {
	base := newMock("chart", 1200, 800)
	red := color.RGBA{R: 255, A: 255}
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddArrow(10, 20, 80, 90, WithArrowColor(red), WithArrowWidth(3), WithArrowHeadSize(12))
	svg := ac.SVG()
	if !strings.Contains(svg, "<polygon") {
		t.Error("styled arrow missing arrowhead")
	}
}

func TestBandOptions(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddBand(20, 80, WithBandColor(color.RGBA{R: 200, A: 80}))
	svg := ac.SVG()
	rectCount := strings.Count(svg, "<rect")
	if rectCount < 2 {
		t.Error("band with custom color missing")
	}
}

func TestAnnotatedChartDeterminism(t *testing.T) {
	make := func() string {
		return NewAnnotatedChart(newMock("chart", 1200, 800), 0, 100, 0, 100).
			AddAnnotation("A", 10, 20).
			AddHLine(50).
			AddVLine(25).
			AddArrow(10, 10, 90, 90).
			AddBand(40, 60).
			WithLegend(LegendConfig{
				Position: LegendTopRight,
				Entries: []LegendEntry{
					{Label: "S1", Color: color.RGBA{R: 255, A: 255}},
				},
			}).SVG()
	}
	first := make()
	for i := 0; i < 100; i++ {
		if make() != first {
			t.Fatal("not deterministic")
		}
	}
}

func TestAnnotatedXMLValidity(t *testing.T) {
	ac := NewAnnotatedChart(newMock("chart", 1200, 800), 0, 100, 0, 100).
		AddAnnotation("x < 5 & y > 3", 50, 50, WithBackground(color.RGBA{R: 255, G: 255, B: 255, A: 255})).
		AddHLine(50, WithLineLabel("mean & median")).
		AddBand(40, 60, WithBandLabel("CI <95%>")).
		WithLegend(LegendConfig{
			Position: LegendTopRight,
			Entries:  []LegendEntry{{Label: "A & B", Color: color.RGBA{R: 255, A: 255}}},
		})
	svg := ac.SVG()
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

func TestAnnotatedSaveSVG(t *testing.T) {
	ac := NewAnnotatedChart(newMock("chart", 1200, 800), 0, 100, 0, 100).
		AddAnnotation("test", 50, 50)
	err := ac.SaveSVG("/tmp/vizgo_annotated_test.svg")
	if err != nil {
		t.Fatal(err)
	}
}

func TestAnnotatedChainable(t *testing.T) {
	ac := NewAnnotatedChart(newMock("chart", 1200, 800), 0, 100, 0, 100).
		WithTheme(theme.Light).
		WithWidth(1600).
		WithHeight(1000).
		AddAnnotation("A", 10, 20).
		AddHLine(50).
		AddVLine(25).
		AddArrow(10, 20, 80, 90).
		AddBand(40, 60)
	svg := ac.SVG()
	if !strings.Contains(svg, "A") {
		t.Error("chained config should work")
	}
}

func TestAnnotatedNilBase(t *testing.T) {
	ac := NewAnnotatedChart(nil, 0, 100, 0, 100).
		AddAnnotation("test", 50, 50)
	svg := ac.SVG()
	if !strings.Contains(svg, "test") {
		t.Error("nil base should still render annotations")
	}
}

func TestAnnotatedEmptyLegend(t *testing.T) {
	ac := NewAnnotatedChart(newMock("chart", 1200, 800), 0, 100, 0, 100).
		WithLegend(LegendConfig{Position: LegendTopRight})
	svg := ac.SVG()
	// No entries → no legend group
	if strings.Contains(svg, `id="legend"`) {
		t.Error("empty legend should not render")
	}
}

func TestAnnotatedRealChart(t *testing.T) {
	line := NewLineChart(Series{
		Name: "data",
		X:    []float64{0, 25, 50, 75, 100},
		Y:    []float64{10, 40, 60, 30, 90},
	}).WithWidth(1200).WithHeight(800)

	ac := NewAnnotatedChart(line, 0, 100, 0, 100).
		AddAnnotation("Peak", 100, 90).
		AddHLine(50, WithLineLabel("median")).
		WithLegend(LegendConfig{
			Position: LegendTopRight,
			Entries:  []LegendEntry{{Label: "data", Color: color.RGBA{R: 31, G: 119, B: 180, A: 255}}},
		})
	svg := ac.SVG()
	if !strings.Contains(svg, "Peak") {
		t.Error("annotation on real chart missing")
	}
	if !strings.Contains(svg, "median") {
		t.Error("HLine label on real chart missing")
	}
}

func TestAnnotationBackgroundAnchorMiddle(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddAnnotation("Mid", 50, 50,
			WithBackground(color.RGBA{R: 255, G: 255, B: 255, A: 255}),
			WithAnnotationAnchor(canvas.AnchorMiddle))
	svg := ac.SVG()
	if !strings.Contains(svg, "Mid") {
		t.Error("middle-anchored annotation missing")
	}
}

func TestAnnotationBackgroundAnchorEnd(t *testing.T) {
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddAnnotation("End", 50, 50,
			WithBackground(color.RGBA{R: 255, G: 255, B: 255, A: 255}),
			WithAnnotationAnchor(canvas.AnchorEnd))
	svg := ac.SVG()
	if !strings.Contains(svg, "End") {
		t.Error("end-anchored annotation missing")
	}
}

func TestBandInvertedRange(t *testing.T) {
	// yMin > yMax → should still render correctly
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddBand(60, 40) // inverted
	svg := ac.SVG()
	rectCount := strings.Count(svg, "<rect")
	if rectCount < 2 {
		t.Error("inverted band should still render")
	}
}

func TestLegendAtWithoutWithLegend(t *testing.T) {
	// LegendAt without prior WithLegend → creates legend config
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		LegendAt(100, 50)
	// legend created but no entries → no rendering
	svg := ac.SVG()
	if strings.Contains(svg, `id="legend"`) {
		t.Error("legend without entries should not render")
	}
}

func TestLegendAutoTR(t *testing.T) {
	// All annotations top-right → auto avoids TR
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddAnnotation("a", 80, 80).
		AddAnnotation("b", 90, 90).
		WithLegend(LegendConfig{
			Position: LegendAuto,
			Entries:  []LegendEntry{{Label: "S", Color: color.RGBA{R: 255, A: 255}}},
		})
	svg := ac.SVG()
	if !strings.Contains(svg, `id="legend"`) {
		t.Error("auto legend should render")
	}
}

func TestLegendAutoBL(t *testing.T) {
	// All annotations bottom-left
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddAnnotation("a", 10, 10).
		AddAnnotation("b", 20, 20).
		AddAnnotation("c", 15, 15).
		WithLegend(LegendConfig{
			Position: LegendAuto,
			Entries:  []LegendEntry{{Label: "S", Color: color.RGBA{R: 255, A: 255}}},
		})
	svg := ac.SVG()
	if !strings.Contains(svg, `id="legend"`) {
		t.Error("auto legend with BL cluster should render")
	}
}

func TestLegendAutoBR(t *testing.T) {
	// All annotations bottom-right → auto should pick elsewhere
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddAnnotation("a", 80, 10).
		AddAnnotation("b", 90, 20).
		WithLegend(LegendConfig{
			Position: LegendAuto,
			Entries:  []LegendEntry{{Label: "S", Color: color.RGBA{R: 255, A: 255}}},
		})
	svg := ac.SVG()
	if !strings.Contains(svg, `id="legend"`) {
		t.Error("auto legend should render")
	}
}

func TestLegendAutoTLCluster(t *testing.T) {
	// All annotations in TL quadrant → auto picks TR (fewer)
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddAnnotation("a", 10, 80). // left, high y → TL
		AddAnnotation("b", 20, 90). // TL
		AddAnnotation("c", 30, 70). // TL
		WithLegend(LegendConfig{
			Position: LegendAuto,
			Entries:  []LegendEntry{{Label: "S", Color: color.RGBA{R: 255, A: 255}}},
		})
	svg := ac.SVG()
	if !strings.Contains(svg, `id="legend"`) {
		t.Error("auto legend should render when TL is busy")
	}
}

func TestLegendAutoBLWins(t *testing.T) {
	// TL and TR crowded, BL empty → BL wins
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddAnnotation("a", 10, 80). // TL
		AddAnnotation("b", 20, 90). // TL
		AddAnnotation("c", 80, 80). // TR
		AddAnnotation("d", 90, 90). // TR
		WithLegend(LegendConfig{
			Position: LegendAuto,
			Entries:  []LegendEntry{{Label: "S", Color: color.RGBA{R: 255, A: 255}}},
		})
	svg := ac.SVG()
	if !strings.Contains(svg, `id="legend"`) {
		t.Error("auto BL legend should render")
	}
}

func TestLegendAutoBRWins(t *testing.T) {
	// TL, TR, BL all crowded → BR wins
	base := newMock("chart", 1200, 800)
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddAnnotation("a", 10, 80). // TL
		AddAnnotation("b", 80, 80). // TR
		AddAnnotation("c", 10, 20). // BL
		WithLegend(LegendConfig{
			Position: LegendAuto,
			Entries:  []LegendEntry{{Label: "S", Color: color.RGBA{R: 255, A: 255}}},
		})
	svg := ac.SVG()
	if !strings.Contains(svg, `id="legend"`) {
		t.Error("auto BR legend should render")
	}
}

func TestLegendAutoCluster(t *testing.T) {
	base := newMock("chart", 1200, 800)
	// All annotations in bottom-left → auto should avoid BL
	ac := NewAnnotatedChart(base, 0, 100, 0, 100).
		AddAnnotation("a", 10, 10).
		AddAnnotation("b", 20, 20).
		AddAnnotation("c", 15, 5).
		WithLegend(LegendConfig{
			Position: LegendAuto,
			Entries:  []LegendEntry{{Label: "S", Color: color.RGBA{R: 255, A: 255}}},
		})
	svg := ac.SVG()
	if !strings.Contains(svg, `id="legend"`) {
		t.Error("auto legend with BL cluster should still render")
	}
}
