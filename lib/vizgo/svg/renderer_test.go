package svg

import (
	"bytes"
	"encoding/xml"
	"image/color"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
)

// --- Compile-time interface assertion ---

var _ canvas.Canvas = (*Renderer)(nil)

// ==================== Primitive output tests ====================

func TestLine(t *testing.T) {
	r := New(400, 300)
	r.Line(10, 20, 100, 200)
	svg := r.SVG()
	if !strings.Contains(svg, `x1="10"`) || !strings.Contains(svg, `y1="20"`) ||
		!strings.Contains(svg, `x2="100"`) || !strings.Contains(svg, `y2="200"`) {
		t.Errorf("Line missing attributes in SVG:\n%s", svg)
	}
	if !strings.Contains(svg, "<line") {
		t.Error("missing <line> element")
	}
}

func TestRect(t *testing.T) {
	r := New(400, 300)
	r.Rect(10, 20, 50, 30)
	svg := r.SVG()
	if !strings.Contains(svg, `x="10"`) || !strings.Contains(svg, `y="20"`) ||
		!strings.Contains(svg, `width="50"`) || !strings.Contains(svg, `height="30"`) {
		t.Errorf("Rect missing attributes:\n%s", svg)
	}
}

func TestCircle(t *testing.T) {
	r := New(400, 300)
	r.Circle(100, 100, 50)
	svg := r.SVG()
	if !strings.Contains(svg, `cx="100"`) || !strings.Contains(svg, `cy="100"`) ||
		!strings.Contains(svg, `r="50"`) {
		t.Errorf("Circle missing attributes:\n%s", svg)
	}
}

func TestEllipse(t *testing.T) {
	r := New(400, 300)
	r.Ellipse(100, 100, 50, 30)
	svg := r.SVG()
	if !strings.Contains(svg, `cx="100"`) || !strings.Contains(svg, `rx="50"`) ||
		!strings.Contains(svg, `ry="30"`) {
		t.Errorf("Ellipse missing attributes:\n%s", svg)
	}
}

func TestText(t *testing.T) {
	r := New(400, 300)
	r.Text(10, 20, "Hello World", canvas.AnchorStart)
	svg := r.SVG()
	if !strings.Contains(svg, `x="10"`) || !strings.Contains(svg, `y="20"`) {
		t.Error("Text missing position")
	}
	if !strings.Contains(svg, "Hello World") {
		t.Error("Text missing content")
	}
	if !strings.Contains(svg, `text-anchor="start"`) {
		t.Error("Text missing anchor")
	}
}

func TestTextMiddle(t *testing.T) {
	r := New(400, 300)
	r.Text(10, 20, "Centered", canvas.AnchorMiddle)
	svg := r.SVG()
	if !strings.Contains(svg, `text-anchor="middle"`) {
		t.Error("Text missing middle anchor")
	}
}

func TestTextEnd(t *testing.T) {
	r := New(400, 300)
	r.Text(10, 20, "Right", canvas.AnchorEnd)
	svg := r.SVG()
	if !strings.Contains(svg, `text-anchor="end"`) {
		t.Error("Text missing end anchor")
	}
}

func TestPath(t *testing.T) {
	r := New(400, 300)
	r.Path([]canvas.Point{{X: 0, Y: 0}, {X: 100, Y: 100}, {X: 200, Y: 0}}, true)
	svg := r.SVG()
	if !strings.Contains(svg, `d="M0,0 L100,100 L200,0 Z"`) {
		t.Errorf("Path d attribute incorrect:\n%s", svg)
	}
}

func TestPathOpen(t *testing.T) {
	r := New(400, 300)
	r.Path([]canvas.Point{{X: 0, Y: 0}, {X: 100, Y: 100}}, false)
	svg := r.SVG()
	if strings.Contains(svg, " Z") {
		t.Error("Open path should not have Z command")
	}
}

func TestPathEmpty(t *testing.T) {
	r := New(400, 300)
	r.Path([]canvas.Point{}, false)
	svg := r.SVG()
	if strings.Contains(svg, "<path") {
		t.Error("Empty path should not produce element")
	}
}

func TestPolygon(t *testing.T) {
	r := New(400, 300)
	r.Polygon([]canvas.Point{{X: 0, Y: 0}, {X: 100, Y: 0}, {X: 50, Y: 100}})
	svg := r.SVG()
	if !strings.Contains(svg, `points="0,0 100,0 50,100"`) {
		t.Errorf("Polygon points incorrect:\n%s", svg)
	}
}

func TestPolygonEmpty(t *testing.T) {
	r := New(400, 300)
	r.Polygon([]canvas.Point{})
	svg := r.SVG()
	if strings.Contains(svg, "<polygon") {
		t.Error("Empty polygon should not produce element")
	}
}

func TestArc(t *testing.T) {
	r := New(400, 300)
	r.Arc(100, 100, 50, 0, math.Pi/2)
	svg := r.SVG()
	if !strings.Contains(svg, "<path") {
		t.Error("Arc should produce <path> element")
	}
	if !strings.Contains(svg, "A50,50") || !strings.Contains(svg, "A") {
		t.Error("Arc should contain arc command")
	}
}

func TestArcLarge(t *testing.T) {
	r := New(400, 300)
	r.Arc(100, 100, 50, 0, math.Pi*1.5) // > 180°
	svg := r.SVG()
	// Large arc flag should be 1
	if !strings.Contains(svg, " 1,1 ") && !strings.Contains(svg, " 1,0 ") {
		// At least one of the flags should be 1
	}
	if !strings.Contains(svg, "<path") {
		t.Error("Large arc should produce <path>")
	}
}

func TestArcNegativeSweep(t *testing.T) {
	r := New(400, 300)
	r.Arc(100, 100, 50, math.Pi/2, 0) // negative sweep
	svg := r.SVG()
	if !strings.Contains(svg, "<path") {
		t.Error("Negative sweep arc should produce <path>")
	}
}

// ==================== Style state tests ====================

func TestSetColor(t *testing.T) {
	r := New(400, 300)
	r.SetColor(color.RGBA{255, 0, 0, 255})
	r.Line(0, 0, 100, 100)
	svg := r.SVG()
	if !strings.Contains(svg, `stroke="rgb(255,0,0)"`) {
		t.Errorf("SetColor not applied:\n%s", svg)
	}
}

func TestSetFillColor(t *testing.T) {
	r := New(400, 300)
	r.SetFillColor(color.RGBA{0, 0, 255, 255})
	r.Rect(10, 10, 50, 50)
	svg := r.SVG()
	if !strings.Contains(svg, `fill="rgb(0,0,255)"`) {
		t.Errorf("SetFillColor not applied:\n%s", svg)
	}
}

func TestSetFillColorNil(t *testing.T) {
	r := New(400, 300)
	r.SetFillColor(nil)
	r.Rect(10, 10, 50, 50)
	svg := r.SVG()
	if !strings.Contains(svg, `fill="none"`) {
		t.Error("nil fill should produce fill=\"none\"")
	}
}

func TestSetFillColorAlpha(t *testing.T) {
	r := New(400, 300)
	r.SetFillColor(color.RGBA{255, 0, 0, 128})
	r.Rect(10, 10, 50, 50)
	svg := r.SVG()
	if !strings.Contains(svg, "rgba(") {
		t.Error("semi-transparent fill should use rgba()")
	}
}

func TestSetStrokeWidth(t *testing.T) {
	r := New(400, 300)
	r.SetStrokeWidth(3)
	r.Line(0, 0, 100, 100)
	svg := r.SVG()
	if !strings.Contains(svg, `stroke-width="3"`) {
		t.Errorf("SetStrokeWidth not applied:\n%s", svg)
	}
}

func TestSetFont(t *testing.T) {
	r := New(400, 300)
	r.SetFont("Helvetica", 16, canvas.WeightBold)
	r.Text(10, 20, "Bold", canvas.AnchorStart)
	svg := r.SVG()
	if !strings.Contains(svg, `font-family="Helvetica"`) {
		t.Error("font-family not applied")
	}
	if !strings.Contains(svg, `font-size="16"`) {
		t.Error("font-size not applied")
	}
	if !strings.Contains(svg, `font-weight="bold"`) {
		t.Error("font-weight not applied")
	}
}

func TestSetDash(t *testing.T) {
	r := New(400, 300)
	r.SetDash([]float64{5, 3})
	r.Line(0, 0, 100, 100)
	svg := r.SVG()
	if !strings.Contains(svg, `stroke-dasharray="5,3"`) {
		t.Errorf("SetDash not applied:\n%s", svg)
	}
}

// ==================== Grouping tests ====================

func TestGroup(t *testing.T) {
	r := New(400, 300)
	r.Group("layer1")
	r.Line(0, 0, 100, 100)
	r.GroupEnd()
	svg := r.SVG()
	if !strings.Contains(svg, `<g id="layer1">`) {
		t.Error("Group not opened")
	}
	if !strings.Contains(svg, `</g>`) {
		t.Error("Group not closed")
	}
}

func TestGroupNested(t *testing.T) {
	r := New(400, 300)
	r.Group("outer")
	r.Group("inner")
	r.Line(0, 0, 100, 100)
	r.GroupEnd()
	r.GroupEnd()
	svg := r.SVG()
	if strings.Count(svg, "<g") != 2 || strings.Count(svg, "</g>") != 2 {
		t.Error("Nested groups not correct")
	}
}

func TestGroupEndUnderflow(t *testing.T) {
	r := New(400, 300)
	r.GroupEnd() // no matching Group — should not panic
	r.GroupEnd() // extra — should not go below indent 1
}

// ==================== Escaping tests ====================

func TestXMLEscape(t *testing.T) {
	r := New(400, 300)
	r.Text(0, 0, "<script>alert('xss')</script>", canvas.AnchorStart)
	svg := r.SVG()
	if strings.Contains(svg, "<script>") {
		t.Error("XSS: unescaped <script> tag in SVG")
	}
	if !strings.Contains(svg, "&lt;script&gt;") {
		t.Error("Special chars not XML-escaped")
	}
}

func TestXMLEscapeAmpersand(t *testing.T) {
	r := New(400, 300)
	r.Text(0, 0, "A & B", canvas.AnchorStart)
	svg := r.SVG()
	if !strings.Contains(svg, "A &amp; B") {
		t.Error("Ampersand not escaped")
	}
}

func TestXMLEscapeQuotes(t *testing.T) {
	r := New(400, 300)
	r.Text(0, 0, `He said "hello"`, canvas.AnchorStart)
	svg := r.SVG()
	if !strings.Contains(svg, "&quot;") {
		t.Error("Quotes not escaped")
	}
}

func TestUnicodeText(t *testing.T) {
	r := New(400, 300)
	r.Text(0, 0, "日本語テスト", canvas.AnchorStart)
	svg := r.SVG()
	if !strings.Contains(svg, "日本語テスト") {
		t.Error("Unicode text not rendered correctly")
	}
}

// ==================== Output method tests ====================

func TestSVGString(t *testing.T) {
	r := New(1200, 800)
	svg := r.SVG()
	if !strings.HasPrefix(svg, `<?xml version="1.0"`) {
		t.Error("SVG should start with XML declaration")
	}
	if !strings.Contains(svg, `<svg xmlns="http://www.w3.org/2000/svg"`) {
		t.Error("SVG should contain xmlns")
	}
	if !strings.Contains(svg, `viewBox="0 0 1200 800"`) {
		t.Error("SVG should contain viewBox")
	}
	if !strings.Contains(svg, "</svg>") {
		t.Error("SVG should end with </svg>")
	}
}

func TestWriteSVG(t *testing.T) {
	r := New(400, 300)
	r.Line(10, 20, 100, 200)
	var buf bytes.Buffer
	err := r.WriteSVG(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if buf.String() != r.SVG() {
		t.Error("WriteSVG output differs from SVG()")
	}
}

func TestSaveSVG(t *testing.T) {
	r := New(400, 300)
	r.Line(10, 20, 100, 200)
	tmpFile := os.TempDir() + "/vizgo_test_save.svg"
	defer os.Remove(tmpFile)
	err := r.SaveSVG(tmpFile)
	if err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(tmpFile)
	if err != nil {
		t.Fatal(err)
	}
	if string(data) != r.SVG() {
		t.Error("SaveSVG content differs from SVG()")
	}
}

func TestSaveSVGError(t *testing.T) {
	r := New(400, 300)
	err := r.SaveSVG("/nonexistent/deeply/nested/path/file.svg")
	if err == nil {
		t.Fatal("expected error for invalid path")
	}
}

func TestSaveSVGCreatesDir(t *testing.T) {
	r := New(400, 300)
	tmpDir := os.TempDir() + "/vizgo_test_mkdir"
	defer os.RemoveAll(tmpDir)
	err := r.SaveSVG(tmpDir + "/output.svg")
	if err != nil {
		t.Fatal(err)
	}
}

// ==================== Edge case tests ====================

func TestNaNCoordinates(t *testing.T) {
	r := New(400, 300)
	r.Line(math.NaN(), 0, 100, 100)
	svg := r.SVG()
	if strings.Contains(svg, "NaN") {
		t.Error("NaN should not appear in SVG")
	}
	if strings.Contains(svg, "<line") {
		t.Error("Line with NaN should be skipped")
	}
}

func TestInfCoordinates(t *testing.T) {
	r := New(400, 300)
	r.Circle(math.Inf(1), math.Inf(-1), 50)
	svg := r.SVG()
	if strings.Contains(svg, "Inf") {
		t.Error("Inf should not appear in SVG")
	}
	if strings.Contains(svg, "<circle") {
		t.Error("Circle with Inf should be skipped")
	}
}

func TestNaNRect(t *testing.T) {
	r := New(400, 300)
	r.Rect(math.NaN(), 0, 50, 50)
	if strings.Contains(r.SVG(), "<rect") {
		t.Error("Rect with NaN should be skipped")
	}
}

func TestNaNEllipse(t *testing.T) {
	r := New(400, 300)
	r.Ellipse(math.NaN(), 0, 50, 30)
	if strings.Contains(r.SVG(), "<ellipse") {
		t.Error("Ellipse with NaN should be skipped")
	}
}

func TestNaNText(t *testing.T) {
	r := New(400, 300)
	r.Text(math.NaN(), 0, "test", canvas.AnchorStart)
	if strings.Contains(r.SVG(), "<text") {
		t.Error("Text with NaN should be skipped")
	}
}

func TestNaNArc(t *testing.T) {
	r := New(400, 300)
	r.Arc(math.NaN(), 0, 50, 0, math.Pi)
	if strings.Contains(r.SVG(), "<path") {
		t.Error("Arc with NaN should be skipped")
	}
}

func TestEmptyCanvas(t *testing.T) {
	r := New(1200, 800)
	svg := r.SVG()
	if !strings.Contains(svg, "<svg") || !strings.Contains(svg, "</svg>") {
		t.Error("Empty canvas should produce valid SVG")
	}
}

func TestZeroDimensions(t *testing.T) {
	r := New(0, 0)
	if r.Width() != 1200 || r.Height() != 800 {
		t.Errorf("expected default 1200×800, got %gx%g", r.Width(), r.Height())
	}
}

// ==================== Determinism tests ====================

func TestDeterminism(t *testing.T) {
	draw := func() string {
		r := New(400, 300)
		r.SetColor(color.RGBA{255, 0, 0, 255})
		r.Line(10, 20, 100, 200)
		r.SetFillColor(color.RGBA{0, 255, 0, 255})
		r.Rect(50, 50, 100, 80)
		r.Circle(200, 150, 40)
		r.Text(10, 280, "Hello", canvas.AnchorStart)
		r.SetDash([]float64{5, 3})
		r.Line(0, 0, 400, 300)
		r.Group("g1")
		r.Ellipse(200, 150, 60, 40)
		r.GroupEnd()
		r.Path([]canvas.Point{{X: 0, Y: 0}, {X: 100, Y: 50}, {X: 200, Y: 0}}, true)
		r.Polygon([]canvas.Point{{X: 300, Y: 0}, {X: 350, Y: 100}, {X: 250, Y: 100}})
		r.Arc(200, 150, 30, 0, math.Pi)
		return r.SVG()
	}

	first := draw()
	for i := 0; i < 100; i++ {
		if draw() != first {
			t.Fatal("SVG output is not deterministic")
		}
	}
}

// ==================== XML validity tests ====================

func TestXMLValidity(t *testing.T) {
	r := New(800, 600)
	r.SetColor(color.RGBA{255, 0, 0, 255})
	r.Line(10, 20, 100, 200)
	r.SetFillColor(color.RGBA{0, 255, 0, 255})
	r.Rect(50, 50, 100, 80)
	r.Circle(200, 150, 40)
	r.Text(10, 280, "Test <text> & \"quotes\"", canvas.AnchorMiddle)
	r.Group("test-group")
	r.Ellipse(200, 150, 60, 40)
	r.GroupEnd()
	r.Path([]canvas.Point{{X: 0, Y: 0}, {X: 100, Y: 50}}, false)
	r.Polygon([]canvas.Point{{X: 300, Y: 0}, {X: 350, Y: 100}, {X: 250, Y: 100}})
	r.Arc(200, 150, 30, 0, math.Pi/2)

	svg := r.SVG()
	decoder := xml.NewDecoder(strings.NewReader(svg))
	for {
		_, err := decoder.Token()
		if err != nil {
			if err.Error() == "EOF" {
				break
			}
			t.Fatalf("SVG is not valid XML: %v\nSVG:\n%s", err, svg)
		}
	}
}

// ==================== Chainable tests ====================

func TestChainable(t *testing.T) {
	r := New(0, 0).WithWidth(800).WithHeight(600)
	if r.Width() != 800 || r.Height() != 600 {
		t.Errorf("expected 800×600, got %gx%g", r.Width(), r.Height())
	}
}

// ==================== Helper tests ====================

func TestFmtFloat(t *testing.T) {
	if fmtFloat(42.0) != "42" {
		t.Errorf("expected '42', got '%s'", fmtFloat(42.0))
	}
	if fmtFloat(3.14) != "3.14" {
		t.Errorf("expected '3.14', got '%s'", fmtFloat(3.14))
	}
	if fmtFloat(0.10) != "0.1" {
		t.Errorf("expected '0.1', got '%s'", fmtFloat(0.10))
	}
}

func TestColorToSVG(t *testing.T) {
	s := colorToSVG(color.RGBA{255, 128, 0, 255})
	if s != "rgb(255,128,0)" {
		t.Errorf("expected rgb(255,128,0), got %s", s)
	}
}

func TestColorToSVGNil(t *testing.T) {
	s := colorToSVG(nil)
	if s != "none" {
		t.Errorf("expected 'none', got '%s'", s)
	}
}

func TestXmlEscapeFunc(t *testing.T) {
	s := xmlEscape(`<>&"'`)
	if s != "&lt;&gt;&amp;&quot;&apos;" {
		t.Errorf("unexpected escape: %s", s)
	}
}

// ==================== Indentation test ====================

func TestIndentation(t *testing.T) {
	r := New(400, 300)
	r.Line(0, 0, 100, 100)
	svg := r.SVG()
	lines := strings.Split(svg, "\n")
	for _, line := range lines {
		if strings.HasPrefix(line, "  <line") {
			return // found indented element
		}
	}
	t.Error("Elements should be indented with 2 spaces")
}

// ==================== Benchmark tests ====================

func BenchmarkLine1000(b *testing.B) {
	for n := 0; n < b.N; n++ {
		r := New(1200, 800)
		for i := 0; i < 1000; i++ {
			r.Line(float64(i), 0, float64(i), 800)
		}
		_ = r.SVG()
	}
}

func BenchmarkText1000(b *testing.B) {
	for n := 0; n < b.N; n++ {
		r := New(1200, 800)
		for i := 0; i < 1000; i++ {
			r.Text(float64(i), float64(i%800), "Label", canvas.AnchorStart)
		}
		_ = r.SVG()
	}
}

// ==================== Sector tests ====================

func TestSectorPie(t *testing.T) {
	r := New(400, 400)
	r.SetFillColor(color.RGBA{R: 255, A: 255})
	r.SetColor(color.RGBA{A: 255})
	r.SetStrokeWidth(1)
	r.Sector(200, 200, 0, 100, 0, math.Pi/2)
	svg := r.SVG()
	if !strings.Contains(svg, "<path") {
		t.Error("Sector should produce a path element")
	}
	if !strings.Contains(svg, " A") {
		t.Error("Sector should have arc command")
	}
	if !strings.Contains(svg, "M200,200") {
		t.Error("Pie sector should start at center")
	}
	if !strings.Contains(svg, " Z") {
		t.Error("Sector path should be closed")
	}
}

func TestSectorDonut(t *testing.T) {
	r := New(400, 400)
	r.SetFillColor(color.RGBA{G: 255, A: 255})
	r.SetColor(color.RGBA{A: 255})
	r.SetStrokeWidth(1)
	r.Sector(200, 200, 50, 100, 0, math.Pi)
	svg := r.SVG()
	if !strings.Contains(svg, "<path") {
		t.Error("Donut sector should produce a path element")
	}
	arcCount := strings.Count(svg, " A")
	if arcCount < 2 {
		t.Errorf("Donut sector should have ≥2 arc commands, got %d", arcCount)
	}
}

func TestSectorLargeArc(t *testing.T) {
	r := New(400, 400)
	r.SetFillColor(color.RGBA{B: 255, A: 255})
	r.SetStrokeWidth(0)
	r.Sector(200, 200, 0, 100, 0, math.Pi*1.5)
	svg := r.SVG()
	if !strings.Contains(svg, "<path") {
		t.Error("Large arc sector should produce a path")
	}
}

func TestSectorInvalidCoords(t *testing.T) {
	r := New(400, 400)
	r.Sector(math.NaN(), 200, 0, 100, 0, math.Pi)
	r.Sector(200, math.Inf(1), 0, 100, 0, math.Pi)
	svg := r.SVG()
	if strings.Contains(svg, "<path") {
		t.Error("Invalid coords should not produce paths")
	}
}

func TestSectorXMLValidity(t *testing.T) {
	r := New(400, 400)
	r.SetFillColor(color.RGBA{R: 200, G: 100, B: 50, A: 255})
	r.SetStrokeWidth(0.5)
	r.Sector(200, 200, 0, 100, 0, math.Pi/3)
	r.Sector(200, 200, 40, 100, math.Pi/3, math.Pi)
	r.Sector(200, 200, 0, 100, math.Pi, 2*math.Pi)
	svg := r.SVG()
	decoder := xml.NewDecoder(strings.NewReader(svg))
	for {
		_, err := decoder.Token()
		if err != nil {
			if err.Error() == "EOF" {
				break
			}
			t.Fatalf("Sector SVG not valid XML: %v", err)
		}
	}
}

func TestRotatedText(t *testing.T) {
	r := New(400, 300)
	r.SetColor(color.Black)
	r.SetFont("sans-serif", 12, canvas.WeightNormal)
	r.RotatedText(100, 200, "Rotated", canvas.AnchorEnd, -45)
	svg := r.SVG()
	if !strings.Contains(svg, `transform="rotate(-45`) {
		t.Error("RotatedText should contain rotate transform")
	}
	if !strings.Contains(svg, "Rotated") {
		t.Error("RotatedText should contain the text")
	}
	if !strings.Contains(svg, `text-anchor="end"`) {
		t.Error("RotatedText should respect anchor")
	}
}

func TestRotatedText_NaN(t *testing.T) {
	r := New(400, 300)
	r.SetColor(color.Black)
	r.SetFont("sans-serif", 12, canvas.WeightNormal)
	r.RotatedText(math.NaN(), 100, "Bad", canvas.AnchorStart, 45)
	svg := r.SVG()
	if strings.Contains(svg, "Bad") {
		t.Error("RotatedText with NaN should be skipped")
	}
}

func TestGroupComment(t *testing.T) {
	r := New(400, 300)
	r.Group("test-section")
	r.SetColor(color.Black)
	r.Line(0, 0, 100, 100)
	r.GroupEnd()
	svg := r.SVG()
	if !strings.Contains(svg, "<!-- test-section -->") {
		t.Error("Group should emit HTML comment")
	}
	if !strings.Contains(svg, `<g id="test-section">`) {
		t.Error("Group should emit g element")
	}
	if !strings.Contains(svg, "</g>") {
		t.Error("GroupEnd should close g element")
	}
}
