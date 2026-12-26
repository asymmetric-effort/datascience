package png

import (
	"bytes"
	"image"
	"image/color"
	imgpng "image/png"
	"math"
	"os"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
)

// --- Compile-time interface assertion ---
var _ canvas.Canvas = (*Renderer)(nil)

// helper: decode PNG bytes back to image
func decodePNG(t *testing.T, data []byte) image.Image {
	t.Helper()
	img, err := imgpng.Decode(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("failed to decode PNG: %v", err)
	}
	return img
}

// helper: check if a pixel is non-background (not all zeros)
func isColored(img image.Image, x, y int) bool {
	r, g, b, a := img.At(x, y).RGBA()
	return r > 0 || g > 0 || b > 0 || a > 0
}

// helper: count non-background pixels in a region
func countColored(img image.Image, x1, y1, x2, y2 int) int {
	count := 0
	for y := y1; y < y2; y++ {
		for x := x1; x < x2; x++ {
			if isColored(img, x, y) {
				count++
			}
		}
	}
	return count
}

func TestPNGNew(t *testing.T) {
	r := New(1200, 800)
	if r.Width() != 1200 || r.Height() != 800 {
		t.Errorf("dimensions: expected 1200x800, got %gx%g", r.Width(), r.Height())
	}
}

func TestPNGDimensions(t *testing.T) {
	r := New(800, 600)
	r.SetColor(color.White)
	r.SetFillColor(color.White)
	r.Rect(0, 0, 800, 600)
	data := r.PNG()
	img := decodePNG(t, data)
	bounds := img.Bounds()
	if bounds.Dx() != 800 || bounds.Dy() != 600 {
		t.Errorf("decoded dimensions: expected 800x600, got %dx%d", bounds.Dx(), bounds.Dy())
	}
}

func TestPNGDecode(t *testing.T) {
	r := New(400, 300)
	data := r.PNG()
	_, err := imgpng.Decode(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("PNG decode failed: %v", err)
	}
}

func TestPNGLine(t *testing.T) {
	r := New(200, 200)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.SetStrokeWidth(1)
	r.Line(10, 10, 100, 100)
	img := r.Image()

	// Check a few pixels along the diagonal
	colored := 0
	for i := 20; i < 90; i++ {
		if isColored(img, i, i) || isColored(img, i, i+1) || isColored(img, i, i-1) {
			colored++
		}
	}
	if colored < 50 {
		t.Errorf("line: expected ≥50 colored pixels along diagonal, got %d", colored)
	}
}

func TestPNGAntiAliasing(t *testing.T) {
	r := New(200, 200)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.Line(10, 10, 190, 150)
	img := r.Image()

	// Anti-aliasing should produce intermediate alpha values
	hasIntermediate := false
	for y := 20; y < 140; y++ {
		for x := 20; x < 180; x++ {
			_, _, _, a := img.At(x, y).RGBA()
			a8 := a >> 8
			if a8 > 0 && a8 < 255 {
				hasIntermediate = true
				break
			}
		}
		if hasIntermediate {
			break
		}
	}
	if !hasIntermediate {
		t.Error("anti-aliased line should have intermediate alpha values")
	}
}

func TestPNGRect(t *testing.T) {
	r := New(200, 200)
	r.SetFillColor(color.RGBA{B: 255, A: 255})
	r.SetColor(color.RGBA{B: 255, A: 255})
	r.Rect(10, 20, 50, 30)
	img := r.Image()

	// Interior should be blue
	c := img.RGBAAt(35, 35)
	if c.B == 0 {
		t.Error("rect interior should be colored")
	}
	// Outside should be empty
	if isColored(img, 0, 0) {
		t.Error("outside rect should be empty")
	}
}

func TestPNGCircle(t *testing.T) {
	r := New(300, 300)
	r.SetFillColor(color.RGBA{G: 200, A: 255})
	r.SetColor(color.RGBA{G: 200, A: 255})
	r.Circle(100, 100, 50)
	img := r.Image()

	// Center should be filled
	if !isColored(img, 100, 100) {
		t.Error("circle center should be colored")
	}
	// Far outside should be empty
	if isColored(img, 200, 200) {
		t.Error("outside circle should be empty")
	}
}

func TestPNGEllipse(t *testing.T) {
	r := New(300, 300)
	r.SetFillColor(color.RGBA{R: 200, A: 255})
	r.Ellipse(150, 150, 80, 40)
	img := r.Image()
	if !isColored(img, 150, 150) {
		t.Error("ellipse center should be colored")
	}
}

func TestPNGTextASCII(t *testing.T) {
	r := New(400, 100)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.SetFont("mono", 14, canvas.WeightNormal)
	r.Text(10, 50, "ABCXYZ0189", canvas.AnchorStart)
	img := r.Image()

	colored := countColored(img, 5, 20, 300, 60)
	if colored < 50 {
		t.Errorf("ASCII text should produce colored pixels, got %d", colored)
	}
}

func TestPNGTextUnicode(t *testing.T) {
	r := New(300, 100)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.SetFont("mono", 14, canvas.WeightNormal)
	r.Text(10, 50, "αβγΣ", canvas.AnchorStart)
	img := r.Image()

	colored := countColored(img, 5, 20, 200, 60)
	if colored < 20 {
		t.Errorf("Greek text should produce colored pixels, got %d", colored)
	}
}

func TestPNGTextLatinExtended(t *testing.T) {
	r := New(300, 100)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.SetFont("mono", 14, canvas.WeightNormal)
	r.Text(10, 50, "éñüöàç", canvas.AnchorStart)
	img := r.Image()

	colored := countColored(img, 5, 20, 200, 60)
	if colored < 20 {
		t.Errorf("Latin Extended text should produce colored pixels, got %d", colored)
	}
}

func TestPNGTextSizes(t *testing.T) {
	sizes := []float64{8, 14, 24, 32}
	var heights []int
	for _, sz := range sizes {
		r := New(400, 100)
		r.SetColor(color.RGBA{R: 255, A: 255})
		r.SetFont("mono", sz, canvas.WeightNormal)
		r.Text(10, 70, "Hg", canvas.AnchorStart)
		img := r.Image()

		// Find vertical extent of colored pixels
		minY, maxY := 100, 0
		for y := 0; y < 100; y++ {
			for x := 0; x < 200; x++ {
				if isColored(img, x, y) {
					if y < minY {
						minY = y
					}
					if y > maxY {
						maxY = y
					}
				}
			}
		}
		heights = append(heights, maxY-minY)
	}

	// Each size should be taller than the previous
	for i := 1; i < len(heights); i++ {
		if heights[i] <= heights[i-1] {
			t.Errorf("size %.0f (h=%d) should be taller than size %.0f (h=%d)",
				sizes[i], heights[i], sizes[i-1], heights[i-1])
		}
	}
}

func TestPNGTextBold(t *testing.T) {
	// Bold text should have more colored pixels
	rNormal := New(300, 100)
	rNormal.SetColor(color.RGBA{R: 255, A: 255})
	rNormal.SetFont("mono", 14, canvas.WeightNormal)
	rNormal.Text(10, 50, "Bold Test", canvas.AnchorStart)
	normalCount := countColored(rNormal.Image(), 0, 0, 300, 100)

	rBold := New(300, 100)
	rBold.SetColor(color.RGBA{R: 255, A: 255})
	rBold.SetFont("mono", 14, canvas.WeightBold)
	rBold.Text(10, 50, "Bold Test", canvas.AnchorStart)
	boldCount := countColored(rBold.Image(), 0, 0, 300, 100)

	if boldCount <= normalCount {
		t.Errorf("bold (%d px) should have more colored pixels than normal (%d px)", boldCount, normalCount)
	}
}

func TestPNGTextAnchor(t *testing.T) {
	// AnchorStart: text starts at x
	rStart := New(400, 100)
	rStart.SetColor(color.RGBA{R: 255, A: 255})
	rStart.SetFont("mono", 14, canvas.WeightNormal)
	rStart.Text(200, 50, "Test", canvas.AnchorStart)

	// AnchorMiddle: text centered at x
	rMid := New(400, 100)
	rMid.SetColor(color.RGBA{R: 255, A: 255})
	rMid.SetFont("mono", 14, canvas.WeightNormal)
	rMid.Text(200, 50, "Test", canvas.AnchorMiddle)

	// AnchorEnd: text ends at x
	rEnd := New(400, 100)
	rEnd.SetColor(color.RGBA{R: 255, A: 255})
	rEnd.SetFont("mono", 14, canvas.WeightNormal)
	rEnd.Text(200, 50, "Test", canvas.AnchorEnd)

	// Start should have text to the right of 200
	startRight := countColored(rStart.Image(), 200, 0, 400, 100)
	startLeft := countColored(rStart.Image(), 0, 0, 200, 100)
	if startRight < startLeft {
		t.Error("AnchorStart: more pixels should be right of anchor point")
	}

	// End should have text to the left of 200
	endRight := countColored(rEnd.Image(), 200, 0, 400, 100)
	endLeft := countColored(rEnd.Image(), 0, 0, 200, 100)
	if endLeft < endRight {
		t.Error("AnchorEnd: more pixels should be left of anchor point")
	}

	// Middle should be roughly balanced
	midRight := countColored(rMid.Image(), 200, 0, 400, 100)
	midLeft := countColored(rMid.Image(), 0, 0, 200, 100)
	balance := float64(midLeft) / float64(midRight+1)
	if balance < 0.3 || balance > 3.0 {
		t.Errorf("AnchorMiddle: should be roughly balanced, got left=%d right=%d", midLeft, midRight)
	}
}

func TestPNGSetColor(t *testing.T) {
	r := New(200, 200)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.SetFillColor(color.RGBA{R: 255, A: 255})
	r.Rect(50, 50, 100, 100)
	img := r.Image()
	c := img.RGBAAt(80, 80)
	if c.R == 0 {
		t.Error("fill color should be red")
	}
}

func TestPNGAlphaBlending(t *testing.T) {
	r := New(200, 200)
	// Draw opaque red rect
	r.SetFillColor(color.RGBA{R: 255, A: 255})
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.SetStrokeWidth(0)
	r.Rect(50, 50, 100, 100)
	// Draw semi-transparent blue rect overlapping
	r.SetFillColor(color.RGBA{B: 255, A: 128})
	r.SetColor(color.RGBA{B: 255, A: 128})
	r.Rect(80, 80, 100, 100)

	img := r.Image()
	// Overlapping region should have both red and blue
	c := img.RGBAAt(90, 90)
	if c.R == 0 || c.B == 0 {
		t.Errorf("blended pixel should have R and B, got R=%d B=%d", c.R, c.B)
	}
}

func TestPNGSave(t *testing.T) {
	r := New(400, 300)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.Line(0, 0, 400, 300)
	err := r.SavePNG("/tmp/vizgo_png_test.png")
	if err != nil {
		t.Fatal(err)
	}
	// Read back and decode
	data, err := os.ReadFile("/tmp/vizgo_png_test.png")
	if err != nil {
		t.Fatal(err)
	}
	decodePNG(t, data)
}

func TestPNGWriteEquality(t *testing.T) {
	r := New(400, 300)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.Line(10, 10, 100, 100)

	pngBytes := r.PNG()
	var buf bytes.Buffer
	r.WritePNG(&buf)

	if !bytes.Equal(pngBytes, buf.Bytes()) {
		t.Error("PNG() and WritePNG() should produce identical output")
	}
}

func TestPNGNaNCoords(t *testing.T) {
	r := New(200, 200)
	// These should not panic or corrupt
	r.Line(math.NaN(), 0, 100, 100)
	r.Rect(math.NaN(), 0, 50, 50)
	r.Circle(math.NaN(), 100, 50)
	r.Ellipse(100, math.Inf(1), 50, 30)
	r.Text(math.NaN(), 50, "test", canvas.AnchorStart)
	r.Arc(math.NaN(), 100, 50, 0, math.Pi)
	r.Sector(math.NaN(), 100, 0, 50, 0, math.Pi)

	data := r.PNG()
	decodePNG(t, data) // should still be valid
}

func TestPNGEmptyCanvas(t *testing.T) {
	r := New(200, 200)
	data := r.PNG()
	img := decodePNG(t, data)
	// All pixels should be background (zero)
	colored := countColored(img, 0, 0, 200, 200)
	if colored != 0 {
		t.Errorf("empty canvas should have 0 colored pixels, got %d", colored)
	}
}

func TestPNGZeroDimensions(t *testing.T) {
	r := New(0, 0)
	if r.Width() != 1200 || r.Height() != 800 {
		t.Error("zero dimensions should use defaults")
	}
}

func TestPNGDeterminism(t *testing.T) {
	render := func() []byte {
		r := New(400, 300)
		r.SetColor(color.RGBA{R: 255, A: 255})
		r.SetFillColor(color.RGBA{B: 128, A: 255})
		r.Rect(10, 10, 100, 100)
		r.Line(0, 0, 400, 300)
		r.Circle(200, 150, 50)
		r.SetFont("mono", 14, canvas.WeightNormal)
		r.Text(50, 200, "Hello", canvas.AnchorStart)
		return r.PNG()
	}
	first := render()
	for i := 0; i < 50; i++ {
		if !bytes.Equal(render(), first) {
			t.Fatal("not deterministic")
		}
	}
}

func TestPNGPolygon(t *testing.T) {
	r := New(200, 200)
	r.SetFillColor(color.RGBA{G: 255, A: 255})
	r.SetColor(color.RGBA{G: 255, A: 255})
	r.Polygon([]canvas.Point{
		{X: 100, Y: 10},
		{X: 190, Y: 190},
		{X: 10, Y: 190},
	})
	img := r.Image()
	// Interior should be colored
	if !isColored(img, 100, 100) {
		t.Error("polygon interior should be colored")
	}
	// Exterior should be empty
	if isColored(img, 5, 5) {
		t.Error("polygon exterior should be empty")
	}
}

func TestPNGPath(t *testing.T) {
	r := New(200, 200)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.Path([]canvas.Point{
		{X: 10, Y: 10},
		{X: 100, Y: 10},
		{X: 100, Y: 100},
	}, false)
	img := r.Image()
	// Should have colored pixels along the path
	if !isColored(img, 50, 10) {
		t.Error("path should have colored pixels along horizontal segment")
	}
}

func TestPNGPathClosed(t *testing.T) {
	r := New(200, 200)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.Path([]canvas.Point{
		{X: 10, Y: 10},
		{X: 100, Y: 10},
		{X: 100, Y: 100},
	}, true)
	// Closing line from (100,100) back to (10,10) should exist
	img := r.Image()
	diagonal := 0
	for i := 20; i < 90; i++ {
		x := 10 + (100-10)*i/100
		y := 10 + (100-10)*i/100
		if isColored(img, x, y) || isColored(img, x+1, y) || isColored(img, x, y+1) {
			diagonal++
		}
	}
	if diagonal < 20 {
		t.Error("closed path should have closing line segment")
	}
}

func TestPNGArc(t *testing.T) {
	r := New(200, 200)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.Arc(100, 100, 50, 0, math.Pi)
	img := r.Image()
	// Should have colored pixels along the arc
	if !isColored(img, 150, 100) { // rightmost point of arc
		t.Error("arc should have colored pixel at start")
	}
}

func TestPNGSector(t *testing.T) {
	r := New(200, 200)
	r.SetFillColor(color.RGBA{R: 200, A: 255})
	r.SetColor(color.RGBA{R: 200, A: 255})
	r.Sector(100, 100, 0, 50, 0, math.Pi/2)
	img := r.Image()
	// Center region should be filled
	if !isColored(img, 110, 85) { // slightly right and up from center
		t.Error("sector interior should be colored")
	}
}

func TestPNGSectorDonut(t *testing.T) {
	r := New(200, 200)
	r.SetFillColor(color.RGBA{B: 200, A: 255})
	r.SetColor(color.RGBA{B: 200, A: 255})
	r.Sector(100, 100, 30, 60, 0, math.Pi)
	img := r.Image()
	// Annular region should be colored
	if !isColored(img, 140, 100) {
		t.Error("donut sector should be colored in annular region")
	}
}

func TestPNGImage(t *testing.T) {
	r := New(400, 300)
	img := r.Image()
	if img == nil {
		t.Error("Image() should return non-nil")
	}
	bounds := img.Bounds()
	if bounds.Dx() != 400 || bounds.Dy() != 300 {
		t.Error("Image bounds should match renderer dimensions")
	}
}

func TestPNGTextEmpty(t *testing.T) {
	r := New(200, 200)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.Text(10, 50, "", canvas.AnchorStart) // should not panic
	colored := countColored(r.Image(), 0, 0, 200, 200)
	if colored != 0 {
		t.Error("empty text should produce no pixels")
	}
}

func TestPNGGroupNoop(t *testing.T) {
	r := New(200, 200)
	r.Group("test")
	r.GroupEnd()
	// Should not panic or affect output
	data := r.PNG()
	decodePNG(t, data)
}

func TestPNGSetDash(t *testing.T) {
	r := New(200, 200)
	r.SetDash([]float64{3, 3})
	r.SetDash(nil)
	// No panic
}

func TestPNGNilStroke(t *testing.T) {
	r := New(200, 200)
	r.SetColor(nil)
	r.Line(10, 10, 100, 100) // nil stroke → nothing drawn
	colored := countColored(r.Image(), 0, 0, 200, 200)
	if colored != 0 {
		t.Error("nil stroke should produce no pixels")
	}
}

func TestPNGNilFill(t *testing.T) {
	r := New(200, 200)
	r.SetFillColor(nil)
	r.SetColor(nil)
	r.Rect(10, 10, 100, 100) // nil fill and stroke → nothing
	colored := countColored(r.Image(), 0, 0, 200, 200)
	if colored != 0 {
		t.Error("nil fill+stroke should produce no pixels")
	}
}

func TestPNGThickLine(t *testing.T) {
	r := New(200, 200)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.SetStrokeWidth(3)
	r.Line(10, 100, 190, 100)
	img := r.Image()
	// Should be wider than 1 pixel
	if !isColored(img, 100, 99) && !isColored(img, 100, 101) {
		t.Error("thick line should span multiple pixel rows")
	}
}

func TestPNGUnknownGlyph(t *testing.T) {
	r := New(200, 100)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.SetFont("mono", 14, canvas.WeightNormal)
	r.Text(10, 50, "A\u4e16B", canvas.AnchorStart) // CJK character between ASCII
	// Should render A and B, skip unknown glyph
	img := r.Image()
	colored := countColored(img, 0, 0, 200, 100)
	if colored == 0 {
		t.Error("text with unknown glyphs should still render known chars")
	}
}

func TestPNGShortPath(t *testing.T) {
	r := New(200, 200)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.Path([]canvas.Point{{X: 10, Y: 10}}, false) // too short
	r.Path(nil, false)                            // nil
	colored := countColored(r.Image(), 0, 0, 200, 200)
	if colored != 0 {
		t.Error("short path should produce no pixels")
	}
}

func TestPNGSmallPolygon(t *testing.T) {
	r := New(200, 200)
	r.SetFillColor(color.RGBA{R: 255, A: 255})
	r.Polygon([]canvas.Point{{X: 10, Y: 10}, {X: 20, Y: 20}}) // < 3 points
	colored := countColored(r.Image(), 0, 0, 200, 200)
	if colored != 0 {
		t.Error("polygon with < 3 points should produce no pixels")
	}
}

func TestPNGSteepThickLine(t *testing.T) {
	r := New(200, 200)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.SetStrokeWidth(3)
	r.Line(100, 10, 100, 190) // vertical thick line (steep)
	img := r.Image()
	if !isColored(img, 100, 100) {
		t.Error("steep thick line should be colored")
	}
}

func TestPNGNilArcStroke(t *testing.T) {
	r := New(200, 200)
	r.SetColor(nil)
	r.Arc(100, 100, 50, 0, math.Pi) // nil stroke
	colored := countColored(r.Image(), 0, 0, 200, 200)
	if colored != 0 {
		t.Error("nil stroke arc should produce no pixels")
	}
}

func TestPNGEllipseStrokeOnly(t *testing.T) {
	r := New(200, 200)
	r.SetFillColor(nil)
	r.SetColor(color.RGBA{G: 255, A: 255})
	r.Ellipse(100, 100, 50, 30)
	img := r.Image()
	// Edge should be colored but center might not be (no fill)
	if !isColored(img, 150, 100) && !isColored(img, 149, 100) {
		t.Error("ellipse stroke should be visible at edge")
	}
}

// === DPI Scaling Tests ===

func TestDPI2Dimensions(t *testing.T) {
	r := New(1200, 800).WithDPI(2)
	data := r.PNG()
	img := decodePNG(t, data)
	bounds := img.Bounds()
	if bounds.Dx() != 2400 || bounds.Dy() != 1600 {
		t.Errorf("DPI(2): expected 2400x1600, got %dx%d", bounds.Dx(), bounds.Dy())
	}
}

func TestDPI4Dimensions(t *testing.T) {
	r := New(1200, 800).WithDPI(4)
	data := r.PNG()
	img := decodePNG(t, data)
	bounds := img.Bounds()
	if bounds.Dx() != 4800 || bounds.Dy() != 3200 {
		t.Errorf("DPI(4): expected 4800x3200, got %dx%d", bounds.Dx(), bounds.Dy())
	}
}

func TestLogicalWidth(t *testing.T) {
	r := New(1200, 800).WithDPI(3)
	if r.Width() != 1200 {
		t.Errorf("Width should return logical 1200, got %g", r.Width())
	}
	if r.Height() != 800 {
		t.Errorf("Height should return logical 800, got %g", r.Height())
	}
}

func TestCoordinateScaling(t *testing.T) {
	r := New(400, 300).WithDPI(2)
	r.SetFillColor(color.RGBA{R: 255, A: 255})
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.SetStrokeWidth(0)
	r.Rect(100, 100, 10, 10)
	img := r.Image()
	// Logical (105,105) → physical (210,210) should be colored
	if !isColored(img, 210, 210) {
		t.Error("logical (105,105) should map to physical (210,210) at DPI(2)")
	}
}

func TestTextScaling(t *testing.T) {
	r1 := New(400, 200).WithDPI(1)
	r1.SetColor(color.RGBA{R: 255, A: 255})
	r1.SetFont("mono", 14, canvas.WeightNormal)
	r1.Text(10, 100, "A", canvas.AnchorStart)

	r2 := New(400, 200).WithDPI(2)
	r2.SetColor(color.RGBA{R: 255, A: 255})
	r2.SetFont("mono", 14, canvas.WeightNormal)
	r2.Text(10, 100, "A", canvas.AnchorStart)

	h1 := measureTextHeight(r1.Image(), 400, 200)
	h2 := measureTextHeight(r2.Image(), 800, 400)

	if h2 <= h1 {
		t.Errorf("text at DPI(2) should be taller: h1=%d h2=%d", h1, h2)
	}
	ratio := float64(h2) / float64(h1)
	if ratio < 1.5 || ratio > 2.5 {
		t.Errorf("text height ratio should be ~2x, got %.1f (h1=%d, h2=%d)", ratio, h1, h2)
	}
}

func measureTextHeight(img image.Image, w, h int) int {
	minY, maxY := h, 0
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if isColored(img, x, y) {
				if y < minY {
					minY = y
				}
				if y > maxY {
					maxY = y
				}
			}
		}
	}
	if maxY < minY {
		return 0
	}
	return maxY - minY + 1
}

func TestLineWidthScaling(t *testing.T) {
	r := New(200, 200).WithDPI(2)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.SetStrokeWidth(2)
	r.Line(10, 100, 190, 100)
	img := r.Image()
	colored := 0
	for dy := -6; dy <= 6; dy++ {
		if isColored(img, 200, 200+dy) {
			colored++
		}
	}
	if colored < 4 {
		t.Errorf("line at DPI(2) should be ~4px wide, got %d colored rows", colored)
	}
}

func TestDPIZero(t *testing.T) {
	r := New(400, 300).WithDPI(0)
	if r.DPI() != 1 {
		t.Errorf("DPI(0) should default to 1, got %d", r.DPI())
	}
}

func TestDPINegative(t *testing.T) {
	r := New(400, 300).WithDPI(-1)
	if r.DPI() != 1 {
		t.Errorf("DPI(-1) should default to 1, got %d", r.DPI())
	}
}

func TestPresets(t *testing.T) {
	if ScreenDPI != 1 {
		t.Errorf("ScreenDPI should be 1, got %d", ScreenDPI)
	}
	if RetinaDPI != 2 {
		t.Errorf("RetinaDPI should be 2, got %d", RetinaDPI)
	}
	if PrintDPI != 4 {
		t.Errorf("PrintDPI should be 4, got %d", PrintDPI)
	}
}

func TestDPIDeterminism(t *testing.T) {
	render := func() []byte {
		r := New(400, 300).WithDPI(2)
		r.SetColor(color.RGBA{R: 255, A: 255})
		r.SetFillColor(color.RGBA{B: 128, A: 255})
		r.Rect(10, 10, 100, 100)
		r.Line(0, 0, 400, 300)
		r.Circle(200, 150, 50)
		r.SetFont("mono", 14, canvas.WeightNormal)
		r.Text(50, 200, "Hi-DPI", canvas.AnchorStart)
		return r.PNG()
	}
	first := render()
	for i := 0; i < 50; i++ {
		if !bytes.Equal(render(), first) {
			t.Fatal("DPI(2) not deterministic")
		}
	}
}

func TestDPI8Allowed(t *testing.T) {
	r := New(100, 100).WithDPI(8)
	if r.DPI() != 8 {
		t.Errorf("DPI(8) should be allowed, got %d", r.DPI())
	}
	img := decodePNG(t, r.PNG())
	bounds := img.Bounds()
	if bounds.Dx() != 800 || bounds.Dy() != 800 {
		t.Errorf("DPI(8) on 100x100: expected 800x800, got %dx%d", bounds.Dx(), bounds.Dy())
	}
}

func BenchmarkPNG1000Lines(b *testing.B) {
	for n := 0; n < b.N; n++ {
		r := New(1200, 800)
		r.SetColor(color.RGBA{R: 255, A: 255})
		for i := 0; i < 1000; i++ {
			r.Line(float64(i), 0, float64(i), 800)
		}
		_ = r.PNG()
	}
}

func BenchmarkPNG1000Text(b *testing.B) {
	for n := 0; n < b.N; n++ {
		r := New(1200, 800)
		r.SetColor(color.RGBA{R: 255, A: 255})
		r.SetFont("mono", 14, canvas.WeightNormal)
		for i := 0; i < 1000; i++ {
			r.Text(float64(i%600), float64(i%400+200), "Label", canvas.AnchorStart)
		}
		_ = r.PNG()
	}
}

// --- Coverage: WithDPI edge cases ---

func TestWithDPI_Zero(t *testing.T) {
	r := New(100, 100)
	r.WithDPI(0) // should default to 1
	data := r.PNG()
	img := decodePNG(t, data)
	if img.Bounds().Dx() != 100 || img.Bounds().Dy() != 100 {
		t.Errorf("DPI 0 should default to 1x: got %dx%d", img.Bounds().Dx(), img.Bounds().Dy())
	}
}

func TestWithDPI_Negative(t *testing.T) {
	r := New(100, 100)
	r.WithDPI(-5) // should default to 1
	data := r.PNG()
	img := decodePNG(t, data)
	if img.Bounds().Dx() != 100 {
		t.Errorf("negative DPI should default to 1x: got %d", img.Bounds().Dx())
	}
}

func TestWithDPI_ExceedsCap(t *testing.T) {
	r := New(10, 10)
	r.WithDPI(20) // should cap at 16
	data := r.PNG()
	img := decodePNG(t, data)
	if img.Bounds().Dx() != 160 { // 10 * 16
		t.Errorf("DPI > 16 should cap at 16: got %d", img.Bounds().Dx())
	}
}

// --- Coverage: SavePNG ---

func TestSavePNG_Success(t *testing.T) {
	r := New(50, 50)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.Line(0, 0, 50, 50)
	tmp := t.TempDir()
	err := r.SavePNG(tmp + "/test.png")
	if err != nil {
		t.Fatalf("SavePNG: %v", err)
	}
	data, err := os.ReadFile(tmp + "/test.png")
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}
	if len(data) == 0 {
		t.Error("saved file is empty")
	}
}

func TestSavePNG_CreatesDir(t *testing.T) {
	r := New(50, 50)
	tmp := t.TempDir()
	err := r.SavePNG(tmp + "/sub/dir/test.png")
	if err != nil {
		t.Fatalf("SavePNG with subdirs: %v", err)
	}
}

func TestSavePNG_InvalidPath(t *testing.T) {
	r := New(50, 50)
	err := r.SavePNG("/dev/null/impossible/test.png")
	if err == nil {
		t.Error("expected error for invalid path")
	}
}

// --- Coverage: Group/GroupEnd (no-ops for PNG) ---

func TestGroup_NoOp(t *testing.T) {
	r := New(50, 50)
	r.Group("test-group") // should not panic
	r.GroupEnd()          // should not panic
}

// --- Coverage: blendOver with outA == 0 ---

func TestBlendOver_BothTransparent(t *testing.T) {
	dst := color.RGBA{R: 0, G: 0, B: 0, A: 0}
	src := color.RGBA{R: 0, G: 0, B: 0, A: 0}
	result := blendOver(dst, src)
	if result.A != 0 {
		t.Errorf("both transparent should give A=0, got %d", result.A)
	}
}

// --- Coverage: setPixelBlend out of bounds ---

func TestSetPixelBlend_OutOfBounds(t *testing.T) {
	r := New(10, 10)
	// Should not panic for negative or out-of-range coordinates
	r.setPixelBlend(-1, 5, color.RGBA{R: 255, A: 255})
	r.setPixelBlend(5, -1, color.RGBA{R: 255, A: 255})
	r.setPixelBlend(100, 5, color.RGBA{R: 255, A: 255})
	r.setPixelBlend(5, 100, color.RGBA{R: 255, A: 255})
}

// --- Coverage: setPixelAA edge cases ---

func TestSetPixelAA_AlphaZero(t *testing.T) {
	r := New(10, 10)
	// alpha <= 0 should be a no-op
	r.setPixelAA(5, 5, color.RGBA{R: 255, A: 255}, 0)
	r.setPixelAA(5, 5, color.RGBA{R: 255, A: 255}, -1)
}

func TestSetPixelAA_AlphaClamp(t *testing.T) {
	r := New(10, 10)
	// alpha > 1 should clamp to 1
	r.setPixelAA(5, 5, color.RGBA{R: 255, A: 255}, 2.0)
	px := r.img.RGBAAt(5, 5)
	if px.R != 255 {
		t.Errorf("expected R=255 with alpha clamped to 1, got %d", px.R)
	}
}

func TestSetPixelAA_OutOfBounds(t *testing.T) {
	r := New(10, 10)
	r.setPixelAA(-1, 5, color.RGBA{R: 255, A: 255}, 0.5)
	r.setPixelAA(100, 5, color.RGBA{R: 255, A: 255}, 0.5)
}

// --- Coverage: toRGBA with nil and non-RGBA color ---

func TestToRGBA_Nil(t *testing.T) {
	result := toRGBA(nil)
	if result.A != 0 {
		t.Errorf("nil should give transparent, got A=%d", result.A)
	}
}

func TestToRGBA_NonRGBA(t *testing.T) {
	// Use a non-RGBA color type
	c := color.NRGBA{R: 128, G: 64, B: 32, A: 200}
	result := toRGBA(c)
	if result.A == 0 {
		t.Error("non-RGBA color should convert to non-transparent")
	}
}

// --- Coverage: Path with nil stroke, short paths, closed ---

func TestPath_NilStroke(t *testing.T) {
	r := New(100, 100)
	r.SetColor(nil)
	r.Path([]canvas.Point{{X: 10, Y: 10}, {X: 50, Y: 50}}, false) // should return early
}

func TestPath_SinglePoint(t *testing.T) {
	r := New(100, 100)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.Path([]canvas.Point{{X: 10, Y: 10}}, false) // < 2 points, return early
}

func TestPath_ClosedTriangle(t *testing.T) {
	r := New(100, 100)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.Path([]canvas.Point{
		{X: 10, Y: 10},
		{X: 90, Y: 10},
		{X: 50, Y: 90},
	}, true) // closed path draws closing segment
	data := r.PNG()
	if len(data) == 0 {
		t.Error("closed path should produce output")
	}
}

// --- Coverage: Ellipse with very small radii ---

func TestEllipse_TinyRadius(t *testing.T) {
	r := New(100, 100)
	r.SetFillColor(color.RGBA{R: 255, A: 255})
	r.Ellipse(50, 50, 0.5, 0.5) // sub-pixel ellipse
	_ = r.PNG()
}

// --- Coverage: Text edge cases ---

func TestText_EmptyString(t *testing.T) {
	r := New(100, 100)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.SetFont("mono", 12, canvas.WeightNormal)
	r.Text(50, 50, "", canvas.AnchorStart) // empty string
}

func TestText_AnchorEnd(t *testing.T) {
	r := New(200, 100)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.SetFont("mono", 12, canvas.WeightNormal)
	r.Text(180, 50, "Right-aligned", canvas.AnchorEnd)
	_ = r.PNG()
}

// --- Coverage: RotatedText ---

func TestRotatedText_Basic(t *testing.T) {
	r := New(200, 200)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.SetFont("mono", 12, canvas.WeightNormal)
	r.RotatedText(100, 100, "Hello", canvas.AnchorStart, -45)
	data := r.PNG()
	img := decodePNG(t, data)
	if img.Bounds().Dx() != 200 {
		t.Errorf("unexpected width: %d", img.Bounds().Dx())
	}
}

func TestRotatedText_AnchorMiddle(t *testing.T) {
	r := New(200, 200)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.SetFont("mono", 14, canvas.WeightNormal)
	r.RotatedText(100, 100, "Center", canvas.AnchorMiddle, 90)
	_ = r.PNG()
}

func TestRotatedText_AnchorEnd(t *testing.T) {
	r := New(200, 200)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.SetFont("mono", 14, canvas.WeightNormal)
	r.RotatedText(100, 100, "End", canvas.AnchorEnd, 30)
	_ = r.PNG()
}

func TestRotatedText_Empty(t *testing.T) {
	r := New(200, 200)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.SetFont("mono", 14, canvas.WeightNormal)
	r.RotatedText(100, 100, "", canvas.AnchorStart, 45) // should not panic
}

func TestRotatedText_NilStroke(t *testing.T) {
	r := New(200, 200)
	r.SetColor(nil)
	r.SetFont("mono", 14, canvas.WeightNormal)
	r.RotatedText(100, 100, "Test", canvas.AnchorStart, 45) // nil stroke defaults to black
	_ = r.PNG()
}

func TestRotatedText_UnknownGlyph(t *testing.T) {
	r := New(200, 200)
	r.SetColor(color.RGBA{R: 255, A: 255})
	r.SetFont("mono", 14, canvas.WeightNormal)
	r.RotatedText(100, 100, "\x01\x02ABC", canvas.AnchorStart, -30) // unknown glyphs skipped
	_ = r.PNG()
}
