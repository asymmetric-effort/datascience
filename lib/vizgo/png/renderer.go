// Package png implements the canvas.Canvas interface for PNG raster output.
// It uses only Go stdlib (image, image/color, image/png) with no external
// dependencies. Drawing uses anti-aliased algorithms; text uses embedded
// bitmap fonts.
package png

import (
	"image"
	"image/color"
	imgpng "image/png"
	"io"
	"math"
	"os"
	"path/filepath"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
)

// DPI presets
const (
	ScreenDPI = 1 // 72/96 dpi equivalent
	RetinaDPI = 2 // 144/192 dpi
	PrintDPI  = 4 // 288/384 dpi
)

// Renderer implements canvas.Canvas and produces PNG raster output.
type Renderer struct {
	img         *image.RGBA
	w, h        int // logical dimensions
	dpi         int // DPI scale factor (1=screen, 2=retina, 4=print)
	stroke      color.Color
	fill        color.Color
	strokeWidth float64
	fontFamily  string
	fontSize    float64
	fontWeight  canvas.FontWeight
	dash        []float64
}

// New creates a new PNG Renderer with the given logical dimensions.
func New(width, height int) *Renderer {
	if width <= 0 {
		width = 1200
	}
	if height <= 0 {
		height = 800
	}
	r := &Renderer{
		img:         image.NewRGBA(image.Rect(0, 0, width, height)),
		w:           width,
		h:           height,
		dpi:         1,
		stroke:      color.Black,
		fill:        nil,
		strokeWidth: 1,
		fontFamily:  "sans-serif",
		fontSize:    14,
		fontWeight:  canvas.WeightNormal,
	}
	return r
}

// WithDPI sets the DPI scale factor. The image is re-allocated at logical × dpi.
// DPI <= 0 defaults to 1. DPI is capped at 16 to prevent excessive memory use.
func (r *Renderer) WithDPI(dpi int) *Renderer {
	if dpi <= 0 {
		dpi = 1
	}
	if dpi > 16 {
		dpi = 16 // cap to prevent OOM (16× on 1200×800 = ~590MB)
	}
	r.dpi = dpi
	r.img = image.NewRGBA(image.Rect(0, 0, r.w*dpi, r.h*dpi))
	return r
}

// DPI returns the current DPI scale factor.
func (r *Renderer) DPI() int { return r.dpi }

// s scales a logical coordinate to physical pixels.
func (r *Renderer) s(v float64) float64 { return v * float64(r.dpi) }

// Width returns the canvas width.
func (r *Renderer) Width() float64 { return float64(r.w) }

// Height returns the canvas height.
func (r *Renderer) Height() float64 { return float64(r.h) }

// Image returns the raw RGBA image.
func (r *Renderer) Image() *image.RGBA { return r.img }

// PNG encodes and returns the PNG bytes.
func (r *Renderer) PNG() []byte {
	var buf bytesBuffer
	imgpng.Encode(&buf, r.img)
	return buf.Bytes()
}

// WritePNG writes the PNG to a writer.
func (r *Renderer) WritePNG(w io.Writer) error {
	return imgpng.Encode(w, r.img)
}

// SavePNG saves the PNG to a file.
func (r *Renderer) SavePNG(filename string) error {
	filename = filepath.Clean(filename)
	dir := filepath.Dir(filename)
	if dir != "." {
		if err := os.MkdirAll(dir, 0755); err != nil {
			return err
		}
	}
	f, err := os.Create(filename)
	if err != nil {
		return err
	}
	defer f.Close()
	return imgpng.Encode(f, r.img)
}

// --- Style state ---

func (r *Renderer) SetColor(c color.Color)     { r.stroke = c }
func (r *Renderer) SetFillColor(c color.Color) { r.fill = c }
func (r *Renderer) SetStrokeWidth(w float64)   { r.strokeWidth = w }
func (r *Renderer) SetDash(pattern []float64)  { r.dash = append([]float64{}, pattern...) }
func (r *Renderer) Group(id string)            {}
func (r *Renderer) GroupEnd()                  {}

func (r *Renderer) SetFont(family string, size float64, weight canvas.FontWeight) {
	r.fontFamily = family
	r.fontSize = size
	r.fontWeight = weight
}

// --- Coordinate validation ---

func validCoord(values ...float64) bool {
	for _, v := range values {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return false
		}
	}
	return true
}

// --- Alpha compositing ---

// blendOver composites src over dst using Porter-Duff "over" operator.
func blendOver(dst, src color.RGBA) color.RGBA {
	if src.A == 255 {
		return src
	}
	if src.A == 0 {
		return dst
	}
	sa := uint32(src.A)
	da := uint32(dst.A)
	invSa := 255 - sa

	outA := sa + (da*invSa)/255
	if outA == 0 {
		return color.RGBA{}
	}

	outR := (uint32(src.R)*sa + uint32(dst.R)*da*invSa/255) / outA
	outG := (uint32(src.G)*sa + uint32(dst.G)*da*invSa/255) / outA
	outB := (uint32(src.B)*sa + uint32(dst.B)*da*invSa/255) / outA

	return color.RGBA{R: uint8(outR), G: uint8(outG), B: uint8(outB), A: uint8(outA)}
}

// setPixelBlend sets a pixel with alpha blending. Coordinates are physical pixels.
func (r *Renderer) setPixelBlend(x, y int, c color.Color) {
	pw, ph := r.w*r.dpi, r.h*r.dpi
	if x < 0 || y < 0 || x >= pw || y >= ph {
		return
	}
	src := toRGBA(c)
	dst := r.img.RGBAAt(x, y)
	r.img.SetRGBA(x, y, blendOver(dst, src))
}

// setPixelAA sets a pixel with alpha-adjusted color. Coordinates are physical pixels.
func (r *Renderer) setPixelAA(x, y int, c color.Color, alpha float64) {
	pw, ph := r.w*r.dpi, r.h*r.dpi
	if x < 0 || y < 0 || x >= pw || y >= ph || alpha <= 0 {
		return
	}
	if alpha > 1 {
		alpha = 1
	}
	src := toRGBA(c)
	src.A = uint8(float64(src.A) * alpha)
	dst := r.img.RGBAAt(x, y)
	r.img.SetRGBA(x, y, blendOver(dst, src))
}

func toRGBA(c color.Color) color.RGBA {
	if c == nil {
		return color.RGBA{}
	}
	if rgba, ok := c.(color.RGBA); ok {
		return rgba
	}
	r, g, b, a := c.RGBA()
	return color.RGBA{R: uint8(r >> 8), G: uint8(g >> 8), B: uint8(b >> 8), A: uint8(a >> 8)}
}

// --- Primitives ---

// Line draws a line using Wu's anti-aliased algorithm.
func (r *Renderer) Line(x1, y1, x2, y2 float64) {
	if !validCoord(x1, y1, x2, y2) {
		return
	}
	if r.stroke == nil {
		return
	}
	r.linePhysical(r.s(x1), r.s(y1), r.s(x2), r.s(y2), r.stroke, r.strokeWidth*float64(r.dpi))
}

// linePhysical draws in physical pixel coordinates. Used internally.
func (r *Renderer) linePhysical(x1, y1, x2, y2 float64, c color.Color, width float64) {
	// Wu's anti-aliased line algorithm
	steep := math.Abs(y2-y1) > math.Abs(x2-x1)
	if steep {
		x1, y1 = y1, x1
		x2, y2 = y2, x2
	}
	if x1 > x2 {
		x1, x2 = x2, x1
		y1, y2 = y2, y1
	}

	dx := x2 - x1
	dy := y2 - y1
	gradient := 0.0
	if dx != 0 {
		gradient = dy / dx
	}

	// First endpoint
	xEnd := math.Round(x1)
	yEnd := y1 + gradient*(xEnd-x1)
	xGap := 1 - fpart(x1+0.5)
	xPx1 := int(xEnd)
	yPx1 := int(math.Floor(yEnd))
	if steep {
		r.setPixelAA(yPx1, xPx1, c, (1-fpart(yEnd))*xGap)
		r.setPixelAA(yPx1+1, xPx1, c, fpart(yEnd)*xGap)
	} else {
		r.setPixelAA(xPx1, yPx1, c, (1-fpart(yEnd))*xGap)
		r.setPixelAA(xPx1, yPx1+1, c, fpart(yEnd)*xGap)
	}
	intery := yEnd + gradient

	// Second endpoint
	xEnd = math.Round(x2)
	yEnd = y2 + gradient*(xEnd-x2)
	xGap = fpart(x2 + 0.5)
	xPx2 := int(xEnd)
	yPx2 := int(math.Floor(yEnd))
	if steep {
		r.setPixelAA(yPx2, xPx2, c, (1-fpart(yEnd))*xGap)
		r.setPixelAA(yPx2+1, xPx2, c, fpart(yEnd)*xGap)
	} else {
		r.setPixelAA(xPx2, yPx2, c, (1-fpart(yEnd))*xGap)
		r.setPixelAA(xPx2, yPx2+1, c, fpart(yEnd)*xGap)
	}

	// Main loop
	for x := xPx1 + 1; x < xPx2; x++ {
		iy := int(math.Floor(intery))
		if steep {
			r.setPixelAA(iy, x, c, 1-fpart(intery))
			r.setPixelAA(iy+1, x, c, fpart(intery))
		} else {
			r.setPixelAA(x, iy, c, 1-fpart(intery))
			r.setPixelAA(x, iy+1, c, fpart(intery))
		}
		intery += gradient
	}

	// For thick lines, draw additional parallel lines
	if width > 1.5 {
		hw := width / 2
		for off := 1.0; off <= hw; off++ {
			if steep {
				r.linePhysical(y1-off, x1, y2-off, x2, c, 1)
				r.linePhysical(y1+off, x1, y2+off, x2, c, 1)
			} else {
				r.linePhysical(x1, y1-off, x2, y2-off, c, 1)
				r.linePhysical(x1, y1+off, x2, y2+off, c, 1)
			}
		}
	}
}

// Rect draws a rectangle.
func (r *Renderer) Rect(x, y, w, h float64) {
	if !validCoord(x, y, w, h) {
		return
	}
	ix, iy := int(math.Round(r.s(x))), int(math.Round(r.s(y)))
	iw, ih := int(math.Round(r.s(w))), int(math.Round(r.s(h)))

	// Fill
	if r.fill != nil {
		for py := iy; py < iy+ih; py++ {
			for px := ix; px < ix+iw; px++ {
				r.setPixelBlend(px, py, r.fill)
			}
		}
	}

	// Stroke
	if r.stroke != nil && r.strokeWidth > 0 {
		sw := int(math.Max(1, math.Round(r.strokeWidth*float64(r.dpi))))
		for s := 0; s < sw; s++ {
			// Top and bottom edges
			for px := ix; px < ix+iw; px++ {
				r.setPixelBlend(px, iy+s, r.stroke)
				r.setPixelBlend(px, iy+ih-1-s, r.stroke)
			}
			// Left and right edges
			for py := iy; py < iy+ih; py++ {
				r.setPixelBlend(ix+s, py, r.stroke)
				r.setPixelBlend(ix+iw-1-s, py, r.stroke)
			}
		}
	}
}

// Circle draws a circle using the midpoint algorithm with anti-aliasing.
func (r *Renderer) Circle(cx, cy, radius float64) {
	if !validCoord(cx, cy, radius) {
		return
	}
	r.Ellipse(cx, cy, radius, radius)
}

// Ellipse draws an ellipse.
func (r *Renderer) Ellipse(cx, cy, rx, ry float64) {
	if !validCoord(cx, cy, rx, ry) {
		return
	}
	icx, icy := int(math.Round(r.s(cx))), int(math.Round(r.s(cy)))
	irx, iry := int(math.Round(r.s(rx))), int(math.Round(r.s(ry)))

	// Fill using scanline
	if r.fill != nil {
		for dy := -iry; dy <= iry; dy++ {
			// x² / rx² + y² / ry² = 1  →  x = rx * sqrt(1 - y²/ry²)
			t := 1 - float64(dy*dy)/float64(iry*iry)
			if t < 0 {
				t = 0
			}
			halfW := int(float64(irx) * math.Sqrt(t))
			for dx := -halfW; dx <= halfW; dx++ {
				r.setPixelBlend(icx+dx, icy+dy, r.fill)
			}
		}
	}

	// Stroke outline using parametric sampling (physical coords)
	if r.stroke != nil && r.strokeWidth > 0 {
		prx, pry := r.s(rx), r.s(ry)
		pcx, pcy := r.s(cx), r.s(cy)
		steps := int(math.Max(60, (prx+pry)*2))
		for i := 0; i < steps; i++ {
			angle := float64(i) * 2 * math.Pi / float64(steps)
			px := pcx + prx*math.Cos(angle)
			py := pcy + pry*math.Sin(angle)
			r.setPixelAA(int(math.Round(px)), int(math.Round(py)), r.stroke, 1)
		}
	}
}

// Text renders text using the embedded bitmap font.
func (r *Renderer) Text(x, y float64, text string, anchor canvas.TextAnchor) {
	if !validCoord(x, y) || text == "" {
		return
	}
	c := r.stroke
	if c == nil {
		c = color.Black
	}

	// Scale font size by DPI
	physFontSize := r.fontSize * float64(r.dpi)
	scale := int(math.Max(1, math.Round(physFontSize/float64(glyphHeight()))))
	charW := glyphWidth() * scale
	charH := glyphHeight() * scale
	totalW := len([]rune(text)) * (charW + scale) // +scale for spacing

	// Adjust for anchor (scale to physical pixels)
	ix := int(math.Round(r.s(x)))
	iy := int(math.Round(r.s(y))) - charH // baseline adjustment
	switch anchor {
	case canvas.AnchorMiddle:
		ix -= totalW / 2
	case canvas.AnchorEnd:
		ix -= totalW
	}

	for _, ch := range text {
		glyph, ok := glyphData(ch)
		if !ok {
			ix += charW + scale
			continue
		}
		r.drawGlyph(ix, iy, glyph, scale, c)
		// Bold: draw again offset by 1 pixel
		if r.fontWeight == canvas.WeightBold {
			r.drawGlyph(ix+1, iy, glyph, scale, c)
		}
		ix += charW + scale
	}
}

// RotatedText draws text rotated by angleDeg degrees around (x, y).
// For the bitmap PNG renderer, characters are placed along the rotated
// direction using simple trigonometric positioning.
func (r *Renderer) RotatedText(x, y float64, text string, anchor canvas.TextAnchor, angleDeg float64) {
	if !validCoord(x, y) || text == "" {
		return
	}
	c := r.stroke
	if c == nil {
		c = color.Black
	}

	physFontSize := r.fontSize * float64(r.dpi)
	sc := int(math.Max(1, math.Round(physFontSize/float64(glyphHeight()))))
	charW := glyphWidth() * sc
	charH := glyphHeight() * sc
	totalW := len([]rune(text)) * (charW + sc)

	rad := angleDeg * math.Pi / 180.0
	cosA := math.Cos(rad)
	sinA := math.Sin(rad)

	// Anchor offset along the rotated direction
	var offsetX, offsetY float64
	switch anchor {
	case canvas.AnchorMiddle:
		offsetX = -float64(totalW) / 2 * cosA
		offsetY = -float64(totalW) / 2 * sinA
	case canvas.AnchorEnd:
		offsetX = -float64(totalW) * cosA
		offsetY = -float64(totalW) * sinA
	}

	px := r.s(x) + offsetX
	py := r.s(y) + offsetY - float64(charH)*cosA

	for _, ch := range text {
		glyph, ok := glyphData(ch)
		if !ok {
			px += float64(charW+sc) * cosA
			py += float64(charW+sc) * sinA
			continue
		}
		// Draw glyph with rotation: each pixel (col, row) maps to rotated position
		for row := 0; row < 7; row++ {
			bits := glyph[row]
			for col := 0; col < 5; col++ {
				if bits&(0x80>>uint(col)) != 0 {
					for sy := 0; sy < sc; sy++ {
						for sx := 0; sx < sc; sx++ {
							lx := float64(col*sc + sx)
							ly := float64(row*sc + sy)
							rx := px + lx*cosA - ly*sinA
							ry := py + lx*sinA + ly*cosA
							r.setPixelBlend(int(math.Round(rx)), int(math.Round(ry)), c)
						}
					}
				}
			}
		}
		px += float64(charW+sc) * cosA
		py += float64(charW+sc) * sinA
	}
}

func (r *Renderer) drawGlyph(ox, oy int, glyph [7]uint8, scale int, c color.Color) {
	for row := 0; row < 7; row++ {
		bits := glyph[row]
		for col := 0; col < 5; col++ {
			if bits&(0x80>>uint(col)) != 0 {
				// Scale up
				for sy := 0; sy < scale; sy++ {
					for sx := 0; sx < scale; sx++ {
						r.setPixelBlend(ox+col*scale+sx, oy+row*scale+sy, c)
					}
				}
			}
		}
	}
}

// Path draws a polyline or polygon.
func (r *Renderer) Path(points []canvas.Point, closed bool) {
	if len(points) < 2 {
		return
	}
	if r.stroke == nil {
		return
	}
	sw := r.strokeWidth * float64(r.dpi)
	for i := 1; i < len(points); i++ {
		r.linePhysical(r.s(points[i-1].X), r.s(points[i-1].Y),
			r.s(points[i].X), r.s(points[i].Y), r.stroke, sw)
	}
	if closed && len(points) > 2 {
		r.linePhysical(r.s(points[len(points)-1].X), r.s(points[len(points)-1].Y),
			r.s(points[0].X), r.s(points[0].Y), r.stroke, sw)
	}
}

// Polygon draws a filled polygon using scanline fill.
func (r *Renderer) Polygon(points []canvas.Point) {
	if len(points) < 3 {
		return
	}

	// Scale points to physical pixels
	scaled := make([]canvas.Point, len(points))
	for i, p := range points {
		scaled[i] = canvas.Point{X: r.s(p.X), Y: r.s(p.Y)}
	}

	// Find bounding box (physical)
	minY, maxY := scaled[0].Y, scaled[0].Y
	for _, p := range scaled[1:] {
		if p.Y < minY {
			minY = p.Y
		}
		if p.Y > maxY {
			maxY = p.Y
		}
	}

	// Scanline fill
	if r.fill != nil {
		for y := int(math.Floor(minY)); y <= int(math.Ceil(maxY)); y++ {
			fy := float64(y) + 0.5
			var xIntersections []float64
			n := len(scaled)
			for i := 0; i < n; i++ {
				j := (i + 1) % n
				y1, y2 := scaled[i].Y, scaled[j].Y
				if y1 == y2 {
					continue
				}
				if fy < math.Min(y1, y2) || fy >= math.Max(y1, y2) {
					continue
				}
				x := scaled[i].X + (fy-y1)*(scaled[j].X-scaled[i].X)/(y2-y1)
				xIntersections = append(xIntersections, x)
			}
			// Sort intersections
			for i := 0; i < len(xIntersections)-1; i++ {
				for j := i + 1; j < len(xIntersections); j++ {
					if xIntersections[j] < xIntersections[i] {
						xIntersections[i], xIntersections[j] = xIntersections[j], xIntersections[i]
					}
				}
			}
			// Fill between pairs
			for i := 0; i+1 < len(xIntersections); i += 2 {
				x1 := int(math.Ceil(xIntersections[i]))
				x2 := int(math.Floor(xIntersections[i+1]))
				for x := x1; x <= x2; x++ {
					r.setPixelBlend(x, y, r.fill)
				}
			}
		}
	}

	// Stroke outline (already in physical coords via scaled)
	if r.stroke != nil && r.strokeWidth > 0 {
		sw := r.strokeWidth * float64(r.dpi)
		for i := 0; i < len(scaled); i++ {
			j := (i + 1) % len(scaled)
			r.linePhysical(scaled[i].X, scaled[i].Y, scaled[j].X, scaled[j].Y, r.stroke, sw)
		}
	}
}

// Arc draws an arc from startAngle to endAngle.
func (r *Renderer) Arc(cx, cy, radius, startAngle, endAngle float64) {
	if !validCoord(cx, cy, radius, startAngle, endAngle) {
		return
	}
	c := r.stroke
	if c == nil {
		return
	}
	pcx, pcy, pr := r.s(cx), r.s(cy), r.s(radius)
	steps := int(math.Max(60, pr*math.Abs(endAngle-startAngle)))
	for i := 0; i <= steps; i++ {
		angle := startAngle + float64(i)*(endAngle-startAngle)/float64(steps)
		px := pcx + pr*math.Cos(angle)
		py := pcy + pr*math.Sin(angle)
		r.setPixelAA(int(math.Round(px)), int(math.Round(py)), c, 1)
	}
}

// Sector draws a filled sector (pie wedge) or annular sector.
func (r *Renderer) Sector(cx, cy, innerRadius, outerRadius, startAngle, endAngle float64) {
	if !validCoord(cx, cy, innerRadius, outerRadius, startAngle, endAngle) {
		return
	}

	// Approximate sector as a polygon for filling
	steps := int(math.Max(60, r.s(outerRadius)*math.Abs(endAngle-startAngle)))
	var points []canvas.Point

	if innerRadius <= 0 {
		// Pie sector: center + outer arc
		points = append(points, canvas.Point{X: cx, Y: cy})
		for i := 0; i <= steps; i++ {
			angle := startAngle + float64(i)*(endAngle-startAngle)/float64(steps)
			points = append(points, canvas.Point{
				X: cx + outerRadius*math.Cos(angle),
				Y: cy - outerRadius*math.Sin(angle),
			})
		}
	} else {
		// Annular sector: outer arc forward + inner arc backward
		for i := 0; i <= steps; i++ {
			angle := startAngle + float64(i)*(endAngle-startAngle)/float64(steps)
			points = append(points, canvas.Point{
				X: cx + outerRadius*math.Cos(angle),
				Y: cy - outerRadius*math.Sin(angle),
			})
		}
		for i := steps; i >= 0; i-- {
			angle := startAngle + float64(i)*(endAngle-startAngle)/float64(steps)
			points = append(points, canvas.Point{
				X: cx + innerRadius*math.Cos(angle),
				Y: cy - innerRadius*math.Sin(angle),
			})
		}
	}

	r.Polygon(points)
}

// --- Helpers ---

func fpart(x float64) float64 {
	return x - math.Floor(x)
}

// bytesBuffer is a simple in-memory buffer for PNG encoding.
type bytesBuffer struct {
	data []byte
}

func (b *bytesBuffer) Write(p []byte) (int, error) {
	b.data = append(b.data, p...)
	return len(p), nil
}

func (b *bytesBuffer) Bytes() []byte {
	return b.data
}
