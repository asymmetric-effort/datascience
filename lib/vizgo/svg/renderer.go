// Package svg implements the canvas.Canvas interface for SVG output.
// It produces valid SVG 1.1 XML as indented, human-readable strings.
package svg

import (
	"fmt"
	"image/color"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
)

// Renderer implements canvas.Canvas and produces SVG output.
type Renderer struct {
	width       float64
	height      float64
	elements    []string
	indent      int
	stroke      string
	fill        string
	strokeWidth float64
	fontFamily  string
	fontSize    float64
	fontWeight  canvas.FontWeight
	dash        []float64
}

// New creates a new SVG Renderer with the given dimensions.
// If width or height is 0, defaults to 1200×800.
func New(width, height float64) *Renderer {
	if width <= 0 {
		width = 1200
	}
	if height <= 0 {
		height = 800
	}
	return &Renderer{
		width:       width,
		height:      height,
		stroke:      "black",
		fill:        "none",
		strokeWidth: 1,
		fontFamily:  "sans-serif",
		fontSize:    14,
		fontWeight:  canvas.WeightNormal,
		indent:      1, // inside the root <svg> element
	}
}

// WithWidth sets the canvas width (chainable).
func (r *Renderer) WithWidth(w float64) *Renderer {
	r.width = w
	return r
}

// WithHeight sets the canvas height (chainable).
func (r *Renderer) WithHeight(h float64) *Renderer {
	r.height = h
	return r
}

// Width returns the canvas width.
func (r *Renderer) Width() float64 { return r.width }

// Height returns the canvas height.
func (r *Renderer) Height() float64 { return r.height }

func (r *Renderer) addElement(s string) {
	prefix := strings.Repeat("  ", r.indent)
	r.elements = append(r.elements, prefix+s)
}

func (r *Renderer) styleAttrs() string {
	attrs := fmt.Sprintf(`stroke="%s" fill="%s" stroke-width="%s"`,
		r.stroke, r.fill, fmtFloat(r.strokeWidth))
	if len(r.dash) > 0 {
		parts := make([]string, len(r.dash))
		for i, d := range r.dash {
			parts[i] = fmtFloat(d)
		}
		attrs += fmt.Sprintf(` stroke-dasharray="%s"`, strings.Join(parts, ","))
	}
	return attrs
}

func (r *Renderer) fontAttrs() string {
	weight := "normal"
	if r.fontWeight == canvas.WeightBold {
		weight = "bold"
	}
	return fmt.Sprintf(`font-family="%s" font-size="%s" font-weight="%s"`,
		xmlEscape(r.fontFamily), fmtFloat(r.fontSize), weight)
}

func isValidCoord(values ...float64) bool {
	for _, v := range values {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return false
		}
	}
	return true
}

// --- Primitives ---

// Line draws a line from (x1,y1) to (x2,y2).
func (r *Renderer) Line(x1, y1, x2, y2 float64) {
	if !isValidCoord(x1, y1, x2, y2) {
		return
	}
	r.addElement(fmt.Sprintf(`<line x1="%s" y1="%s" x2="%s" y2="%s" %s/>`,
		fmtFloat(x1), fmtFloat(y1), fmtFloat(x2), fmtFloat(y2), r.styleAttrs()))
}

// Rect draws a rectangle at (x,y) with width w and height h.
func (r *Renderer) Rect(x, y, w, h float64) {
	if !isValidCoord(x, y, w, h) {
		return
	}
	r.addElement(fmt.Sprintf(`<rect x="%s" y="%s" width="%s" height="%s" %s/>`,
		fmtFloat(x), fmtFloat(y), fmtFloat(w), fmtFloat(h), r.styleAttrs()))
}

// Circle draws a circle at (cx,cy) with radius r.
func (r *Renderer) Circle(cx, cy, radius float64) {
	if !isValidCoord(cx, cy, radius) {
		return
	}
	r.addElement(fmt.Sprintf(`<circle cx="%s" cy="%s" r="%s" %s/>`,
		fmtFloat(cx), fmtFloat(cy), fmtFloat(radius), r.styleAttrs()))
}

// Ellipse draws an ellipse at (cx,cy) with radii rx and ry.
func (r *Renderer) Ellipse(cx, cy, rx, ry float64) {
	if !isValidCoord(cx, cy, rx, ry) {
		return
	}
	r.addElement(fmt.Sprintf(`<ellipse cx="%s" cy="%s" rx="%s" ry="%s" %s/>`,
		fmtFloat(cx), fmtFloat(cy), fmtFloat(rx), fmtFloat(ry), r.styleAttrs()))
}

// Text draws text at (x,y) with the given anchor alignment.
func (r *Renderer) Text(x, y float64, text string, anchor canvas.TextAnchor) {
	if !isValidCoord(x, y) {
		return
	}
	anchorStr := "start"
	switch anchor {
	case canvas.AnchorMiddle:
		anchorStr = "middle"
	case canvas.AnchorEnd:
		anchorStr = "end"
	}
	r.addElement(fmt.Sprintf(`<text x="%s" y="%s" text-anchor="%s" %s %s>%s</text>`,
		fmtFloat(x), fmtFloat(y), anchorStr, r.styleAttrs(), r.fontAttrs(), xmlEscape(text)))
}

// RotatedText draws text rotated by angleDeg degrees around (x, y).
func (r *Renderer) RotatedText(x, y float64, text string, anchor canvas.TextAnchor, angleDeg float64) {
	if !isValidCoord(x, y) {
		return
	}
	anchorStr := "start"
	switch anchor {
	case canvas.AnchorMiddle:
		anchorStr = "middle"
	case canvas.AnchorEnd:
		anchorStr = "end"
	}
	r.addElement(fmt.Sprintf(`<text x="%s" y="%s" text-anchor="%s" transform="rotate(%s,%s,%s)" %s %s>%s</text>`,
		fmtFloat(x), fmtFloat(y), anchorStr, fmtFloat(angleDeg), fmtFloat(x), fmtFloat(y),
		r.styleAttrs(), r.fontAttrs(), xmlEscape(text)))
}

// Path draws a polyline or polygon from a sequence of points.
func (r *Renderer) Path(points []canvas.Point, closed bool) {
	if len(points) == 0 {
		return
	}
	var b strings.Builder
	b.WriteString("M")
	b.WriteString(fmtFloat(points[0].X))
	b.WriteString(",")
	b.WriteString(fmtFloat(points[0].Y))
	for i := 1; i < len(points); i++ {
		b.WriteString(" L")
		b.WriteString(fmtFloat(points[i].X))
		b.WriteString(",")
		b.WriteString(fmtFloat(points[i].Y))
	}
	if closed {
		b.WriteString(" Z")
	}
	r.addElement(fmt.Sprintf(`<path d="%s" %s/>`, b.String(), r.styleAttrs()))
}

// Polygon draws a closed polygon from a sequence of points.
func (r *Renderer) Polygon(points []canvas.Point) {
	if len(points) == 0 {
		return
	}
	parts := make([]string, len(points))
	for i, p := range points {
		parts[i] = fmtFloat(p.X) + "," + fmtFloat(p.Y)
	}
	r.addElement(fmt.Sprintf(`<polygon points="%s" %s/>`,
		strings.Join(parts, " "), r.styleAttrs()))
}

// Arc draws an arc from startAngle to endAngle (in radians) on a circle
// centered at (cx,cy) with radius r. Uses SVG path arc commands.
func (r *Renderer) Arc(cx, cy, radius, startAngle, endAngle float64) {
	if !isValidCoord(cx, cy, radius, startAngle, endAngle) {
		return
	}
	x1 := cx + radius*math.Cos(startAngle)
	y1 := cy + radius*math.Sin(startAngle)
	x2 := cx + radius*math.Cos(endAngle)
	y2 := cy + radius*math.Sin(endAngle)

	sweep := endAngle - startAngle
	largeArc := 0
	if math.Abs(sweep) > math.Pi {
		largeArc = 1
	}
	sweepFlag := 1
	if sweep < 0 {
		sweepFlag = 0
	}

	d := fmt.Sprintf("M%s,%s A%s,%s 0 %d,%d %s,%s",
		fmtFloat(x1), fmtFloat(y1),
		fmtFloat(radius), fmtFloat(radius),
		largeArc, sweepFlag,
		fmtFloat(x2), fmtFloat(y2))

	r.addElement(fmt.Sprintf(`<path d="%s" %s/>`, d, r.styleAttrs()))
}

// Sector draws a filled sector (pie wedge) or annular sector (donut wedge).
// Angles are in radians. innerRadius=0 gives a pie slice.
func (r *Renderer) Sector(cx, cy, innerRadius, outerRadius, startAngle, endAngle float64) {
	if !isValidCoord(cx, cy, innerRadius, outerRadius, startAngle, endAngle) {
		return
	}

	// Outer arc endpoints
	ox1 := cx + outerRadius*math.Cos(startAngle)
	oy1 := cy - outerRadius*math.Sin(startAngle)
	ox2 := cx + outerRadius*math.Cos(endAngle)
	oy2 := cy - outerRadius*math.Sin(endAngle)

	sweep := endAngle - startAngle
	largeArc := 0
	if math.Abs(sweep) > math.Pi {
		largeArc = 1
	}

	var d string
	if innerRadius <= 0 {
		// Pie sector: center → outer start → arc → close
		d = fmt.Sprintf("M%s,%s L%s,%s A%s,%s 0 %d,0 %s,%s Z",
			fmtFloat(cx), fmtFloat(cy),
			fmtFloat(ox1), fmtFloat(oy1),
			fmtFloat(outerRadius), fmtFloat(outerRadius),
			largeArc,
			fmtFloat(ox2), fmtFloat(oy2))
	} else {
		// Annular (donut) sector: outer arc CW then inner arc CCW
		ix1 := cx + innerRadius*math.Cos(startAngle)
		iy1 := cy - innerRadius*math.Sin(startAngle)
		ix2 := cx + innerRadius*math.Cos(endAngle)
		iy2 := cy - innerRadius*math.Sin(endAngle)

		d = fmt.Sprintf("M%s,%s A%s,%s 0 %d,0 %s,%s L%s,%s A%s,%s 0 %d,1 %s,%s Z",
			fmtFloat(ox1), fmtFloat(oy1),
			fmtFloat(outerRadius), fmtFloat(outerRadius),
			largeArc,
			fmtFloat(ox2), fmtFloat(oy2),
			fmtFloat(ix2), fmtFloat(iy2),
			fmtFloat(innerRadius), fmtFloat(innerRadius),
			largeArc,
			fmtFloat(ix1), fmtFloat(iy1))
	}

	r.addElement(fmt.Sprintf(`<path d="%s" %s/>`, d, r.styleAttrs()))
}

// --- Style state ---

// SetColor sets the stroke color for subsequent elements.
func (r *Renderer) SetColor(c color.Color) {
	r.stroke = colorToSVG(c)
}

// SetFillColor sets the fill color for subsequent elements.
func (r *Renderer) SetFillColor(c color.Color) {
	r.fill = colorToSVG(c)
}

// SetStrokeWidth sets the stroke width for subsequent elements.
func (r *Renderer) SetStrokeWidth(w float64) {
	r.strokeWidth = w
}

// SetFont sets the font for subsequent text elements.
func (r *Renderer) SetFont(family string, size float64, weight canvas.FontWeight) {
	r.fontFamily = family
	r.fontSize = size
	r.fontWeight = weight
}

// SetDash sets the dash pattern for subsequent elements.
func (r *Renderer) SetDash(pattern []float64) {
	r.dash = make([]float64, len(pattern))
	copy(r.dash, pattern)
}

// --- Grouping ---

// Group begins a named SVG group with an identifying comment.
func (r *Renderer) Group(id string) {
	r.addElement(fmt.Sprintf(`<!-- %s -->`, xmlEscape(id)))
	r.addElement(fmt.Sprintf(`<g id="%s">`, xmlEscape(id)))
	r.indent++
}

// GroupEnd closes the current SVG group.
func (r *Renderer) GroupEnd() {
	if r.indent > 1 {
		r.indent--
	}
	r.addElement(`</g>`)
}

// --- Output ---

// SVG returns the complete SVG document as a string.
func (r *Renderer) SVG() string {
	var b strings.Builder
	b.WriteString(`<?xml version="1.0" encoding="UTF-8"?>` + "\n")
	b.WriteString(fmt.Sprintf(`<svg xmlns="http://www.w3.org/2000/svg" width="%s" height="%s" viewBox="0 0 %s %s">`+"\n",
		fmtFloat(r.width), fmtFloat(r.height), fmtFloat(r.width), fmtFloat(r.height)))
	for _, elem := range r.elements {
		b.WriteString(elem)
		b.WriteString("\n")
	}
	b.WriteString("</svg>\n")
	return b.String()
}

// WriteSVG writes the SVG document to a writer.
func (r *Renderer) WriteSVG(w io.Writer) error {
	_, err := w.Write([]byte(r.SVG()))
	return err
}

// SaveSVG writes the SVG document to a file.
func (r *Renderer) SaveSVG(filename string) error {
	filename = filepath.Clean(filename)
	dir := filepath.Dir(filename)
	if dir != "." {
		if err := os.MkdirAll(dir, 0755); err != nil {
			return err
		}
	}
	return os.WriteFile(filename, []byte(r.SVG()), 0644)
}

// --- Helpers ---

func colorToSVG(c color.Color) string {
	if c == nil {
		return "none"
	}
	r, g, b, a := c.RGBA()
	ri, gi, bi := int(r>>8), int(g>>8), int(b>>8)
	if a < 0xFFFF {
		ai := float64(a) / 65535.0
		return fmt.Sprintf("rgba(%d,%d,%d,%.2f)", ri, gi, bi, ai)
	}
	return fmt.Sprintf("rgb(%d,%d,%d)", ri, gi, bi)
}

func xmlEscape(s string) string {
	s = strings.ReplaceAll(s, "&", "&amp;")
	s = strings.ReplaceAll(s, "<", "&lt;")
	s = strings.ReplaceAll(s, ">", "&gt;")
	s = strings.ReplaceAll(s, `"`, "&quot;")
	s = strings.ReplaceAll(s, "'", "&apos;")
	return s
}

func fmtFloat(v float64) string {
	if v == math.Trunc(v) && !math.IsInf(v, 0) {
		return fmt.Sprintf("%d", int(v))
	}
	s := fmt.Sprintf("%.2f", v)
	// Trim trailing zeros after decimal
	if strings.Contains(s, ".") {
		s = strings.TrimRight(s, "0")
		s = strings.TrimRight(s, ".")
	}
	return s
}
