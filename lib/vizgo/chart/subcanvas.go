package chart

import (
	"image/color"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
)

// SubCanvas wraps a Canvas, translating all coordinates by an offset
// and reporting custom dimensions. Used by Figure to position charts
// within grid cells.
type SubCanvas struct {
	parent canvas.Canvas
	ox, oy float64
	w, h   float64
}

func NewSubCanvas(parent canvas.Canvas, ox, oy, w, h float64) *SubCanvas {
	return &SubCanvas{parent: parent, ox: ox, oy: oy, w: w, h: h}
}

func (s *SubCanvas) Line(x1, y1, x2, y2 float64) {
	s.parent.Line(x1+s.ox, y1+s.oy, x2+s.ox, y2+s.oy)
}

func (s *SubCanvas) Rect(x, y, w, h float64) {
	s.parent.Rect(x+s.ox, y+s.oy, w, h)
}

func (s *SubCanvas) Circle(cx, cy, r float64) {
	s.parent.Circle(cx+s.ox, cy+s.oy, r)
}

func (s *SubCanvas) Ellipse(cx, cy, rx, ry float64) {
	s.parent.Ellipse(cx+s.ox, cy+s.oy, rx, ry)
}

func (s *SubCanvas) Text(x, y float64, text string, anchor canvas.TextAnchor) {
	s.parent.Text(x+s.ox, y+s.oy, text, anchor)
}

func (s *SubCanvas) RotatedText(x, y float64, text string, anchor canvas.TextAnchor, angleDeg float64) {
	s.parent.RotatedText(x+s.ox, y+s.oy, text, anchor, angleDeg)
}

func (s *SubCanvas) Path(points []canvas.Point, closed bool) {
	translated := make([]canvas.Point, len(points))
	for i, p := range points {
		translated[i] = canvas.Point{X: p.X + s.ox, Y: p.Y + s.oy}
	}
	s.parent.Path(translated, closed)
}

func (s *SubCanvas) Polygon(points []canvas.Point) {
	translated := make([]canvas.Point, len(points))
	for i, p := range points {
		translated[i] = canvas.Point{X: p.X + s.ox, Y: p.Y + s.oy}
	}
	s.parent.Polygon(translated)
}

func (s *SubCanvas) Arc(cx, cy, r, startAngle, endAngle float64) {
	s.parent.Arc(cx+s.ox, cy+s.oy, r, startAngle, endAngle)
}

func (s *SubCanvas) Sector(cx, cy, innerRadius, outerRadius, startAngle, endAngle float64) {
	s.parent.Sector(cx+s.ox, cy+s.oy, innerRadius, outerRadius, startAngle, endAngle)
}

func (s *SubCanvas) SetColor(c color.Color)     { s.parent.SetColor(c) }
func (s *SubCanvas) SetFillColor(c color.Color) { s.parent.SetFillColor(c) }
func (s *SubCanvas) SetStrokeWidth(w float64)   { s.parent.SetStrokeWidth(w) }
func (s *SubCanvas) SetFont(family string, size float64, weight canvas.FontWeight) {
	s.parent.SetFont(family, size, weight)
}
func (s *SubCanvas) SetDash(pattern []float64) { s.parent.SetDash(pattern) }

func (s *SubCanvas) Group(id string) { s.parent.Group(id) }
func (s *SubCanvas) GroupEnd()       { s.parent.GroupEnd() }

func (s *SubCanvas) Width() float64  { return s.w }
func (s *SubCanvas) Height() float64 { return s.h }

// Compile-time interface assertion
var _ canvas.Canvas = (*SubCanvas)(nil)
