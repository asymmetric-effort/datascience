// Package canvas defines a format-agnostic drawing interface for vizgo.
// Renderers (SVG, PNG) implement this interface so chart types can draw
// once and output to any format.
package canvas

import "image/color"

// TextAnchor defines horizontal text alignment.
type TextAnchor int

const (
	// AnchorStart aligns text to the start (left).
	AnchorStart TextAnchor = iota
	// AnchorMiddle centers text horizontally.
	AnchorMiddle
	// AnchorEnd aligns text to the end (right).
	AnchorEnd
)

// FontWeight defines text weight.
type FontWeight int

const (
	// WeightNormal is regular text weight.
	WeightNormal FontWeight = iota
	// WeightBold is bold text weight.
	WeightBold
)

// Point represents a 2D coordinate.
type Point struct {
	X, Y float64
}

// Renderable is anything that can draw itself onto a Canvas.
type Renderable interface {
	Render(cv Canvas)
}

// Canvas is the core drawing interface. Renderers implement this to
// produce SVG, PNG, or other output formats. All coordinates are in
// logical pixels.
type Canvas interface {
	// Primitives
	Line(x1, y1, x2, y2 float64)
	Rect(x, y, w, h float64)
	Circle(cx, cy, r float64)
	Ellipse(cx, cy, rx, ry float64)
	Text(x, y float64, text string, anchor TextAnchor)
	// RotatedText draws text rotated by angleDeg degrees around (x, y).
	RotatedText(x, y float64, text string, anchor TextAnchor, angleDeg float64)
	Path(points []Point, closed bool)
	Polygon(points []Point)
	Arc(cx, cy, r, startAngle, endAngle float64)
	// Sector draws a filled sector (pie wedge). Angles in radians.
	// innerRadius=0 → full pie sector; innerRadius>0 → annular (donut) sector.
	Sector(cx, cy, innerRadius, outerRadius, startAngle, endAngle float64)

	// Style state
	SetColor(c color.Color)
	SetFillColor(c color.Color)
	SetStrokeWidth(w float64)
	SetFont(family string, size float64, weight FontWeight)
	SetDash(pattern []float64)

	// Grouping
	Group(id string)
	GroupEnd()

	// Dimensions
	Width() float64
	Height() float64
}
