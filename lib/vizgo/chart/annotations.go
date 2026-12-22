package chart

import (
	"image/color"
	"math"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
	"github.com/asymmetric-effort/datascience/lib/vizgo/scale"
	"github.com/asymmetric-effort/datascience/lib/vizgo/svg"
	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

// LegendPosition defines preset legend placement.
type LegendPosition int

const (
	LegendAuto          LegendPosition = iota // least-obstructed quadrant
	LegendTopRight                            // inside plot area, top-right
	LegendTopLeft                             // inside plot area, top-left
	LegendBottomRight                         // inside plot area, bottom-right
	LegendBottomLeft                          // inside plot area, bottom-left
	LegendOutsideRight                        // right of plot area
	LegendOutsideBottom                       // below plot area
)

// LegendConfig configures legend placement.
type LegendConfig struct {
	Position LegendPosition
	X, Y     float64 // explicit pixel position (overrides Position if > 0)
	Entries  []LegendEntry
}

// LegendEntry represents a single legend item.
type LegendEntry struct {
	Label string
	Color color.Color
}

// textAnnotation represents a text label at a data position.
type textAnnotation struct {
	text       string
	x, y       float64 // data coordinates
	offsetX    float64 // pixel offset
	offsetY    float64
	anchor     canvas.TextAnchor
	color      color.Color
	fontSize   float64
	background color.Color // nil = no background box
}

// hlineAnnotation is a horizontal reference line.
type hlineAnnotation struct {
	y     float64 // data coordinate
	color color.Color
	width float64
	dash  []float64
	label string
}

// vlineAnnotation is a vertical reference line.
type vlineAnnotation struct {
	x     float64 // data coordinate
	color color.Color
	width float64
	dash  []float64
	label string
}

// arrowAnnotation draws an arrow between two data positions.
type arrowAnnotation struct {
	x1, y1, x2, y2 float64 // data coordinates
	color          color.Color
	width          float64
	headSize       float64
}

// bandAnnotation is a horizontal shaded band.
type bandAnnotation struct {
	yMin, yMax float64 // data coordinates
	color      color.Color
	label      string
}

// AnnotatedChart wraps a Renderable with annotation overlays.
type AnnotatedChart struct {
	base   canvas.Renderable
	config annotatedConfig
	anns   []textAnnotation
	hlines []hlineAnnotation
	vlines []vlineAnnotation
	arrows []arrowAnnotation
	bands  []bandAnnotation
	legend *LegendConfig
}

type annotatedConfig struct {
	Theme  theme.Theme
	Width  float64
	Height float64
	// Data bounds for coordinate transformation
	XMin, XMax float64
	YMin, YMax float64
}

// NewAnnotatedChart wraps a Renderable with data bounds for coordinate mapping.
func NewAnnotatedChart(base canvas.Renderable, xMin, xMax, yMin, yMax float64) *AnnotatedChart {
	return &AnnotatedChart{
		base: base,
		config: annotatedConfig{
			Theme:  theme.Dark,
			Width:  1200,
			Height: 800,
			XMin:   xMin,
			XMax:   xMax,
			YMin:   yMin,
			YMax:   yMax,
		},
	}
}

// Chainable configuration

func (a *AnnotatedChart) WithTheme(t theme.Theme) *AnnotatedChart { a.config.Theme = t; return a }
func (a *AnnotatedChart) WithWidth(w float64) *AnnotatedChart     { a.config.Width = w; return a }
func (a *AnnotatedChart) WithHeight(h float64) *AnnotatedChart    { a.config.Height = h; return a }

// AddAnnotation adds a text annotation at data coordinates.
func (a *AnnotatedChart) AddAnnotation(text string, x, y float64, opts ...func(*textAnnotation)) *AnnotatedChart {
	ann := textAnnotation{
		text:   text,
		x:      x,
		y:      y,
		anchor: canvas.AnchorStart,
	}
	for _, opt := range opts {
		opt(&ann)
	}
	a.anns = append(a.anns, ann)
	return a
}

// Annotation option functions

func WithOffset(dx, dy float64) func(*textAnnotation) {
	return func(a *textAnnotation) {
		a.offsetX = dx
		a.offsetY = dy
	}
}

func WithAnnotationColor(c color.Color) func(*textAnnotation) {
	return func(a *textAnnotation) { a.color = c }
}

func WithAnnotationFontSize(s float64) func(*textAnnotation) {
	return func(a *textAnnotation) { a.fontSize = s }
}

func WithAnnotationAnchor(anchor canvas.TextAnchor) func(*textAnnotation) {
	return func(a *textAnnotation) { a.anchor = anchor }
}

func WithBackground(c color.Color) func(*textAnnotation) {
	return func(a *textAnnotation) { a.background = c }
}

// AddHLine adds a horizontal reference line at a data y-coordinate.
func (a *AnnotatedChart) AddHLine(y float64, opts ...func(*hlineAnnotation)) *AnnotatedChart {
	hl := hlineAnnotation{y: y, width: 1}
	for _, opt := range opts {
		opt(&hl)
	}
	a.hlines = append(a.hlines, hl)
	return a
}

// HLine option functions

func WithLineColor(c color.Color) func(*hlineAnnotation) {
	return func(h *hlineAnnotation) { h.color = c }
}

func WithLineDash(pattern []float64) func(*hlineAnnotation) {
	return func(h *hlineAnnotation) { h.dash = pattern }
}

func WithLineWidth(w float64) func(*hlineAnnotation) {
	return func(h *hlineAnnotation) { h.width = w }
}

func WithLineLabel(l string) func(*hlineAnnotation) {
	return func(h *hlineAnnotation) { h.label = l }
}

// AddVLine adds a vertical reference line at a data x-coordinate.
func (a *AnnotatedChart) AddVLine(x float64, opts ...func(*vlineAnnotation)) *AnnotatedChart {
	vl := vlineAnnotation{x: x, width: 1}
	for _, opt := range opts {
		opt(&vl)
	}
	a.vlines = append(a.vlines, vl)
	return a
}

// VLine option functions

func WithVLineColor(c color.Color) func(*vlineAnnotation) {
	return func(v *vlineAnnotation) { v.color = c }
}

func WithVLineDash(pattern []float64) func(*vlineAnnotation) {
	return func(v *vlineAnnotation) { v.dash = pattern }
}

func WithVLineWidth(w float64) func(*vlineAnnotation) {
	return func(v *vlineAnnotation) { v.width = w }
}

func WithVLineLabel(l string) func(*vlineAnnotation) {
	return func(v *vlineAnnotation) { v.label = l }
}

// AddArrow adds an arrow from (x1,y1) to (x2,y2) in data coordinates.
func (a *AnnotatedChart) AddArrow(x1, y1, x2, y2 float64, opts ...func(*arrowAnnotation)) *AnnotatedChart {
	ar := arrowAnnotation{
		x1: x1, y1: y1, x2: x2, y2: y2,
		width: 1.5, headSize: 8,
	}
	for _, opt := range opts {
		opt(&ar)
	}
	a.arrows = append(a.arrows, ar)
	return a
}

// Arrow option functions

func WithArrowColor(c color.Color) func(*arrowAnnotation) {
	return func(ar *arrowAnnotation) { ar.color = c }
}

func WithArrowWidth(w float64) func(*arrowAnnotation) {
	return func(ar *arrowAnnotation) { ar.width = w }
}

func WithArrowHeadSize(s float64) func(*arrowAnnotation) {
	return func(ar *arrowAnnotation) { ar.headSize = s }
}

// AddBand adds a horizontal shaded band between yMin and yMax.
func (a *AnnotatedChart) AddBand(yMin, yMax float64, opts ...func(*bandAnnotation)) *AnnotatedChart {
	b := bandAnnotation{yMin: yMin, yMax: yMax}
	for _, opt := range opts {
		opt(&b)
	}
	a.bands = append(a.bands, b)
	return a
}

// Band option functions

func WithBandColor(c color.Color) func(*bandAnnotation) {
	return func(b *bandAnnotation) { b.color = c }
}

func WithBandLabel(l string) func(*bandAnnotation) {
	return func(b *bandAnnotation) { b.label = l }
}

// WithLegend configures the legend.
func (a *AnnotatedChart) WithLegend(cfg LegendConfig) *AnnotatedChart {
	a.legend = &cfg
	return a
}

// LegendAt sets the legend to an explicit pixel position.
func (a *AnnotatedChart) LegendAt(x, y float64) *AnnotatedChart {
	if a.legend == nil {
		a.legend = &LegendConfig{}
	}
	a.legend.X = x
	a.legend.Y = y
	return a
}

// SVG renders and returns SVG string.
func (a *AnnotatedChart) SVG() string {
	r := svg.New(a.config.Width, a.config.Height)
	a.Render(r)
	return r.SVG()
}

// SaveSVG renders and saves to file.
func (a *AnnotatedChart) SaveSVG(filename string) error {
	r := svg.New(a.config.Width, a.config.Height)
	a.Render(r)
	return r.SaveSVG(filename)
}

// Render draws the base chart then overlays annotations.
func (a *AnnotatedChart) Render(cv canvas.Canvas) {
	th := a.config.Theme
	m := th.GetMargin()

	// Reserve space for outside legend
	legendReserve := 0.0
	if a.legend != nil && a.legend.Position == LegendOutsideRight {
		legendReserve = 150
	}

	plotW := a.config.Width - m.Left - m.Right - legendReserve
	plotH := a.config.Height - m.Top - m.Bottom
	if a.legend != nil && a.legend.Position == LegendOutsideBottom {
		plotH -= 60
	}

	// Render base chart
	if a.base != nil {
		a.base.Render(cv)
	}

	// Create scales for data→pixel mapping
	xScale := scale.NewLinearScaleNice(a.config.XMin, a.config.XMax, 0, plotW)
	yScale := scale.NewLinearScaleNice(a.config.YMin, a.config.YMax, 0, plotH)

	// Helper to convert data coords to pixel coords
	dataToPixelX := func(x float64) float64 { return m.Left + xScale.Map(x) }
	dataToPixelY := func(y float64) float64 { return m.Top + plotH - yScale.Map(y) }

	// 1. Render bands (behind other annotations)
	for _, b := range a.bands {
		py1 := dataToPixelY(b.yMax)
		py2 := dataToPixelY(b.yMin)
		bandH := py2 - py1
		if bandH < 0 {
			py1, py2 = py2, py1
			bandH = -bandH
		}
		fillColor := b.color
		if fillColor == nil {
			fillColor = color.RGBA{R: 100, G: 100, B: 200, A: 60}
		}
		cv.SetFillColor(fillColor)
		cv.SetColor(fillColor)
		cv.SetStrokeWidth(0)
		cv.Rect(m.Left, py1, plotW, bandH)

		if b.label != "" {
			cv.SetColor(th.TextMuted)
			cv.SetFillColor(nil)
			cv.SetFont(th.FontFamily, th.FontSize-3, canvas.WeightNormal)
			cv.Text(m.Left+plotW+4, py1+bandH/2+4, b.label, canvas.AnchorStart)
		}
	}

	// 2. Render reference lines
	for _, hl := range a.hlines {
		py := dataToPixelY(hl.y)
		lineColor := hl.color
		if lineColor == nil {
			lineColor = th.TextMuted
		}
		cv.SetColor(lineColor)
		cv.SetStrokeWidth(hl.width)
		if len(hl.dash) > 0 {
			cv.SetDash(hl.dash)
		}
		cv.Line(m.Left, py, m.Left+plotW, py)
		cv.SetDash(nil)

		if hl.label != "" {
			cv.SetColor(lineColor)
			cv.SetFillColor(nil)
			cv.SetFont(th.FontFamily, th.FontSize-3, canvas.WeightNormal)
			cv.Text(m.Left+plotW+4, py+4, hl.label, canvas.AnchorStart)
		}
	}

	for _, vl := range a.vlines {
		px := dataToPixelX(vl.x)
		lineColor := vl.color
		if lineColor == nil {
			lineColor = th.TextMuted
		}
		cv.SetColor(lineColor)
		cv.SetStrokeWidth(vl.width)
		if len(vl.dash) > 0 {
			cv.SetDash(vl.dash)
		}
		cv.Line(px, m.Top, px, m.Top+plotH)
		cv.SetDash(nil)

		if vl.label != "" {
			cv.SetColor(lineColor)
			cv.SetFillColor(nil)
			cv.SetFont(th.FontFamily, th.FontSize-3, canvas.WeightNormal)
			cv.Text(px+4, m.Top-4, vl.label, canvas.AnchorStart)
		}
	}

	// 3. Render arrows
	for _, ar := range a.arrows {
		px1 := dataToPixelX(ar.x1)
		py1 := dataToPixelY(ar.y1)
		px2 := dataToPixelX(ar.x2)
		py2 := dataToPixelY(ar.y2)

		arrowColor := ar.color
		if arrowColor == nil {
			arrowColor = th.Foreground
		}
		cv.SetColor(arrowColor)
		cv.SetStrokeWidth(ar.width)
		cv.Line(px1, py1, px2, py2)

		// Draw arrowhead as a small triangle
		angle := math.Atan2(py2-py1, px2-px1)
		hs := ar.headSize
		cv.SetFillColor(arrowColor)
		cv.Polygon([]canvas.Point{
			{X: px2, Y: py2},
			{X: px2 - hs*math.Cos(angle-math.Pi/6), Y: py2 - hs*math.Sin(angle-math.Pi/6)},
			{X: px2 - hs*math.Cos(angle+math.Pi/6), Y: py2 - hs*math.Sin(angle+math.Pi/6)},
		})
	}

	// 4. Render text annotations (highest z-order)
	for _, ann := range a.anns {
		px := dataToPixelX(ann.x) + ann.offsetX
		py := dataToPixelY(ann.y) + ann.offsetY

		fontSize := ann.fontSize
		if fontSize == 0 {
			fontSize = th.FontSize
		}

		// Background box
		if ann.background != nil {
			// Approximate text width (rough: 0.6 * fontSize * len)
			textW := 0.6 * fontSize * float64(len(ann.text))
			textH := fontSize * 1.2
			bgX := px - 2
			if ann.anchor == canvas.AnchorMiddle {
				bgX = px - textW/2 - 2
			} else if ann.anchor == canvas.AnchorEnd {
				bgX = px - textW - 2
			}
			cv.SetFillColor(ann.background)
			cv.SetColor(ann.background)
			cv.SetStrokeWidth(0)
			cv.Rect(bgX, py-textH+2, textW+4, textH+2)
		}

		annColor := ann.color
		if annColor == nil {
			annColor = th.Foreground
		}
		cv.SetColor(annColor)
		cv.SetFillColor(nil)
		cv.SetFont(th.FontFamily, fontSize, canvas.WeightNormal)
		cv.Text(px, py, ann.text, ann.anchor)
	}

	// 5. Render legend
	if a.legend != nil && len(a.legend.Entries) > 0 {
		a.renderLegend(cv, th, m, plotW, plotH)
	}
}

func (a *AnnotatedChart) renderLegend(cv canvas.Canvas, th theme.Theme, m theme.Margin, plotW, plotH float64) {
	entries := a.legend.Entries
	entryH := 20.0
	legendW := 140.0
	legendH := float64(len(entries)) * entryH

	var lx, ly float64

	if a.legend.X > 0 || a.legend.Y > 0 {
		// Explicit pixel position
		lx = a.legend.X
		ly = a.legend.Y
	} else {
		switch a.legend.Position {
		case LegendTopRight:
			lx = m.Left + plotW - legendW - 10
			ly = m.Top + 10
		case LegendTopLeft:
			lx = m.Left + 10
			ly = m.Top + 10
		case LegendBottomRight:
			lx = m.Left + plotW - legendW - 10
			ly = m.Top + plotH - legendH - 10
		case LegendBottomLeft:
			lx = m.Left + 10
			ly = m.Top + plotH - legendH - 10
		case LegendOutsideRight:
			lx = m.Left + plotW + 20
			ly = m.Top + 10
		case LegendOutsideBottom:
			lx = m.Left + 10
			ly = m.Top + plotH + 20
		default: // LegendAuto — pick quadrant with least entries
			lx, ly = a.autoLegendPosition(m, plotW, plotH, legendW, legendH)
		}
	}

	cv.Group("legend")

	// Background box
	cv.SetFillColor(th.Background)
	cv.SetColor(th.GridColor)
	cv.SetStrokeWidth(0.5)
	cv.Rect(lx-4, ly-4, legendW+8, legendH+8)

	cv.SetFont(th.FontFamily, th.FontSize-2, canvas.WeightNormal)
	for i, entry := range entries {
		ey := ly + float64(i)*entryH

		cv.SetFillColor(entry.Color)
		cv.SetColor(entry.Color)
		cv.SetStrokeWidth(0)
		cv.Rect(lx, ey, 14, 14)

		cv.SetColor(th.Foreground)
		cv.SetFillColor(nil)
		cv.Text(lx+20, ey+11, entry.Label, canvas.AnchorStart)
	}

	cv.GroupEnd()
}

// autoLegendPosition picks the quadrant with least annotations.
func (a *AnnotatedChart) autoLegendPosition(m theme.Margin, plotW, plotH, legendW, legendH float64) (float64, float64) {
	midX := (a.config.XMin + a.config.XMax) / 2
	midY := (a.config.YMin + a.config.YMax) / 2

	// Count annotations in each quadrant
	var tl, tr, bl, br int
	for _, ann := range a.anns {
		if ann.x < midX {
			if ann.y >= midY {
				tl++
			} else {
				bl++
			}
		} else {
			if ann.y >= midY {
				tr++
			} else {
				br++
			}
		}
	}

	// Pick quadrant with fewest annotations
	minCount := tl
	bestX := m.Left + 10.0
	bestY := m.Top + 10.0

	if tr < minCount {
		minCount = tr
		bestX = m.Left + plotW - legendW - 10
		bestY = m.Top + 10
	}
	if bl < minCount {
		minCount = bl
		bestX = m.Left + 10
		bestY = m.Top + plotH - legendH - 10
	}
	if br < minCount {
		bestX = m.Left + plotW - legendW - 10
		bestY = m.Top + plotH - legendH - 10
	}

	return bestX, bestY
}
