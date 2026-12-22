package chart

import (
	"image/color"
	"math"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
	vizcolor "github.com/asymmetric-effort/datascience/lib/vizgo/color"
	"github.com/asymmetric-effort/datascience/lib/vizgo/scale"
	"github.com/asymmetric-effort/datascience/lib/vizgo/svg"
	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

// ScatterConfig holds configuration for a scatter plot.
type ScatterConfig struct {
	Title      string
	XLabel     string
	YLabel     string
	Grid       bool
	Theme      theme.Theme
	Width      float64
	Height     float64
	PointSize  float64               // default point radius (0 = use theme)
	Color      color.Color           // point color (nil = use theme)
	SizeVar    []float64             // optional: map point size from this variable
	ColorVar   []float64             // optional: map point color from this variable
	ColorScale *vizcolor.LinearScale // color scale for ColorVar
}

// ScatterPlot renders x/y data as a scatter of circles.
type ScatterPlot struct {
	x      []float64
	y      []float64
	config ScatterConfig
}

// NewScatterPlot creates a new scatter plot.
func NewScatterPlot(x, y []float64) *ScatterPlot {
	return &ScatterPlot{
		x: x, y: y,
		config: ScatterConfig{
			Theme:  theme.Dark,
			Width:  1200,
			Height: 800,
		},
	}
}

// Chainable configuration

func (s *ScatterPlot) WithTitle(t string) *ScatterPlot       { s.config.Title = t; return s }
func (s *ScatterPlot) WithXLabel(l string) *ScatterPlot      { s.config.XLabel = l; return s }
func (s *ScatterPlot) WithYLabel(l string) *ScatterPlot      { s.config.YLabel = l; return s }
func (s *ScatterPlot) WithGrid(g bool) *ScatterPlot          { s.config.Grid = g; return s }
func (s *ScatterPlot) WithTheme(t theme.Theme) *ScatterPlot  { s.config.Theme = t; return s }
func (s *ScatterPlot) WithWidth(w float64) *ScatterPlot      { s.config.Width = w; return s }
func (s *ScatterPlot) WithHeight(h float64) *ScatterPlot     { s.config.Height = h; return s }
func (s *ScatterPlot) WithPointSize(r float64) *ScatterPlot  { s.config.PointSize = r; return s }
func (s *ScatterPlot) WithColor(c color.Color) *ScatterPlot  { s.config.Color = c; return s }
func (s *ScatterPlot) WithSizeVar(v []float64) *ScatterPlot  { s.config.SizeVar = v; return s }
func (s *ScatterPlot) WithColorVar(v []float64) *ScatterPlot { s.config.ColorVar = v; return s }
func (s *ScatterPlot) WithColorScale(cs *vizcolor.LinearScale) *ScatterPlot {
	s.config.ColorScale = cs
	return s
}

// SVG renders and returns the SVG string.
func (s *ScatterPlot) SVG() string {
	r := svg.New(s.config.Width, s.config.Height)
	s.Render(r)
	return r.SVG()
}

// SaveSVG renders and saves to file.
func (s *ScatterPlot) SaveSVG(filename string) error {
	r := svg.New(s.config.Width, s.config.Height)
	s.Render(r)
	return r.SaveSVG(filename)
}

// Render draws the scatter plot onto a canvas.
func (s *ScatterPlot) Render(cv canvas.Canvas) {
	th := s.config.Theme
	m := th.GetMargin()
	plotW := s.config.Width - m.Left - m.Right
	plotH := s.config.Height - m.Top - m.Bottom

	// Background
	cv.SetColor(th.Background)
	cv.SetFillColor(th.Background)
	cv.SetStrokeWidth(0)
	cv.Rect(0, 0, s.config.Width, s.config.Height)

	// Data bounds
	xMin, xMax := dataBounds1D(s.x)
	yMin, yMax := dataBounds1D(s.y)
	if xMin == xMax {
		xMin -= 1
		xMax += 1
	}
	if yMin == yMax {
		yMin -= 1
		yMax += 1
	}

	xScale := scale.NewLinearScaleNice(xMin, xMax, 0, plotW)
	yScale := scale.NewLinearScaleNice(yMin, yMax, 0, plotH)

	// Grid
	if s.config.Grid {
		cv.SetColor(th.GridColor)
		cv.SetStrokeWidth(0.5)
		cv.SetDash([]float64{3, 3})
		for _, tick := range xScale.Ticks() {
			x := m.Left + tick.Position
			cv.Line(x, m.Top, x, m.Top+plotH)
		}
		for _, tick := range yScale.Ticks() {
			y := m.Top + plotH - tick.Position
			cv.Line(m.Left, y, m.Left+plotW, y)
		}
		cv.SetDash(nil)
	}

	// Axes
	cv.SetColor(th.Foreground)
	cv.SetStrokeWidth(1)
	cv.SetFillColor(nil)
	cv.Line(m.Left, m.Top+plotH, m.Left+plotW, m.Top+plotH)
	cv.Line(m.Left, m.Top, m.Left, m.Top+plotH)

	// Tick labels
	cv.SetColor(th.TextMuted)
	cv.SetFont(th.FontFamily, th.FontSize-2, canvas.WeightNormal)
	for _, tick := range xScale.Ticks() {
		x := m.Left + tick.Position
		cv.Line(x, m.Top+plotH, x, m.Top+plotH+4)
		cv.Text(x, m.Top+plotH+16, tick.Label, canvas.AnchorMiddle)
	}
	for _, tick := range yScale.Ticks() {
		y := m.Top + plotH - tick.Position
		cv.Line(m.Left-4, y, m.Left, y)
		cv.Text(m.Left-8, y+4, tick.Label, canvas.AnchorEnd)
	}

	// Labels
	if s.config.XLabel != "" {
		cv.SetColor(th.Foreground)
		cv.SetFont(th.FontFamily, th.FontSize, canvas.WeightNormal)
		cv.Text(m.Left+plotW/2, s.config.Height-8, s.config.XLabel, canvas.AnchorMiddle)
	}
	if s.config.YLabel != "" {
		cv.SetColor(th.Foreground)
		cv.Text(12, m.Top+plotH/2, s.config.YLabel, canvas.AnchorMiddle)
	}

	// Title
	if s.config.Title != "" {
		cv.SetColor(th.Foreground)
		cv.SetFont(th.FontFamily, th.TitleFontSize, canvas.WeightBold)
		cv.Text(s.config.Width/2, m.Top-10, s.config.Title, canvas.AnchorMiddle)
	}

	// Size variable bounds
	var sizeMin, sizeMax float64
	if len(s.config.SizeVar) > 0 {
		sizeMin, sizeMax = dataBounds1D(s.config.SizeVar)
		if sizeMin == sizeMax {
			sizeMax = sizeMin + 1
		}
	}

	// Color variable bounds
	var colorMin, colorMax float64
	if len(s.config.ColorVar) > 0 {
		colorMin, colorMax = dataBounds1D(s.config.ColorVar)
		if colorMin == colorMax {
			colorMax = colorMin + 1
		}
	}

	// Draw points
	baseSize := s.config.PointSize
	if baseSize == 0 {
		baseSize = th.PointSize
	}
	baseColor := s.config.Color
	if baseColor == nil {
		if len(th.Palette) > 0 {
			baseColor = th.Palette[0]
		} else {
			baseColor = vizcolor.Default8[0]
		}
	}

	colorScale := s.config.ColorScale
	if colorScale == nil && len(s.config.ColorVar) > 0 {
		colorScale = vizcolor.NewLinearScale(vizcolor.Viridis)
	}

	n := len(s.x)
	if len(s.y) < n {
		n = len(s.y)
	}

	cv.SetStrokeWidth(0.5)
	for i := 0; i < n; i++ {
		if math.IsNaN(s.x[i]) || math.IsNaN(s.y[i]) {
			continue
		}
		px := m.Left + xScale.Map(s.x[i])
		py := m.Top + plotH - yScale.Map(s.y[i])

		// Point size
		r := baseSize
		if i < len(s.config.SizeVar) && !math.IsNaN(s.config.SizeVar[i]) {
			t := (s.config.SizeVar[i] - sizeMin) / (sizeMax - sizeMin)
			r = 2 + t*10 // scale between 2 and 12
		}

		// Point color
		pc := baseColor
		if i < len(s.config.ColorVar) && !math.IsNaN(s.config.ColorVar[i]) && colorScale != nil {
			t := (s.config.ColorVar[i] - colorMin) / (colorMax - colorMin)
			pc = colorScale.Map(t)
		}

		cv.SetColor(pc)
		cv.SetFillColor(pc)
		cv.Circle(px, py, r)
	}
}

// dataBounds1D computes min/max of a slice, skipping NaN.
func dataBounds1D(data []float64) (float64, float64) {
	min, max := math.Inf(1), math.Inf(-1)
	for _, v := range data {
		if math.IsNaN(v) {
			continue
		}
		if v < min {
			min = v
		}
		if v > max {
			max = v
		}
	}
	if math.IsInf(min, 1) {
		return 0, 1
	}
	return min, max
}
