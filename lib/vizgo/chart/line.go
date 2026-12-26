// Package chart provides high-level chart types for vizgo.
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

// Series represents a named data series for a line chart.
type Series struct {
	Name  string
	X     []float64
	Y     []float64
	Color color.Color // nil = auto from theme palette
	Width float64     // 0 = use theme default
}

// LineConfig holds configuration for a line chart.
type LineConfig struct {
	Title   string
	XLabel  string
	YLabel  string
	Grid    bool
	Theme   theme.Theme
	Width   float64
	Height  float64
	Markers bool // draw point markers
}

// LineChart renders one or more data series as connected lines.
type LineChart struct {
	series []Series
	config LineConfig
}

// NewLineChart creates a new line chart with the given data series.
func NewLineChart(series ...Series) *LineChart {
	return &LineChart{
		series: series,
		config: LineConfig{
			Theme:  theme.Dark,
			Width:  1200,
			Height: 800,
		},
	}
}

// Chainable configuration methods

func (c *LineChart) WithTitle(t string) *LineChart      { c.config.Title = t; return c }
func (c *LineChart) WithXLabel(l string) *LineChart     { c.config.XLabel = l; return c }
func (c *LineChart) WithYLabel(l string) *LineChart     { c.config.YLabel = l; return c }
func (c *LineChart) WithGrid(g bool) *LineChart         { c.config.Grid = g; return c }
func (c *LineChart) WithTheme(t theme.Theme) *LineChart { c.config.Theme = t; return c }
func (c *LineChart) WithWidth(w float64) *LineChart     { c.config.Width = w; return c }
func (c *LineChart) WithHeight(h float64) *LineChart    { c.config.Height = h; return c }
func (c *LineChart) WithMarkers(m bool) *LineChart      { c.config.Markers = m; return c }

// SVG renders the line chart and returns the SVG string.
func (c *LineChart) SVG() string {
	r := svg.New(c.config.Width, c.config.Height)
	c.Render(r)
	return r.SVG()
}

// SaveSVG renders and saves to a file.
func (c *LineChart) SaveSVG(filename string) error {
	r := svg.New(c.config.Width, c.config.Height)
	c.Render(r)
	return r.SaveSVG(filename)
}

// Render draws the line chart onto a canvas.
func (c *LineChart) Render(cv canvas.Canvas) {
	th := c.config.Theme
	m := th.GetMargin()

	plotW := c.config.Width - m.Left - m.Right
	plotH := c.config.Height - m.Top - m.Bottom

	// Background
	cv.Group("background")
	cv.SetColor(th.Background)
	cv.SetFillColor(th.Background)
	cv.SetStrokeWidth(0)
	cv.Rect(0, 0, c.config.Width, c.config.Height)
	cv.GroupEnd()

	// Compute data bounds
	xMin, xMax, yMin, yMax := c.dataBounds()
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

	// Draw grid
	if c.config.Grid {
		cv.SetColor(th.GridColor)
		cv.SetStrokeWidth(0.5)
		for _, tick := range xScale.Ticks() {
			x := m.Left + tick.Position
			cv.SetDash([]float64{3, 3})
			cv.Line(x, m.Top, x, m.Top+plotH)
		}
		for _, tick := range yScale.Ticks() {
			y := m.Top + plotH - tick.Position
			cv.Line(m.Left, y, m.Left+plotW, y)
		}
		cv.SetDash(nil)
	}

	// Draw axes
	cv.SetColor(th.Foreground)
	cv.SetStrokeWidth(1)
	cv.SetFillColor(nil)
	// X axis
	cv.Line(m.Left, m.Top+plotH, m.Left+plotW, m.Top+plotH)
	// Y axis
	cv.Line(m.Left, m.Top, m.Left, m.Top+plotH)

	// X tick labels
	cv.SetColor(th.TextMuted)
	cv.SetFont(th.FontFamily, th.FontSize-2, canvas.WeightNormal)
	for _, tick := range xScale.Ticks() {
		x := m.Left + tick.Position
		cv.Line(x, m.Top+plotH, x, m.Top+plotH+4)
		cv.Text(x, m.Top+plotH+16, tick.Label, canvas.AnchorMiddle)
	}

	// Y tick labels
	for _, tick := range yScale.Ticks() {
		y := m.Top + plotH - tick.Position
		cv.Line(m.Left-4, y, m.Left, y)
		cv.Text(m.Left-8, y+4, tick.Label, canvas.AnchorEnd)
	}

	// Axis labels
	if c.config.XLabel != "" {
		cv.SetColor(th.Foreground)
		cv.SetFont(th.FontFamily, th.FontSize, canvas.WeightNormal)
		cv.Text(m.Left+plotW/2, c.config.Height-8, c.config.XLabel, canvas.AnchorMiddle)
	}
	if c.config.YLabel != "" {
		cv.SetColor(th.Foreground)
		cv.SetFont(th.FontFamily, th.FontSize, canvas.WeightNormal)
		cv.Text(12, m.Top+plotH/2, c.config.YLabel, canvas.AnchorMiddle)
	}

	// Title
	if c.config.Title != "" {
		cv.SetColor(th.Foreground)
		cv.SetFont(th.FontFamily, th.TitleFontSize, canvas.WeightBold)
		cv.Text(c.config.Width/2, m.Top-10, c.config.Title, canvas.AnchorMiddle)
	}

	// Draw series
	for si, s := range c.series {
		lineColor := s.Color
		if lineColor == nil {
			if si < len(th.Palette) {
				lineColor = th.Palette[si]
			} else {
				lineColor = vizcolor.Default8[si%len(vizcolor.Default8)]
			}
		}
		lineWidth := s.Width
		if lineWidth == 0 {
			lineWidth = th.LineWidth
		}

		cv.SetColor(lineColor)
		cv.SetFillColor(nil)
		cv.SetStrokeWidth(lineWidth)

		// Draw line segments, skipping NaN
		var points []canvas.Point
		for i := 0; i < len(s.X) && i < len(s.Y); i++ {
			if math.IsNaN(s.X[i]) || math.IsNaN(s.Y[i]) {
				// NaN gap: flush accumulated points as a path
				if len(points) > 1 {
					cv.Path(points, false)
				}
				points = nil
				continue
			}
			px := m.Left + xScale.Map(s.X[i])
			py := m.Top + plotH - yScale.Map(s.Y[i])
			points = append(points, canvas.Point{X: px, Y: py})
		}
		if len(points) > 1 {
			cv.Path(points, false)
		}

		// Draw markers
		if c.config.Markers {
			cv.SetFillColor(lineColor)
			for i := 0; i < len(s.X) && i < len(s.Y); i++ {
				if math.IsNaN(s.X[i]) || math.IsNaN(s.Y[i]) {
					continue
				}
				px := m.Left + xScale.Map(s.X[i])
				py := m.Top + plotH - yScale.Map(s.Y[i])
				cv.Circle(px, py, th.PointSize)
			}
		}
	}

	// Draw legend (if multiple series with names)
	namedCount := 0
	for _, s := range c.series {
		if s.Name != "" {
			namedCount++
		}
	}
	if namedCount > 1 {
		c.drawLegend(cv, th, m)
	}
}

// drawLegend renders the legend in the top-right corner.
func (c *LineChart) drawLegend(cv canvas.Canvas, th theme.Theme, m theme.Margin) {
	legendX := c.config.Width - m.Right - 120
	legendY := m.Top + 10

	cv.SetFont(th.FontFamily, th.FontSize-2, canvas.WeightNormal)

	for si, s := range c.series {
		if s.Name == "" {
			continue
		}
		y := legendY + float64(si)*20

		lineColor := s.Color
		if lineColor == nil {
			if si < len(th.Palette) {
				lineColor = th.Palette[si]
			} else {
				lineColor = vizcolor.Default8[si%len(vizcolor.Default8)]
			}
		}

		// Color indicator
		cv.SetColor(lineColor)
		cv.SetFillColor(lineColor)
		cv.Rect(legendX, y, 14, 3)

		// Label
		cv.SetColor(th.Foreground)
		cv.SetFillColor(nil)
		cv.Text(legendX+20, y+6, s.Name, canvas.AnchorStart)
	}
}

// dataBounds computes the data extent across all series.
func (c *LineChart) dataBounds() (xMin, xMax, yMin, yMax float64) {
	xMin, xMax = math.Inf(1), math.Inf(-1)
	yMin, yMax = math.Inf(1), math.Inf(-1)

	for _, s := range c.series {
		for i := 0; i < len(s.X) && i < len(s.Y); i++ {
			x, y := s.X[i], s.Y[i]
			if math.IsNaN(x) || math.IsNaN(y) {
				continue
			}
			if x < xMin {
				xMin = x
			}
			if x > xMax {
				xMax = x
			}
			if y < yMin {
				yMin = y
			}
			if y > yMax {
				yMax = y
			}
		}
	}

	if math.IsInf(xMin, 1) {
		xMin, xMax = 0, 1
	}
	if math.IsInf(yMin, 1) {
		yMin, yMax = 0, 1
	}
	return
}
