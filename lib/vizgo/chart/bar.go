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

// BarMode defines the bar chart layout.
type BarMode int

const (
	BarGrouped BarMode = iota
	BarStacked
)

// BarSeries represents one data series in a bar chart.
type BarSeries struct {
	Name   string
	Values []float64
	Color  color.Color
}

// BarConfig holds configuration for a bar chart.
type BarConfig struct {
	Title       string
	XLabel      string
	YLabel      string
	Grid        bool
	Theme       theme.Theme
	Width       float64
	Height      float64
	Horizontal  bool
	Mode        BarMode
	BarWidth    float64 // 0-1 fraction of available space (default 0.8)
	ValueLabels bool
}

// BarChart renders categorical data as bars.
type BarChart struct {
	categories []string
	series     []BarSeries
	config     BarConfig
}

// NewBarChart creates a new bar chart.
func NewBarChart(categories []string, series ...BarSeries) *BarChart {
	return &BarChart{
		categories: categories,
		series:     series,
		config: BarConfig{
			Theme:    theme.Dark,
			Width:    1200,
			Height:   800,
			BarWidth: 0.8,
		},
	}
}

// Chainable configuration

func (c *BarChart) WithTitle(t string) *BarChart      { c.config.Title = t; return c }
func (c *BarChart) WithXLabel(l string) *BarChart     { c.config.XLabel = l; return c }
func (c *BarChart) WithYLabel(l string) *BarChart     { c.config.YLabel = l; return c }
func (c *BarChart) WithGrid(g bool) *BarChart         { c.config.Grid = g; return c }
func (c *BarChart) WithTheme(t theme.Theme) *BarChart { c.config.Theme = t; return c }
func (c *BarChart) WithWidth(w float64) *BarChart     { c.config.Width = w; return c }
func (c *BarChart) WithHeight(h float64) *BarChart    { c.config.Height = h; return c }
func (c *BarChart) WithHorizontal(h bool) *BarChart   { c.config.Horizontal = h; return c }
func (c *BarChart) WithMode(m BarMode) *BarChart      { c.config.Mode = m; return c }
func (c *BarChart) WithBarWidth(w float64) *BarChart  { c.config.BarWidth = w; return c }
func (c *BarChart) WithValueLabels(v bool) *BarChart  { c.config.ValueLabels = v; return c }

// SVG renders and returns SVG string.
func (c *BarChart) SVG() string {
	r := svg.New(c.config.Width, c.config.Height)
	c.Render(r)
	return r.SVG()
}

// SaveSVG renders and saves to file.
func (c *BarChart) SaveSVG(filename string) error {
	r := svg.New(c.config.Width, c.config.Height)
	c.Render(r)
	return r.SaveSVG(filename)
}

// Render draws the bar chart onto a canvas.
func (c *BarChart) Render(cv canvas.Canvas) {
	th := c.config.Theme
	m := th.GetMargin()
	plotW := c.config.Width - m.Left - m.Right
	plotH := c.config.Height - m.Top - m.Bottom
	nCats := len(c.categories)
	nSeries := len(c.series)

	// Background
	cv.SetColor(th.Background)
	cv.SetFillColor(th.Background)
	cv.SetStrokeWidth(0)
	cv.Rect(0, 0, c.config.Width, c.config.Height)

	if nCats == 0 {
		c.drawAxesAndLabels(cv, th, m, plotW, plotH, nil, nil)
		return
	}

	// Compute value range
	vMin, vMax := c.valueBounds()
	if vMin > 0 {
		vMin = 0 // bars start from 0
	}
	if vMax < 0 {
		vMax = 0
	}
	if vMin == vMax {
		vMax = vMin + 1
	}

	catScale := scale.NewCategoricalScale(c.categories, 0, plotW)
	valScale := scale.NewLinearScaleNice(vMin, vMax, 0, plotH)

	c.drawAxesAndLabels(cv, th, m, plotW, plotH, catScale, valScale)

	// Draw bars
	catBandWidth := plotW / float64(nCats)
	barGroupWidth := catBandWidth * c.config.BarWidth

	for ci := 0; ci < nCats; ci++ {
		catCenter := catScale.Map(ci)

		if c.config.Mode == BarStacked {
			c.drawStacked(cv, th, m, ci, catCenter, barGroupWidth, plotH, valScale)
		} else {
			c.drawGrouped(cv, th, m, ci, catCenter, barGroupWidth, plotH, valScale, nSeries)
		}
	}
}

func (c *BarChart) drawGrouped(cv canvas.Canvas, th theme.Theme, m theme.Margin,
	ci int, catCenter, barGroupWidth, plotH float64, valScale *scale.LinearScale, nSeries int) {

	barW := barGroupWidth / float64(nSeries)
	startX := m.Left + catCenter - barGroupWidth/2

	for si, s := range c.series {
		if ci >= len(s.Values) {
			continue
		}
		val := s.Values[ci]
		if math.IsNaN(val) {
			continue
		}

		barColor := s.Color
		if barColor == nil {
			if si < len(th.Palette) {
				barColor = th.Palette[si]
			} else {
				barColor = vizcolor.Default8[si%len(vizcolor.Default8)]
			}
		}

		cv.SetColor(barColor)
		cv.SetFillColor(barColor)
		cv.SetStrokeWidth(0)

		x := startX + float64(si)*barW
		zeroY := m.Top + plotH - valScale.Map(0)
		valY := m.Top + plotH - valScale.Map(val)

		if c.config.Horizontal {
			// Swap x/y for horizontal bars
			cv.Rect(m.Left+valScale.Map(0), m.Top+plotH-catCenter-barGroupWidth/2+float64(si)*barW,
				valScale.Map(val)-valScale.Map(0), barW)
		} else {
			if val >= 0 {
				cv.Rect(x, valY, barW, zeroY-valY)
			} else {
				cv.Rect(x, zeroY, barW, valY-zeroY)
			}
		}

		// Value label
		if c.config.ValueLabels {
			cv.SetColor(th.Foreground)
			cv.SetFillColor(nil)
			cv.SetFont(th.FontFamily, th.FontSize-3, canvas.WeightNormal)
			label := scale.FmtTickLabel(val)
			if c.config.Horizontal {
				cv.Text(m.Left+valScale.Map(val)+4, m.Top+plotH-catCenter-barGroupWidth/2+float64(si)*barW+barW/2+4, label, canvas.AnchorStart)
			} else {
				cv.Text(x+barW/2, valY-4, label, canvas.AnchorMiddle)
			}
		}
	}
}

func (c *BarChart) drawStacked(cv canvas.Canvas, th theme.Theme, m theme.Margin,
	ci int, catCenter, barGroupWidth, plotH float64, valScale *scale.LinearScale) {

	x := m.Left + catCenter - barGroupWidth/2
	posStack := 0.0
	negStack := 0.0

	for si, s := range c.series {
		if ci >= len(s.Values) {
			continue
		}
		val := s.Values[ci]
		if math.IsNaN(val) {
			continue
		}

		barColor := s.Color
		if barColor == nil {
			if si < len(th.Palette) {
				barColor = th.Palette[si]
			} else {
				barColor = vizcolor.Default8[si%len(vizcolor.Default8)]
			}
		}

		cv.SetColor(barColor)
		cv.SetFillColor(barColor)
		cv.SetStrokeWidth(0)

		if val >= 0 {
			bottom := m.Top + plotH - valScale.Map(posStack)
			top := m.Top + plotH - valScale.Map(posStack+val)
			cv.Rect(x, top, barGroupWidth, bottom-top)
			posStack += val
		} else {
			top := m.Top + plotH - valScale.Map(negStack)
			bottom := m.Top + plotH - valScale.Map(negStack+val)
			cv.Rect(x, top, barGroupWidth, bottom-top)
			negStack += val
		}
	}
}

func (c *BarChart) drawAxesAndLabels(cv canvas.Canvas, th theme.Theme, m theme.Margin,
	plotW, plotH float64, catScale *scale.CategoricalScale, valScale *scale.LinearScale) {

	// Grid
	if c.config.Grid && valScale != nil {
		cv.SetColor(th.GridColor)
		cv.SetStrokeWidth(0.5)
		cv.SetDash([]float64{3, 3})
		for _, tick := range valScale.Ticks() {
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

	// Category labels — rotate 45° if they would overlap
	if catScale != nil {
		cv.SetColor(th.TextMuted)
		cv.SetFont(th.FontFamily, th.FontSize-2, canvas.WeightNormal)
		ticks := catScale.Ticks()
		rotateLabels := labelsOverlap(ticks, th.FontSize-2)
		for _, tick := range ticks {
			x := m.Left + tick.Position
			if rotateLabels {
				cv.RotatedText(x, m.Top+plotH+16, tick.Label, canvas.AnchorEnd, -45)
			} else {
				cv.Text(x, m.Top+plotH+16, tick.Label, canvas.AnchorMiddle)
			}
		}
	}

	// Value tick labels
	if valScale != nil {
		cv.SetColor(th.TextMuted)
		cv.SetFont(th.FontFamily, th.FontSize-2, canvas.WeightNormal)
		for _, tick := range valScale.Ticks() {
			y := m.Top + plotH - tick.Position
			cv.Text(m.Left-8, y+4, tick.Label, canvas.AnchorEnd)
		}
	}

	// Axis labels
	if c.config.XLabel != "" {
		cv.SetColor(th.Foreground)
		cv.SetFont(th.FontFamily, th.FontSize, canvas.WeightNormal)
		cv.Text(m.Left+plotW/2, c.config.Height-8, c.config.XLabel, canvas.AnchorMiddle)
	}
	if c.config.YLabel != "" {
		cv.SetColor(th.Foreground)
		cv.Text(12, m.Top+plotH/2, c.config.YLabel, canvas.AnchorMiddle)
	}

	// Title
	if c.config.Title != "" {
		cv.SetColor(th.Foreground)
		cv.SetFont(th.FontFamily, th.TitleFontSize, canvas.WeightBold)
		cv.Text(c.config.Width/2, m.Top-10, c.config.Title, canvas.AnchorMiddle)
	}
}

func (c *BarChart) valueBounds() (float64, float64) {
	vMin, vMax := math.Inf(1), math.Inf(-1)

	if c.config.Mode == BarStacked {
		nCats := len(c.categories)
		for ci := 0; ci < nCats; ci++ {
			posSum, negSum := 0.0, 0.0
			for _, s := range c.series {
				if ci < len(s.Values) && !math.IsNaN(s.Values[ci]) {
					if s.Values[ci] >= 0 {
						posSum += s.Values[ci]
					} else {
						negSum += s.Values[ci]
					}
				}
			}
			if posSum > vMax {
				vMax = posSum
			}
			if negSum < vMin {
				vMin = negSum
			}
		}
	} else {
		for _, s := range c.series {
			for _, v := range s.Values {
				if math.IsNaN(v) {
					continue
				}
				if v < vMin {
					vMin = v
				}
				if v > vMax {
					vMax = v
				}
			}
		}
	}

	if math.IsInf(vMin, 1) {
		vMin, vMax = 0, 1
	}
	return vMin, vMax
}
