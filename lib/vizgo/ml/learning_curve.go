package ml

import (
	"image/color"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
	"github.com/asymmetric-effort/datascience/lib/vizgo/scale"
	"github.com/asymmetric-effort/datascience/lib/vizgo/svg"
	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

// LearningCurveConfig holds configuration.
type LearningCurveConfig struct {
	Title  string
	YLabel string
	Theme  theme.Theme
	Width  float64
	Height float64
	Grid   bool
}

// LearningCurve renders training and validation scores vs. training set size.
type LearningCurve struct {
	trainSizes []float64
	trainScore []float64
	valScore   []float64
	trainStd   []float64
	valStd     []float64
	config     LearningCurveConfig
}

// NewLearningCurve creates a learning curve chart.
func NewLearningCurve(trainSizes, trainScores, valScores []float64) *LearningCurve {
	return &LearningCurve{
		trainSizes: trainSizes,
		trainScore: trainScores,
		valScore:   valScores,
		config: LearningCurveConfig{
			YLabel: "Score",
			Theme:  theme.Dark,
			Width:  1000,
			Height: 700,
			Grid:   true,
		},
	}
}

func (l *LearningCurve) WithTitle(t string) *LearningCurve      { l.config.Title = t; return l }
func (l *LearningCurve) WithYLabel(y string) *LearningCurve     { l.config.YLabel = y; return l }
func (l *LearningCurve) WithTheme(t theme.Theme) *LearningCurve { l.config.Theme = t; return l }
func (l *LearningCurve) WithWidth(w float64) *LearningCurve     { l.config.Width = w; return l }
func (l *LearningCurve) WithHeight(h float64) *LearningCurve    { l.config.Height = h; return l }
func (l *LearningCurve) WithGrid(g bool) *LearningCurve         { l.config.Grid = g; return l }

func (l *LearningCurve) WithStdDev(trainStd, valStd []float64) *LearningCurve {
	l.trainStd = trainStd
	l.valStd = valStd
	return l
}

func (l *LearningCurve) SVG() string {
	r := svg.New(l.config.Width, l.config.Height)
	l.Render(r)
	return r.SVG()
}

func (l *LearningCurve) SaveSVG(filename string) error {
	r := svg.New(l.config.Width, l.config.Height)
	l.Render(r)
	return r.SaveSVG(filename)
}

func (l *LearningCurve) Render(cv canvas.Canvas) {
	th := l.config.Theme
	m := th.GetMargin()
	plotW := l.config.Width - m.Left - m.Right
	plotH := l.config.Height - m.Top - m.Bottom

	// Background
	cv.SetColor(th.Background)
	cv.SetFillColor(th.Background)
	cv.SetStrokeWidth(0)
	cv.Rect(0, 0, l.config.Width, l.config.Height)

	n := len(l.trainSizes)
	if n == 0 {
		l.drawEmpty(cv, th, m, plotW, plotH)
		return
	}

	// Compute data bounds
	xMin, xMax := l.trainSizes[0], l.trainSizes[0]
	yMin, yMax := 0.0, 1.0
	for _, v := range l.trainSizes {
		if v < xMin {
			xMin = v
		}
		if v > xMax {
			xMax = v
		}
	}
	for _, scores := range [][]float64{l.trainScore, l.valScore} {
		for _, v := range scores {
			if v < yMin {
				yMin = v
			}
			if v > yMax {
				yMax = v
			}
		}
	}
	if xMin == xMax {
		xMin -= 1
		xMax += 1
	}

	xScale := scale.NewLinearScaleNice(xMin, xMax, 0, plotW)
	yScale := scale.NewLinearScaleNice(yMin, yMax, 0, plotH)

	// Grid
	if l.config.Grid {
		cv.SetColor(th.GridColor)
		cv.SetStrokeWidth(0.5)
		cv.SetDash([]float64{3, 3})
		for _, tick := range yScale.Ticks() {
			y := m.Top + plotH - tick.Position
			cv.Line(m.Left, y, m.Left+plotW, y)
		}
		cv.SetDash(nil)
	}

	trainColor := th.Palette[0]
	valColor := th.Palette[1]

	// Std-dev bands
	if len(l.trainStd) >= n {
		l.drawBand(cv, m, xScale, yScale, plotH, l.trainSizes, l.trainScore, l.trainStd, trainColor)
	}
	if len(l.valStd) >= n {
		l.drawBand(cv, m, xScale, yScale, plotH, l.trainSizes, l.valScore, l.valStd, valColor)
	}

	// Training line
	l.drawLine(cv, m, xScale, yScale, plotH, l.trainSizes, l.trainScore, trainColor, th.LineWidth)
	// Validation line
	l.drawLine(cv, m, xScale, yScale, plotH, l.trainSizes, l.valScore, valColor, th.LineWidth)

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
		cv.Text(m.Left-8, y+4, tick.Label, canvas.AnchorEnd)
	}

	// Axis labels
	cv.SetColor(th.Foreground)
	cv.SetFont(th.FontFamily, th.FontSize, canvas.WeightNormal)
	cv.Text(m.Left+plotW/2, l.config.Height-8, "Training Examples", canvas.AnchorMiddle)
	if l.config.YLabel != "" {
		cv.Text(12, m.Top+plotH/2, l.config.YLabel, canvas.AnchorMiddle)
	}

	// Title
	if l.config.Title != "" {
		cv.SetColor(th.Foreground)
		cv.SetFont(th.FontFamily, th.TitleFontSize, canvas.WeightBold)
		cv.Text(l.config.Width/2, m.Top-10, l.config.Title, canvas.AnchorMiddle)
	}

	// Legend
	legendX := m.Left + plotW - 160
	legendY := m.Top + 20
	cv.SetFont(th.FontFamily, th.FontSize-2, canvas.WeightNormal)

	cv.SetColor(trainColor)
	cv.SetFillColor(trainColor)
	cv.Rect(legendX, legendY, 14, 3)
	cv.SetColor(th.Foreground)
	cv.SetFillColor(nil)
	cv.Text(legendX+20, legendY+6, "Training", canvas.AnchorStart)

	cv.SetColor(valColor)
	cv.SetFillColor(valColor)
	cv.Rect(legendX, legendY+20, 14, 3)
	cv.SetColor(th.Foreground)
	cv.SetFillColor(nil)
	cv.Text(legendX+20, legendY+26, "Validation", canvas.AnchorStart)
}

func (l *LearningCurve) drawLine(cv canvas.Canvas, m theme.Margin, xScale, yScale *scale.LinearScale, plotH float64, xs, ys []float64, c color.Color, width float64) {
	cv.SetColor(c)
	cv.SetFillColor(nil)
	cv.SetStrokeWidth(width)
	var pts []canvas.Point
	for i := 0; i < len(xs) && i < len(ys); i++ {
		pts = append(pts, canvas.Point{
			X: m.Left + xScale.Map(xs[i]),
			Y: m.Top + plotH - yScale.Map(ys[i]),
		})
	}
	if len(pts) > 1 {
		cv.Path(pts, false)
	}
}

func (l *LearningCurve) drawBand(cv canvas.Canvas, m theme.Margin, xScale, yScale *scale.LinearScale, plotH float64, xs, ys, std []float64, c color.Color) {
	n := len(xs)
	if n == 0 {
		return
	}
	var band []canvas.Point
	// Upper bound forward
	for i := 0; i < n && i < len(ys) && i < len(std); i++ {
		band = append(band, canvas.Point{
			X: m.Left + xScale.Map(xs[i]),
			Y: m.Top + plotH - yScale.Map(ys[i]+std[i]),
		})
	}
	// Lower bound backward
	for i := n - 1; i >= 0 && i < len(ys) && i < len(std); i-- {
		band = append(band, canvas.Point{
			X: m.Left + xScale.Map(xs[i]),
			Y: m.Top + plotH - yScale.Map(ys[i]-std[i]),
		})
	}
	r32, g32, b32, _ := c.RGBA()
	cv.SetFillColor(color.RGBA{R: uint8(r32 >> 8), G: uint8(g32 >> 8), B: uint8(b32 >> 8), A: 50})
	cv.SetColor(nil)
	cv.SetStrokeWidth(0)
	cv.Path(band, true)
}

func (l *LearningCurve) drawEmpty(cv canvas.Canvas, th theme.Theme, m theme.Margin, plotW, plotH float64) {
	cv.SetColor(th.Foreground)
	cv.SetStrokeWidth(1)
	cv.SetFillColor(nil)
	cv.Line(m.Left, m.Top+plotH, m.Left+plotW, m.Top+plotH)
	cv.Line(m.Left, m.Top, m.Left, m.Top+plotH)
	if l.config.Title != "" {
		cv.SetFont(th.FontFamily, th.TitleFontSize, canvas.WeightBold)
		cv.Text(l.config.Width/2, m.Top-10, l.config.Title, canvas.AnchorMiddle)
	}
}
