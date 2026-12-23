package ml

import (
	"fmt"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
	"github.com/asymmetric-effort/datascience/lib/vizgo/scale"
	"github.com/asymmetric-effort/datascience/lib/vizgo/svg"
	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

// PRSeries represents one precision-recall curve.
type PRSeries struct {
	Name      string
	Recall    []float64
	Precision []float64
}

// PRConfig holds configuration for a precision-recall curve chart.
type PRConfig struct {
	Title            string
	Theme            theme.Theme
	Width            float64
	Height           float64
	AveragePrecision float64 // -1 = not shown
	Baseline         float64 // -1 = not shown (prevalence)
}

// PrecisionRecallCurve renders a precision-recall curve.
type PrecisionRecallCurve struct {
	series []PRSeries
	config PRConfig
}

// NewPrecisionRecallCurve creates a PR curve from recall and precision arrays.
func NewPrecisionRecallCurve(recall, precision []float64) *PrecisionRecallCurve {
	return &PrecisionRecallCurve{
		series: []PRSeries{{Recall: recall, Precision: precision}},
		config: PRConfig{
			Theme:            theme.Dark,
			Width:            800,
			Height:           800,
			AveragePrecision: -1,
			Baseline:         -1,
		},
	}
}

// NewPRMultiClass creates a multi-class PR chart.
func NewPRMultiClass(series ...PRSeries) *PrecisionRecallCurve {
	return &PrecisionRecallCurve{
		series: series,
		config: PRConfig{
			Theme:            theme.Dark,
			Width:            800,
			Height:           800,
			AveragePrecision: -1,
			Baseline:         -1,
		},
	}
}

func (p *PrecisionRecallCurve) WithTitle(t string) *PrecisionRecallCurve {
	p.config.Title = t
	return p
}
func (p *PrecisionRecallCurve) WithTheme(t theme.Theme) *PrecisionRecallCurve {
	p.config.Theme = t
	return p
}
func (p *PrecisionRecallCurve) WithWidth(w float64) *PrecisionRecallCurve {
	p.config.Width = w
	return p
}
func (p *PrecisionRecallCurve) WithHeight(h float64) *PrecisionRecallCurve {
	p.config.Height = h
	return p
}
func (p *PrecisionRecallCurve) WithAveragePrecision(ap float64) *PrecisionRecallCurve {
	p.config.AveragePrecision = ap
	return p
}
func (p *PrecisionRecallCurve) WithBaseline(prevalence float64) *PrecisionRecallCurve {
	p.config.Baseline = prevalence
	return p
}

func (p *PrecisionRecallCurve) SVG() string {
	r := svg.New(p.config.Width, p.config.Height)
	p.Render(r)
	return r.SVG()
}

func (p *PrecisionRecallCurve) SaveSVG(filename string) error {
	r := svg.New(p.config.Width, p.config.Height)
	p.Render(r)
	return r.SaveSVG(filename)
}

func (p *PrecisionRecallCurve) Render(cv canvas.Canvas) {
	th := p.config.Theme
	m := th.GetMargin()
	plotW := p.config.Width - m.Left - m.Right
	plotH := p.config.Height - m.Top - m.Bottom

	// Background
	cv.SetColor(th.Background)
	cv.SetFillColor(th.Background)
	cv.SetStrokeWidth(0)
	cv.Rect(0, 0, p.config.Width, p.config.Height)

	// Fixed [0,1] × [0,1] scales
	xScale := scale.NewLinearScaleNice(0, 1, 0, plotW)
	yScale := scale.NewLinearScaleNice(0, 1, 0, plotH)

	// Baseline (prevalence line)
	if p.config.Baseline >= 0 {
		py := m.Top + plotH - yScale.Map(p.config.Baseline)
		cv.SetColor(th.GridColor)
		cv.SetStrokeWidth(1)
		cv.SetDash([]float64{5, 5})
		cv.Line(m.Left, py, m.Left+plotW, py)
		cv.SetDash(nil)
	}

	// Draw curves
	for si, s := range p.series {
		if len(s.Recall) == 0 || len(s.Precision) == 0 {
			continue
		}
		lineColor := getSeriesColor(th, si)
		cv.SetColor(lineColor)
		cv.SetFillColor(nil)
		cv.SetStrokeWidth(th.LineWidth)
		var points []canvas.Point
		for i := 0; i < len(s.Recall) && i < len(s.Precision); i++ {
			points = append(points, canvas.Point{
				X: m.Left + xScale.Map(s.Recall[i]),
				Y: m.Top + plotH - yScale.Map(s.Precision[i]),
			})
		}
		if len(points) > 1 {
			cv.Path(points, false)
		} else if len(points) == 1 {
			cv.Circle(points[0].X, points[0].Y, 3)
		}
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
		cv.Text(m.Left-8, y+4, tick.Label, canvas.AnchorEnd)
	}

	// Axis labels
	cv.SetColor(th.Foreground)
	cv.SetFont(th.FontFamily, th.FontSize, canvas.WeightNormal)
	cv.Text(m.Left+plotW/2, p.config.Height-8, "Recall", canvas.AnchorMiddle)
	cv.Text(12, m.Top+plotH/2, "Precision", canvas.AnchorMiddle)

	// AP annotation
	if p.config.AveragePrecision >= 0 {
		cv.SetColor(th.Foreground)
		cv.SetFont(th.FontFamily, th.FontSize, canvas.WeightNormal)
		cv.Text(m.Left+plotW-80, m.Top+20, fmt.Sprintf("AP = %.2f", p.config.AveragePrecision), canvas.AnchorStart)
	}

	// Title
	if p.config.Title != "" {
		cv.SetColor(th.Foreground)
		cv.SetFont(th.FontFamily, th.TitleFontSize, canvas.WeightBold)
		cv.Text(p.config.Width/2, m.Top-10, p.config.Title, canvas.AnchorMiddle)
	}

	// Legend for multi-class
	if len(p.series) > 1 {
		drawPRLegend(cv, th, p.series, m.Left+10, m.Top+20)
	}
}

func drawPRLegend(cv canvas.Canvas, th theme.Theme, series []PRSeries, x, y float64) {
	cv.SetFont(th.FontFamily, th.FontSize-2, canvas.WeightNormal)
	for i, s := range series {
		if s.Name == "" {
			continue
		}
		ly := y + float64(i)*20
		lineColor := getSeriesColor(th, i)
		cv.SetColor(lineColor)
		cv.SetFillColor(lineColor)
		cv.Rect(x, ly, 14, 3)
		cv.SetColor(th.Foreground)
		cv.SetFillColor(nil)
		cv.Text(x+20, ly+6, s.Name, canvas.AnchorStart)
	}
}
