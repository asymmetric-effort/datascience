// Package ml provides ML-specific visualization charts.
// It imports only vizgo packages and stdlib — no dependency on lib/ml.
package ml

import (
	"fmt"
	"image/color"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
	vizcolor "github.com/asymmetric-effort/datascience/lib/vizgo/color"
	"github.com/asymmetric-effort/datascience/lib/vizgo/scale"
	"github.com/asymmetric-effort/datascience/lib/vizgo/svg"
	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

// ROCSeries represents one ROC curve (for multi-class support).
type ROCSeries struct {
	Name string
	FPR  []float64
	TPR  []float64
}

// ROCConfig holds configuration for a ROC curve chart.
type ROCConfig struct {
	Title    string
	Theme    theme.Theme
	Width    float64
	Height   float64
	Diagonal bool    // dashed reference line
	AUC      float64 // -1 = not shown
	Shade    bool    // shade area under curve
}

// ROCCurve renders a Receiver Operating Characteristic curve.
type ROCCurve struct {
	series []ROCSeries
	config ROCConfig
}

// NewROCCurve creates a ROC curve from FPR and TPR arrays.
func NewROCCurve(fpr, tpr []float64) *ROCCurve {
	return &ROCCurve{
		series: []ROCSeries{{FPR: fpr, TPR: tpr}},
		config: ROCConfig{
			Theme:    theme.Dark,
			Width:    800,
			Height:   800,
			Diagonal: true,
			AUC:      -1,
		},
	}
}

// NewROCMultiClass creates a multi-class ROC chart.
func NewROCMultiClass(series ...ROCSeries) *ROCCurve {
	return &ROCCurve{
		series: series,
		config: ROCConfig{
			Theme:    theme.Dark,
			Width:    800,
			Height:   800,
			Diagonal: true,
			AUC:      -1,
		},
	}
}

func (r *ROCCurve) WithTitle(t string) *ROCCurve      { r.config.Title = t; return r }
func (r *ROCCurve) WithTheme(t theme.Theme) *ROCCurve { r.config.Theme = t; return r }
func (r *ROCCurve) WithWidth(w float64) *ROCCurve     { r.config.Width = w; return r }
func (r *ROCCurve) WithHeight(h float64) *ROCCurve    { r.config.Height = h; return r }
func (r *ROCCurve) WithDiagonal(d bool) *ROCCurve     { r.config.Diagonal = d; return r }
func (r *ROCCurve) WithAUC(auc float64) *ROCCurve     { r.config.AUC = auc; return r }
func (r *ROCCurve) WithShade(s bool) *ROCCurve        { r.config.Shade = s; return r }

func (r *ROCCurve) SVG() string {
	rv := svg.New(r.config.Width, r.config.Height)
	r.Render(rv)
	return rv.SVG()
}

func (r *ROCCurve) SaveSVG(filename string) error {
	rv := svg.New(r.config.Width, r.config.Height)
	r.Render(rv)
	return rv.SaveSVG(filename)
}

func (r *ROCCurve) Render(cv canvas.Canvas) {
	th := r.config.Theme
	m := th.GetMargin()
	plotW := r.config.Width - m.Left - m.Right
	plotH := r.config.Height - m.Top - m.Bottom

	// Background
	cv.SetColor(th.Background)
	cv.SetFillColor(th.Background)
	cv.SetStrokeWidth(0)
	cv.Rect(0, 0, r.config.Width, r.config.Height)

	// Fixed [0,1] × [0,1] scales
	xScale := scale.NewLinearScaleNice(0, 1, 0, plotW)
	yScale := scale.NewLinearScaleNice(0, 1, 0, plotH)

	// Diagonal reference line
	if r.config.Diagonal {
		cv.SetColor(th.GridColor)
		cv.SetStrokeWidth(1)
		cv.SetDash([]float64{5, 5})
		cv.Line(m.Left, m.Top+plotH, m.Left+plotW, m.Top)
		cv.SetDash(nil)
	}

	// Draw curves
	for si, s := range r.series {
		if len(s.FPR) == 0 || len(s.TPR) == 0 {
			continue
		}

		lineColor := getSeriesColor(th, si)

		// Shaded area under curve
		if r.config.Shade && si == 0 {
			var shadePoints []canvas.Point
			shadePoints = append(shadePoints, canvas.Point{
				X: m.Left + xScale.Map(s.FPR[0]),
				Y: m.Top + plotH,
			})
			for i := 0; i < len(s.FPR) && i < len(s.TPR); i++ {
				shadePoints = append(shadePoints, canvas.Point{
					X: m.Left + xScale.Map(s.FPR[i]),
					Y: m.Top + plotH - yScale.Map(s.TPR[i]),
				})
			}
			shadePoints = append(shadePoints, canvas.Point{
				X: m.Left + xScale.Map(s.FPR[len(s.FPR)-1]),
				Y: m.Top + plotH,
			})
			r32, g32, b32, _ := lineColor.RGBA()
			cv.SetFillColor(color.RGBA{
				R: uint8(r32 >> 8), G: uint8(g32 >> 8), B: uint8(b32 >> 8), A: 60,
			})
			cv.SetColor(nil)
			cv.SetStrokeWidth(0)
			cv.Path(shadePoints, true)
		}

		// Curve line
		cv.SetColor(lineColor)
		cv.SetFillColor(nil)
		cv.SetStrokeWidth(th.LineWidth)
		var points []canvas.Point
		for i := 0; i < len(s.FPR) && i < len(s.TPR); i++ {
			points = append(points, canvas.Point{
				X: m.Left + xScale.Map(s.FPR[i]),
				Y: m.Top + plotH - yScale.Map(s.TPR[i]),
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
	cv.Text(m.Left+plotW/2, r.config.Height-8, "False Positive Rate", canvas.AnchorMiddle)
	cv.Text(12, m.Top+plotH/2, "True Positive Rate", canvas.AnchorMiddle)

	// AUC annotation
	if r.config.AUC >= 0 {
		cv.SetColor(th.Foreground)
		cv.SetFont(th.FontFamily, th.FontSize, canvas.WeightNormal)
		cv.Text(m.Left+plotW-80, m.Top+plotH-20, fmt.Sprintf("AUC = %.2f", r.config.AUC), canvas.AnchorStart)
	}

	// Title
	if r.config.Title != "" {
		cv.SetColor(th.Foreground)
		cv.SetFont(th.FontFamily, th.TitleFontSize, canvas.WeightBold)
		cv.Text(r.config.Width/2, m.Top-10, r.config.Title, canvas.AnchorMiddle)
	}

	// Legend for multi-class
	if len(r.series) > 1 {
		drawMLLegend(cv, th, r.series, m.Left+plotW-120, m.Top+20)
	}
}

func getSeriesColor(th theme.Theme, idx int) color.Color {
	if idx < len(th.Palette) {
		return th.Palette[idx]
	}
	return vizcolor.Default8[idx%len(vizcolor.Default8)]
}

func drawMLLegend(cv canvas.Canvas, th theme.Theme, series []ROCSeries, x, y float64) {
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
