package chart

import (
	"math"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
	vizcolor "github.com/asymmetric-effort/datascience/lib/vizgo/color"
	"github.com/asymmetric-effort/datascience/lib/vizgo/scale"
	"github.com/asymmetric-effort/datascience/lib/vizgo/svg"
	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

// HeatmapConfig holds configuration.
type HeatmapConfig struct {
	Title       string
	Theme       theme.Theme
	Width       float64
	Height      float64
	RowLabels   []string
	ColLabels   []string
	ColorScale  *vizcolor.LinearScale
	Annotations bool    // show numeric values in cells
	VMin        float64 // explicit min (NaN = auto)
	VMax        float64 // explicit max (NaN = auto)
}

// Heatmap renders a 2D matrix as a grid of colored cells.
type Heatmap struct {
	data   [][]float64 // rows × cols
	config HeatmapConfig
}

// NewHeatmap creates a new heatmap from a 2D float slice.
func NewHeatmap(data [][]float64) *Heatmap {
	return &Heatmap{
		data: data,
		config: HeatmapConfig{
			Theme:  theme.Dark,
			Width:  1200,
			Height: 800,
			VMin:   math.NaN(),
			VMax:   math.NaN(),
		},
	}
}

// Chainable configuration

func (h *Heatmap) WithTitle(t string) *Heatmap       { h.config.Title = t; return h }
func (h *Heatmap) WithTheme(t theme.Theme) *Heatmap  { h.config.Theme = t; return h }
func (h *Heatmap) WithWidth(w float64) *Heatmap      { h.config.Width = w; return h }
func (h *Heatmap) WithHeight(ht float64) *Heatmap    { h.config.Height = ht; return h }
func (h *Heatmap) WithRowLabels(l []string) *Heatmap { h.config.RowLabels = l; return h }
func (h *Heatmap) WithColLabels(l []string) *Heatmap { h.config.ColLabels = l; return h }
func (h *Heatmap) WithColorScale(cs *vizcolor.LinearScale) *Heatmap {
	h.config.ColorScale = cs
	return h
}
func (h *Heatmap) WithAnnotations(a bool) *Heatmap { h.config.Annotations = a; return h }
func (h *Heatmap) WithVMin(v float64) *Heatmap     { h.config.VMin = v; return h }
func (h *Heatmap) WithVMax(v float64) *Heatmap     { h.config.VMax = v; return h }

// SVG renders and returns SVG string.
func (h *Heatmap) SVG() string {
	r := svg.New(h.config.Width, h.config.Height)
	h.Render(r)
	return r.SVG()
}

// SaveSVG renders and saves to file.
func (h *Heatmap) SaveSVG(filename string) error {
	r := svg.New(h.config.Width, h.config.Height)
	h.Render(r)
	return r.SaveSVG(filename)
}

// Render draws the heatmap onto a canvas.
func (h *Heatmap) Render(cv canvas.Canvas) {
	th := h.config.Theme
	m := th.GetMargin()

	// Background
	cv.SetColor(th.Background)
	cv.SetFillColor(th.Background)
	cv.SetStrokeWidth(0)
	cv.Rect(0, 0, h.config.Width, h.config.Height)

	nRows := len(h.data)
	if nRows == 0 {
		h.drawTitle(cv, th)
		return
	}
	nCols := len(h.data[0])
	if nCols == 0 {
		h.drawTitle(cv, th)
		return
	}

	// Label offsets
	leftOffset := m.Left
	if len(h.config.RowLabels) > 0 {
		leftOffset += 60
	}
	topOffset := m.Top
	if len(h.config.ColLabels) > 0 {
		topOffset += 20
	}

	plotW := h.config.Width - leftOffset - m.Right - 60 // reserve space for color bar
	plotH := h.config.Height - topOffset - m.Bottom

	cellW := plotW / float64(nCols)
	cellH := plotH / float64(nRows)

	// Value range
	vMin, vMax := h.valueBounds()

	// Color scale
	cs := h.config.ColorScale
	if cs == nil {
		cs = vizcolor.NewLinearScale(vizcolor.Viridis)
	}
	missingColor := cs.Map(math.NaN())

	// Draw cells
	for i := 0; i < nRows; i++ {
		for j := 0; j < nCols; j++ {
			x := leftOffset + float64(j)*cellW
			y := topOffset + float64(i)*cellH
			v := h.data[i][j]

			var cellColor interface {
				RGBA() (uint32, uint32, uint32, uint32)
			}
			if math.IsNaN(v) {
				cellColor = missingColor
			} else {
				t := 0.5
				if vMax != vMin {
					t = (v - vMin) / (vMax - vMin)
				}
				cellColor = cs.Map(t)
			}

			cv.SetFillColor(cellColor)
			cv.SetColor(th.Background) // thin border between cells
			cv.SetStrokeWidth(0.5)
			cv.Rect(x, y, cellW, cellH)

			// Annotation
			if h.config.Annotations && !math.IsNaN(v) {
				cv.SetColor(th.Foreground)
				cv.SetFillColor(nil)
				cv.SetFont(th.FontFamily, th.FontSize-3, canvas.WeightNormal)
				cv.Text(x+cellW/2, y+cellH/2+4, scale.FmtTickLabel(v), canvas.AnchorMiddle)
			}
		}
	}

	// Row labels
	if len(h.config.RowLabels) > 0 {
		cv.SetColor(th.TextMuted)
		cv.SetFillColor(nil)
		cv.SetFont(th.FontFamily, th.FontSize-2, canvas.WeightNormal)
		for i, label := range h.config.RowLabels {
			if i >= nRows {
				break
			}
			y := topOffset + float64(i)*cellH + cellH/2 + 4
			cv.Text(leftOffset-8, y, label, canvas.AnchorEnd)
		}
	}

	// Column labels
	if len(h.config.ColLabels) > 0 {
		cv.SetColor(th.TextMuted)
		cv.SetFont(th.FontFamily, th.FontSize-2, canvas.WeightNormal)
		for j, label := range h.config.ColLabels {
			if j >= nCols {
				break
			}
			x := leftOffset + float64(j)*cellW + cellW/2
			cv.Text(x, topOffset-6, label, canvas.AnchorMiddle)
		}
	}

	// Color bar
	barX := leftOffset + plotW + 20
	barW := 20.0
	barH := plotH
	nStops := 50
	for i := 0; i < nStops; i++ {
		t := 1.0 - float64(i)/float64(nStops)
		c := cs.Map(t)
		y := topOffset + float64(i)*barH/float64(nStops)
		h2 := barH / float64(nStops)
		cv.SetFillColor(c)
		cv.SetColor(c)
		cv.SetStrokeWidth(0)
		cv.Rect(barX, y, barW, h2+1)
	}

	// Color bar labels
	cv.SetColor(th.TextMuted)
	cv.SetFont(th.FontFamily, th.FontSize-3, canvas.WeightNormal)
	cv.Text(barX+barW+8, topOffset+4, scale.FmtTickLabel(vMax), canvas.AnchorStart)
	cv.Text(barX+barW+8, topOffset+barH+4, scale.FmtTickLabel(vMin), canvas.AnchorStart)

	// Title
	h.drawTitle(cv, th)
}

func (h *Heatmap) drawTitle(cv canvas.Canvas, th theme.Theme) {
	if h.config.Title != "" {
		cv.SetColor(th.Foreground)
		cv.SetFillColor(nil)
		cv.SetFont(th.FontFamily, th.TitleFontSize, canvas.WeightBold)
		cv.Text(h.config.Width/2, 24, h.config.Title, canvas.AnchorMiddle)
	}
}

func (h *Heatmap) valueBounds() (float64, float64) {
	vMin := h.config.VMin
	vMax := h.config.VMax

	if !math.IsNaN(vMin) && !math.IsNaN(vMax) {
		return vMin, vMax
	}

	autoMin, autoMax := math.Inf(1), math.Inf(-1)
	for _, row := range h.data {
		for _, v := range row {
			if math.IsNaN(v) {
				continue
			}
			if v < autoMin {
				autoMin = v
			}
			if v > autoMax {
				autoMax = v
			}
		}
	}
	if math.IsInf(autoMin, 1) {
		autoMin, autoMax = 0, 1
	}

	if math.IsNaN(vMin) {
		vMin = autoMin
	}
	if math.IsNaN(vMax) {
		vMax = autoMax
	}
	return vMin, vMax
}
