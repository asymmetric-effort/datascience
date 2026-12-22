package chart

import (
	"math"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
	"github.com/asymmetric-effort/datascience/lib/vizgo/scale"
	"github.com/asymmetric-effort/datascience/lib/vizgo/svg"
	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

// BinRule defines the auto-binning algorithm.
type BinRule int

const (
	BinSturges          BinRule = iota // ceil(log2(n) + 1)
	BinScott                           // 3.5 * std / n^(1/3)
	BinFreedmanDiaconis                // 2 * IQR / n^(1/3)
)

// HistogramConfig holds configuration.
type HistogramConfig struct {
	Title   string
	XLabel  string
	YLabel  string
	Grid    bool
	Theme   theme.Theme
	Width   float64
	Height  float64
	Bins    int // 0 = auto
	BinRule BinRule
	Density bool // normalize to density (area sums to ~1)
}

// Histogram renders a frequency distribution of continuous data.
type Histogram struct {
	data   []float64
	config HistogramConfig
}

// NewHistogram creates a new histogram.
func NewHistogram(data []float64) *Histogram {
	return &Histogram{
		data: data,
		config: HistogramConfig{
			Theme:  theme.Dark,
			Width:  1200,
			Height: 800,
		},
	}
}

// Chainable configuration

func (h *Histogram) WithTitle(t string) *Histogram      { h.config.Title = t; return h }
func (h *Histogram) WithXLabel(l string) *Histogram     { h.config.XLabel = l; return h }
func (h *Histogram) WithYLabel(l string) *Histogram     { h.config.YLabel = l; return h }
func (h *Histogram) WithGrid(g bool) *Histogram         { h.config.Grid = g; return h }
func (h *Histogram) WithTheme(t theme.Theme) *Histogram { h.config.Theme = t; return h }
func (h *Histogram) WithWidth(w float64) *Histogram     { h.config.Width = w; return h }
func (h *Histogram) WithHeight(ht float64) *Histogram   { h.config.Height = ht; return h }
func (h *Histogram) WithBins(n int) *Histogram          { h.config.Bins = n; return h }
func (h *Histogram) WithBinRule(r BinRule) *Histogram   { h.config.BinRule = r; return h }
func (h *Histogram) WithDensity(d bool) *Histogram      { h.config.Density = d; return h }

// SVG renders and returns SVG string.
func (h *Histogram) SVG() string {
	r := svg.New(h.config.Width, h.config.Height)
	h.Render(r)
	return r.SVG()
}

// SaveSVG renders and saves to file.
func (h *Histogram) SaveSVG(filename string) error {
	r := svg.New(h.config.Width, h.config.Height)
	h.Render(r)
	return r.SaveSVG(filename)
}

// Render draws the histogram onto a canvas.
func (h *Histogram) Render(cv canvas.Canvas) {
	th := h.config.Theme
	m := th.GetMargin()
	plotW := h.config.Width - m.Left - m.Right
	plotH := h.config.Height - m.Top - m.Bottom

	// Background
	cv.SetColor(th.Background)
	cv.SetFillColor(th.Background)
	cv.SetStrokeWidth(0)
	cv.Rect(0, 0, h.config.Width, h.config.Height)

	// Filter NaN
	valid := make([]float64, 0, len(h.data))
	for _, v := range h.data {
		if !math.IsNaN(v) {
			valid = append(valid, v)
		}
	}

	if len(valid) == 0 {
		h.drawEmpty(cv, th, m, plotW, plotH)
		return
	}

	// Compute bins
	nBins := h.config.Bins
	if nBins <= 0 {
		nBins = h.autoBins(valid)
	}
	if nBins < 1 {
		nBins = 1
	}

	dMin, dMax := dataBounds1D(valid)
	if dMin == dMax {
		dMin -= 0.5
		dMax += 0.5
	}
	binWidth := (dMax - dMin) / float64(nBins)

	// Count per bin
	counts := make([]float64, nBins)
	for _, v := range valid {
		bin := int((v - dMin) / binWidth)
		if bin >= nBins {
			bin = nBins - 1
		}
		if bin < 0 {
			bin = 0
		}
		counts[bin]++
	}

	// Density normalization
	yValues := counts
	if h.config.Density {
		total := float64(len(valid))
		yValues = make([]float64, nBins)
		for i, c := range counts {
			yValues[i] = c / (total * binWidth)
		}
	}

	// Scales
	yMax := 0.0
	for _, v := range yValues {
		if v > yMax {
			yMax = v
		}
	}
	if yMax == 0 {
		yMax = 1
	}

	xScale := scale.NewLinearScaleNice(dMin, dMax, 0, plotW)
	yScale := scale.NewLinearScaleNice(0, yMax, 0, plotH)

	// Grid
	if h.config.Grid {
		cv.SetColor(th.GridColor)
		cv.SetStrokeWidth(0.5)
		cv.SetDash([]float64{3, 3})
		for _, tick := range yScale.Ticks() {
			y := m.Top + plotH - tick.Position
			cv.Line(m.Left, y, m.Left+plotW, y)
		}
		cv.SetDash(nil)
	}

	// Draw bars
	fillColor := th.Palette[0]
	strokeColor := th.Foreground

	for i := 0; i < nBins; i++ {
		binLeft := dMin + float64(i)*binWidth
		binRight := binLeft + binWidth

		x1 := m.Left + xScale.Map(binLeft)
		x2 := m.Left + xScale.Map(binRight)
		y := m.Top + plotH - yScale.Map(yValues[i])
		barH := yScale.Map(yValues[i])

		cv.SetFillColor(fillColor)
		cv.SetColor(strokeColor)
		cv.SetStrokeWidth(0.5)
		cv.Rect(x1, y, x2-x1, barH)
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

	// Labels
	if h.config.XLabel != "" {
		cv.SetColor(th.Foreground)
		cv.SetFont(th.FontFamily, th.FontSize, canvas.WeightNormal)
		cv.Text(m.Left+plotW/2, h.config.Height-8, h.config.XLabel, canvas.AnchorMiddle)
	}
	if h.config.YLabel != "" {
		cv.SetColor(th.Foreground)
		cv.Text(12, m.Top+plotH/2, h.config.YLabel, canvas.AnchorMiddle)
	}

	// Title
	if h.config.Title != "" {
		cv.SetColor(th.Foreground)
		cv.SetFont(th.FontFamily, th.TitleFontSize, canvas.WeightBold)
		cv.Text(h.config.Width/2, m.Top-10, h.config.Title, canvas.AnchorMiddle)
	}
}

func (h *Histogram) drawEmpty(cv canvas.Canvas, th theme.Theme, m theme.Margin, plotW, plotH float64) {
	cv.SetColor(th.Foreground)
	cv.SetStrokeWidth(1)
	cv.SetFillColor(nil)
	cv.Line(m.Left, m.Top+plotH, m.Left+plotW, m.Top+plotH)
	cv.Line(m.Left, m.Top, m.Left, m.Top+plotH)
	if h.config.Title != "" {
		cv.SetFont(th.FontFamily, th.TitleFontSize, canvas.WeightBold)
		cv.Text(h.config.Width/2, m.Top-10, h.config.Title, canvas.AnchorMiddle)
	}
}

// autoBins computes the number of bins using the configured rule.
func (h *Histogram) autoBins(data []float64) int {
	n := float64(len(data))
	switch h.config.BinRule {
	case BinScott:
		mean := 0.0
		for _, v := range data {
			mean += v
		}
		mean /= n
		variance := 0.0
		for _, v := range data {
			d := v - mean
			variance += d * d
		}
		std := math.Sqrt(variance / n)
		if std == 0 {
			return 1
		}
		binW := 3.5 * std / math.Pow(n, 1.0/3.0)
		dMin, dMax := dataBounds1D(data)
		return int(math.Ceil((dMax - dMin) / binW))

	case BinFreedmanDiaconis:
		sorted := make([]float64, len(data))
		copy(sorted, data)
		insertionSort(sorted)
		q1 := percentileFromSorted(sorted, 25)
		q3 := percentileFromSorted(sorted, 75)
		iqr := q3 - q1
		if iqr == 0 {
			return 1
		}
		binW := 2 * iqr / math.Pow(n, 1.0/3.0)
		dMin, dMax := dataBounds1D(data)
		return int(math.Ceil((dMax - dMin) / binW))

	default: // BinSturges
		return int(math.Ceil(math.Log2(n) + 1))
	}
}

// insertionSort sorts a float64 slice in-place (iterative, no recursion).
func insertionSort(data []float64) {
	for i := 1; i < len(data); i++ {
		key := data[i]
		j := i - 1
		for j >= 0 && data[j] > key {
			data[j+1] = data[j]
			j--
		}
		data[j+1] = key
	}
}

// percentileFromSorted computes p-th percentile from sorted data.
func percentileFromSorted(sorted []float64, p float64) float64 {
	n := len(sorted)
	if n == 0 {
		return 0
	}
	if n == 1 {
		return sorted[0]
	}
	k := (p / 100.0) * float64(n-1)
	f := math.Floor(k)
	c := math.Ceil(k)
	if f == c {
		return sorted[int(f)]
	}
	return sorted[int(f)]*(c-k) + sorted[int(c)]*(k-f)
}
