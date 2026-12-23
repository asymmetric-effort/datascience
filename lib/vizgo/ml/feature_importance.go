package ml

import (
	"math"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
	"github.com/asymmetric-effort/datascience/lib/vizgo/scale"
	"github.com/asymmetric-effort/datascience/lib/vizgo/svg"
	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

// FeatureImportanceConfig holds configuration.
type FeatureImportanceConfig struct {
	Title      string
	Theme      theme.Theme
	Width      float64
	Height     float64
	Sorted     bool
	Horizontal bool
	TopN       int // 0 = show all
}

// FeatureImportance renders a feature importance bar chart.
type FeatureImportance struct {
	names       []string
	importances []float64
	errorBars   []float64
	config      FeatureImportanceConfig
}

// NewFeatureImportance creates a feature importance chart.
func NewFeatureImportance(names []string, importances []float64) *FeatureImportance {
	return &FeatureImportance{
		names:       names,
		importances: importances,
		config: FeatureImportanceConfig{
			Theme:      theme.Dark,
			Width:      1000,
			Height:     600,
			Sorted:     true,
			Horizontal: true,
		},
	}
}

func (f *FeatureImportance) WithTitle(t string) *FeatureImportance      { f.config.Title = t; return f }
func (f *FeatureImportance) WithTheme(t theme.Theme) *FeatureImportance { f.config.Theme = t; return f }
func (f *FeatureImportance) WithWidth(w float64) *FeatureImportance     { f.config.Width = w; return f }
func (f *FeatureImportance) WithHeight(h float64) *FeatureImportance    { f.config.Height = h; return f }
func (f *FeatureImportance) WithSorted(s bool) *FeatureImportance       { f.config.Sorted = s; return f }
func (f *FeatureImportance) WithHorizontal(h bool) *FeatureImportance {
	f.config.Horizontal = h
	return f
}
func (f *FeatureImportance) WithTopN(n int) *FeatureImportance { f.config.TopN = n; return f }
func (f *FeatureImportance) WithErrorBars(std []float64) *FeatureImportance {
	f.errorBars = std
	return f
}

func (f *FeatureImportance) SVG() string {
	r := svg.New(f.config.Width, f.config.Height)
	f.Render(r)
	return r.SVG()
}

func (f *FeatureImportance) SaveSVG(filename string) error {
	r := svg.New(f.config.Width, f.config.Height)
	f.Render(r)
	return r.SaveSVG(filename)
}

func (f *FeatureImportance) Render(cv canvas.Canvas) {
	th := f.config.Theme
	m := th.GetMargin()

	// Background
	cv.SetColor(th.Background)
	cv.SetFillColor(th.Background)
	cv.SetStrokeWidth(0)
	cv.Rect(0, 0, f.config.Width, f.config.Height)

	// Title
	if f.config.Title != "" {
		cv.SetColor(th.Foreground)
		cv.SetFillColor(nil)
		cv.SetFont(th.FontFamily, th.TitleFontSize, canvas.WeightBold)
		cv.Text(f.config.Width/2, m.Top-10, f.config.Title, canvas.AnchorMiddle)
	}

	if len(f.importances) == 0 {
		// Empty: draw axes only
		cv.SetColor(th.Foreground)
		cv.SetStrokeWidth(1)
		cv.SetFillColor(nil)
		plotW := f.config.Width - m.Left - m.Right
		plotH := f.config.Height - m.Top - m.Bottom
		cv.Line(m.Left, m.Top+plotH, m.Left+plotW, m.Top+plotH)
		cv.Line(m.Left, m.Top, m.Left, m.Top+plotH)
		return
	}

	// Prepare data: sort and filter
	names, imps, errs := f.prepareData()
	n := len(imps)

	// Determine value range
	vMin, vMax := 0.0, 0.0
	for i, v := range imps {
		lo, hi := v, v
		if i < len(errs) {
			lo -= errs[i]
			hi += errs[i]
		}
		if lo < vMin {
			vMin = lo
		}
		if hi > vMax {
			vMax = hi
		}
	}
	if vMax == 0 {
		vMax = 1
	}
	hasNegative := vMin < 0

	// Label offset for feature names
	labelW := 120.0
	plotW := f.config.Width - m.Left - m.Right - labelW
	plotH := f.config.Height - m.Top - m.Bottom

	barH := plotH / float64(n)
	barPad := barH * 0.15

	xScale := scale.NewLinearScaleNice(vMin, vMax, 0, plotW)
	zeroX := m.Left + labelW + xScale.Map(0)

	// Draw bars (horizontal)
	primaryColor := th.Palette[0]
	errorColor := th.Palette[3] // typically red

	for i := 0; i < n; i++ {
		y := m.Top + float64(i)*barH + barPad
		bh := barH - 2*barPad
		v := imps[i]

		barStart := zeroX
		barEnd := m.Left + labelW + xScale.Map(v)
		if barEnd < barStart {
			barStart, barEnd = barEnd, barStart
		}
		barW := barEnd - barStart

		if v < 0 || (hasNegative && v < 0) {
			cv.SetFillColor(errorColor)
		} else {
			cv.SetFillColor(primaryColor)
		}
		cv.SetColor(th.Background)
		cv.SetStrokeWidth(0.5)
		cv.Rect(barStart, y, barW, bh)

		// Error bars
		if i < len(errs) && errs[i] > 0 {
			ex := m.Left + labelW + xScale.Map(v)
			eLo := m.Left + labelW + xScale.Map(v-errs[i])
			eHi := m.Left + labelW + xScale.Map(v+errs[i])
			mid := y + bh/2
			cv.SetColor(th.Foreground)
			cv.SetStrokeWidth(1)
			cv.Line(eLo, mid, eHi, mid)
			cv.Line(eLo, mid-3, eLo, mid+3)
			cv.Line(eHi, mid-3, eHi, mid+3)
			_ = ex // used indirectly
		}

		// Feature name label
		cv.SetColor(th.TextMuted)
		cv.SetFillColor(nil)
		cv.SetFont(th.FontFamily, th.FontSize-2, canvas.WeightNormal)
		label := ""
		if i < len(names) {
			label = names[i]
		}
		cv.Text(m.Left+labelW-8, y+bh/2+4, label, canvas.AnchorEnd)
	}

	// Zero line
	if hasNegative {
		cv.SetColor(th.Foreground)
		cv.SetStrokeWidth(1)
		cv.Line(zeroX, m.Top, zeroX, m.Top+plotH)
	}

	// Axes
	cv.SetColor(th.Foreground)
	cv.SetStrokeWidth(1)
	cv.SetFillColor(nil)
	cv.Line(m.Left+labelW, m.Top+plotH, m.Left+labelW+plotW, m.Top+plotH)

	// X tick labels
	cv.SetColor(th.TextMuted)
	cv.SetFont(th.FontFamily, th.FontSize-2, canvas.WeightNormal)
	for _, tick := range xScale.Ticks() {
		x := m.Left + labelW + tick.Position
		cv.Line(x, m.Top+plotH, x, m.Top+plotH+4)
		cv.Text(x, m.Top+plotH+16, tick.Label, canvas.AnchorMiddle)
	}

	// X-axis label
	cv.SetColor(th.Foreground)
	cv.SetFont(th.FontFamily, th.FontSize, canvas.WeightNormal)
	cv.Text(m.Left+labelW+plotW/2, f.config.Height-8, "Importance", canvas.AnchorMiddle)
}

// prepareData applies sorting and top-N filtering.
func (f *FeatureImportance) prepareData() ([]string, []float64, []float64) {
	n := len(f.importances)
	type entry struct {
		name string
		imp  float64
		err  float64
	}
	entries := make([]entry, n)
	for i := 0; i < n; i++ {
		name := ""
		if i < len(f.names) {
			name = f.names[i]
		}
		errV := 0.0
		if i < len(f.errorBars) {
			errV = f.errorBars[i]
		}
		entries[i] = entry{name: name, imp: f.importances[i], err: errV}
	}

	if f.config.Sorted {
		sort.SliceStable(entries, func(i, j int) bool {
			return math.Abs(entries[i].imp) > math.Abs(entries[j].imp)
		})
	}

	if f.config.TopN > 0 && f.config.TopN < len(entries) {
		entries = entries[:f.config.TopN]
	}

	names := make([]string, len(entries))
	imps := make([]float64, len(entries))
	errs := make([]float64, len(entries))
	for i, e := range entries {
		names[i] = e.name
		imps[i] = e.imp
		errs[i] = e.err
	}
	return names, imps, errs
}
