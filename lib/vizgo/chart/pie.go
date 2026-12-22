package chart

import (
	"errors"
	"fmt"
	"math"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
	vizcolor "github.com/asymmetric-effort/datascience/lib/vizgo/color"
	"github.com/asymmetric-effort/datascience/lib/vizgo/svg"
	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

// PieConfig holds configuration for a pie chart.
type PieConfig struct {
	Title      string
	Theme      theme.Theme
	Width      float64
	Height     float64
	DonutHole  float64         // 0 = pie, (0,0.95) = donut ratio
	Explode    map[int]float64 // slice index → offset distance
	StartAngle float64         // radians; default π/2 (12 o'clock)
	Legend     bool
	MinSlice   float64 // fraction threshold (0–1); smaller slices grouped into "Other"
}

// PieChart renders proportional data as filled wedges.
type PieChart struct {
	labels []string
	values []float64
	config PieConfig
	err    error
}

// NewPieChart creates a pie chart from labels and values.
// Returns an error-carrying chart if values contain negatives or NaN.
func NewPieChart(labels []string, values []float64) *PieChart {
	p := &PieChart{
		config: PieConfig{
			Theme:      theme.Dark,
			Width:      1200,
			Height:     800,
			StartAngle: math.Pi / 2, // 12 o'clock
		},
	}

	// Validate inputs
	if len(values) == 0 {
		p.err = errors.New("pie chart: empty data")
		return p
	}
	for i, v := range values {
		if math.IsNaN(v) {
			p.err = fmt.Errorf("pie chart: NaN value at index %d", i)
			return p
		}
		if v < 0 {
			p.err = fmt.Errorf("pie chart: negative value %g at index %d", v, i)
			return p
		}
	}

	// Copy inputs (never mutate caller's slices)
	p.labels = make([]string, len(labels))
	copy(p.labels, labels)
	p.values = make([]float64, len(values))
	copy(p.values, values)

	return p
}

// Err returns any construction-time error.
func (p *PieChart) Err() error { return p.err }

// Chainable configuration

func (p *PieChart) WithTitle(t string) *PieChart      { p.config.Title = t; return p }
func (p *PieChart) WithTheme(t theme.Theme) *PieChart { p.config.Theme = t; return p }
func (p *PieChart) WithWidth(w float64) *PieChart     { p.config.Width = w; return p }
func (p *PieChart) WithHeight(h float64) *PieChart    { p.config.Height = h; return p }
func (p *PieChart) WithLegend(l bool) *PieChart       { p.config.Legend = l; return p }
func (p *PieChart) WithMinSlice(m float64) *PieChart  { p.config.MinSlice = m; return p }

func (p *PieChart) WithStartAngle(a float64) *PieChart {
	p.config.StartAngle = a
	return p
}

func (p *PieChart) WithDonutHole(ratio float64) *PieChart {
	if ratio <= 0 {
		ratio = 0
	}
	if ratio > 0.95 {
		ratio = 0.95
	}
	p.config.DonutHole = ratio
	return p
}

func (p *PieChart) WithExplode(index int, distance float64) *PieChart {
	if p.config.Explode == nil {
		p.config.Explode = make(map[int]float64)
	}
	p.config.Explode[index] = distance
	return p
}

// SVG renders and returns SVG string. Returns empty SVG on error.
func (p *PieChart) SVG() string {
	r := svg.New(p.config.Width, p.config.Height)
	p.Render(r)
	return r.SVG()
}

// SaveSVG renders and saves to file.
func (p *PieChart) SaveSVG(filename string) error {
	r := svg.New(p.config.Width, p.config.Height)
	p.Render(r)
	return r.SaveSVG(filename)
}

// Render draws the pie chart onto a canvas.
func (p *PieChart) Render(cv canvas.Canvas) {
	th := p.config.Theme

	// Background
	cv.SetColor(th.Background)
	cv.SetFillColor(th.Background)
	cv.SetStrokeWidth(0)
	cv.Rect(0, 0, p.config.Width, p.config.Height)

	// Title
	if p.config.Title != "" {
		cv.SetColor(th.Foreground)
		cv.SetFillColor(nil)
		cv.SetFont(th.FontFamily, th.TitleFontSize, canvas.WeightBold)
		cv.Text(p.config.Width/2, 30, p.config.Title, canvas.AnchorMiddle)
	}

	if p.err != nil {
		return
	}

	// Prepare slices: filter zeros, apply min-slice grouping
	sliceLabels, sliceValues := p.prepareSlices()
	if len(sliceValues) == 0 {
		return
	}

	total := 0.0
	for _, v := range sliceValues {
		total += v
	}
	if total == 0 {
		return
	}

	// Compute percentage labels that sum to exactly 100%
	pctLabels := computePercentages(sliceValues, total)

	// Layout
	legendWidth := 0.0
	if p.config.Legend {
		legendWidth = 200
	}
	cx := (p.config.Width - legendWidth) / 2
	cy := p.config.Height / 2
	if p.config.Title != "" {
		cy += 15
	}
	maxR := math.Min(cx-40, cy-50)
	if maxR < 20 {
		maxR = 20
	}
	outerR := maxR
	innerR := outerR * p.config.DonutHole

	// Draw slices
	angle := p.config.StartAngle
	nSlices := len(sliceValues)

	for i := 0; i < nSlices; i++ {
		frac := sliceValues[i] / total
		sweep := frac * 2 * math.Pi

		// Slice color
		var sliceColor interface {
			RGBA() (uint32, uint32, uint32, uint32)
		}
		if i < len(th.Palette) {
			sliceColor = th.Palette[i]
		} else {
			sliceColor = vizcolor.Default8[i%len(vizcolor.Default8)]
		}

		startA := angle
		endA := angle + sweep

		// Explosion offset
		sliceCx, sliceCy := cx, cy
		if dist, ok := p.config.Explode[i]; ok && dist > 0 {
			midAngle := startA + sweep/2
			sliceCx += dist * math.Cos(midAngle)
			sliceCy -= dist * math.Sin(midAngle)
		}

		cv.SetFillColor(sliceColor)
		cv.SetColor(th.Background) // border between slices
		cv.SetStrokeWidth(1)

		if nSlices == 1 {
			// Full circle — special case
			if innerR > 0 {
				// Donut: draw two concentric circles
				cv.SetFillColor(sliceColor)
				cv.SetColor(th.Background)
				cv.Circle(sliceCx, sliceCy, outerR)
				// Inner hole
				cv.SetFillColor(th.Background)
				cv.SetColor(th.Background)
				cv.Circle(sliceCx, sliceCy, innerR)
			} else {
				cv.Circle(sliceCx, sliceCy, outerR)
			}
		} else {
			cv.Sector(sliceCx, sliceCy, innerR, outerR, startA, endA)
		}

		// Label: "Category (XX%)"
		labelAngle := startA + sweep/2
		labelR := outerR + 16
		if innerR > 0 {
			labelR = (outerR+innerR)/2 + 0
		}
		// For outside labels use outerR + offset
		if innerR <= 0 || outerR-innerR < 40 {
			labelR = outerR + 16
		}
		lx := sliceCx + labelR*math.Cos(labelAngle)
		ly := sliceCy - labelR*math.Sin(labelAngle)

		labelText := pctLabels[i]
		if i < len(sliceLabels) && sliceLabels[i] != "" {
			labelText = sliceLabels[i] + " (" + pctLabels[i] + ")"
		}

		cv.SetColor(th.Foreground)
		cv.SetFillColor(nil)
		cv.SetFont(th.FontFamily, th.FontSize-2, canvas.WeightNormal)

		anc := canvas.AnchorMiddle
		cosA := math.Cos(labelAngle)
		if cosA > 0.1 {
			anc = canvas.AnchorStart
		} else if cosA < -0.1 {
			anc = canvas.AnchorEnd
		}
		cv.Text(lx, ly, labelText, anc)

		angle = endA
	}

	// Legend
	if p.config.Legend {
		p.drawLegend(cv, th, sliceLabels, pctLabels, p.config.Width-legendWidth+10, 60)
	}
}

// prepareSlices filters zeros and applies min-slice grouping.
func (p *PieChart) prepareSlices() ([]string, []float64) {
	// Filter zero values
	var labels []string
	var values []float64
	total := 0.0
	for i, v := range p.values {
		if v <= 0 {
			continue
		}
		total += v
		lbl := ""
		if i < len(p.labels) {
			lbl = p.labels[i]
		}
		labels = append(labels, lbl)
		values = append(values, v)
	}

	if total == 0 || p.config.MinSlice <= 0 {
		return labels, values
	}

	// Group small slices into "Other"
	var outLabels []string
	var outValues []float64
	otherSum := 0.0
	for i, v := range values {
		if v/total < p.config.MinSlice {
			otherSum += v
		} else {
			outLabels = append(outLabels, labels[i])
			outValues = append(outValues, v)
		}
	}
	if otherSum > 0 {
		outLabels = append(outLabels, "Other")
		outValues = append(outValues, otherSum)
	}
	return outLabels, outValues
}

// computePercentages returns formatted percentage strings that sum to exactly 100%.
// Uses largest remainder method for rounding.
func computePercentages(values []float64, total float64) []string {
	n := len(values)
	exact := make([]float64, n)
	floored := make([]int, n)
	sumFloored := 0

	for i, v := range values {
		exact[i] = (v / total) * 100.0
		floored[i] = int(math.Floor(exact[i]))
		sumFloored += floored[i]
	}

	remainder := 100 - sumFloored
	// Distribute remainder to entries with largest fractional parts
	type indexRemainder struct {
		idx  int
		frac float64
	}
	entries := make([]indexRemainder, n)
	for i := range entries {
		entries[i] = indexRemainder{idx: i, frac: exact[i] - float64(floored[i])}
	}
	// Sort by fractional part descending (stable: by index ascending for ties)
	for i := 0; i < len(entries)-1; i++ {
		for j := i + 1; j < len(entries); j++ {
			if entries[j].frac > entries[i].frac ||
				(entries[j].frac == entries[i].frac && entries[j].idx < entries[i].idx) {
				entries[i], entries[j] = entries[j], entries[i]
			}
		}
	}
	for i := 0; i < remainder && i < n; i++ {
		floored[entries[i].idx]++
	}

	result := make([]string, n)
	for i := range result {
		result[i] = fmt.Sprintf("%d%%", floored[i])
	}
	return result
}

func (p *PieChart) drawLegend(cv canvas.Canvas, th theme.Theme, labels, pcts []string, x, y float64) {
	cv.SetFont(th.FontFamily, th.FontSize-2, canvas.WeightNormal)
	for i := range labels {
		ly := y + float64(i)*22

		var sliceColor interface {
			RGBA() (uint32, uint32, uint32, uint32)
		}
		if i < len(th.Palette) {
			sliceColor = th.Palette[i]
		} else {
			sliceColor = vizcolor.Default8[i%len(vizcolor.Default8)]
		}

		cv.SetFillColor(sliceColor)
		cv.SetColor(sliceColor)
		cv.SetStrokeWidth(0)
		cv.Rect(x, ly-8, 14, 14)

		lbl := ""
		if i < len(labels) {
			lbl = labels[i]
		}
		if i < len(pcts) {
			lbl += " (" + pcts[i] + ")"
		}
		cv.SetColor(th.Foreground)
		cv.SetFillColor(nil)
		cv.Text(x+20, ly+4, lbl, canvas.AnchorStart)
	}
}
