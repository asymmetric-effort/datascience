// Package scale provides axis scales (linear, log, categorical) and tick
// generation for vizgo chart axes.
package scale

import (
	"fmt"
	"math"
	"strings"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
)

// Tick represents a single tick mark on an axis.
type Tick struct {
	Value    float64
	Position float64
	Label    string
}

// Scale maps data values to pixel positions and generates ticks.
type Scale interface {
	Map(value float64) float64
	Inverse(pixel float64) float64
	Ticks() []Tick
	Domain() (min, max float64)
	Range() (min, max float64)
}

// --- LinearScale ---

// LinearScale maps data values linearly to pixel positions.
type LinearScale struct {
	domainMin, domainMax float64
	rangeMin, rangeMax   float64
	niceApplied          bool
}

// NewLinearScale creates a scale mapping [domainMin, domainMax] to [rangeMin, rangeMax].
func NewLinearScale(domainMin, domainMax, rangeMin, rangeMax float64) *LinearScale {
	return &LinearScale{
		domainMin: domainMin, domainMax: domainMax,
		rangeMin: rangeMin, rangeMax: rangeMax,
	}
}

// NewLinearScaleNice creates a scale with auto-computed "nice" domain bounds.
func NewLinearScaleNice(dataMin, dataMax, rangeMin, rangeMax float64) *LinearScale {
	niceMin, niceMax := niceRange(dataMin, dataMax)
	return &LinearScale{
		domainMin: niceMin, domainMax: niceMax,
		rangeMin: rangeMin, rangeMax: rangeMax,
		niceApplied: true,
	}
}

// Map converts a data value to a pixel position.
func (s *LinearScale) Map(value float64) float64 {
	span := s.domainMax - s.domainMin
	if span == 0 {
		return (s.rangeMin + s.rangeMax) / 2
	}
	t := (value - s.domainMin) / span
	return s.rangeMin + t*(s.rangeMax-s.rangeMin)
}

// Inverse converts a pixel position back to a data value.
func (s *LinearScale) Inverse(pixel float64) float64 {
	rSpan := s.rangeMax - s.rangeMin
	if rSpan == 0 {
		return (s.domainMin + s.domainMax) / 2
	}
	t := (pixel - s.rangeMin) / rSpan
	return s.domainMin + t*(s.domainMax-s.domainMin)
}

// Ticks generates evenly-spaced "nice" tick marks.
func (s *LinearScale) Ticks() []Tick {
	span := s.domainMax - s.domainMin
	if span == 0 {
		return []Tick{{Value: s.domainMin, Position: s.Map(s.domainMin), Label: FmtTickLabel(s.domainMin)}}
	}
	step := niceStep(span, 8)
	start := math.Ceil(s.domainMin/step) * step
	var ticks []Tick
	for v := start; v <= s.domainMax+step*0.001; v += step {
		if v > s.domainMax+step*0.5 { // defensive: for-condition already tighter
			break
		}
		ticks = append(ticks, Tick{
			Value:    v,
			Position: s.Map(v),
			Label:    FmtTickLabel(v),
		})
	}
	if len(ticks) < 2 {
		ticks = []Tick{
			{Value: s.domainMin, Position: s.Map(s.domainMin), Label: FmtTickLabel(s.domainMin)},
			{Value: s.domainMax, Position: s.Map(s.domainMax), Label: FmtTickLabel(s.domainMax)},
		}
	}
	return ticks
}

// Domain returns the data domain bounds.
func (s *LinearScale) Domain() (float64, float64) { return s.domainMin, s.domainMax }

// Range returns the pixel range bounds.
func (s *LinearScale) Range() (float64, float64) { return s.rangeMin, s.rangeMax }

// --- LogScale ---

// LogScale maps data values logarithmically to pixel positions.
type LogScale struct {
	domainMin, domainMax float64
	rangeMin, rangeMax   float64
	base                 float64
}

// NewLogScale creates a logarithmic scale.
func NewLogScale(domainMin, domainMax, rangeMin, rangeMax, base float64) *LogScale {
	if domainMin <= 0 {
		domainMin = 1
	}
	if domainMax <= domainMin {
		domainMax = domainMin * 10
	}
	return &LogScale{
		domainMin: domainMin, domainMax: domainMax,
		rangeMin: rangeMin, rangeMax: rangeMax,
		base: base,
	}
}

// Map converts a data value to a pixel position using log scaling.
// Non-positive values are clamped to domainMin.
func (s *LogScale) Map(value float64) float64 {
	if value <= 0 {
		value = s.domainMin
	}
	logBase := math.Log(s.base)
	logMin := math.Log(s.domainMin) / logBase
	logMax := math.Log(s.domainMax) / logBase
	logVal := math.Log(value) / logBase
	span := logMax - logMin
	if span == 0 {
		return (s.rangeMin + s.rangeMax) / 2
	}
	t := (logVal - logMin) / span
	return s.rangeMin + t*(s.rangeMax-s.rangeMin)
}

// Inverse converts a pixel position back to a data value.
func (s *LogScale) Inverse(pixel float64) float64 {
	logBase := math.Log(s.base)
	logMin := math.Log(s.domainMin) / logBase
	logMax := math.Log(s.domainMax) / logBase
	rSpan := s.rangeMax - s.rangeMin
	if rSpan == 0 {
		return math.Sqrt(s.domainMin * s.domainMax)
	}
	t := (pixel - s.rangeMin) / rSpan
	logVal := logMin + t*(logMax-logMin)
	return math.Pow(s.base, logVal)
}

// Ticks generates tick marks at powers of the base.
func (s *LogScale) Ticks() []Tick {
	logBase := math.Log(s.base)
	startPow := math.Floor(math.Log(s.domainMin) / logBase)
	endPow := math.Ceil(math.Log(s.domainMax) / logBase)
	var ticks []Tick
	for p := startPow; p <= endPow; p++ {
		v := math.Pow(s.base, p)
		if v >= s.domainMin*0.999 && v <= s.domainMax*1.001 {
			ticks = append(ticks, Tick{
				Value:    v,
				Position: s.Map(v),
				Label:    FmtTickLabel(v),
			})
		}
	}
	if len(ticks) < 2 {
		ticks = []Tick{
			{Value: s.domainMin, Position: s.Map(s.domainMin), Label: FmtTickLabel(s.domainMin)},
			{Value: s.domainMax, Position: s.Map(s.domainMax), Label: FmtTickLabel(s.domainMax)},
		}
	}
	return ticks
}

func (s *LogScale) Domain() (float64, float64) { return s.domainMin, s.domainMax }
func (s *LogScale) Range() (float64, float64)  { return s.rangeMin, s.rangeMax }

// --- CategoricalScale ---

// CategoricalScale maps discrete labels to evenly-spaced positions.
type CategoricalScale struct {
	labels   []string
	rangeMin float64
	rangeMax float64
}

// NewCategoricalScale creates a categorical scale with the given labels.
func NewCategoricalScale(labels []string, rangeMin, rangeMax float64) *CategoricalScale {
	return &CategoricalScale{labels: labels, rangeMin: rangeMin, rangeMax: rangeMax}
}

// Map maps a label index to its centered position.
func (s *CategoricalScale) Map(index int) float64 {
	n := len(s.labels)
	if n == 0 {
		return (s.rangeMin + s.rangeMax) / 2
	}
	step := (s.rangeMax - s.rangeMin) / float64(n)
	return s.rangeMin + step*(float64(index)+0.5)
}

// Ticks returns a tick for each label, centered in its band.
func (s *CategoricalScale) Ticks() []Tick {
	ticks := make([]Tick, len(s.labels))
	for i, label := range s.labels {
		ticks[i] = Tick{
			Value:    float64(i),
			Position: s.Map(i),
			Label:    label,
		}
	}
	return ticks
}

func (s *CategoricalScale) Range() (float64, float64) { return s.rangeMin, s.rangeMax }

// --- Axis ---

// AxisPosition defines where the axis is drawn.
type AxisPosition int

const (
	AxisBottom AxisPosition = iota
	AxisTop
	AxisLeft
	AxisRight
)

// Axis renders an axis with tick marks, labels, and optional grid lines.
type Axis struct {
	Scale      Scale
	Position   AxisPosition
	Label      string
	GridLines  bool
	PlotWidth  float64 // for grid lines
	PlotHeight float64
}

// Render draws the axis onto a canvas.
func (a *Axis) Render(c canvas.Canvas, originX, originY float64) {
	ticks := a.Scale.Ticks()
	_, rangeMax := a.Scale.Range()

	switch a.Position {
	case AxisBottom:
		// Axis line
		c.Line(originX, originY, originX+rangeMax, originY)
		for _, tick := range ticks {
			x := originX + tick.Position
			// Tick mark
			c.Line(x, originY, x, originY+5)
			// Label
			c.Text(x, originY+18, tick.Label, canvas.AnchorMiddle)
			// Grid line
			if a.GridLines {
				c.SetDash([]float64{3, 3})
				c.Line(x, originY, x, originY-a.PlotHeight)
				c.SetDash(nil)
			}
		}
		// Axis label centered
		if a.Label != "" {
			midX := originX + rangeMax/2
			c.Text(midX, originY+35, a.Label, canvas.AnchorMiddle)
		}

	case AxisLeft:
		c.Line(originX, originY, originX, originY-rangeMax)
		for _, tick := range ticks {
			y := originY - tick.Position
			c.Line(originX-5, y, originX, y)
			c.Text(originX-8, y+4, tick.Label, canvas.AnchorEnd)
			if a.GridLines {
				c.SetDash([]float64{3, 3})
				c.Line(originX, y, originX+a.PlotWidth, y)
				c.SetDash(nil)
			}
		}
		// Y-axis label — rotated 90° (approximated by placing vertically)
		if a.Label != "" {
			midY := originY - rangeMax/2
			c.Text(originX-45, midY, a.Label, canvas.AnchorMiddle)
		}
	}
}

// --- Nice number utilities ---

// niceRange computes "nice" domain bounds for the given data range.
func niceRange(dataMin, dataMax float64) (float64, float64) {
	if dataMin == dataMax {
		if dataMin == 0 {
			return -1, 1
		}
		return dataMin - math.Abs(dataMin)*0.1, dataMax + math.Abs(dataMax)*0.1
	}
	span := dataMax - dataMin
	step := niceStep(span, 8)
	niceMin := math.Floor(dataMin/step) * step
	niceMax := math.Ceil(dataMax/step) * step
	return niceMin, niceMax
}

// niceStep computes a "nice" step size (1, 2, or 5 × 10^n) for the given
// range to produce approximately targetTicks ticks.
func niceStep(span float64, targetTicks int) float64 {
	if span <= 0 {
		return 1
	}
	rawStep := span / float64(targetTicks)
	magnitude := math.Pow(10, math.Floor(math.Log10(rawStep)))
	normalized := rawStep / magnitude
	var niceVal float64
	if normalized <= 1.5 {
		niceVal = 1
	} else if normalized <= 3.5 {
		niceVal = 2
	} else if normalized <= 7.5 {
		niceVal = 5
	} else {
		niceVal = 10
	}
	return niceVal * magnitude
}

// FmtTickLabel formats a tick value with minimal precision.
func FmtTickLabel(v float64) string {
	if v == 0 {
		return "0"
	}
	if v == math.Trunc(v) && math.Abs(v) < 1e15 {
		return fmt.Sprintf("%d", int(v))
	}
	s := fmt.Sprintf("%.6f", v)
	s = strings.TrimRight(s, "0")
	s = strings.TrimRight(s, ".")
	return s
}
