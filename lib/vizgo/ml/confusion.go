package ml

import (
	"fmt"
	"math"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
	vizcolor "github.com/asymmetric-effort/datascience/lib/vizgo/color"
	"github.com/asymmetric-effort/datascience/lib/vizgo/svg"
	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

// CMConfig holds configuration for a confusion matrix chart.
type CMConfig struct {
	Title      string
	Theme      theme.Theme
	Width      float64
	Height     float64
	Normalize  bool
	ColorScale *vizcolor.LinearScale
}

// ConfusionMatrix renders a classification confusion matrix.
type ConfusionMatrix struct {
	matrix [][]int
	labels []string
	config CMConfig
	err    error
}

// NewConfusionMatrix creates a confusion matrix chart.
// Matrix must be square (n×n). Non-square returns an error.
func NewConfusionMatrix(matrix [][]int, labels []string) *ConfusionMatrix {
	cm := &ConfusionMatrix{
		config: CMConfig{
			Theme:  theme.Dark,
			Width:  800,
			Height: 800,
		},
	}

	if len(matrix) == 0 {
		cm.matrix = matrix
		cm.labels = labels
		return cm
	}

	n := len(matrix)
	for i, row := range matrix {
		if len(row) != n {
			cm.err = fmt.Errorf("confusion matrix: non-square matrix (row %d has %d cols, expected %d)", i, len(row), n)
			return cm
		}
	}

	// Copy matrix
	cm.matrix = make([][]int, n)
	for i := range matrix {
		cm.matrix[i] = make([]int, n)
		copy(cm.matrix[i], matrix[i])
	}
	cm.labels = make([]string, len(labels))
	copy(cm.labels, labels)

	return cm
}

func (c *ConfusionMatrix) Err() error                               { return c.err }
func (c *ConfusionMatrix) WithTitle(t string) *ConfusionMatrix      { c.config.Title = t; return c }
func (c *ConfusionMatrix) WithTheme(t theme.Theme) *ConfusionMatrix { c.config.Theme = t; return c }
func (c *ConfusionMatrix) WithWidth(w float64) *ConfusionMatrix     { c.config.Width = w; return c }
func (c *ConfusionMatrix) WithHeight(h float64) *ConfusionMatrix    { c.config.Height = h; return c }
func (c *ConfusionMatrix) WithNormalize(n bool) *ConfusionMatrix    { c.config.Normalize = n; return c }
func (c *ConfusionMatrix) WithColorScale(cs *vizcolor.LinearScale) *ConfusionMatrix {
	c.config.ColorScale = cs
	return c
}

func (c *ConfusionMatrix) SVG() string {
	r := svg.New(c.config.Width, c.config.Height)
	c.Render(r)
	return r.SVG()
}

func (c *ConfusionMatrix) SaveSVG(filename string) error {
	r := svg.New(c.config.Width, c.config.Height)
	c.Render(r)
	return r.SaveSVG(filename)
}

func (c *ConfusionMatrix) Render(cv canvas.Canvas) {
	th := c.config.Theme

	// Background
	cv.SetColor(th.Background)
	cv.SetFillColor(th.Background)
	cv.SetStrokeWidth(0)
	cv.Rect(0, 0, c.config.Width, c.config.Height)

	// Title
	if c.config.Title != "" {
		cv.SetColor(th.Foreground)
		cv.SetFillColor(nil)
		cv.SetFont(th.FontFamily, th.TitleFontSize, canvas.WeightBold)
		cv.Text(c.config.Width/2, 28, c.config.Title, canvas.AnchorMiddle)
	}

	if c.err != nil || len(c.matrix) == 0 {
		return
	}

	n := len(c.matrix)
	labelOffset := 60.0
	if len(c.labels) > 0 {
		labelOffset = 80
	}
	topOffset := 50.0
	if c.config.Title != "" {
		topOffset = 60
	}

	plotW := c.config.Width - labelOffset - 40
	plotH := c.config.Height - topOffset - labelOffset
	cellW := plotW / float64(n)
	cellH := plotH / float64(n)

	// Find max value for color scaling
	maxVal := 0
	for _, row := range c.matrix {
		for _, v := range row {
			if v > maxVal {
				maxVal = v
			}
		}
	}
	if maxVal == 0 {
		maxVal = 1
	}

	// Color scale
	cs := c.config.ColorScale
	if cs == nil {
		cs = vizcolor.NewLinearScale(vizcolor.Blues)
	}

	// Compute normalized values
	var normalized [][]float64
	if c.config.Normalize {
		normalized = make([][]float64, n)
		for i := range c.matrix {
			normalized[i] = make([]float64, n)
			rowSum := 0
			for _, v := range c.matrix[i] {
				rowSum += v
			}
			for j, v := range c.matrix[i] {
				if rowSum > 0 {
					normalized[i][j] = float64(v) / float64(rowSum)
				}
			}
		}
	}

	// Draw cells
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			x := labelOffset + float64(j)*cellW
			y := topOffset + float64(i)*cellH

			// Color intensity
			var t float64
			if c.config.Normalize && normalized != nil {
				t = normalized[i][j]
			} else {
				t = float64(c.matrix[i][j]) / float64(maxVal)
			}
			cellColor := cs.Map(t)

			cv.SetFillColor(cellColor)
			cv.SetColor(th.Background)
			cv.SetStrokeWidth(1)
			cv.Rect(x, y, cellW, cellH)

			// Cell label
			cv.SetColor(th.Foreground)
			cv.SetFillColor(nil)
			cv.SetFont(th.FontFamily, th.FontSize, canvas.WeightBold)
			var label string
			if c.config.Normalize && normalized != nil {
				pct := int(math.Round(normalized[i][j] * 100))
				label = fmt.Sprintf("%d%%", pct)
			} else {
				label = fmt.Sprintf("%d", c.matrix[i][j])
			}
			cv.Text(x+cellW/2, y+cellH/2+5, label, canvas.AnchorMiddle)
		}
	}

	// Row labels (true class)
	if len(c.labels) > 0 {
		cv.SetColor(th.TextMuted)
		cv.SetFillColor(nil)
		cv.SetFont(th.FontFamily, th.FontSize-2, canvas.WeightNormal)
		for i := 0; i < n && i < len(c.labels); i++ {
			y := topOffset + float64(i)*cellH + cellH/2 + 4
			cv.Text(labelOffset-8, y, c.labels[i], canvas.AnchorEnd)
		}
	}

	// Column labels (predicted class)
	if len(c.labels) > 0 {
		cv.SetColor(th.TextMuted)
		cv.SetFont(th.FontFamily, th.FontSize-2, canvas.WeightNormal)
		for j := 0; j < n && j < len(c.labels); j++ {
			x := labelOffset + float64(j)*cellW + cellW/2
			cv.Text(x, topOffset-8, c.labels[j], canvas.AnchorMiddle)
		}
	}

	// Axis titles
	cv.SetColor(th.Foreground)
	cv.SetFont(th.FontFamily, th.FontSize, canvas.WeightNormal)
	cv.Text(12, topOffset+plotH/2, "True", canvas.AnchorMiddle)
	cv.Text(labelOffset+plotW/2, c.config.Height-8, "Predicted", canvas.AnchorMiddle)
}
