package chart

import (
	"fmt"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
	"github.com/asymmetric-effort/datascience/lib/vizgo/svg"
	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

// cellKey identifies a grid cell by (row, col).
type cellKey [2]int

// cellEntry stores a chart and its optional span.
type cellEntry struct {
	chart   canvas.Renderable
	rowSpan int
	colSpan int
}

// FigureConfig holds configuration for a figure.
type FigureConfig struct {
	Title   string
	Theme   theme.Theme
	Width   float64
	Height  float64
	Spacing float64 // pixels between cells
}

// Figure arranges multiple charts in a grid layout.
type Figure struct {
	rows, cols int
	cells      map[cellKey]cellEntry
	config     FigureConfig
	err        error
}

// NewFigure creates a new figure with the given grid dimensions.
func NewFigure(rows, cols int) *Figure {
	f := &Figure{
		rows:  rows,
		cols:  cols,
		cells: make(map[cellKey]cellEntry),
		config: FigureConfig{
			Theme:   theme.Dark,
			Width:   2400,
			Height:  1600,
			Spacing: 10,
		},
	}
	if rows <= 0 || cols <= 0 {
		f.err = fmt.Errorf("figure: invalid grid dimensions %dx%d", rows, cols)
	}
	return f
}

// Err returns any construction-time error.
func (f *Figure) Err() error { return f.err }

// Chainable configuration

func (f *Figure) WithTitle(t string) *Figure      { f.config.Title = t; return f }
func (f *Figure) WithTheme(t theme.Theme) *Figure { f.config.Theme = t; return f }
func (f *Figure) WithWidth(w float64) *Figure     { f.config.Width = w; return f }
func (f *Figure) WithHeight(h float64) *Figure    { f.config.Height = h; return f }
func (f *Figure) WithSpacing(s float64) *Figure   { f.config.Spacing = s; return f }
func (f *Figure) WithSize(w, h float64) *Figure   { f.config.Width = w; f.config.Height = h; return f }

// Set places a chart in the given cell. Returns error for out-of-bounds.
func (f *Figure) Set(row, col int, chart canvas.Renderable) *Figure {
	if f.err != nil {
		return f
	}
	if row < 0 || row >= f.rows || col < 0 || col >= f.cols {
		f.err = fmt.Errorf("figure: cell (%d,%d) out of bounds for %dx%d grid", row, col, f.rows, f.cols)
		return f
	}
	f.cells[cellKey{row, col}] = cellEntry{chart: chart, rowSpan: 1, colSpan: 1}
	return f
}

// SetSpan places a chart spanning multiple cells.
func (f *Figure) SetSpan(row, col, rowSpan, colSpan int, chart canvas.Renderable) *Figure {
	if f.err != nil {
		return f
	}
	if row < 0 || row >= f.rows || col < 0 || col >= f.cols {
		f.err = fmt.Errorf("figure: cell (%d,%d) out of bounds for %dx%d grid", row, col, f.rows, f.cols)
		return f
	}
	if rowSpan < 1 {
		rowSpan = 1
	}
	if colSpan < 1 {
		colSpan = 1
	}
	if row+rowSpan > f.rows {
		f.err = fmt.Errorf("figure: span (%d,%d)+(%d,%d) exceeds grid %dx%d", row, col, rowSpan, colSpan, f.rows, f.cols)
		return f
	}
	if col+colSpan > f.cols {
		f.err = fmt.Errorf("figure: span (%d,%d)+(%d,%d) exceeds grid %dx%d", row, col, rowSpan, colSpan, f.rows, f.cols)
		return f
	}
	f.cells[cellKey{row, col}] = cellEntry{chart: chart, rowSpan: rowSpan, colSpan: colSpan}
	return f
}

// SVG renders and returns SVG string.
func (f *Figure) SVG() string {
	r := svg.New(f.config.Width, f.config.Height)
	f.Render(r)
	return r.SVG()
}

// SaveSVG renders and saves to file.
func (f *Figure) SaveSVG(filename string) error {
	r := svg.New(f.config.Width, f.config.Height)
	f.Render(r)
	return r.SaveSVG(filename)
}

// Render draws the figure layout onto a canvas.
func (f *Figure) Render(cv canvas.Canvas) {
	th := f.config.Theme

	// Background
	cv.SetColor(th.Background)
	cv.SetFillColor(th.Background)
	cv.SetStrokeWidth(0)
	cv.Rect(0, 0, f.config.Width, f.config.Height)

	// Title
	titleHeight := 0.0
	if f.config.Title != "" {
		titleHeight = 40
		cv.SetColor(th.Foreground)
		cv.SetFillColor(nil)
		cv.SetFont(th.FontFamily, th.TitleFontSize, canvas.WeightBold)
		cv.Text(f.config.Width/2, 28, f.config.Title, canvas.AnchorMiddle)
	}

	if f.err != nil {
		return
	}

	spacing := f.config.Spacing
	gridW := f.config.Width - spacing*2
	gridH := f.config.Height - titleHeight - spacing*2

	cellW := (gridW - spacing*float64(f.cols-1)) / float64(f.cols)
	cellH := (gridH - spacing*float64(f.rows-1)) / float64(f.rows)

	// Render each cell in deterministic order (row-major)
	for row := 0; row < f.rows; row++ {
		for col := 0; col < f.cols; col++ {
			entry, ok := f.cells[cellKey{row, col}]
			if !ok || entry.chart == nil {
				continue
			}

			// Calculate cell position and size (accounting for spans)
			x := spacing + float64(col)*(cellW+spacing)
			y := titleHeight + spacing + float64(row)*(cellH+spacing)
			w := cellW*float64(entry.colSpan) + spacing*float64(entry.colSpan-1)
			h := cellH*float64(entry.rowSpan) + spacing*float64(entry.rowSpan-1)

			// Create group for this cell
			groupID := fmt.Sprintf("cell-%d-%d", row, col)
			cv.Group(groupID)

			// Render chart into sub-canvas at the cell's position
			sub := NewSubCanvas(cv, x, y, w, h)
			entry.chart.Render(sub)

			cv.GroupEnd()
		}
	}
}
