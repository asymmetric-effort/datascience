// Package theme provides theming for vizgo charts. Themes control colors,
// fonts, margins, and dimensions for consistent visual styling.
package theme

import "image/color"

// Margin defines spacing around the plot area.
type Margin struct {
	Top    float64
	Right  float64
	Bottom float64
	Left   float64
}

// Theme defines the visual styling for a chart.
type Theme struct {
	Background    color.Color
	Foreground    color.Color // primary text, axis lines
	TextMuted     color.Color // secondary text (subtitles, tick labels)
	GridColor     color.Color
	BorderColor   color.Color
	Palette       []color.Color // categorical series colors
	FontFamily    string
	FontSize      float64 // base font size (px)
	TitleFontSize float64
	LineWidth     float64 // default stroke width
	PointSize     float64 // default scatter point radius
	Margin        Margin
	Width         float64 // default canvas width
	Height        float64 // default canvas height
}

// clampMargin ensures margin values are non-negative.
func clampMargin(m Margin) Margin {
	if m.Top < 0 {
		m.Top = 0
	}
	if m.Right < 0 {
		m.Right = 0
	}
	if m.Bottom < 0 {
		m.Bottom = 0
	}
	if m.Left < 0 {
		m.Left = 0
	}
	return m
}

// GetMargin returns the theme's margin with negative values clamped to 0.
func (t Theme) GetMargin() Margin {
	return clampMargin(t.Margin)
}

// Dark is the default theme matching the datascience project website.
var Dark = Theme{
	Background:  color.RGBA{R: 0x0f, G: 0x17, B: 0x2a, A: 0xff}, // #0f172a
	Foreground:  color.RGBA{R: 0xf1, G: 0xf5, B: 0xf9, A: 0xff}, // #f1f5f9
	TextMuted:   color.RGBA{R: 0x94, G: 0xa3, B: 0xb8, A: 0xff}, // #94a3b8
	GridColor:   color.RGBA{R: 0x33, G: 0x41, B: 0x55, A: 0x80}, // #334155 semi-transparent
	BorderColor: color.RGBA{R: 0x33, G: 0x41, B: 0x55, A: 0xff}, // #334155
	Palette: []color.Color{
		color.RGBA{R: 0x5e, G: 0xea, B: 0xd4, A: 0xff}, // teal (primary)
		color.RGBA{R: 0x2d, G: 0xd4, B: 0xbf, A: 0xff},
		color.RGBA{R: 0x38, G: 0xbd, B: 0xf8, A: 0xff},
		color.RGBA{R: 0xa7, G: 0x8b, B: 0xfa, A: 0xff},
		color.RGBA{R: 0xfb, G: 0x92, B: 0x3c, A: 0xff},
		color.RGBA{R: 0xf4, G: 0x72, B: 0xb6, A: 0xff},
		color.RGBA{R: 0x34, G: 0xd3, B: 0x99, A: 0xff},
		color.RGBA{R: 0xfa, G: 0xcc, B: 0x15, A: 0xff},
	},
	FontFamily:    "-apple-system, BlinkMacSystemFont, sans-serif",
	FontSize:      14,
	TitleFontSize: 18,
	LineWidth:     1.5,
	PointSize:     4,
	Margin:        Margin{Top: 40, Right: 20, Bottom: 50, Left: 60},
	Width:         1200,
	Height:        800,
}

// Light is a white-background theme for publication/print.
var Light = Theme{
	Background:  color.RGBA{R: 0xff, G: 0xff, B: 0xff, A: 0xff},
	Foreground:  color.RGBA{R: 0x0f, G: 0x17, B: 0x2a, A: 0xff},
	TextMuted:   color.RGBA{R: 0x64, G: 0x74, B: 0x8b, A: 0xff},
	GridColor:   color.RGBA{R: 0xe2, G: 0xe8, B: 0xf0, A: 0xff},
	BorderColor: color.RGBA{R: 0xe2, G: 0xe8, B: 0xf0, A: 0xff},
	Palette: []color.Color{
		color.RGBA{R: 0x3b, G: 0x82, B: 0xf6, A: 0xff}, // blue (primary)
		color.RGBA{R: 0xef, G: 0x44, B: 0x44, A: 0xff},
		color.RGBA{R: 0x22, G: 0xc5, B: 0x5e, A: 0xff},
		color.RGBA{R: 0xf5, G: 0x9e, B: 0x0b, A: 0xff},
		color.RGBA{R: 0x8b, G: 0x5c, B: 0xf6, A: 0xff},
		color.RGBA{R: 0xec, G: 0x48, B: 0x99, A: 0xff},
		color.RGBA{R: 0x14, G: 0xb8, B: 0xa6, A: 0xff},
		color.RGBA{R: 0xf9, G: 0x73, B: 0x16, A: 0xff},
	},
	FontFamily:    "-apple-system, BlinkMacSystemFont, sans-serif",
	FontSize:      14,
	TitleFontSize: 18,
	LineWidth:     1.5,
	PointSize:     4,
	Margin:        Margin{Top: 40, Right: 20, Bottom: 50, Left: 60},
	Width:         1200,
	Height:        800,
}

// Minimal is a light theme with no grid and minimal chrome.
var Minimal = Theme{
	Background:    color.RGBA{R: 0xff, G: 0xff, B: 0xff, A: 0xff},
	Foreground:    color.RGBA{R: 0x1a, G: 0x1a, B: 0x1a, A: 0xff},
	TextMuted:     color.RGBA{R: 0x99, G: 0x99, B: 0x99, A: 0xff},
	GridColor:     color.RGBA{A: 0x00}, // transparent — no grid
	BorderColor:   color.RGBA{R: 0xcc, G: 0xcc, B: 0xcc, A: 0xff},
	Palette:       Light.Palette,
	FontFamily:    "-apple-system, BlinkMacSystemFont, sans-serif",
	FontSize:      14,
	TitleFontSize: 18,
	LineWidth:     1,
	PointSize:     3,
	Margin:        Margin{Top: 30, Right: 15, Bottom: 40, Left: 50},
	Width:         1200,
	Height:        800,
}

// Publication is a journal-ready theme with serif fonts and thicker lines.
var Publication = Theme{
	Background:  color.RGBA{R: 0xff, G: 0xff, B: 0xff, A: 0xff},
	Foreground:  color.RGBA{R: 0x00, G: 0x00, B: 0x00, A: 0xff},
	TextMuted:   color.RGBA{R: 0x33, G: 0x33, B: 0x33, A: 0xff},
	GridColor:   color.RGBA{R: 0xdd, G: 0xdd, B: 0xdd, A: 0xff},
	BorderColor: color.RGBA{R: 0x00, G: 0x00, B: 0x00, A: 0xff},
	Palette: []color.Color{
		color.RGBA{R: 0x00, G: 0x00, B: 0x00, A: 0xff}, // black
		color.RGBA{R: 0x88, G: 0x88, B: 0x88, A: 0xff}, // gray
		color.RGBA{R: 0xcc, G: 0x00, B: 0x00, A: 0xff}, // red
		color.RGBA{R: 0x00, G: 0x00, B: 0xcc, A: 0xff}, // blue
		color.RGBA{R: 0x00, G: 0x88, B: 0x00, A: 0xff}, // green
		color.RGBA{R: 0xcc, G: 0x88, B: 0x00, A: 0xff}, // orange
		color.RGBA{R: 0x88, G: 0x00, B: 0x88, A: 0xff}, // purple
		color.RGBA{R: 0x00, G: 0x88, B: 0x88, A: 0xff}, // teal
	},
	FontFamily:    "Georgia, 'Times New Roman', serif",
	FontSize:      16,
	TitleFontSize: 22,
	LineWidth:     2,
	PointSize:     5,
	Margin:        Margin{Top: 50, Right: 30, Bottom: 60, Left: 70},
	Width:         1200,
	Height:        800,
}
