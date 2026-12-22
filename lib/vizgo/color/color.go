// Package color provides color palettes, scales, and utilities for vizgo
// chart rendering. All palettes are designed to be colorblind-friendly.
package color

import (
	"fmt"
	"image/color"
	"math"
	"strconv"
	"strings"
)

// --- Palettes ---

// Default8 is an 8-color general-purpose categorical palette (colorblind-friendly).
var Default8 = []color.Color{
	color.RGBA{R: 0x1f, G: 0x77, B: 0xb4, A: 0xff}, // blue
	color.RGBA{R: 0xff, G: 0x7f, B: 0x0e, A: 0xff}, // orange
	color.RGBA{R: 0x2c, G: 0xa0, B: 0x2c, A: 0xff}, // green
	color.RGBA{R: 0xd6, G: 0x27, B: 0x28, A: 0xff}, // red
	color.RGBA{R: 0x94, G: 0x67, B: 0xbd, A: 0xff}, // purple
	color.RGBA{R: 0x8c, G: 0x56, B: 0x4b, A: 0xff}, // brown
	color.RGBA{R: 0xe3, G: 0x77, B: 0xc2, A: 0xff}, // pink
	color.RGBA{R: 0x17, G: 0xbe, B: 0xcf, A: 0xff}, // cyan
}

// Pastel8 is an 8-color softer categorical palette.
var Pastel8 = []color.Color{
	color.RGBA{R: 0xae, G: 0xc7, B: 0xe8, A: 0xff},
	color.RGBA{R: 0xff, G: 0xbb, B: 0x78, A: 0xff},
	color.RGBA{R: 0x98, G: 0xdf, B: 0x8a, A: 0xff},
	color.RGBA{R: 0xff, G: 0x98, B: 0x96, A: 0xff},
	color.RGBA{R: 0xc5, G: 0xb0, B: 0xd5, A: 0xff},
	color.RGBA{R: 0xc4, G: 0x9c, B: 0x94, A: 0xff},
	color.RGBA{R: 0xf7, G: 0xb6, B: 0xd2, A: 0xff},
	color.RGBA{R: 0x9e, G: 0xda, B: 0xe5, A: 0xff},
}

// Bold8 is an 8-color high-contrast categorical palette.
var Bold8 = []color.Color{
	color.RGBA{R: 0xe6, G: 0x19, B: 0x4b, A: 0xff}, // red
	color.RGBA{R: 0x3c, G: 0xb4, B: 0x4b, A: 0xff}, // green
	color.RGBA{R: 0x43, G: 0x63, B: 0xd8, A: 0xff}, // blue
	color.RGBA{R: 0xf5, G: 0x82, B: 0x31, A: 0xff}, // orange
	color.RGBA{R: 0x91, G: 0x1e, B: 0xb4, A: 0xff}, // purple
	color.RGBA{R: 0x42, G: 0xd4, B: 0xf4, A: 0xff}, // cyan
	color.RGBA{R: 0xf0, G: 0x32, B: 0xe6, A: 0xff}, // magenta
	color.RGBA{R: 0xfa, G: 0xbe, B: 0xd4, A: 0xff}, // pink
}

// viridisStops contains the 256 RGB values for the Viridis colormap.
// Viridis is perceptually uniform and colorblind-safe.
func generateViridis() []color.Color {
	// Viridis endpoints: dark purple → yellow
	// Simplified: generate via interpolation through key stops
	stops := [][3]uint8{
		{68, 1, 84},    // 0: dark purple
		{72, 35, 116},  // 32
		{64, 67, 135},  // 64
		{52, 94, 141},  // 96
		{33, 145, 140}, // 128
		{53, 183, 121}, // 160
		{109, 205, 89}, // 192
		{180, 222, 44}, // 224
		{253, 231, 37}, // 255: yellow
	}
	palette := make([]color.Color, 256)
	nStops := len(stops)
	for i := 0; i < 256; i++ {
		t := float64(i) / 255.0
		segIdx := t * float64(nStops-1)
		lo := int(math.Floor(segIdx))
		hi := int(math.Ceil(segIdx))
		if lo >= nStops-1 {
			lo = nStops - 2
			hi = nStops - 1
		}
		frac := segIdx - float64(lo)
		r := float64(stops[lo][0])*(1-frac) + float64(stops[hi][0])*frac
		g := float64(stops[lo][1])*(1-frac) + float64(stops[hi][1])*frac
		b := float64(stops[lo][2])*(1-frac) + float64(stops[hi][2])*frac
		palette[i] = color.RGBA{R: uint8(r), G: uint8(g), B: uint8(b), A: 255}
	}
	return palette
}

func generateSequential(start, end [3]uint8) []color.Color {
	palette := make([]color.Color, 256)
	for i := 0; i < 256; i++ {
		t := float64(i) / 255.0
		r := float64(start[0])*(1-t) + float64(end[0])*t
		g := float64(start[1])*(1-t) + float64(end[1])*t
		b := float64(start[2])*(1-t) + float64(end[2])*t
		palette[i] = color.RGBA{R: uint8(r), G: uint8(g), B: uint8(b), A: 255}
	}
	return palette
}

func generateDiverging(low, mid, high [3]uint8) []color.Color {
	palette := make([]color.Color, 256)
	for i := 0; i < 256; i++ {
		t := float64(i) / 255.0
		var r, g, b float64
		if t < 0.5 {
			t2 := t * 2
			r = float64(low[0])*(1-t2) + float64(mid[0])*t2
			g = float64(low[1])*(1-t2) + float64(mid[1])*t2
			b = float64(low[2])*(1-t2) + float64(mid[2])*t2
		} else {
			t2 := (t - 0.5) * 2
			r = float64(mid[0])*(1-t2) + float64(high[0])*t2
			g = float64(mid[1])*(1-t2) + float64(high[1])*t2
			b = float64(mid[2])*(1-t2) + float64(high[2])*t2
		}
		palette[i] = color.RGBA{R: uint8(r), G: uint8(g), B: uint8(b), A: 255}
	}
	return palette
}

// Viridis is a perceptually uniform, colorblind-safe sequential palette.
var Viridis = generateViridis()

// Blues is a single-hue blue sequential palette.
var Blues = generateSequential([3]uint8{247, 251, 255}, [3]uint8{8, 48, 107})

// Greens is a single-hue green sequential palette.
var Greens = generateSequential([3]uint8{247, 252, 245}, [3]uint8{0, 68, 27})

// RdBu is a red-white-blue diverging palette.
var RdBu = generateDiverging([3]uint8{178, 24, 43}, [3]uint8{247, 247, 247}, [3]uint8{33, 102, 172})

// PiYG is a pink-white-green diverging palette.
var PiYG = generateDiverging([3]uint8{197, 27, 125}, [3]uint8{247, 247, 247}, [3]uint8{77, 172, 38})

// --- Scales ---

// Scale maps a value to a color.
type Scale interface {
	Map(value float64) color.Color
}

// LinearScale maps [0,1] to interpolated colors from a palette.
type LinearScale struct {
	colors  []color.Color
	missing color.Color
}

// NewLinearScale creates a scale from a palette.
func NewLinearScale(palette []color.Color) *LinearScale {
	return &LinearScale{
		colors:  palette,
		missing: color.RGBA{R: 128, G: 128, B: 128, A: 128}, // gray semi-transparent
	}
}

// WithMissing sets the color returned for NaN values.
func (s *LinearScale) WithMissing(c color.Color) *LinearScale {
	s.missing = c
	return s
}

// Map maps a value in [0,1] to a color via linear interpolation.
// Values outside [0,1] are clamped. NaN returns the missing color.
func (s *LinearScale) Map(value float64) color.Color {
	if math.IsNaN(value) {
		return s.missing
	}
	if value <= 0 {
		return s.colors[0]
	}
	if value >= 1 {
		return s.colors[len(s.colors)-1]
	}
	pos := value * float64(len(s.colors)-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	if lo == hi {
		return s.colors[lo]
	}
	frac := pos - float64(lo)
	return Lerp(s.colors[lo], s.colors[hi], frac)
}

// CategoricalScale maps integer indices to discrete palette colors.
type CategoricalScale struct {
	colors []color.Color
}

// NewCategoricalScale creates a scale from a categorical palette.
func NewCategoricalScale(palette []color.Color) *CategoricalScale {
	return &CategoricalScale{colors: palette}
}

// Map maps an integer index to a palette color. Wraps on overflow.
func (s *CategoricalScale) Map(index int) color.Color {
	if len(s.colors) == 0 {
		return color.Black
	}
	idx := index % len(s.colors)
	if idx < 0 {
		idx += len(s.colors)
	}
	return s.colors[idx]
}

// --- Utilities ---

// Lerp performs linear interpolation between two colors.
func Lerp(c1, c2 color.Color, t float64) color.Color {
	r1, g1, b1, a1 := c1.RGBA()
	r2, g2, b2, a2 := c2.RGBA()
	return color.RGBA{
		R: uint8(float64(r1>>8)*(1-t) + float64(r2>>8)*t),
		G: uint8(float64(g1>>8)*(1-t) + float64(g2>>8)*t),
		B: uint8(float64(b1>>8)*(1-t) + float64(b2>>8)*t),
		A: uint8(float64(a1>>8)*(1-t) + float64(a2>>8)*t),
	}
}

// ToHex converts a color to a #RRGGBB hex string.
func ToHex(c color.Color) string {
	r, g, b, _ := c.RGBA()
	return fmt.Sprintf("#%02X%02X%02X", r>>8, g>>8, b>>8)
}

// FromHex parses a hex color string. Supports:
// "#RRGGBB", "RRGGBB", "#RGB", "RGB", "#RRGGBBAA", "RRGGBBAA"
func FromHex(hex string) (color.Color, error) {
	hex = strings.TrimPrefix(hex, "#")
	switch len(hex) {
	case 3:
		r, err := strconv.ParseUint(string(hex[0])+string(hex[0]), 16, 8)
		if err != nil {
			return nil, fmt.Errorf("invalid hex color: %s", hex)
		}
		g, err := strconv.ParseUint(string(hex[1])+string(hex[1]), 16, 8)
		if err != nil {
			return nil, fmt.Errorf("invalid hex color: %s", hex)
		}
		b, err := strconv.ParseUint(string(hex[2])+string(hex[2]), 16, 8)
		if err != nil {
			return nil, fmt.Errorf("invalid hex color: %s", hex)
		}
		return color.RGBA{R: uint8(r), G: uint8(g), B: uint8(b), A: 255}, nil
	case 6:
		r, err := strconv.ParseUint(hex[0:2], 16, 8)
		if err != nil {
			return nil, fmt.Errorf("invalid hex color: %s", hex)
		}
		g, err := strconv.ParseUint(hex[2:4], 16, 8)
		if err != nil {
			return nil, fmt.Errorf("invalid hex color: %s", hex)
		}
		b, err := strconv.ParseUint(hex[4:6], 16, 8)
		if err != nil {
			return nil, fmt.Errorf("invalid hex color: %s", hex)
		}
		return color.RGBA{R: uint8(r), G: uint8(g), B: uint8(b), A: 255}, nil
	case 8:
		r, err := strconv.ParseUint(hex[0:2], 16, 8)
		if err != nil {
			return nil, fmt.Errorf("invalid hex color: %s", hex)
		}
		g, err := strconv.ParseUint(hex[2:4], 16, 8)
		if err != nil {
			return nil, fmt.Errorf("invalid hex color: %s", hex)
		}
		b, err := strconv.ParseUint(hex[4:6], 16, 8)
		if err != nil {
			return nil, fmt.Errorf("invalid hex color: %s", hex)
		}
		a, err := strconv.ParseUint(hex[6:8], 16, 8)
		if err != nil {
			return nil, fmt.Errorf("invalid hex color: %s", hex)
		}
		return color.RGBA{R: uint8(r), G: uint8(g), B: uint8(b), A: uint8(a)}, nil
	default:
		return nil, fmt.Errorf("invalid hex color length: %s", hex)
	}
}

// WithAlpha returns a copy of the color with the given alpha value.
func WithAlpha(c color.Color, a uint8) color.Color {
	r, g, b, _ := c.RGBA()
	return color.RGBA{R: uint8(r >> 8), G: uint8(g >> 8), B: uint8(b >> 8), A: a}
}
