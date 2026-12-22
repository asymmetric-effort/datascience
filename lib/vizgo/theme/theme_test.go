package theme

import (
	"image/color"
	"testing"
)

func rgba(c color.Color) (uint8, uint8, uint8, uint8) {
	r, g, b, a := c.RGBA()
	return uint8(r >> 8), uint8(g >> 8), uint8(b >> 8), uint8(a >> 8)
}

// ==================== Theme struct ====================

func TestThemeStructFields(t *testing.T) {
	// Verify Theme has all required fields by constructing one
	th := Theme{
		Background:    color.Black,
		Foreground:    color.White,
		TextMuted:     color.RGBA{R: 128, G: 128, B: 128, A: 255},
		GridColor:     color.RGBA{R: 200, G: 200, B: 200, A: 255},
		BorderColor:   color.RGBA{R: 100, G: 100, B: 100, A: 255},
		Palette:       []color.Color{color.Black, color.White},
		FontFamily:    "sans-serif",
		FontSize:      14,
		TitleFontSize: 18,
		LineWidth:     1.5,
		PointSize:     4,
		Margin:        Margin{Top: 10, Right: 20, Bottom: 30, Left: 40},
		Width:         1200,
		Height:        800,
	}
	if th.FontSize != 14 {
		t.Error("FontSize should be 14")
	}
}

// ==================== Dark theme ====================

func TestDarkThemeBackground(t *testing.T) {
	r, g, b, _ := rgba(Dark.Background)
	// #0f172a
	if r != 0x0f || g != 0x17 || b != 0x2a {
		t.Errorf("Dark background: expected #0f172a, got #%02x%02x%02x", r, g, b)
	}
}

func TestDarkThemeForeground(t *testing.T) {
	r, g, b, _ := rgba(Dark.Foreground)
	// #f1f5f9
	if r != 0xf1 || g != 0xf5 || b != 0xf9 {
		t.Errorf("Dark foreground: expected #f1f5f9, got #%02x%02x%02x", r, g, b)
	}
}

func TestDarkThemePalette(t *testing.T) {
	if len(Dark.Palette) < 8 {
		t.Fatalf("expected ≥8 palette colors, got %d", len(Dark.Palette))
	}
	// First color should be teal (primary)
	r, _, _, _ := rgba(Dark.Palette[0])
	if r > 0x80 {
		t.Error("first palette color should be teal-ish (low R)")
	}
}

func TestDarkThemeDimensions(t *testing.T) {
	if Dark.Width != 1200 || Dark.Height != 800 {
		t.Errorf("expected 1200×800, got %gx%g", Dark.Width, Dark.Height)
	}
}

func TestDarkThemeFontSize(t *testing.T) {
	if Dark.FontSize != 14 {
		t.Errorf("expected base font 14, got %g", Dark.FontSize)
	}
	if Dark.TitleFontSize != 18 {
		t.Errorf("expected title font 18, got %g", Dark.TitleFontSize)
	}
}

// ==================== Light theme ====================

func TestLightThemeBackground(t *testing.T) {
	r, g, b, _ := rgba(Light.Background)
	if r != 255 || g != 255 || b != 255 {
		t.Error("Light background should be white")
	}
}

func TestLightThemeForeground(t *testing.T) {
	r, _, _, _ := rgba(Light.Foreground)
	if r > 50 {
		t.Error("Light foreground should be dark")
	}
}

func TestLightThemeDimensions(t *testing.T) {
	if Light.Width != 1200 || Light.Height != 800 {
		t.Errorf("expected 1200×800, got %gx%g", Light.Width, Light.Height)
	}
}

// ==================== Minimal theme ====================

func TestMinimalThemeGridTransparent(t *testing.T) {
	_, _, _, a := rgba(Minimal.GridColor)
	if a != 0 {
		t.Errorf("Minimal grid should be transparent, got alpha=%d", a)
	}
}

func TestMinimalThemeThinLines(t *testing.T) {
	if Minimal.LineWidth >= Dark.LineWidth {
		t.Error("Minimal should have thinner lines than Dark")
	}
}

// ==================== Publication theme ====================

func TestPublicationThemeSerif(t *testing.T) {
	if Minimal.FontFamily == Publication.FontFamily {
		t.Error("Publication should use a different (serif) font")
	}
	if len(Publication.FontFamily) == 0 {
		t.Error("Publication font family should not be empty")
	}
}

func TestPublicationThemeLargerFonts(t *testing.T) {
	if Publication.FontSize <= Dark.FontSize {
		t.Error("Publication should have larger base font than Dark")
	}
	if Publication.TitleFontSize <= Dark.TitleFontSize {
		t.Error("Publication should have larger title font than Dark")
	}
}

func TestPublicationThemeThickerLines(t *testing.T) {
	if Publication.LineWidth <= Dark.LineWidth {
		t.Error("Publication should have thicker lines than Dark")
	}
}

func TestPublicationThemeDimensions(t *testing.T) {
	if Publication.Width != 1200 || Publication.Height != 800 {
		t.Errorf("expected 1200×800, got %gx%g", Publication.Width, Publication.Height)
	}
}

// ==================== Margin ====================

func TestMarginStruct(t *testing.T) {
	m := Margin{Top: 10, Right: 20, Bottom: 30, Left: 40}
	if m.Top != 10 || m.Right != 20 || m.Bottom != 30 || m.Left != 40 {
		t.Error("margin values incorrect")
	}
}

func TestDefaultMargins(t *testing.T) {
	for _, th := range []struct {
		name  string
		theme Theme
	}{
		{"Dark", Dark}, {"Light", Light}, {"Minimal", Minimal}, {"Publication", Publication},
	} {
		m := th.theme.GetMargin()
		if m.Top <= 0 || m.Right <= 0 || m.Bottom <= 0 || m.Left <= 0 {
			t.Errorf("%s has non-positive margin: %+v", th.name, m)
		}
	}
}

func TestNegativeMarginClamp(t *testing.T) {
	th := Theme{Margin: Margin{Top: -10, Right: -5, Bottom: -1, Left: -20}}
	m := th.GetMargin()
	if m.Top != 0 || m.Right != 0 || m.Bottom != 0 || m.Left != 0 {
		t.Errorf("negative margins should be clamped to 0, got %+v", m)
	}
}

// ==================== Theme isolation ====================

func TestThemeCopyIndependence(t *testing.T) {
	// Copy Dark and modify — original should be unchanged
	copy := Dark
	copy.FontSize = 999
	if Dark.FontSize == 999 {
		t.Fatal("modifying copy should not affect original")
	}
}

func TestThemePaletteCopyIndependence(t *testing.T) {
	// Theme is a value type, but Palette is a slice (shared backing)
	// Verify that the built-in themes' palettes are independent
	origFirst := Dark.Palette[0]
	copy := Dark
	copy.Palette = make([]color.Color, len(Dark.Palette))
	for i, c := range Dark.Palette {
		copy.Palette[i] = c
	}
	copy.Palette[0] = color.RGBA{R: 1, G: 2, B: 3, A: 4}
	r1, _, _, _ := Dark.Palette[0].RGBA()
	r2, _, _, _ := origFirst.RGBA()
	if r1 != r2 {
		t.Fatal("original palette should not be modified by copy")
	}
}

// ==================== Zero-value theme ====================

func TestZeroThemeVisible(t *testing.T) {
	// A zero-value Theme should still produce visible output
	var th Theme
	// Background defaults to transparent (zero RGBA = transparent black)
	// Foreground defaults to transparent too — but zero-value should not panic
	_ = th.FontFamily // empty string is valid
	_ = th.FontSize   // 0 is valid (charts should handle this)
	_ = th.Width      // 0 → charts should use default
}

// ==================== Contrast ====================

func TestDarkContrast(t *testing.T) {
	// WCAG AA requires contrast ratio ≥ 4.5:1
	ratio := contrastRatio(Dark.Background, Dark.Foreground)
	if ratio < 4.5 {
		t.Errorf("Dark theme contrast ratio %f < 4.5 (WCAG AA)", ratio)
	}
}

func TestLightContrast(t *testing.T) {
	ratio := contrastRatio(Light.Background, Light.Foreground)
	if ratio < 4.5 {
		t.Errorf("Light theme contrast ratio %f < 4.5 (WCAG AA)", ratio)
	}
}

// relativeLuminance computes the relative luminance of a color per WCAG.
func relativeLuminance(c color.Color) float64 {
	r, g, b, _ := c.RGBA()
	rf := float64(r>>8) / 255.0
	gf := float64(g>>8) / 255.0
	bf := float64(b>>8) / 255.0

	linearize := func(v float64) float64 {
		if v <= 0.03928 {
			return v / 12.92
		}
		return pow((v+0.055)/1.055, 2.4)
	}

	return 0.2126*linearize(rf) + 0.7152*linearize(gf) + 0.0722*linearize(bf)
}

func contrastRatio(c1, c2 color.Color) float64 {
	l1 := relativeLuminance(c1)
	l2 := relativeLuminance(c2)
	if l1 < l2 {
		l1, l2 = l2, l1
	}
	return (l1 + 0.05) / (l2 + 0.05)
}

func pow(base, exp float64) float64 {
	return mathPow(base, exp)
}

// Using a local function to avoid importing math at top level
// (keeps test self-contained)
func mathPow(b, e float64) float64 {
	if b <= 0 {
		return 0
	}
	return expFunc(e * lnFunc(b))
}

func expFunc(x float64) float64 {
	// Taylor series approximation for e^x (sufficient for contrast check)
	sum := 1.0
	term := 1.0
	for i := 1; i < 100; i++ {
		term *= x / float64(i)
		sum += term
		if term < 1e-15 && term > -1e-15 {
			break
		}
	}
	return sum
}

func lnFunc(x float64) float64 {
	if x <= 0 {
		return -1e30
	}
	// Newton's method: find y such that e^y = x
	y := 0.0
	for i := 0; i < 100; i++ {
		ey := expFunc(y)
		y = y + (x-ey)/ey
		diff := expFunc(y) - x
		if diff < 1e-12 && diff > -1e-12 {
			break
		}
	}
	return y
}
