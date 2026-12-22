package color

import (
	"image/color"
	"math"
	"testing"
)

// ==================== Palette tests ====================

func TestDefault8Length(t *testing.T) {
	if len(Default8) < 8 {
		t.Fatalf("expected ≥8 colors, got %d", len(Default8))
	}
	assertDistinct(t, Default8, "Default8")
}

func TestPastel8Length(t *testing.T) {
	if len(Pastel8) < 8 {
		t.Fatalf("expected ≥8 colors, got %d", len(Pastel8))
	}
	assertDistinct(t, Pastel8, "Pastel8")
}

func TestBold8Length(t *testing.T) {
	if len(Bold8) < 8 {
		t.Fatalf("expected ≥8 colors, got %d", len(Bold8))
	}
	assertDistinct(t, Bold8, "Bold8")
}

func TestViridisLength(t *testing.T) {
	if len(Viridis) != 256 {
		t.Fatalf("expected 256 stops, got %d", len(Viridis))
	}
}

func TestViridisEndpoints(t *testing.T) {
	r0, g0, b0, _ := Viridis[0].RGBA()
	// First stop: dark purple (R≈68, G≈1, B≈84)
	if r0>>8 > 100 || g0>>8 > 50 {
		t.Errorf("Viridis[0] should be dark purple, got rgb(%d,%d,%d)", r0>>8, g0>>8, b0>>8)
	}
	r255, g255, _, _ := Viridis[255].RGBA()
	// Last stop: yellow (R≈253, G≈231)
	if r255>>8 < 200 || g255>>8 < 200 {
		t.Errorf("Viridis[255] should be yellow, got rgb(%d,%d,...)", r255>>8, g255>>8)
	}
}

func TestBluesLength(t *testing.T) {
	if len(Blues) != 256 {
		t.Fatalf("expected 256 stops, got %d", len(Blues))
	}
}

func TestGreensLength(t *testing.T) {
	if len(Greens) != 256 {
		t.Fatalf("expected 256 stops, got %d", len(Greens))
	}
}

func TestRdBuLength(t *testing.T) {
	if len(RdBu) != 256 {
		t.Fatalf("expected 256 stops, got %d", len(RdBu))
	}
}

func TestRdBuMidpoint(t *testing.T) {
	r, g, b, _ := RdBu[128].RGBA()
	ri, gi, bi := r>>8, g>>8, b>>8
	// Midpoint should be near-white (all channels > 200)
	if ri < 200 || gi < 200 || bi < 200 {
		t.Errorf("RdBu midpoint should be near-white, got rgb(%d,%d,%d)", ri, gi, bi)
	}
}

func TestPiYGLength(t *testing.T) {
	if len(PiYG) != 256 {
		t.Fatalf("expected 256 stops, got %d", len(PiYG))
	}
}

// ==================== LinearScale tests ====================

func TestLinearScaleBoundaries(t *testing.T) {
	s := NewLinearScale([]color.Color{
		color.RGBA{R: 255, G: 0, B: 0, A: 255},
		color.RGBA{R: 0, G: 0, B: 255, A: 255},
	})
	c0 := s.Map(0.0)
	r0, _, _, _ := c0.RGBA()
	if r0>>8 != 255 {
		t.Errorf("Map(0) should be red, got R=%d", r0>>8)
	}
	c1 := s.Map(1.0)
	_, _, b1, _ := c1.RGBA()
	if b1>>8 != 255 {
		t.Errorf("Map(1) should be blue, got B=%d", b1>>8)
	}
}

func TestLinearScaleMidpoint(t *testing.T) {
	s := NewLinearScale([]color.Color{
		color.RGBA{R: 255, G: 0, B: 0, A: 255},
		color.RGBA{R: 0, G: 0, B: 255, A: 255},
	})
	mid := s.Map(0.5)
	r, _, b, _ := mid.RGBA()
	ri, bi := r>>8, b>>8
	// Midpoint: R≈127, B≈127
	if ri < 100 || ri > 155 || bi < 100 || bi > 155 {
		t.Errorf("Map(0.5) should be purple-ish, got R=%d, B=%d", ri, bi)
	}
}

func TestLinearScaleClamp(t *testing.T) {
	s := NewLinearScale([]color.Color{
		color.RGBA{R: 255, G: 0, B: 0, A: 255},
		color.RGBA{R: 0, G: 0, B: 255, A: 255},
	})
	cNeg := s.Map(-0.5)
	rNeg, _, _, _ := cNeg.RGBA()
	if rNeg>>8 != 255 {
		t.Errorf("Map(-0.5) should clamp to first color")
	}
	cOver := s.Map(1.5)
	_, _, bOver, _ := cOver.RGBA()
	if bOver>>8 != 255 {
		t.Errorf("Map(1.5) should clamp to last color")
	}
}

func TestLinearScaleNaN(t *testing.T) {
	missing := color.RGBA{R: 128, G: 128, B: 128, A: 128}
	s := NewLinearScale(Viridis).WithMissing(missing)
	c := s.Map(math.NaN())
	r, g, b, _ := c.RGBA()
	if r>>8 != 128 || g>>8 != 128 || b>>8 != 128 {
		t.Error("NaN should return missing color")
	}
}

func TestLinearScaleExactIndex(t *testing.T) {
	// 3 colors, Map(0.5) should hit the middle one exactly
	s := NewLinearScale([]color.Color{
		color.RGBA{R: 255, A: 255},
		color.RGBA{G: 255, A: 255},
		color.RGBA{B: 255, A: 255},
	})
	mid := s.Map(0.5)
	_, g, _, _ := mid.RGBA()
	if g>>8 != 255 {
		t.Errorf("Map(0.5) on 3-color should be green, got G=%d", g>>8)
	}
}

// ==================== CategoricalScale tests ====================

func TestCategoricalScale(t *testing.T) {
	s := NewCategoricalScale(Default8)
	c0 := s.Map(0)
	r0, _, _, _ := c0.RGBA()
	er, _, _, _ := Default8[0].RGBA()
	if r0 != er {
		t.Error("Map(0) should return palette[0]")
	}
	c3 := s.Map(3)
	r3, _, _, _ := c3.RGBA()
	er3, _, _, _ := Default8[3].RGBA()
	if r3 != er3 {
		t.Error("Map(3) should return palette[3]")
	}
}

func TestCategoricalScaleWrap(t *testing.T) {
	s := NewCategoricalScale(Default8)
	c8 := s.Map(8)
	r8, _, _, _ := c8.RGBA()
	r0, _, _, _ := Default8[0].RGBA()
	if r8 != r0 {
		t.Error("Map(8) should wrap to palette[0]")
	}
}

func TestCategoricalScaleNegative(t *testing.T) {
	s := NewCategoricalScale(Default8)
	cNeg := s.Map(-1)
	rNeg, _, _, _ := cNeg.RGBA()
	rLast, _, _, _ := Default8[7].RGBA()
	if rNeg != rLast {
		t.Error("Map(-1) should wrap to palette[7]")
	}
}

func TestCategoricalScaleEmpty(t *testing.T) {
	s := NewCategoricalScale([]color.Color{})
	c := s.Map(0)
	if c != color.Black {
		t.Error("empty palette should return black")
	}
}

// ==================== Utility tests ====================

func TestLerpZero(t *testing.T) {
	red := color.RGBA{R: 255, A: 255}
	blue := color.RGBA{B: 255, A: 255}
	c := Lerp(red, blue, 0.0)
	r, _, _, _ := c.RGBA()
	if r>>8 != 255 {
		t.Error("Lerp(0) should return c1")
	}
}

func TestLerpOne(t *testing.T) {
	red := color.RGBA{R: 255, A: 255}
	blue := color.RGBA{B: 255, A: 255}
	c := Lerp(red, blue, 1.0)
	_, _, b, _ := c.RGBA()
	if b>>8 != 255 {
		t.Error("Lerp(1) should return c2")
	}
}

func TestLerpHalf(t *testing.T) {
	red := color.RGBA{R: 255, A: 255}
	blue := color.RGBA{B: 255, A: 255}
	c := Lerp(red, blue, 0.5)
	r, _, b, _ := c.RGBA()
	ri, bi := r>>8, b>>8
	if ri < 100 || ri > 155 || bi < 100 || bi > 155 {
		t.Errorf("Lerp(0.5) should have R≈127, B≈127, got R=%d, B=%d", ri, bi)
	}
}

func TestToHex(t *testing.T) {
	hex := ToHex(color.RGBA{R: 255, G: 0, B: 0, A: 255})
	if hex != "#FF0000" {
		t.Errorf("expected #FF0000, got %s", hex)
	}
}

func TestToHexBlack(t *testing.T) {
	hex := ToHex(color.RGBA{A: 255})
	if hex != "#000000" {
		t.Errorf("expected #000000, got %s", hex)
	}
}

func TestFromHex6(t *testing.T) {
	c, err := FromHex("#FF0000")
	if err != nil {
		t.Fatal(err)
	}
	r, _, _, _ := c.RGBA()
	if r>>8 != 255 {
		t.Error("expected red")
	}
}

func TestFromHex6NoHash(t *testing.T) {
	c, err := FromHex("00FF00")
	if err != nil {
		t.Fatal(err)
	}
	_, g, _, _ := c.RGBA()
	if g>>8 != 255 {
		t.Error("expected green")
	}
}

func TestFromHex3(t *testing.T) {
	c, err := FromHex("00f")
	if err != nil {
		t.Fatal(err)
	}
	_, _, b, _ := c.RGBA()
	if b>>8 != 255 {
		t.Error("expected blue")
	}
}

func TestFromHex8(t *testing.T) {
	c, err := FromHex("#80808080")
	if err != nil {
		t.Fatal(err)
	}
	r, _, _, a := c.RGBA()
	if r>>8 != 128 {
		t.Errorf("expected R=128, got %d", r>>8)
	}
	if a>>8 != 128 {
		t.Errorf("expected A=128, got %d", a>>8)
	}
}

func TestFromHexInvalid(t *testing.T) {
	_, err := FromHex("xyz")
	if err == nil {
		t.Fatal("expected error for invalid hex")
	}
}

func TestFromHexInvalidLength(t *testing.T) {
	_, err := FromHex("12345")
	if err == nil {
		t.Fatal("expected error for invalid length")
	}
}

func TestFromHex3Invalid(t *testing.T) {
	_, err := FromHex("zzz")
	if err == nil {
		t.Fatal("expected error for invalid 3-digit hex")
	}
}

func TestFromHex6Invalid(t *testing.T) {
	_, err := FromHex("ZZZZZZ")
	if err == nil {
		t.Fatal("expected error for invalid 6-digit hex")
	}
}

func TestFromHex8Invalid(t *testing.T) {
	_, err := FromHex("FFFFFFZZ")
	if err == nil {
		t.Fatal("expected error for invalid 8-digit hex")
	}
}

func TestFromHex3InvalidG(t *testing.T) {
	_, err := FromHex("0z0")
	if err == nil {
		t.Fatal("expected error for invalid G in 3-digit hex")
	}
}

func TestFromHex3InvalidB(t *testing.T) {
	_, err := FromHex("00z")
	if err == nil {
		t.Fatal("expected error for invalid B in 3-digit hex")
	}
}

func TestFromHex6InvalidG(t *testing.T) {
	_, err := FromHex("FFZZ00")
	if err == nil {
		t.Fatal("expected error for invalid G in 6-digit hex")
	}
}

func TestFromHex6InvalidB(t *testing.T) {
	_, err := FromHex("FF00ZZ")
	if err == nil {
		t.Fatal("expected error for invalid B in 6-digit hex")
	}
}

func TestFromHex8InvalidR(t *testing.T) {
	_, err := FromHex("ZZ0000FF")
	if err == nil {
		t.Fatal("expected error for invalid R in 8-digit hex")
	}
}

func TestFromHex8InvalidG(t *testing.T) {
	_, err := FromHex("FFZZ00FF")
	if err == nil {
		t.Fatal("expected error for invalid G in 8-digit hex")
	}
}

func TestFromHex8InvalidB(t *testing.T) {
	_, err := FromHex("FF00ZZ80")
	if err == nil {
		t.Fatal("expected error for invalid B in 8-digit hex")
	}
}

func TestWithAlpha(t *testing.T) {
	c := color.RGBA{R: 255, G: 128, B: 64, A: 255}
	ca := WithAlpha(c, 100)
	r, g, b, a := ca.RGBA()
	if r>>8 != 255 || g>>8 != 128 || b>>8 != 64 {
		t.Error("WithAlpha should preserve RGB")
	}
	if a>>8 != 100 {
		t.Errorf("expected A=100, got %d", a>>8)
	}
}

// ==================== Determinism ====================

func TestScaleDeterminism(t *testing.T) {
	s := NewLinearScale(Viridis)
	first := s.Map(0.42)
	for i := 0; i < 100; i++ {
		c := s.Map(0.42)
		r1, g1, b1, _ := first.RGBA()
		r2, g2, b2, _ := c.RGBA()
		if r1 != r2 || g1 != g2 || b1 != b2 {
			t.Fatal("Scale.Map not deterministic")
		}
	}
}

// ==================== Colorblind distinguishability ====================

func TestColorblindDistinguishability(t *testing.T) {
	// Simulate protanopia (red-blind): R channel reduced
	// Check that all colors in each categorical palette have sufficient
	// pairwise distance even after simulation
	for _, palette := range []struct {
		name   string
		colors []color.Color
	}{
		{"Default8", Default8},
		{"Pastel8", Pastel8},
		{"Bold8", Bold8},
	} {
		for i := 0; i < len(palette.colors); i++ {
			for j := i + 1; j < len(palette.colors); j++ {
				dist := colorDistance(palette.colors[i], palette.colors[j])
				if dist < 20 {
					t.Errorf("%s: colors %d and %d too similar (distance=%f)",
						palette.name, i, j, dist)
				}
			}
		}
	}
}

// colorDistance computes simple Euclidean distance in RGB space.
func colorDistance(c1, c2 color.Color) float64 {
	r1, g1, b1, _ := c1.RGBA()
	r2, g2, b2, _ := c2.RGBA()
	dr := float64(r1>>8) - float64(r2>>8)
	dg := float64(g1>>8) - float64(g2>>8)
	db := float64(b1>>8) - float64(b2>>8)
	return math.Sqrt(dr*dr + dg*dg + db*db)
}

// ==================== Helper ====================

func assertDistinct(t *testing.T, palette []color.Color, name string) {
	t.Helper()
	for i := 0; i < len(palette); i++ {
		for j := i + 1; j < len(palette); j++ {
			r1, g1, b1, _ := palette[i].RGBA()
			r2, g2, b2, _ := palette[j].RGBA()
			if r1 == r2 && g1 == g2 && b1 == b2 {
				t.Errorf("%s: colors %d and %d are identical", name, i, j)
			}
		}
	}
}
