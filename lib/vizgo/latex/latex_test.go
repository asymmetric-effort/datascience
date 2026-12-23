package latex

import (
	"strings"
	"testing"
)

// === Math Rendering Tests ===

func TestMathAlpha(t *testing.T) {
	result := RenderToPlainText(`$\alpha$`)
	if result != "α" {
		t.Errorf(`\alpha should render as α, got %q`, result)
	}
}

func TestMathGreekLetters(t *testing.T) {
	cases := map[string]string{
		`$\alpha$`:  "α",
		`$\beta$`:   "β",
		`$\gamma$`:  "γ",
		`$\delta$`:  "δ",
		`$\theta$`:  "θ",
		`$\pi$`:     "π",
		`$\sigma$`:  "σ",
		`$\omega$`:  "ω",
		`$\Sigma$`:  "Σ",
		`$\Omega$`:  "Ω",
		`$\Lambda$`: "Λ",
	}
	for input, expected := range cases {
		result := RenderToPlainText(input)
		if result != expected {
			t.Errorf("%s: expected %q, got %q", input, expected, result)
		}
	}
}

func TestMathSubscript(t *testing.T) {
	result := RenderToPlainText(`$x_1$`)
	if !strings.Contains(result, "x") || !strings.Contains(result, "₁") {
		t.Errorf(`x_1 should render with subscript, got %q`, result)
	}
}

func TestMathSuperscript(t *testing.T) {
	result := RenderToPlainText(`$x^2$`)
	if !strings.Contains(result, "x") || !strings.Contains(result, "²") {
		t.Errorf(`x^2 should render with superscript, got %q`, result)
	}
}

func TestMathBracedSubscript(t *testing.T) {
	result := RenderToPlainText(`$x_{ij}$`)
	if !strings.Contains(result, "x") || !strings.Contains(result, "ᵢ") || !strings.Contains(result, "ⱼ") {
		t.Errorf(`x_{ij} should render with subscript ij, got %q`, result)
	}
}

func TestMathFraction(t *testing.T) {
	result := RenderToPlainText(`$\frac{a}{b}$`)
	if !strings.Contains(result, "a") || !strings.Contains(result, "b") || !strings.Contains(result, "/") {
		t.Errorf(`\frac{a}{b} should render as a/b, got %q`, result)
	}
}

func TestMathSymbols(t *testing.T) {
	cases := map[string]string{
		`$\pm$`:     "±",
		`$\times$`:  "×",
		`$\leq$`:    "≤",
		`$\geq$`:    "≥",
		`$\neq$`:    "≠",
		`$\approx$`: "≈",
		`$\infty$`:  "∞",
	}
	for input, expected := range cases {
		result := RenderToPlainText(input)
		if result != expected {
			t.Errorf("%s: expected %q, got %q", input, expected, result)
		}
	}
}

func TestMathSqrt(t *testing.T) {
	result := RenderToPlainText(`$\sqrt{x}$`)
	if !strings.Contains(result, "√") || !strings.Contains(result, "x") {
		t.Errorf(`\sqrt{x} should contain √ and x, got %q`, result)
	}
}

func TestMathMixed(t *testing.T) {
	result := RenderToPlainText(`Score ($\alpha = 0.05$)`)
	if !strings.Contains(result, "Score ") || !strings.Contains(result, "α") || !strings.Contains(result, "0.05") {
		t.Errorf(`mixed text should have Score + α + 0.05, got %q`, result)
	}
}

func TestMathInvalidCommand(t *testing.T) {
	result := RenderToPlainText(`$\unknowncmd$`)
	if !strings.Contains(result, "unknowncmd") {
		t.Errorf(`unknown command should render as literal, got %q`, result)
	}
}

func TestMathUnmatchedDollar(t *testing.T) {
	result := RenderToPlainText(`$unmatched`)
	if !strings.Contains(result, "unmatched") {
		t.Errorf(`unmatched $ should treat rest as literal, got %q`, result)
	}
}

func TestMathPlainText(t *testing.T) {
	result := RenderToPlainText(`No math here`)
	if result != "No math here" {
		t.Errorf(`plain text should pass through, got %q`, result)
	}
}

func TestMathEmpty(t *testing.T) {
	result := RenderToPlainText(``)
	if result != "" {
		t.Errorf(`empty should produce empty, got %q`, result)
	}
}

func TestParseMathSegments(t *testing.T) {
	segs := ParseMath(`text $\alpha$ more`)
	if len(segs) != 3 {
		t.Fatalf("expected 3 segments, got %d", len(segs))
	}
	if segs[0].Text != "text " || segs[0].IsMath {
		t.Error("first segment should be plain text")
	}
	if !segs[1].IsMath {
		t.Error("second segment should be math")
	}
	if segs[2].Text != " more" || segs[2].IsMath {
		t.Error("third segment should be plain text")
	}
}

func TestMathSubscriptWithCommand(t *testing.T) {
	// Subscript with a LaTeX command like x_\alpha
	result := RenderToPlainText(`$x_\alpha$`)
	if !strings.Contains(result, "x") || !strings.Contains(result, "α") {
		t.Errorf(`x_\alpha should contain x and α, got %q`, result)
	}
}

func TestMathExtractBracedEmpty(t *testing.T) {
	result := extractBraced("")
	if result != "" {
		t.Errorf(`empty extractBraced should return "", got %q`, result)
	}
}

func TestMathFractionMalformed(t *testing.T) {
	// Malformed fraction without proper closing
	result := RenderToPlainText(`$\frac{a$`)
	if !strings.Contains(result, "a") {
		t.Errorf(`malformed frac should still contain a, got %q`, result)
	}
}

func TestMathSuperscriptUnmapped(t *testing.T) {
	// Character not in superscript map → passed through
	result := RenderToPlainText(`$x^a$`)
	if !strings.Contains(result, "x") || !strings.Contains(result, "a") {
		t.Errorf(`x^a should contain x and a, got %q`, result)
	}
}

func TestMathSubscriptUnmapped(t *testing.T) {
	result := RenderToPlainText(`$x_a$`)
	if !strings.Contains(result, "x") || !strings.Contains(result, "a") {
		t.Errorf(`x_a should contain x and a, got %q`, result)
	}
}

func TestRenderMathToUnicode(t *testing.T) {
	result := RenderMathToUnicode(`\alpha + \beta`)
	if result != "α + β" {
		t.Errorf(`expected "α + β", got %q`, result)
	}
}

// === TikZ Export Tests ===

func TestTikZLine(t *testing.T) {
	tikz := TikZLine("Title", "X", "Y", []TikZSeries{
		{Name: "S1", X: []float64{1, 2, 3}, Y: []float64{10, 20, 30}},
	})
	if !strings.Contains(tikz, `\begin{tikzpicture}`) {
		t.Error("missing tikzpicture")
	}
	if !strings.Contains(tikz, `\begin{axis}`) {
		t.Error("missing axis")
	}
	if !strings.Contains(tikz, `\addplot coordinates`) {
		t.Error("missing addplot")
	}
	if !strings.Contains(tikz, "Title") {
		t.Error("missing title")
	}
	if !strings.Contains(tikz, `\addlegendentry{S1}`) {
		t.Error("missing legend entry")
	}
}

func TestTikZLineMultiSeries(t *testing.T) {
	tikz := TikZLine("", "", "", []TikZSeries{
		{Name: "A", X: []float64{1, 2}, Y: []float64{10, 20}},
		{Name: "B", X: []float64{1, 2}, Y: []float64{15, 25}},
	})
	addplotCount := strings.Count(tikz, `\addplot coordinates`)
	if addplotCount != 2 {
		t.Errorf("multi-series: expected 2 addplot, got %d", addplotCount)
	}
	legendCount := strings.Count(tikz, `\addlegendentry`)
	if legendCount != 2 {
		t.Errorf("multi-series: expected 2 legend entries, got %d", legendCount)
	}
}

func TestTikZScatter(t *testing.T) {
	tikz := TikZScatter("Scatter", "X", "Y", []float64{1, 2, 3}, []float64{10, 20, 30})
	if !strings.Contains(tikz, "only marks") {
		t.Error("scatter should use 'only marks'")
	}
	if !strings.Contains(tikz, `\addplot coordinates`) {
		t.Error("missing addplot")
	}
}

func TestTikZBar(t *testing.T) {
	tikz := TikZBar("Bar", "Cat", "Val", []string{"A", "B", "C"}, []float64{10, 20, 30})
	if !strings.Contains(tikz, "ybar") {
		t.Error("bar should use 'ybar'")
	}
	if !strings.Contains(tikz, "symbolic x coords") {
		t.Error("bar should have symbolic x coords")
	}
}

func TestTikZHistogram(t *testing.T) {
	tikz := TikZHistogram("Hist", "Val", "Freq", []float64{0, 10, 20, 30}, []float64{5, 15, 10, 0})
	if !strings.Contains(tikz, "ybar interval") {
		t.Error("histogram should use 'ybar interval'")
	}
}

func TestTikZHeatmap(t *testing.T) {
	matrix := [][]float64{{1, 2}, {3, 4}}
	tikz := TikZHeatmap("Heat", matrix, nil, nil)
	if !strings.Contains(tikz, "colormap") {
		t.Error("heatmap should use colormap")
	}
	if !strings.Contains(tikz, "matrix plot") {
		t.Error("heatmap should use matrix plot")
	}
}

func TestTikZLineEmpty(t *testing.T) {
	tikz := TikZLine("", "", "", nil)
	if !strings.Contains(tikz, `\begin{axis}`) {
		t.Error("empty line chart should still have axis environment")
	}
}

func TestTikZHeatmapEmpty(t *testing.T) {
	tikz := TikZHeatmap("", nil, nil, nil)
	if !strings.Contains(tikz, `\begin{axis}`) {
		t.Error("empty heatmap should still have axis environment")
	}
}

func TestTikZDeterminism(t *testing.T) {
	make := func() string {
		return TikZLine("T", "X", "Y", []TikZSeries{
			{Name: "S", X: []float64{1, 2, 3}, Y: []float64{10, 20, 30}},
		})
	}
	first := make()
	for i := 0; i < 50; i++ {
		if make() != first {
			t.Fatal("TikZ not deterministic")
		}
	}
}

func TestTikZLineNoLabels(t *testing.T) {
	tikz := TikZLine("", "", "", []TikZSeries{
		{X: []float64{1, 2}, Y: []float64{10, 20}},
	})
	if strings.Contains(tikz, "xlabel") {
		t.Error("empty labels should not produce xlabel")
	}
	if strings.Contains(tikz, `\addlegendentry`) {
		t.Error("unnamed series should not produce legend entry")
	}
}

func TestTikZBarNoLabels(t *testing.T) {
	tikz := TikZBar("", "", "", nil, []float64{10, 20})
	if strings.Contains(tikz, "symbolic x coords") {
		t.Error("no labels should not produce symbolic x coords")
	}
}
