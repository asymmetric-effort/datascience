package ml

import (
	"encoding/xml"
	"strings"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

// === Learning Curve Tests ===

func TestLearningCurveBasic(t *testing.T) {
	sizes := []float64{100, 200, 400, 800, 1600}
	train := []float64{0.95, 0.92, 0.90, 0.89, 0.88}
	val := []float64{0.60, 0.70, 0.78, 0.82, 0.85}
	lc := NewLearningCurve(sizes, train, val)
	svg := lc.SVG()
	pathCount := strings.Count(svg, "<path")
	if pathCount < 2 {
		t.Errorf("learning curve should have ≥2 paths, got %d", pathCount)
	}
	if !strings.Contains(svg, "Training Examples") {
		t.Error("missing x-axis label")
	}
}

func TestLearningCurveStdDev(t *testing.T) {
	sizes := []float64{100, 200, 400, 800}
	train := []float64{0.95, 0.92, 0.90, 0.89}
	val := []float64{0.60, 0.70, 0.78, 0.82}
	trainStd := []float64{0.03, 0.02, 0.02, 0.01}
	valStd := []float64{0.08, 0.05, 0.03, 0.02}
	lc := NewLearningCurve(sizes, train, val).WithStdDev(trainStd, valStd)
	svg := lc.SVG()
	// 2 bands + 2 lines = 4 paths
	pathCount := strings.Count(svg, "<path")
	if pathCount < 4 {
		t.Errorf("std-dev bands should produce ≥4 paths, got %d", pathCount)
	}
}

func TestLearningCurveLegend(t *testing.T) {
	lc := NewLearningCurve([]float64{100, 200}, []float64{0.9, 0.88}, []float64{0.6, 0.7})
	svg := lc.SVG()
	if !strings.Contains(svg, "Training") {
		t.Error("legend missing Training")
	}
	if !strings.Contains(svg, "Validation") {
		t.Error("legend missing Validation")
	}
}

func TestLearningCurveOverfit(t *testing.T) {
	// Train high, val low = overfit scenario
	sizes := []float64{100, 500, 1000}
	train := []float64{0.99, 0.98, 0.97}
	val := []float64{0.50, 0.55, 0.60}
	lc := NewLearningCurve(sizes, train, val)
	svg := lc.SVG()
	if !strings.Contains(svg, "<path") {
		t.Error("overfit learning curve should render")
	}
}

func TestLearningCurveTitle(t *testing.T) {
	lc := NewLearningCurve([]float64{100}, []float64{0.9}, []float64{0.7}).
		WithTitle("Learning Curve")
	svg := lc.SVG()
	if !strings.Contains(svg, "Learning Curve") {
		t.Error("title missing")
	}
}

func TestLearningCurveYLabel(t *testing.T) {
	lc := NewLearningCurve([]float64{100}, []float64{0.9}, []float64{0.7}).
		WithYLabel("Accuracy")
	svg := lc.SVG()
	if !strings.Contains(svg, "Accuracy") {
		t.Error("Y label missing")
	}
}

func TestLearningCurveEmpty(t *testing.T) {
	lc := NewLearningCurve([]float64{}, []float64{}, []float64{})
	svg := lc.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("empty should produce valid SVG")
	}
}

func TestLearningCurveEmptyTitle(t *testing.T) {
	lc := NewLearningCurve([]float64{}, []float64{}, []float64{}).WithTitle("Empty")
	svg := lc.SVG()
	if !strings.Contains(svg, "Empty") {
		t.Error("title should appear on empty learning curve")
	}
}

func TestLearningCurveChainable(t *testing.T) {
	lc := NewLearningCurve([]float64{100, 200}, []float64{0.9, 0.88}, []float64{0.6, 0.7}).
		WithTitle("T").WithYLabel("Score").
		WithTheme(theme.Light).WithWidth(800).WithHeight(600).
		WithGrid(false)
	svg := lc.SVG()
	if !strings.Contains(svg, "T") {
		t.Error("chained config should work")
	}
}

func TestLearningCurveDeterminism(t *testing.T) {
	make := func() string {
		return NewLearningCurve(
			[]float64{100, 200, 400, 800},
			[]float64{0.95, 0.92, 0.90, 0.89},
			[]float64{0.60, 0.70, 0.78, 0.82},
		).WithTitle("Test").SVG()
	}
	first := make()
	for i := 0; i < 50; i++ {
		if make() != first {
			t.Fatal("not deterministic")
		}
	}
}

func TestLearningCurveXMLValidity(t *testing.T) {
	lc := NewLearningCurve([]float64{100, 200}, []float64{0.9, 0.88}, []float64{0.6, 0.7}).
		WithTitle("Test & <LC>")
	svg := lc.SVG()
	decoder := xml.NewDecoder(strings.NewReader(svg))
	for {
		_, err := decoder.Token()
		if err != nil {
			if err.Error() == "EOF" {
				break
			}
			t.Fatalf("not valid XML: %v", err)
		}
	}
}

func TestLearningCurveSaveSVG(t *testing.T) {
	lc := NewLearningCurve([]float64{100, 200}, []float64{0.9, 0.88}, []float64{0.6, 0.7})
	err := lc.SaveSVG("/tmp/vizgo_lc_test.svg")
	if err != nil {
		t.Fatal(err)
	}
}

// === Feature Importance Tests ===

func TestFeatureImportanceBasic(t *testing.T) {
	fi := NewFeatureImportance(
		[]string{"age", "income", "education", "hours", "gender"},
		[]float64{0.3, 0.25, 0.2, 0.15, 0.1},
	)
	svg := fi.SVG()
	rectCount := strings.Count(svg, "<rect")
	if rectCount < 6 { // bg + 5 bars
		t.Errorf("5 features should have ≥6 rects, got %d", rectCount)
	}
}

func TestFeatureImportanceSorted(t *testing.T) {
	fi := NewFeatureImportance(
		[]string{"low", "high", "mid"},
		[]float64{0.1, 0.5, 0.3},
	).WithSorted(true)
	svg := fi.SVG()
	// "high" should appear before "low" in the SVG (sorted by absolute value)
	highIdx := strings.Index(svg, "high")
	lowIdx := strings.Index(svg, "low")
	if highIdx < 0 || lowIdx < 0 {
		t.Error("feature names missing")
	}
	if highIdx > lowIdx {
		t.Error("sorted: 'high' should appear before 'low'")
	}
}

func TestFeatureImportanceTopN(t *testing.T) {
	names := make([]string, 10)
	imps := make([]float64, 10)
	for i := 0; i < 10; i++ {
		names[i] = string(rune('A' + i))
		imps[i] = float64(10 - i)
	}
	fi := NewFeatureImportance(names, imps).WithTopN(3)
	svg := fi.SVG()
	// Should only have 3 bars + background
	rectCount := strings.Count(svg, "<rect")
	if rectCount < 4 || rectCount > 6 {
		t.Errorf("TopN(3): expected ~4 rects (bg+3 bars), got %d", rectCount)
	}
}

func TestFeatureImportanceNegative(t *testing.T) {
	fi := NewFeatureImportance(
		[]string{"pos", "neg"},
		[]float64{0.5, -0.3},
	)
	svg := fi.SVG()
	rectCount := strings.Count(svg, "<rect")
	if rectCount < 3 {
		t.Errorf("negative importance should have ≥3 rects, got %d", rectCount)
	}
}

func TestFeatureImportanceErrorBars(t *testing.T) {
	fi := NewFeatureImportance(
		[]string{"A", "B", "C"},
		[]float64{0.5, 0.3, 0.2},
	).WithErrorBars([]float64{0.05, 0.03, 0.02})
	svg := fi.SVG()
	// Error bars produce additional <line> elements (3 features × 3 lines each = 9)
	lineCount := strings.Count(svg, "<line")
	if lineCount < 9 {
		t.Errorf("error bars should produce ≥9 lines, got %d", lineCount)
	}
}

func TestFeatureImportanceLabels(t *testing.T) {
	fi := NewFeatureImportance(
		[]string{"feature_a", "feature_b"},
		[]float64{0.5, 0.3},
	)
	svg := fi.SVG()
	if !strings.Contains(svg, "feature_a") || !strings.Contains(svg, "feature_b") {
		t.Error("feature name labels missing")
	}
}

func TestFeatureImportanceEmpty(t *testing.T) {
	fi := NewFeatureImportance([]string{}, []float64{})
	svg := fi.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("empty should produce valid SVG")
	}
}

func TestFeatureImportanceTitle(t *testing.T) {
	fi := NewFeatureImportance([]string{"A"}, []float64{0.5}).WithTitle("Feature Importance")
	svg := fi.SVG()
	if !strings.Contains(svg, "Feature Importance") {
		t.Error("title missing")
	}
}

func TestFeatureImportanceChainable(t *testing.T) {
	fi := NewFeatureImportance([]string{"A"}, []float64{0.5}).
		WithTitle("T").WithTheme(theme.Light).
		WithWidth(800).WithHeight(500).
		WithSorted(true).WithHorizontal(true).
		WithTopN(5)
	svg := fi.SVG()
	if !strings.Contains(svg, "T") {
		t.Error("chained config should work")
	}
}

func TestFeatureImportanceDeterminism(t *testing.T) {
	make := func() string {
		return NewFeatureImportance(
			[]string{"a", "b", "c", "d"},
			[]float64{0.4, 0.3, 0.2, 0.1},
		).WithTitle("Test").SVG()
	}
	first := make()
	for i := 0; i < 50; i++ {
		if make() != first {
			t.Fatal("not deterministic")
		}
	}
}

func TestFeatureImportanceXMLValidity(t *testing.T) {
	fi := NewFeatureImportance([]string{"A & B", "<C>"}, []float64{0.5, 0.3}).
		WithTitle("FI & <Test>")
	svg := fi.SVG()
	decoder := xml.NewDecoder(strings.NewReader(svg))
	for {
		_, err := decoder.Token()
		if err != nil {
			if err.Error() == "EOF" {
				break
			}
			t.Fatalf("not valid XML: %v", err)
		}
	}
}

func TestFeatureImportanceSaveSVG(t *testing.T) {
	fi := NewFeatureImportance([]string{"A"}, []float64{0.5})
	err := fi.SaveSVG("/tmp/vizgo_fi_test.svg")
	if err != nil {
		t.Fatal(err)
	}
}

func TestFeatureImportanceUnsorted(t *testing.T) {
	fi := NewFeatureImportance(
		[]string{"low", "high", "mid"},
		[]float64{0.1, 0.5, 0.3},
	).WithSorted(false)
	svg := fi.SVG()
	// "low" should appear before "high" (original order)
	lowIdx := strings.Index(svg, "low")
	highIdx := strings.Index(svg, "high")
	if lowIdx < 0 || highIdx < 0 {
		t.Error("feature names missing")
	}
	if lowIdx > highIdx {
		t.Error("unsorted: 'low' should appear before 'high'")
	}
}

func TestFeatureImportanceAllNegative(t *testing.T) {
	fi := NewFeatureImportance(
		[]string{"A", "B"},
		[]float64{-0.3, -0.1},
	)
	svg := fi.SVG()
	if !strings.Contains(svg, "<rect") {
		t.Error("all-negative should still render bars")
	}
}
