package ml

import (
	"encoding/xml"
	"strings"
	"testing"

	vizcolor "github.com/asymmetric-effort/datascience/lib/vizgo/color"
	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

// === ROC Curve Tests ===

func TestROCBasic(t *testing.T) {
	fpr := []float64{0, 0.1, 0.3, 0.6, 1.0}
	tpr := []float64{0, 0.5, 0.7, 0.9, 1.0}
	r := NewROCCurve(fpr, tpr)
	svg := r.SVG()
	if !strings.Contains(svg, "<path") {
		t.Error("ROC curve should produce a path")
	}
	if !strings.Contains(svg, "False Positive Rate") {
		t.Error("ROC should have FPR axis label")
	}
	if !strings.Contains(svg, "True Positive Rate") {
		t.Error("ROC should have TPR axis label")
	}
}

func TestROCDiagonal(t *testing.T) {
	r := NewROCCurve([]float64{0, 1}, []float64{0, 1}).WithDiagonal(true)
	svg := r.SVG()
	if !strings.Contains(svg, "stroke-dasharray") {
		t.Error("diagonal should be dashed")
	}
}

func TestROCNoDiagonal(t *testing.T) {
	r := NewROCCurve([]float64{0, 1}, []float64{0, 1}).WithDiagonal(false)
	svg := r.SVG()
	if strings.Contains(svg, "stroke-dasharray") {
		t.Error("no diagonal should mean no dashed lines")
	}
}

func TestROCAUCAnnotation(t *testing.T) {
	r := NewROCCurve([]float64{0, 0.5, 1}, []float64{0, 0.8, 1}).WithAUC(0.92)
	svg := r.SVG()
	if !strings.Contains(svg, "0.92") {
		t.Error("AUC annotation missing")
	}
	if !strings.Contains(svg, "AUC") {
		t.Error("AUC label missing")
	}
}

func TestROCShadedArea(t *testing.T) {
	r := NewROCCurve([]float64{0, 0.2, 0.5, 1}, []float64{0, 0.6, 0.8, 1}).WithShade(true)
	svg := r.SVG()
	// Shade produces a filled path
	pathCount := strings.Count(svg, "<path")
	if pathCount < 2 { // shade path + curve path
		t.Errorf("shaded ROC should have ≥2 paths, got %d", pathCount)
	}
}

func TestROCMultiClass(t *testing.T) {
	r := NewROCMultiClass(
		ROCSeries{Name: "Class A", FPR: []float64{0, 0.1, 1}, TPR: []float64{0, 0.9, 1}},
		ROCSeries{Name: "Class B", FPR: []float64{0, 0.3, 1}, TPR: []float64{0, 0.7, 1}},
		ROCSeries{Name: "Class C", FPR: []float64{0, 0.5, 1}, TPR: []float64{0, 0.5, 1}},
	)
	svg := r.SVG()
	pathCount := strings.Count(svg, "<path")
	if pathCount < 3 {
		t.Errorf("multi-class ROC should have ≥3 paths, got %d", pathCount)
	}
	if !strings.Contains(svg, "Class A") {
		t.Error("legend missing Class A")
	}
}

func TestROCPerfectClassifier(t *testing.T) {
	r := NewROCCurve([]float64{0, 0, 1}, []float64{0, 1, 1})
	svg := r.SVG()
	if !strings.Contains(svg, "<path") {
		t.Error("perfect classifier should produce a path")
	}
}

func TestROCRandomClassifier(t *testing.T) {
	r := NewROCCurve([]float64{0, 0.5, 1}, []float64{0, 0.5, 1})
	svg := r.SVG()
	if !strings.Contains(svg, "<path") {
		t.Error("random classifier should produce a path")
	}
}

func TestROCEmpty(t *testing.T) {
	r := NewROCCurve([]float64{}, []float64{})
	svg := r.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("empty ROC should produce valid SVG")
	}
}

func TestROCSinglePoint(t *testing.T) {
	r := NewROCCurve([]float64{0.5}, []float64{0.8})
	svg := r.SVG()
	// Single point → circle marker
	if !strings.Contains(svg, "<circle") {
		t.Error("single point ROC should render a circle marker")
	}
}

func TestROCTitle(t *testing.T) {
	r := NewROCCurve([]float64{0, 1}, []float64{0, 1}).WithTitle("ROC Curve")
	svg := r.SVG()
	if !strings.Contains(svg, "ROC Curve") {
		t.Error("title missing")
	}
}

func TestROCChainable(t *testing.T) {
	r := NewROCCurve([]float64{0, 1}, []float64{0, 1}).
		WithTitle("T").WithTheme(theme.Light).
		WithWidth(600).WithHeight(600).
		WithDiagonal(true).WithAUC(0.95).WithShade(true)
	svg := r.SVG()
	if !strings.Contains(svg, "T") {
		t.Error("chained config should work")
	}
}

func TestROCDeterminism(t *testing.T) {
	make := func() string {
		return NewROCCurve([]float64{0, 0.2, 0.5, 1}, []float64{0, 0.6, 0.8, 1}).
			WithTitle("Test").WithAUC(0.85).WithShade(true).SVG()
	}
	first := make()
	for i := 0; i < 50; i++ {
		if make() != first {
			t.Fatal("ROC not deterministic")
		}
	}
}

func TestROCXMLValidity(t *testing.T) {
	r := NewROCCurve([]float64{0, 0.5, 1}, []float64{0, 0.8, 1}).
		WithTitle("ROC & <Test>").WithAUC(0.9)
	svg := r.SVG()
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

func TestROCSaveSVG(t *testing.T) {
	r := NewROCCurve([]float64{0, 1}, []float64{0, 1})
	err := r.SaveSVG("/tmp/vizgo_roc_test.svg")
	if err != nil {
		t.Fatal(err)
	}
}

// === Precision-Recall Tests ===

func TestPRBasic(t *testing.T) {
	recall := []float64{0, 0.3, 0.6, 0.8, 1.0}
	precision := []float64{1, 0.9, 0.7, 0.5, 0.3}
	p := NewPrecisionRecallCurve(recall, precision)
	svg := p.SVG()
	if !strings.Contains(svg, "<path") {
		t.Error("PR curve should produce a path")
	}
	if !strings.Contains(svg, "Recall") {
		t.Error("PR should have Recall axis label")
	}
	if !strings.Contains(svg, "Precision") {
		t.Error("PR should have Precision axis label")
	}
}

func TestPRAPAnnotation(t *testing.T) {
	p := NewPrecisionRecallCurve([]float64{0, 0.5, 1}, []float64{1, 0.8, 0.5}).
		WithAveragePrecision(0.87)
	svg := p.SVG()
	if !strings.Contains(svg, "0.87") {
		t.Error("AP annotation missing")
	}
	if !strings.Contains(svg, "AP") {
		t.Error("AP label missing")
	}
}

func TestPRBaseline(t *testing.T) {
	p := NewPrecisionRecallCurve([]float64{0, 1}, []float64{1, 0.5}).WithBaseline(0.3)
	svg := p.SVG()
	if !strings.Contains(svg, "stroke-dasharray") {
		t.Error("baseline should be dashed")
	}
}

func TestPRMultiClass(t *testing.T) {
	p := NewPRMultiClass(
		PRSeries{Name: "Class 0", Recall: []float64{0, 0.5, 1}, Precision: []float64{1, 0.9, 0.3}},
		PRSeries{Name: "Class 1", Recall: []float64{0, 0.5, 1}, Precision: []float64{1, 0.7, 0.4}},
		PRSeries{Name: "Class 2", Recall: []float64{0, 0.5, 1}, Precision: []float64{1, 0.5, 0.2}},
	)
	svg := p.SVG()
	pathCount := strings.Count(svg, "<path")
	if pathCount < 3 {
		t.Errorf("multi-class PR should have ≥3 paths, got %d", pathCount)
	}
	if !strings.Contains(svg, "Class 0") {
		t.Error("legend missing Class 0")
	}
}

func TestPREmpty(t *testing.T) {
	p := NewPrecisionRecallCurve([]float64{}, []float64{})
	svg := p.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("empty PR should produce valid SVG")
	}
}

func TestPRTitle(t *testing.T) {
	p := NewPrecisionRecallCurve([]float64{0, 1}, []float64{1, 0.5}).WithTitle("PR Curve")
	svg := p.SVG()
	if !strings.Contains(svg, "PR Curve") {
		t.Error("title missing")
	}
}

func TestPRChainable(t *testing.T) {
	p := NewPrecisionRecallCurve([]float64{0, 1}, []float64{1, 0.5}).
		WithTitle("T").WithTheme(theme.Light).
		WithWidth(600).WithHeight(600).
		WithAveragePrecision(0.9).WithBaseline(0.3)
	svg := p.SVG()
	if !strings.Contains(svg, "T") {
		t.Error("chained config should work")
	}
}

func TestPRDeterminism(t *testing.T) {
	make := func() string {
		return NewPrecisionRecallCurve([]float64{0, 0.3, 0.7, 1}, []float64{1, 0.9, 0.6, 0.3}).
			WithTitle("Test").WithAveragePrecision(0.75).SVG()
	}
	first := make()
	for i := 0; i < 50; i++ {
		if make() != first {
			t.Fatal("PR not deterministic")
		}
	}
}

func TestPRXMLValidity(t *testing.T) {
	p := NewPrecisionRecallCurve([]float64{0, 1}, []float64{1, 0.5}).
		WithTitle("PR & <Test>")
	svg := p.SVG()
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

func TestPRSaveSVG(t *testing.T) {
	p := NewPrecisionRecallCurve([]float64{0, 1}, []float64{1, 0.5})
	err := p.SaveSVG("/tmp/vizgo_pr_test.svg")
	if err != nil {
		t.Fatal(err)
	}
}

func TestPRSinglePoint(t *testing.T) {
	p := NewPrecisionRecallCurve([]float64{0.5}, []float64{0.8})
	svg := p.SVG()
	if !strings.Contains(svg, "<circle") {
		t.Error("single point PR should render a circle marker")
	}
}

// === Confusion Matrix Tests ===

func TestCM2x2(t *testing.T) {
	cm := NewConfusionMatrix([][]int{{50, 10}, {5, 35}}, []string{"Cat", "Dog"})
	if cm.Err() != nil {
		t.Fatal(cm.Err())
	}
	svg := cm.SVG()
	rectCount := strings.Count(svg, "<rect")
	if rectCount < 5 { // 1 bg + 4 cells
		t.Errorf("2x2 CM should have ≥5 rects, got %d", rectCount)
	}
}

func TestCMLabels(t *testing.T) {
	cm := NewConfusionMatrix([][]int{{50, 10}, {5, 35}}, []string{"Cat", "Dog"})
	svg := cm.SVG()
	if !strings.Contains(svg, "Cat") || !strings.Contains(svg, "Dog") {
		t.Error("class labels missing")
	}
	if !strings.Contains(svg, "True") || !strings.Contains(svg, "Predicted") {
		t.Error("axis titles missing")
	}
}

func TestCMCellCounts(t *testing.T) {
	cm := NewConfusionMatrix([][]int{{50, 10}, {5, 35}}, []string{"Cat", "Dog"})
	svg := cm.SVG()
	for _, v := range []string{"50", "10", "35"} {
		if !strings.Contains(svg, v) {
			t.Errorf("cell count %s missing", v)
		}
	}
}

func TestCMNormalized(t *testing.T) {
	cm := NewConfusionMatrix([][]int{{50, 10}, {5, 35}}, []string{"Cat", "Dog"}).WithNormalize(true)
	svg := cm.SVG()
	// Row [50,10] → 83%, 17%
	if !strings.Contains(svg, "83%") {
		t.Error("normalized: missing 83%")
	}
	if !strings.Contains(svg, "17%") {
		t.Error("normalized: missing 17%")
	}
}

func TestCMColorIntensity(t *testing.T) {
	cm := NewConfusionMatrix([][]int{{100, 0}, {0, 1}}, []string{"A", "B"})
	svg := cm.SVG()
	// Just verify it renders with fill colors
	if !strings.Contains(svg, "fill=") {
		t.Error("cells should have fill colors")
	}
}

func TestCMNonSquare(t *testing.T) {
	cm := NewConfusionMatrix([][]int{{1, 2, 3}, {4, 5, 6}}, []string{"A", "B"})
	if cm.Err() == nil {
		t.Error("non-square matrix should return error")
	}
	if !strings.Contains(cm.Err().Error(), "non-square") {
		t.Errorf("error should mention 'non-square', got: %s", cm.Err().Error())
	}
}

func TestCM1x1(t *testing.T) {
	cm := NewConfusionMatrix([][]int{{42}}, []string{"Only"})
	if cm.Err() != nil {
		t.Fatal(cm.Err())
	}
	svg := cm.SVG()
	if !strings.Contains(svg, "42") {
		t.Error("1x1 cell count missing")
	}
}

func TestCMEmpty(t *testing.T) {
	cm := NewConfusionMatrix([][]int{}, nil)
	svg := cm.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("empty CM should produce valid SVG")
	}
}

func TestCMTitle(t *testing.T) {
	cm := NewConfusionMatrix([][]int{{1, 0}, {0, 1}}, []string{"A", "B"}).WithTitle("Confusion")
	svg := cm.SVG()
	if !strings.Contains(svg, "Confusion") {
		t.Error("title missing")
	}
}

func TestCMChainable(t *testing.T) {
	cm := NewConfusionMatrix([][]int{{1, 0}, {0, 1}}, []string{"A", "B"}).
		WithTitle("T").WithTheme(theme.Light).
		WithWidth(600).WithHeight(600).
		WithNormalize(true)
	svg := cm.SVG()
	if !strings.Contains(svg, "T") {
		t.Error("chained config should work")
	}
}

func TestCMDeterminism(t *testing.T) {
	make := func() string {
		return NewConfusionMatrix([][]int{{50, 10}, {5, 35}}, []string{"A", "B"}).
			WithTitle("Test").SVG()
	}
	first := make()
	for i := 0; i < 50; i++ {
		if make() != first {
			t.Fatal("CM not deterministic")
		}
	}
}

func TestCMXMLValidity(t *testing.T) {
	cm := NewConfusionMatrix([][]int{{1, 0}, {0, 1}}, []string{"A & B", "<C>"}).
		WithTitle("CM & <Test>")
	svg := cm.SVG()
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

func TestCMSaveSVG(t *testing.T) {
	cm := NewConfusionMatrix([][]int{{1, 0}, {0, 1}}, []string{"A", "B"})
	err := cm.SaveSVG("/tmp/vizgo_cm_test.svg")
	if err != nil {
		t.Fatal(err)
	}
}

func TestCM3x3(t *testing.T) {
	cm := NewConfusionMatrix(
		[][]int{{40, 5, 5}, {3, 42, 5}, {2, 3, 45}},
		[]string{"Setosa", "Versicolor", "Virginica"},
	)
	svg := cm.SVG()
	rectCount := strings.Count(svg, "<rect")
	if rectCount < 10 { // bg + 9 cells
		t.Errorf("3x3 CM should have ≥10 rects, got %d", rectCount)
	}
}

func TestCMNormalizedRowSum(t *testing.T) {
	// Row sums should equal 100% when normalized
	cm := NewConfusionMatrix([][]int{{7, 3}, {2, 8}}, []string{"A", "B"}).WithNormalize(true)
	svg := cm.SVG()
	// Row 0: 7/(7+3)=70%, 3/(7+3)=30%
	if !strings.Contains(svg, "70%") {
		t.Error("normalized: missing 70%")
	}
	if !strings.Contains(svg, "30%") {
		t.Error("normalized: missing 30%")
	}
}

func TestCMNoLabels(t *testing.T) {
	cm := NewConfusionMatrix([][]int{{1, 0}, {0, 1}}, nil)
	svg := cm.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("CM without labels should produce valid SVG")
	}
}

func TestCMCustomColorScale(t *testing.T) {
	cs := vizcolor.NewLinearScale(vizcolor.RdBu)
	cm := NewConfusionMatrix([][]int{{10, 2}, {3, 15}}, []string{"A", "B"}).WithColorScale(cs)
	svg := cm.SVG()
	if !strings.Contains(svg, "<rect") {
		t.Error("CM with custom color scale should render")
	}
}

func TestROCManySeries(t *testing.T) {
	// More than 8 series to test palette fallback
	var series []ROCSeries
	for i := 0; i < 10; i++ {
		series = append(series, ROCSeries{
			Name: "Class",
			FPR:  []float64{0, 0.5, 1},
			TPR:  []float64{0, 0.5 + float64(i)*0.03, 1},
		})
	}
	r := NewROCMultiClass(series...)
	svg := r.SVG()
	pathCount := strings.Count(svg, "<path")
	if pathCount < 10 {
		t.Errorf("10 series should have ≥10 paths, got %d", pathCount)
	}
}

func TestCMErrorTitle(t *testing.T) {
	cm := NewConfusionMatrix([][]int{{1, 2, 3}, {4, 5, 6}}, nil).WithTitle("Error")
	svg := cm.SVG()
	if !strings.Contains(svg, "Error") {
		t.Error("title should appear on error CM")
	}
}
