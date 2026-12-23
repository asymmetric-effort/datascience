package metrics

import (
	"math"
	"strings"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/numgo"
)

func arr(data ...float64) *numgo.NDArray {
	return numgo.NewNDArray([]int{len(data)}, data)
}

// === Accuracy ===

func TestAccuracy(t *testing.T) {
	a, err := Accuracy(arr(0, 1, 1, 0), arr(0, 1, 0, 0))
	if err != nil {
		t.Fatal(err)
	}
	if a != 0.75 {
		t.Errorf("expected 0.75, got %f", a)
	}
}

func TestAccuracyPerfect(t *testing.T) {
	a, _ := Accuracy(arr(0, 1, 2), arr(0, 1, 2))
	if a != 1.0 {
		t.Errorf("perfect: expected 1.0, got %f", a)
	}
}

func TestAccuracyAllWrong(t *testing.T) {
	a, _ := Accuracy(arr(0, 1, 2), arr(1, 2, 0))
	if a != 0.0 {
		t.Errorf("all wrong: expected 0.0, got %f", a)
	}
}

func TestAccuracyShapeMismatch(t *testing.T) {
	_, err := Accuracy(arr(0, 1), arr(0, 1, 2))
	if err == nil {
		t.Error("shape mismatch should return error")
	}
}

func TestAccuracyEmpty(t *testing.T) {
	_, err := Accuracy(numgo.NewNDArray([]int{0}, nil), numgo.NewNDArray([]int{0}, nil))
	if err == nil {
		t.Error("empty should return error")
	}
}

func TestAccuracyNil(t *testing.T) {
	_, err := Accuracy(nil, arr(0))
	if err == nil {
		t.Error("nil should return error")
	}
}

// === Precision ===

func TestPrecisionBinary(t *testing.T) {
	// TP=5 (pred=1, true=1), FP=2 (pred=1, true=0) → 5/7
	yTrue := arr(1, 1, 1, 1, 1, 0, 0, 0)
	yPred := arr(1, 1, 1, 1, 1, 1, 1, 0) // TP=5, FP=2
	p, err := Precision(yTrue, yPred, "binary")
	if err != nil {
		t.Fatal(err)
	}
	expected := 5.0 / 7.0
	if math.Abs(p-expected) > 1e-10 {
		t.Errorf("binary precision: expected %f, got %f", expected, p)
	}
}

func TestPrecisionMacro(t *testing.T) {
	yTrue := arr(0, 0, 1, 1, 2, 2)
	yPred := arr(0, 1, 1, 1, 2, 0)
	p, err := Precision(yTrue, yPred, "macro")
	if err != nil {
		t.Fatal(err)
	}
	// Class 0: TP=1, FP=1 → 0.5
	// Class 1: TP=2, FP=1 → 2/3
	// Class 2: TP=1, FP=0 → 1.0
	expected := (0.5 + 2.0/3.0 + 1.0) / 3.0
	if math.Abs(p-expected) > 1e-10 {
		t.Errorf("macro precision: expected %f, got %f", expected, p)
	}
}

func TestPrecisionMicro(t *testing.T) {
	yTrue := arr(0, 0, 1, 1, 2, 2)
	yPred := arr(0, 1, 1, 1, 2, 0)
	p, err := Precision(yTrue, yPred, "micro")
	if err != nil {
		t.Fatal(err)
	}
	// Global: TP=4, FP=2 → 4/6
	expected := 4.0 / 6.0
	if math.Abs(p-expected) > 1e-10 {
		t.Errorf("micro precision: expected %f, got %f", expected, p)
	}
}

func TestPrecisionWeighted(t *testing.T) {
	yTrue := arr(0, 0, 1, 1, 2, 2)
	yPred := arr(0, 1, 1, 1, 2, 0)
	p, err := Precision(yTrue, yPred, "weighted")
	if err != nil {
		t.Fatal(err)
	}
	// All classes have support=2, total=6
	// Same as macro when equal support
	if p <= 0 || p > 1 {
		t.Errorf("weighted precision should be in (0,1], got %f", p)
	}
}

func TestPrecisionBinaryMulticlass(t *testing.T) {
	_, err := Precision(arr(0, 1, 2), arr(0, 1, 2), "binary")
	if err == nil {
		t.Error("binary on 3-class should return error")
	}
}

func TestPrecisionZeroDenom(t *testing.T) {
	// No predictions for class 1 → precision=0 for class 1, no panic
	yTrue := arr(0, 1)
	yPred := arr(0, 0)
	p, err := Precision(yTrue, yPred, "macro")
	if err != nil {
		t.Fatal(err)
	}
	// Class 0: TP=1, FP=1 → 0.5; Class 1: TP=0, FP=0 → 0
	expected := (0.5 + 0.0) / 2.0
	if math.Abs(p-expected) > 1e-10 {
		t.Errorf("zero denom: expected %f, got %f", expected, p)
	}
}

// === Recall ===

func TestRecallBinary(t *testing.T) {
	// TP=5, FN=3 → 5/8
	yTrue := arr(1, 1, 1, 1, 1, 1, 1, 1, 0, 0)
	yPred := arr(1, 1, 1, 1, 1, 0, 0, 0, 0, 0) // TP=5, FN=3
	r, err := Recall(yTrue, yPred, "binary")
	if err != nil {
		t.Fatal(err)
	}
	expected := 5.0 / 8.0
	if math.Abs(r-expected) > 1e-10 {
		t.Errorf("binary recall: expected %f, got %f", expected, r)
	}
}

func TestRecallMacro(t *testing.T) {
	yTrue := arr(0, 0, 1, 1, 2, 2)
	yPred := arr(0, 1, 1, 1, 2, 0)
	r, err := Recall(yTrue, yPred, "macro")
	if err != nil {
		t.Fatal(err)
	}
	// Class 0: TP=1, FN=1 → 0.5
	// Class 1: TP=2, FN=0 → 1.0
	// Class 2: TP=1, FN=1 → 0.5
	expected := (0.5 + 1.0 + 0.5) / 3.0
	if math.Abs(r-expected) > 1e-10 {
		t.Errorf("macro recall: expected %f, got %f", expected, r)
	}
}

func TestRecallMicro(t *testing.T) {
	yTrue := arr(0, 0, 1, 1, 2, 2)
	yPred := arr(0, 1, 1, 1, 2, 0)
	r, _ := Recall(yTrue, yPred, "micro")
	expected := 4.0 / 6.0
	if math.Abs(r-expected) > 1e-10 {
		t.Errorf("micro recall: expected %f, got %f", expected, r)
	}
}

func TestRecallWeighted(t *testing.T) {
	yTrue := arr(0, 0, 1, 1, 2, 2)
	yPred := arr(0, 1, 1, 1, 2, 0)
	r, _ := Recall(yTrue, yPred, "weighted")
	if r <= 0 || r > 1 {
		t.Errorf("weighted recall should be in (0,1], got %f", r)
	}
}

func TestRecallBinaryMulticlass(t *testing.T) {
	_, err := Recall(arr(0, 1, 2), arr(0, 1, 2), "binary")
	if err == nil {
		t.Error("binary on 3-class should return error")
	}
}

// === F1 Score ===

func TestF1Binary(t *testing.T) {
	yTrue := arr(1, 1, 1, 0, 0)
	yPred := arr(1, 1, 0, 0, 1) // TP=2, FP=1, FN=1
	f1, err := F1Score(yTrue, yPred, "binary")
	if err != nil {
		t.Fatal(err)
	}
	// P=2/3, R=2/3 → F1=2/3
	expected := 2.0 / 3.0
	if math.Abs(f1-expected) > 1e-10 {
		t.Errorf("F1 binary: expected %f, got %f", expected, f1)
	}
}

func TestF1Zero(t *testing.T) {
	// All wrong for class 1 → P=0, R=0 → F1=0
	yTrue := arr(1, 1, 1)
	yPred := arr(0, 0, 0)
	f1, _ := F1Score(yTrue, yPred, "binary")
	if f1 != 0 {
		t.Errorf("F1 zero: expected 0, got %f", f1)
	}
}

// === ROC AUC ===

func TestROCAUCPerfect(t *testing.T) {
	yTrue := arr(0, 0, 1, 1)
	yScore := arr(0.1, 0.2, 0.9, 0.95)
	auc, err := ROCAUCScore(yTrue, yScore)
	if err != nil {
		t.Fatal(err)
	}
	if auc != 1.0 {
		t.Errorf("perfect AUC: expected 1.0, got %f", auc)
	}
}

func TestROCAUCRandom(t *testing.T) {
	// Equal scores → AUC ≈ 0.5
	yTrue := arr(0, 0, 0, 0, 0, 1, 1, 1, 1, 1)
	yScore := arr(0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5)
	auc, err := ROCAUCScore(yTrue, yScore)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(auc-0.5) > 0.01 {
		t.Errorf("random AUC: expected ~0.5, got %f", auc)
	}
}

func TestROCAUCNoPositives(t *testing.T) {
	_, err := ROCAUCScore(arr(0, 0, 0), arr(0.1, 0.5, 0.9))
	if err == nil {
		t.Error("no positives should return error")
	}
}

// === Confusion Matrix ===

func TestConfusionMatrix2x2(t *testing.T) {
	yTrue := arr(0, 0, 1, 1, 1)
	yPred := arr(0, 1, 1, 1, 0) // TN=1, FP=1, FN=1, TP=2
	cm, err := ConfusionMatrix(yTrue, yPred)
	if err != nil {
		t.Fatal(err)
	}
	if len(cm) != 2 || len(cm[0]) != 2 {
		t.Fatalf("expected 2x2, got %dx%d", len(cm), len(cm[0]))
	}
	// [[TN,FP],[FN,TP]] = [[1,1],[1,2]]
	if cm[0][0] != 1 || cm[0][1] != 1 || cm[1][0] != 1 || cm[1][1] != 2 {
		t.Errorf("2x2 CM wrong: %v", cm)
	}
}

func TestConfusionMatrix3x3(t *testing.T) {
	yTrue := arr(0, 0, 1, 1, 2, 2)
	yPred := arr(0, 1, 1, 1, 2, 0)
	cm, _ := ConfusionMatrix(yTrue, yPred)
	if len(cm) != 3 {
		t.Fatalf("expected 3x3, got %dx%d", len(cm), len(cm[0]))
	}
}

// === Classification Report ===

func TestClassificationReport(t *testing.T) {
	yTrue := arr(0, 0, 1, 1, 2, 2)
	yPred := arr(0, 1, 1, 1, 2, 0)
	report, err := ClassificationReport(yTrue, yPred, []string{"cat", "dog", "bird"})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(report, "precision") || !strings.Contains(report, "recall") {
		t.Error("report should contain precision and recall headers")
	}
	if !strings.Contains(report, "f1-score") || !strings.Contains(report, "support") {
		t.Error("report should contain f1-score and support headers")
	}
	if !strings.Contains(report, "cat") || !strings.Contains(report, "dog") || !strings.Contains(report, "bird") {
		t.Error("report should contain class labels")
	}
	if !strings.Contains(report, "macro avg") || !strings.Contains(report, "weighted avg") {
		t.Error("report should contain macro and weighted averages")
	}
}

func TestClassificationReportNoLabels(t *testing.T) {
	report, _ := ClassificationReport(arr(0, 1), arr(0, 1), nil)
	if !strings.Contains(report, "0") || !strings.Contains(report, "1") {
		t.Error("report without labels should use numeric class names")
	}
}

// === Log Loss ===

func TestLogLossPerfect(t *testing.T) {
	yTrue := arr(1, 0)
	yProb := arr(0.999, 0.001)
	ll, _ := LogLoss(yTrue, yProb)
	if ll > 0.01 {
		t.Errorf("near-perfect log loss should be near 0, got %f", ll)
	}
}

func TestLogLossUniform(t *testing.T) {
	yTrue := arr(1, 0)
	yProb := arr(0.5, 0.5)
	ll, _ := LogLoss(yTrue, yProb)
	expected := -math.Log(0.5) // ln(2) ≈ 0.693
	if math.Abs(ll-expected) > 0.01 {
		t.Errorf("uniform log loss: expected %f, got %f", expected, ll)
	}
}

// === Balanced Accuracy ===

func TestBalancedAccuracy(t *testing.T) {
	// Imbalanced: 8 class-0, 2 class-1
	yTrue := arr(0, 0, 0, 0, 0, 0, 0, 0, 1, 1)
	yPred := arr(0, 0, 0, 0, 0, 0, 0, 0, 0, 0) // predicts all 0
	ba, _ := BalancedAccuracy(yTrue, yPred)
	// Recall class 0 = 1.0, Recall class 1 = 0.0 → BA = 0.5
	if math.Abs(ba-0.5) > 1e-10 {
		t.Errorf("balanced accuracy: expected 0.5, got %f", ba)
	}

	raw, _ := Accuracy(yTrue, yPred)
	// Raw accuracy = 8/10 = 0.8, different from balanced
	if raw == ba {
		t.Error("balanced accuracy should differ from raw accuracy on imbalanced data")
	}
}

// === Cohen's Kappa ===

func TestCohenKappaPerfect(t *testing.T) {
	yTrue := arr(0, 1, 2, 0, 1, 2)
	yPred := arr(0, 1, 2, 0, 1, 2)
	k, _ := CohenKappa(yTrue, yPred)
	if math.Abs(k-1.0) > 1e-10 {
		t.Errorf("perfect kappa: expected 1.0, got %f", k)
	}
}

func TestCohenKappaRandom(t *testing.T) {
	// All same prediction → kappa ≈ 0
	yTrue := arr(0, 0, 1, 1)
	yPred := arr(0, 0, 0, 0)
	k, _ := CohenKappa(yTrue, yPred)
	if math.Abs(k) > 0.01 {
		t.Errorf("trivial kappa: expected ~0, got %f", k)
	}
}

// === Edge cases ===

func TestPrecisionShapeMismatch(t *testing.T) {
	_, err := Precision(arr(0, 1), arr(0, 1, 2), "macro")
	if err == nil {
		t.Error("shape mismatch should error")
	}
}

func TestRecallShapeMismatch(t *testing.T) {
	_, err := Recall(arr(0, 1), arr(0, 1, 2), "macro")
	if err == nil {
		t.Error("shape mismatch should error")
	}
}

func TestF1ShapeMismatch(t *testing.T) {
	_, err := F1Score(arr(0, 1), arr(0, 1, 2), "macro")
	if err == nil {
		t.Error("shape mismatch should error")
	}
}

func TestRecallZeroDenom(t *testing.T) {
	// No true samples for class 1 (only predicted)
	yTrue := arr(0, 0)
	yPred := arr(0, 1)
	r, err := Recall(yTrue, yPred, "binary")
	if err != nil {
		t.Fatal(err)
	}
	// Recall for class 1: TP=0, FN=0 → 0
	if r != 0 {
		t.Errorf("zero denom recall: expected 0, got %f", r)
	}
}

func TestRecallMicroZeroDenom(t *testing.T) {
	// All predictions wrong
	r, _ := Recall(arr(0, 0), arr(1, 1), "micro")
	if r != 0 {
		t.Errorf("micro recall all wrong: expected 0, got %f", r)
	}
}

func TestPrecisionMicroZeroDenom(t *testing.T) {
	r, _ := Precision(arr(1, 1), arr(0, 0), "micro")
	if r != 0 {
		t.Errorf("micro precision no correct: expected 0, got %f", r)
	}
}

func TestRecallWeightedZeroDenom(t *testing.T) {
	r, _ := Recall(arr(0, 0), arr(1, 1), "weighted")
	_ = r // just ensure no panic
}

func TestPrecisionWeightedZeroDenom(t *testing.T) {
	p, _ := Precision(arr(1, 1), arr(0, 0), "weighted")
	_ = p
}

func TestConfusionMatrixShapeMismatch(t *testing.T) {
	_, err := ConfusionMatrix(arr(0, 1), arr(0, 1, 2))
	if err == nil {
		t.Error("shape mismatch should error")
	}
}

func TestLogLossShapeMismatch(t *testing.T) {
	_, err := LogLoss(arr(0, 1), arr(0.5, 0.5, 0.5))
	if err == nil {
		t.Error("shape mismatch should error")
	}
}

func TestBalancedAccuracyShapeMismatch(t *testing.T) {
	_, err := BalancedAccuracy(arr(0, 1), arr(0, 1, 2))
	if err == nil {
		t.Error("shape mismatch should error")
	}
}

func TestCohenKappaShapeMismatch(t *testing.T) {
	_, err := CohenKappa(arr(0, 1), arr(0, 1, 2))
	if err == nil {
		t.Error("shape mismatch should error")
	}
}

func TestROCAUCShapeMismatch(t *testing.T) {
	_, err := ROCAUCScore(arr(0, 1), arr(0.5, 0.5, 0.5))
	if err == nil {
		t.Error("shape mismatch should error")
	}
}

func TestClassificationReportShapeMismatch(t *testing.T) {
	_, err := ClassificationReport(arr(0, 1), arr(0, 1, 2), nil)
	if err == nil {
		t.Error("shape mismatch should error")
	}
}

func TestBalancedAccuracyZeroDenom(t *testing.T) {
	// Only one class present
	ba, _ := BalancedAccuracy(arr(0, 0, 0), arr(0, 0, 0))
	if ba != 1.0 {
		t.Errorf("single class BA: expected 1.0, got %f", ba)
	}
}
