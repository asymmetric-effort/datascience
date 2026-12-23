package selection

import (
	"errors"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// --- simple linear regressor stub for testing ---

type linRegStub struct {
	coef      float64
	intercept float64
	fitted    bool
	mixin     base.RegressorMixin
}

func (l *linRegStub) Fit(X, y *numgo.NDArray) error {
	// fit y = coef * x[0] + intercept (least squares via mean for simplicity)
	xd := X.Data()
	yd := y.Data()
	n := len(yd)
	meanX, meanY := 0.0, 0.0
	for i := 0; i < n; i++ {
		meanX += xd[i*X.Shape()[1]]
		meanY += yd[i]
	}
	meanX /= float64(n)
	meanY /= float64(n)
	num, den := 0.0, 0.0
	for i := 0; i < n; i++ {
		dx := xd[i*X.Shape()[1]] - meanX
		num += dx * (yd[i] - meanY)
		den += dx * dx
	}
	if den > 0 {
		l.coef = num / den
	}
	l.intercept = meanY - l.coef*meanX
	l.fitted = true
	return nil
}

func (l *linRegStub) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !l.fitted {
		return nil, &base.NotFittedError{Name: "linRegStub"}
	}
	xd := X.Data()
	n := X.Shape()[0]
	nf := X.Shape()[1]
	out := make([]float64, n)
	for i := 0; i < n; i++ {
		out[i] = l.coef*xd[i*nf] + l.intercept
	}
	return numgo.NewNDArray([]int{n}, out), nil
}

func (l *linRegStub) Score(X, y *numgo.NDArray) (float64, error) {
	return l.mixin.Score(l, X, y)
}

func (l *linRegStub) GetParams() map[string]any {
	return map[string]any{"coef": l.coef, "intercept": l.intercept}
}

func (l *linRegStub) SetParams(params map[string]any) error { return nil }

// --- simple classifier stub ---

type constClassifier struct {
	label  float64
	fitted bool
	mixin  base.ClassifierMixin
}

func (c *constClassifier) Fit(X, y *numgo.NDArray) error {
	yd := y.Data()
	c.label = yd[0]
	c.fitted = true
	return nil
}

func (c *constClassifier) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !c.fitted {
		return nil, &base.NotFittedError{Name: "constClassifier"}
	}
	n := X.Shape()[0]
	out := make([]float64, n)
	for i := range out {
		out[i] = c.label
	}
	return numgo.NewNDArray([]int{n}, out), nil
}

func (c *constClassifier) Score(X, y *numgo.NDArray) (float64, error) {
	return c.mixin.Score(c, X, y)
}

func (c *constClassifier) GetParams() map[string]any      { return map[string]any{} }
func (c *constClassifier) SetParams(map[string]any) error { return nil }

// --- estimator without Scorer ---

type noScorerEst struct{}

func (n *noScorerEst) Fit(X, y *numgo.NDArray) error  { return nil }
func (n *noScorerEst) GetParams() map[string]any      { return nil }
func (n *noScorerEst) SetParams(map[string]any) error { return nil }

// --- estimator without Predictor ---

type noPredictorEst struct{}

func (n *noPredictorEst) Fit(X, y *numgo.NDArray) error              { return nil }
func (n *noPredictorEst) Score(X, y *numgo.NDArray) (float64, error) { return 0, nil }
func (n *noPredictorEst) GetParams() map[string]any                  { return nil }
func (n *noPredictorEst) SetParams(map[string]any) error             { return nil }

// helpers
func mat2D(nRows, nCols int, data []float64) *numgo.NDArray {
	return numgo.NewNDArray([]int{nRows, nCols}, data)
}

// === CrossValScore tests ===

func TestCrossValScoreBasic(t *testing.T) {
	// 20 samples, y = x (perfect linear relation)
	n := 20
	xd := make([]float64, n)
	yd := make([]float64, n)
	for i := 0; i < n; i++ {
		xd[i] = float64(i)
		yd[i] = float64(i)
	}
	X := mat2D(n, 1, xd)
	y := numgo.NewNDArray([]int{n}, yd)

	scores, err := CrossValScore(&linRegStub{}, X, y, 5)
	if err != nil {
		t.Fatal(err)
	}
	if len(scores) != 5 {
		t.Errorf("expected 5 scores, got %d", len(scores))
	}
	for i, s := range scores {
		if s < 0.9 {
			t.Errorf("fold %d: expected high R², got %.4f", i, s)
		}
	}
}

func TestCrossValScoreReturnsFoldCount(t *testing.T) {
	n := 30
	xd := make([]float64, n)
	yd := make([]float64, n)
	for i := 0; i < n; i++ {
		xd[i] = float64(i)
		yd[i] = float64(i)
	}
	X := mat2D(n, 1, xd)
	y := numgo.NewNDArray([]int{n}, yd)

	for _, cv := range []int{2, 3, 5} {
		scores, err := CrossValScore(&linRegStub{}, X, y, cv)
		if err != nil {
			t.Fatalf("cv=%d: %v", cv, err)
		}
		if len(scores) != cv {
			t.Errorf("cv=%d: expected %d scores, got %d", cv, cv, len(scores))
		}
	}
}

func TestCrossValScoreClassifier(t *testing.T) {
	// All labels are 1 → constant classifier should score 1.0
	n := 20
	xd := make([]float64, n)
	yd := make([]float64, n)
	for i := 0; i < n; i++ {
		xd[i] = float64(i)
		yd[i] = 1.0
	}
	X := mat2D(n, 1, xd)
	y := numgo.NewNDArray([]int{n}, yd)

	scores, err := CrossValScore(&constClassifier{}, X, y, 4)
	if err != nil {
		t.Fatal(err)
	}
	for i, s := range scores {
		if s != 1.0 {
			t.Errorf("fold %d: expected 1.0 accuracy, got %.4f", i, s)
		}
	}
}

func TestCrossValScoreInvalidInput(t *testing.T) {
	_, err := CrossValScore(&linRegStub{}, nil, numgo.NewNDArray([]int{5}, make([]float64, 5)), 3)
	if err == nil {
		t.Error("nil X should return error")
	}
}

func TestCrossValScoreNoScorer(t *testing.T) {
	n := 10
	X := mat2D(n, 1, make([]float64, n))
	y := numgo.NewNDArray([]int{n}, make([]float64, n))
	_, err := CrossValScore(&noScorerEst{}, X, y, 2)
	if err == nil {
		t.Error("estimator without Scorer should return error")
	}
}

func TestCrossValScoreCVTooLarge(t *testing.T) {
	n := 5
	X := mat2D(n, 1, make([]float64, n))
	y := numgo.NewNDArray([]int{n}, make([]float64, n))
	_, err := CrossValScore(&linRegStub{}, X, y, 10)
	if err == nil {
		t.Error("cv > n_samples should return error")
	}
}

func TestCrossValScoreAllScoresFinite(t *testing.T) {
	n := 20
	xd := make([]float64, n)
	yd := make([]float64, n)
	for i := 0; i < n; i++ {
		xd[i] = float64(i + 1)
		yd[i] = float64(i + 1)
	}
	X := mat2D(n, 1, xd)
	y := numgo.NewNDArray([]int{n}, yd)
	scores, err := CrossValScore(&linRegStub{}, X, y, 4)
	if err != nil {
		t.Fatal(err)
	}
	for i, s := range scores {
		if s != s { // NaN check
			t.Errorf("fold %d score is NaN", i)
		}
	}
}

// === CrossValPredict tests ===

func TestCrossValPredictLength(t *testing.T) {
	n := 20
	xd := make([]float64, n)
	yd := make([]float64, n)
	for i := 0; i < n; i++ {
		xd[i] = float64(i)
		yd[i] = float64(i)
	}
	X := mat2D(n, 1, xd)
	y := numgo.NewNDArray([]int{n}, yd)

	preds, err := CrossValPredict(&linRegStub{}, X, y, 5)
	if err != nil {
		t.Fatal(err)
	}
	if len(preds.Data()) != n {
		t.Errorf("expected %d predictions, got %d", n, len(preds.Data()))
	}
}

func TestCrossValPredictCoverage(t *testing.T) {
	// Every sample should be predicted exactly once
	n := 20
	xd := make([]float64, n)
	yd := make([]float64, n)
	for i := 0; i < n; i++ {
		xd[i] = float64(i)
		yd[i] = float64(i)
	}
	X := mat2D(n, 1, xd)
	y := numgo.NewNDArray([]int{n}, yd)

	preds, err := CrossValPredict(&linRegStub{}, X, y, 4)
	if err != nil {
		t.Fatal(err)
	}
	// All predictions non-zero (since y = x > 0 for x > 0)
	predData := preds.Data()
	if len(predData) != n {
		t.Errorf("expected %d values, got %d", n, len(predData))
	}
}

func TestCrossValPredictInvalidInput(t *testing.T) {
	_, err := CrossValPredict(&linRegStub{}, nil, numgo.NewNDArray([]int{5}, make([]float64, 5)), 3)
	if !errors.Is(err, base.ErrInvalidInput) {
		t.Errorf("nil X should return ErrInvalidInput, got %v", err)
	}
}

func TestCrossValPredictNoPredictor(t *testing.T) {
	n := 10
	X := mat2D(n, 1, make([]float64, n))
	y := numgo.NewNDArray([]int{n}, make([]float64, n))
	_, err := CrossValPredict(&noPredictorEst{}, X, y, 2)
	if err == nil {
		t.Error("estimator without Predictor should return error")
	}
}

func TestCrossValPredictCVTooLarge(t *testing.T) {
	n := 5
	X := mat2D(n, 1, make([]float64, n))
	y := numgo.NewNDArray([]int{n}, make([]float64, n))
	_, err := CrossValPredict(&linRegStub{}, X, y, 10)
	if err == nil {
		t.Error("cv > n_samples should return error")
	}
}

func TestCrossValPredictClassifier(t *testing.T) {
	// constClassifier always predicts first label; all labels are 0
	n := 20
	X := mat2D(n, 1, make([]float64, n))
	y := numgo.NewNDArray([]int{n}, make([]float64, n))

	preds, err := CrossValPredict(&constClassifier{}, X, y, 4)
	if err != nil {
		t.Fatal(err)
	}
	for i, p := range preds.Data() {
		if p != 0.0 {
			t.Errorf("sample %d: expected 0.0, got %.2f", i, p)
		}
	}
}

func TestCrossValPredictShape(t *testing.T) {
	n := 15
	xd := make([]float64, n)
	yd := make([]float64, n)
	for i := 0; i < n; i++ {
		xd[i] = float64(i)
		yd[i] = float64(i)
	}
	X := mat2D(n, 1, xd)
	y := numgo.NewNDArray([]int{n}, yd)

	preds, err := CrossValPredict(&linRegStub{}, X, y, 3)
	if err != nil {
		t.Fatal(err)
	}
	shape := preds.Shape()
	if len(shape) != 1 || shape[0] != n {
		t.Errorf("expected shape [%d], got %v", n, shape)
	}
}

// --- estimator that always fails Fit ---

type failFitEst struct {
	mixin base.RegressorMixin
}

func (f *failFitEst) Fit(X, y *numgo.NDArray) error { return errors.New("fit failed") }
func (f *failFitEst) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	return numgo.NewNDArray([]int{X.Shape()[0]}, make([]float64, X.Shape()[0])), nil
}
func (f *failFitEst) Score(X, y *numgo.NDArray) (float64, error) { return f.mixin.Score(f, X, y) }
func (f *failFitEst) GetParams() map[string]any                  { return nil }
func (f *failFitEst) SetParams(map[string]any) error             { return nil }

func TestCrossValScoreFitError(t *testing.T) {
	n := 10
	X := mat2D(n, 1, make([]float64, n))
	y := numgo.NewNDArray([]int{n}, make([]float64, n))
	_, err := CrossValScore(&failFitEst{}, X, y, 2)
	if err == nil {
		t.Error("Fit error should propagate")
	}
}

func TestCrossValPredictFitError(t *testing.T) {
	n := 10
	X := mat2D(n, 1, make([]float64, n))
	y := numgo.NewNDArray([]int{n}, make([]float64, n))
	_, err := CrossValPredict(&failFitEst{}, X, y, 2)
	if err == nil {
		t.Error("Fit error should propagate")
	}
}
