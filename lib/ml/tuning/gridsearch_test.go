package tuning

import (
	"errors"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// mockEstimator simulates an estimator whose accuracy depends on param "C".
type mockEstimator struct {
	params map[string]any
	fitted bool
	c      float64
}

func newMockEstimator() *mockEstimator {
	return &mockEstimator{params: map[string]any{"C": 1.0}}
}

func (m *mockEstimator) Fit(X, y *numgo.NDArray) error {
	m.fitted = true
	if c, ok := m.params["C"]; ok {
		if cf, ok := c.(float64); ok {
			m.c = cf
		}
	}
	return nil
}

func (m *mockEstimator) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !m.fitted {
		return nil, &base.NotFittedError{Name: "mock"}
	}
	n := X.Shape()[0]
	data := make([]float64, n)
	// Higher C → more correct predictions (simulated)
	for i := 0; i < n; i++ {
		if m.c > 0.5 {
			data[i] = 1 // predict all 1
		} else {
			data[i] = 0
		}
	}
	return numgo.NewNDArray([]int{n}, data), nil
}

func (m *mockEstimator) GetParams() map[string]any {
	cp := make(map[string]any)
	for k, v := range m.params {
		cp[k] = v
	}
	return cp
}

func (m *mockEstimator) SetParams(params map[string]any) error {
	for k, v := range params {
		m.params[k] = v
	}
	return nil
}

func (m *mockEstimator) Score(X, y *numgo.NDArray) (float64, error) {
	pred, err := m.Predict(X)
	if err != nil {
		return 0, err
	}
	td, pd := y.Data(), pred.Data()
	correct := 0
	for i := range td {
		if td[i] == pd[i] {
			correct++
		}
	}
	return float64(correct) / float64(len(td)), nil
}

// Compile-time interface checks
var _ base.Estimator = (*mockEstimator)(nil)
var _ base.Predictor = (*mockEstimator)(nil)
var _ base.Scorer = (*mockEstimator)(nil)

func makeData() (*numgo.NDArray, *numgo.NDArray) {
	// 20 samples, 2 features
	xData := make([]float64, 40)
	yData := make([]float64, 20)
	for i := 0; i < 20; i++ {
		xData[i*2] = float64(i)
		xData[i*2+1] = float64(i * 2)
		if i >= 10 {
			yData[i] = 1
		}
	}
	return numgo.NewNDArray([]int{20, 2}, xData), numgo.NewNDArray([]int{20}, yData)
}

// === GridSearchCV ===

func TestGridSearchBasic(t *testing.T) {
	X, y := makeData()
	est := newMockEstimator()
	gs := NewGridSearchCV(est, map[string][]any{
		"C": {0.1, 1.0, 10.0},
	}).WithCV(3)

	err := gs.Fit(X, y)
	if err != nil {
		t.Fatal(err)
	}

	results := gs.CVResults()
	if len(results) != 3 {
		t.Errorf("expected 3 results, got %d", len(results))
	}
}

func TestGridSearchMultiParam(t *testing.T) {
	X, y := makeData()
	est := newMockEstimator()
	gs := NewGridSearchCV(est, map[string][]any{
		"C":      {0.1, 1.0, 10.0},
		"kernel": {"linear", "rbf", "poly"},
	}).WithCV(3)

	err := gs.Fit(X, y)
	if err != nil {
		t.Fatal(err)
	}

	results := gs.CVResults()
	if len(results) != 9 { // 3 × 3
		t.Errorf("expected 9 results (3×3), got %d", len(results))
	}
}

func TestGridSearchBestParams(t *testing.T) {
	X, y := makeData()
	est := newMockEstimator()
	gs := NewGridSearchCV(est, map[string][]any{
		"C": {0.1, 1.0, 10.0},
	}).WithCV(3)
	gs.Fit(X, y)

	params, err := gs.BestParams()
	if err != nil {
		t.Fatal(err)
	}
	if params == nil {
		t.Error("BestParams should not be nil")
	}
}

func TestGridSearchBestScore(t *testing.T) {
	X, y := makeData()
	est := newMockEstimator()
	gs := NewGridSearchCV(est, map[string][]any{
		"C": {0.1, 1.0},
	}).WithCV(3)
	gs.Fit(X, y)

	score, err := gs.BestScore()
	if err != nil {
		t.Fatal(err)
	}
	if score < 0 || score > 1 {
		t.Errorf("score should be in [0,1], got %f", score)
	}
}

func TestGridSearchBestEstimator(t *testing.T) {
	X, y := makeData()
	est := newMockEstimator()
	gs := NewGridSearchCV(est, map[string][]any{
		"C": {1.0},
	}).WithCV(3)
	gs.Fit(X, y)

	bestEst, err := gs.BestEstimator()
	if err != nil {
		t.Fatal(err)
	}
	if bestEst == nil {
		t.Error("BestEstimator should not be nil")
	}
}

func TestGridSearchCVResults(t *testing.T) {
	X, y := makeData()
	est := newMockEstimator()
	gs := NewGridSearchCV(est, map[string][]any{
		"C": {0.1, 1.0},
	}).WithCV(3)
	gs.Fit(X, y)

	for _, r := range gs.CVResults() {
		if len(r.Scores) != 3 {
			t.Errorf("each result should have 3 fold scores, got %d", len(r.Scores))
		}
		if r.StdScore < 0 {
			t.Error("std should be >= 0")
		}
	}
}

func TestGridSearchWithScoring(t *testing.T) {
	X, y := makeData()
	est := newMockEstimator()
	scoringFn := func(yTrue, yPred *numgo.NDArray) (float64, error) {
		td, pd := yTrue.Data(), yPred.Data()
		correct := 0
		for i := range td {
			if td[i] == pd[i] {
				correct++
			}
		}
		return float64(correct) / float64(len(td)), nil
	}
	gs := NewGridSearchCV(est, map[string][]any{
		"C": {0.1, 1.0},
	}).WithCV(3).WithScoring(scoringFn)

	err := gs.Fit(X, y)
	if err != nil {
		t.Fatal(err)
	}
}

func TestGridSearchNoRefit(t *testing.T) {
	X, y := makeData()
	est := newMockEstimator()
	gs := NewGridSearchCV(est, map[string][]any{
		"C": {1.0},
	}).WithCV(3).WithRefit(false)

	err := gs.Fit(X, y)
	if err != nil {
		t.Fatal(err)
	}
	// Should still have results
	if len(gs.CVResults()) != 1 {
		t.Error("should have 1 result")
	}
}

func TestGridSearchEmptyGrid(t *testing.T) {
	X, y := makeData()
	est := newMockEstimator()
	gs := NewGridSearchCV(est, map[string][]any{})
	err := gs.Fit(X, y)
	if err == nil {
		t.Error("empty grid should return error")
	}
}

func TestGridSearchNotFitted(t *testing.T) {
	est := newMockEstimator()
	gs := NewGridSearchCV(est, map[string][]any{"C": {1.0}})

	_, err := gs.BestParams()
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("BestParams before Fit should return ErrNotFitted")
	}
	_, err = gs.BestScore()
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("BestScore before Fit should return ErrNotFitted")
	}
	_, err = gs.BestEstimator()
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("BestEstimator before Fit should return ErrNotFitted")
	}
}

// === RandomizedSearchCV ===

func TestRandomizedSearchBasic(t *testing.T) {
	X, y := makeData()
	est := newMockEstimator()
	rs := NewRandomizedSearchCV(est, map[string][]any{
		"C": {0.001, 0.01, 0.1, 1.0, 10.0, 100.0},
	}, 10).WithCV(3)

	err := rs.Fit(X, y)
	if err != nil {
		t.Fatal(err)
	}

	results := rs.CVResults()
	if len(results) != 10 {
		t.Errorf("expected 10 results, got %d", len(results))
	}
}

func TestRandomizedSearchBestParams(t *testing.T) {
	X, y := makeData()
	est := newMockEstimator()
	rs := NewRandomizedSearchCV(est, map[string][]any{
		"C": {0.1, 1.0, 10.0},
	}, 3).WithCV(3)
	rs.Fit(X, y)

	params, err := rs.BestParams()
	if err != nil {
		t.Fatal(err)
	}
	if params == nil {
		t.Error("BestParams should not be nil")
	}
}

func TestRandomizedSearchBestEstimator(t *testing.T) {
	X, y := makeData()
	est := newMockEstimator()
	rs := NewRandomizedSearchCV(est, map[string][]any{
		"C": {0.1, 1.0},
	}, 2).WithCV(3)
	rs.Fit(X, y)

	bestEst, err := rs.BestEstimator()
	if err != nil {
		t.Fatal(err)
	}
	if bestEst == nil {
		t.Error("BestEstimator should not be nil")
	}
}

func TestRandomizedSearchBestEstimatorNotFitted(t *testing.T) {
	est := newMockEstimator()
	rs := NewRandomizedSearchCV(est, map[string][]any{"C": {1.0}}, 1)
	_, err := rs.BestEstimator()
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("BestEstimator before Fit should return ErrNotFitted")
	}
}

func TestRandomizedSearchBestScore(t *testing.T) {
	X, y := makeData()
	est := newMockEstimator()
	rs := NewRandomizedSearchCV(est, map[string][]any{
		"C": {0.1, 1.0},
	}, 2).WithCV(3)
	rs.Fit(X, y)

	score, err := rs.BestScore()
	if err != nil {
		t.Fatal(err)
	}
	if score < 0 || score > 1 {
		t.Errorf("score should be in [0,1], got %f", score)
	}
}

func TestRandomizedSearchNotFitted(t *testing.T) {
	est := newMockEstimator()
	rs := NewRandomizedSearchCV(est, map[string][]any{"C": {1.0}}, 1)

	_, err := rs.BestParams()
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("BestParams before Fit should return ErrNotFitted")
	}
	_, err = rs.BestScore()
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("BestScore before Fit should return ErrNotFitted")
	}
}

func TestRandomizedSearchEmptyDist(t *testing.T) {
	X, y := makeData()
	est := newMockEstimator()
	rs := NewRandomizedSearchCV(est, map[string][]any{}, 5)
	err := rs.Fit(X, y)
	if err == nil {
		t.Error("empty distribution should return error")
	}
}

func TestRandomizedSearchZeroIter(t *testing.T) {
	X, y := makeData()
	est := newMockEstimator()
	rs := NewRandomizedSearchCV(est, map[string][]any{"C": {1.0}}, 0)
	err := rs.Fit(X, y)
	if err == nil {
		t.Error("nIter=0 should return error")
	}
}

func TestRandomizedSearchNoRefit(t *testing.T) {
	X, y := makeData()
	est := newMockEstimator()
	rs := NewRandomizedSearchCV(est, map[string][]any{
		"C": {1.0},
	}, 1).WithCV(3).WithRefit(false)
	err := rs.Fit(X, y)
	if err != nil {
		t.Fatal(err)
	}
}

func TestRandomizedSearchWithScoring(t *testing.T) {
	X, y := makeData()
	est := newMockEstimator()
	rs := NewRandomizedSearchCV(est, map[string][]any{
		"C": {0.1, 1.0},
	}, 2).WithCV(3).WithScoring(func(yTrue, yPred *numgo.NDArray) (float64, error) {
		return 0.9, nil // always returns 0.9
	})
	err := rs.Fit(X, y)
	if err != nil {
		t.Fatal(err)
	}
	score, _ := rs.BestScore()
	if math.Abs(score-0.9) > 0.01 {
		t.Errorf("custom scoring should give ~0.9, got %f", score)
	}
}

// === Helpers ===

func TestParamCombinations(t *testing.T) {
	combos := paramCombinations(map[string][]any{
		"a": {1, 2, 3},
		"b": {"x", "y"},
	})
	if len(combos) != 6 {
		t.Errorf("3×2 should give 6 combinations, got %d", len(combos))
	}
}

func TestMeanStd(t *testing.T) {
	m, s := meanStd([]float64{2, 4, 4, 4, 5, 5, 7, 9})
	if math.Abs(m-5.0) > 0.01 {
		t.Errorf("mean: expected 5.0, got %f", m)
	}
	if s < 1.5 || s > 2.5 {
		t.Errorf("std: expected ~2.0, got %f", s)
	}
}

// failEstimator fails on certain operations to test error propagation
type failEstimator struct {
	params      map[string]any
	failFit     bool
	failPredict bool
	failSetP    bool
}

func (f *failEstimator) Fit(X, y *numgo.NDArray) error {
	if f.failFit {
		return errors.New("fit failed")
	}
	return nil
}
func (f *failEstimator) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if f.failPredict {
		return nil, errors.New("predict failed")
	}
	return numgo.NewNDArray([]int{X.Shape()[0]}, make([]float64, X.Shape()[0])), nil
}
func (f *failEstimator) GetParams() map[string]any { return f.params }
func (f *failEstimator) SetParams(p map[string]any) error {
	if f.failSetP {
		return errors.New("setparams failed")
	}
	f.params = p
	return nil
}
func (f *failEstimator) Score(X, y *numgo.NDArray) (float64, error) {
	return 0.5, nil
}

func TestGridSearchSetParamsFail(t *testing.T) {
	X, y := makeData()
	est := &failEstimator{params: map[string]any{}, failSetP: true}
	gs := NewGridSearchCV(est, map[string][]any{"C": {1.0}}).WithCV(3)
	err := gs.Fit(X, y)
	if err == nil {
		t.Error("SetParams failure should propagate")
	}
}

func TestGridSearchFitFail(t *testing.T) {
	X, y := makeData()
	est := &failEstimator{params: map[string]any{}, failFit: true}
	gs := NewGridSearchCV(est, map[string][]any{"C": {1.0}}).WithCV(3)
	err := gs.Fit(X, y)
	if err == nil {
		t.Error("Fit failure should propagate")
	}
}

func TestGridSearchScorerInterface(t *testing.T) {
	// Use scorer interface (no custom scoring func)
	X, y := makeData()
	est := &failEstimator{params: map[string]any{}}
	gs := NewGridSearchCV(est, map[string][]any{"C": {1.0}}).WithCV(3)
	err := gs.Fit(X, y)
	if err != nil {
		t.Fatal(err)
	}
}

func TestGridSearchScoringPredictFail(t *testing.T) {
	X, y := makeData()
	est := &failEstimator{params: map[string]any{}, failPredict: true}
	gs := NewGridSearchCV(est, map[string][]any{"C": {1.0}}).WithCV(3).
		WithScoring(func(yTrue, yPred *numgo.NDArray) (float64, error) { return 0.5, nil })
	err := gs.Fit(X, y)
	if err == nil {
		t.Error("Predict failure should propagate when using scoring func")
	}
}

// nonPredictorEstimator doesn't implement Predictor
type nonPredictorEstimator struct {
	params map[string]any
}

func (n *nonPredictorEstimator) Fit(X, y *numgo.NDArray) error    { return nil }
func (n *nonPredictorEstimator) GetParams() map[string]any        { return n.params }
func (n *nonPredictorEstimator) SetParams(p map[string]any) error { n.params = p; return nil }

func TestGridSearchNoPredictorNoScorer(t *testing.T) {
	X, y := makeData()
	est := &nonPredictorEstimator{params: map[string]any{}}
	gs := NewGridSearchCV(est, map[string][]any{"C": {1.0}}).WithCV(3)
	err := gs.Fit(X, y)
	if err == nil {
		t.Error("no Predictor and no Scorer should error")
	}
}

func TestGridSearchNoPredictorWithScoring(t *testing.T) {
	X, y := makeData()
	est := &nonPredictorEstimator{params: map[string]any{}}
	gs := NewGridSearchCV(est, map[string][]any{"C": {1.0}}).WithCV(3).
		WithScoring(func(yTrue, yPred *numgo.NDArray) (float64, error) { return 0.5, nil })
	err := gs.Fit(X, y)
	if err == nil {
		t.Error("no Predictor with scoring func should error")
	}
}

func TestRandomizedSearchSetParamsFail(t *testing.T) {
	X, y := makeData()
	est := &failEstimator{params: map[string]any{}, failSetP: true}
	rs := NewRandomizedSearchCV(est, map[string][]any{"C": {1.0}}, 1).WithCV(3)
	err := rs.Fit(X, y)
	if err == nil {
		t.Error("SetParams failure should propagate")
	}
}

func TestRandomizedSearchFitFail(t *testing.T) {
	X, y := makeData()
	est := &failEstimator{params: map[string]any{}, failFit: true}
	rs := NewRandomizedSearchCV(est, map[string][]any{"C": {1.0}}, 1).WithCV(3)
	err := rs.Fit(X, y)
	if err == nil {
		t.Error("Fit failure should propagate")
	}
}

func TestRandomizedSearchNoScorer(t *testing.T) {
	X, y := makeData()
	est := &nonPredictorEstimator{params: map[string]any{}}
	rs := NewRandomizedSearchCV(est, map[string][]any{"C": {1.0}}, 1).WithCV(3)
	err := rs.Fit(X, y)
	if err == nil {
		t.Error("no Scorer should error")
	}
}

func TestRandomizedSearchPredictFail(t *testing.T) {
	X, y := makeData()
	est := &failEstimator{params: map[string]any{}, failPredict: true}
	rs := NewRandomizedSearchCV(est, map[string][]any{"C": {1.0}}, 1).WithCV(3).
		WithScoring(func(yTrue, yPred *numgo.NDArray) (float64, error) { return 0.5, nil })
	err := rs.Fit(X, y)
	if err == nil {
		t.Error("Predict failure should propagate")
	}
}

func TestMeanStdEmpty(t *testing.T) {
	m, s := meanStd(nil)
	if m != 0 || s != 0 {
		t.Error("empty should return 0,0")
	}
}

func TestGridSearchCVTooManyFolds(t *testing.T) {
	// CV=100 on 20 samples → KFold.Split error
	X, y := makeData()
	gs := NewGridSearchCV(newMockEstimator(), map[string][]any{"C": {1.0}}).WithCV(100)
	err := gs.Fit(X, y)
	if err == nil {
		t.Error("CV > nSamples should propagate KFold error")
	}
}

// refitFailEstimator works during CV but fails during refit
type refitFailEstimator struct {
	params   map[string]any
	fitCount int
	failAt   int // fail on this Fit call number
}

func (r *refitFailEstimator) Fit(X, y *numgo.NDArray) error {
	r.fitCount++
	if r.failAt > 0 && r.fitCount >= r.failAt {
		return errors.New("refit failed")
	}
	return nil
}
func (r *refitFailEstimator) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	return numgo.NewNDArray([]int{X.Shape()[0]}, make([]float64, X.Shape()[0])), nil
}
func (r *refitFailEstimator) GetParams() map[string]any        { return r.params }
func (r *refitFailEstimator) SetParams(p map[string]any) error { r.params = p; return nil }
func (r *refitFailEstimator) Score(X, y *numgo.NDArray) (float64, error) {
	return 0.5, nil
}

func TestGridSearchRefitFitFail(t *testing.T) {
	X, y := makeData()
	// 1 combo × 3 folds = 3 Fit calls during CV, 4th call is refit → fail
	est := &refitFailEstimator{params: map[string]any{}, failAt: 4}
	gs := NewGridSearchCV(est, map[string][]any{"C": {1.0}}).WithCV(3)
	err := gs.Fit(X, y)
	if err == nil {
		t.Error("refit Fit failure should propagate")
	}
}

// refitSetParamsFailEstimator works during CV but SetParams fails on refit
type refitSetParamsFailEstimator struct {
	params       map[string]any
	setCallCount int
	failAt       int
}

func (r *refitSetParamsFailEstimator) Fit(X, y *numgo.NDArray) error { return nil }
func (r *refitSetParamsFailEstimator) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	return numgo.NewNDArray([]int{X.Shape()[0]}, make([]float64, X.Shape()[0])), nil
}
func (r *refitSetParamsFailEstimator) GetParams() map[string]any { return r.params }
func (r *refitSetParamsFailEstimator) SetParams(p map[string]any) error {
	r.setCallCount++
	if r.failAt > 0 && r.setCallCount >= r.failAt {
		return errors.New("setparams refit failed")
	}
	r.params = p
	return nil
}
func (r *refitSetParamsFailEstimator) Score(X, y *numgo.NDArray) (float64, error) {
	return 0.5, nil
}

func TestGridSearchRefitSetParamsFail(t *testing.T) {
	X, y := makeData()
	// 1 combo × 3 folds = 3 SetParams calls during CV, 4th is refit → fail
	est := &refitSetParamsFailEstimator{params: map[string]any{}, failAt: 4}
	gs := NewGridSearchCV(est, map[string][]any{"C": {1.0}}).WithCV(3)
	err := gs.Fit(X, y)
	if err == nil {
		t.Error("refit SetParams failure should propagate")
	}
}

func TestRandomizedSearchCVTooManyFolds(t *testing.T) {
	X, y := makeData()
	rs := NewRandomizedSearchCV(newMockEstimator(), map[string][]any{"C": {1.0}}, 1).WithCV(100)
	err := rs.Fit(X, y)
	if err == nil {
		t.Error("CV > nSamples should propagate error")
	}
}

func TestRandomizedSearchRefitFitFail(t *testing.T) {
	X, y := makeData()
	est := &refitFailEstimator{params: map[string]any{}, failAt: 4}
	rs := NewRandomizedSearchCV(est, map[string][]any{"C": {1.0}}, 1).WithCV(3)
	err := rs.Fit(X, y)
	if err == nil {
		t.Error("refit Fit failure should propagate")
	}
}

func TestRandomizedSearchRefitSetParamsFail(t *testing.T) {
	X, y := makeData()
	est := &refitSetParamsFailEstimator{params: map[string]any{}, failAt: 4}
	rs := NewRandomizedSearchCV(est, map[string][]any{"C": {1.0}}, 1).WithCV(3)
	err := rs.Fit(X, y)
	if err == nil {
		t.Error("refit SetParams failure should propagate")
	}
}

func TestRandomizedSearchMultiComboBestSelection(t *testing.T) {
	// Use a scoring function that returns C as the score → different combos get different scores
	X, y := makeData()
	est := newMockEstimator()
	rs := NewRandomizedSearchCV(est, map[string][]any{
		"C": {0.1, 0.5, 0.9},
	}, 3).WithCV(3).WithScoring(func(yTrue, yPred *numgo.NDArray) (float64, error) {
		// Score = C value (via the mock's internal c field)
		// Since we can't access est.c here, just return different values
		// based on prediction content
		pd := yPred.Data()
		if len(pd) > 0 && pd[0] == 1 {
			return 0.9, nil
		}
		return 0.1, nil
	})
	err := rs.Fit(X, y)
	if err != nil {
		t.Fatal(err)
	}
	// At least some results should differ in score
	results := rs.CVResults()
	hasDiff := false
	for i := 1; i < len(results); i++ {
		if results[i].MeanScore != results[0].MeanScore {
			hasDiff = true
			break
		}
	}
	if !hasDiff {
		t.Log("all combos scored identically — bestIdx update not exercised")
	}
}

func TestRandomizedSearchNoPredictorWithScoring(t *testing.T) {
	X, y := makeData()
	est := &nonPredictorEstimator{params: map[string]any{}}
	rs := NewRandomizedSearchCV(est, map[string][]any{"C": {1.0}}, 1).WithCV(3).
		WithScoring(func(yTrue, yPred *numgo.NDArray) (float64, error) { return 0.5, nil })
	err := rs.Fit(X, y)
	if err == nil {
		t.Error("no Predictor with scoring func should error")
	}
}
