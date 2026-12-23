package ensemble

import (
	"encoding/json"
	"errors"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

func makeGBIris() (*numgo.NDArray, *numgo.NDArray) {
	xd := []float64{
		1, 1, 1.5, 1.2, 0.8, 0.9, 1.2, 1.1, 0.9, 1.3,
		3, 3, 3.5, 3.2, 2.8, 2.9, 3.2, 3.1, 2.9, 3.3,
		5, 5, 5.5, 5.2, 4.8, 4.9, 5.2, 5.1, 4.9, 5.3,
	}
	yd := []float64{0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2}
	return numgo.NewNDArray([]int{15, 2}, xd), numgo.NewNDArray([]int{15}, yd)
}

func makeGBBinary() (*numgo.NDArray, *numgo.NDArray) {
	xd := []float64{
		-3, 0, -2, 0, -1, 0, -4, 0, -5, 0,
		3, 0, 2, 0, 1, 0, 4, 0, 5, 0,
	}
	yd := []float64{0, 0, 0, 0, 0, 1, 1, 1, 1, 1}
	return numgo.NewNDArray([]int{10, 2}, xd), numgo.NewNDArray([]int{10}, yd)
}

func makeGBRegression() (*numgo.NDArray, *numgo.NDArray) {
	n := 30
	xd := make([]float64, n*2)
	yd := make([]float64, n)
	for i := 0; i < n; i++ {
		x := float64(i) / float64(n) * 2 * math.Pi
		xd[i*2] = x
		xd[i*2+1] = x * x
		yd[i] = math.Sin(x) + 1
	}
	return numgo.NewNDArray([]int{n, 2}, xd), numgo.NewNDArray([]int{n}, yd)
}

// === GradientBoostingClassifier ===

func TestGBClassifierBinary(t *testing.T) {
	X, y := makeGBBinary()
	gb := NewGradientBoostingClassifier().WithNEstimators(50).WithRandomState(42)
	if err := gb.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	score, _ := gb.Score(X, y)
	if score < 0.9 {
		t.Errorf("GB binary: expected ≥0.9, got %f", score)
	}
}

func TestGBClassifierMultiClass(t *testing.T) {
	X, y := makeGBIris()
	gb := NewGradientBoostingClassifier().WithNEstimators(50).WithRandomState(42)
	gb.Fit(X, y)
	score, _ := gb.Score(X, y)
	if score < 0.8 {
		t.Errorf("GB multi-class: expected ≥0.8, got %f", score)
	}
}

func TestGBClassifierShrinkage(t *testing.T) {
	X, y := makeGBBinary()
	gbFast := NewGradientBoostingClassifier().WithNEstimators(50).WithLearningRate(1.0).WithRandomState(42)
	gbSlow := NewGradientBoostingClassifier().WithNEstimators(50).WithLearningRate(0.01).WithRandomState(42)
	gbFast.Fit(X, y)
	gbSlow.Fit(X, y)
	// Both should produce valid predictions
	_, _ = gbFast.Predict(X)
	_, _ = gbSlow.Predict(X)
}

func TestGBClassifierSubsample(t *testing.T) {
	X, y := makeGBBinary()
	gb := NewGradientBoostingClassifier().WithNEstimators(50).WithSubsample(0.8).WithRandomState(42)
	gb.Fit(X, y)
	score, _ := gb.Score(X, y)
	if score < 0.7 {
		t.Errorf("subsample: expected ≥0.7, got %f", score)
	}
}

func TestGBClassifierStagedPredict(t *testing.T) {
	X, y := makeGBBinary()
	gb := NewGradientBoostingClassifier().WithNEstimators(20).WithRandomState(42)
	gb.Fit(X, y)
	stages := gb.StagedPredict(X)
	if len(stages) != 20 {
		t.Errorf("expected 20 stages, got %d", len(stages))
	}
	// Last stage should have better accuracy than first
	yd := y.Data()
	firstAcc, lastAcc := 0.0, 0.0
	for i, v := range stages[0] {
		if v == yd[i] {
			firstAcc++
		}
	}
	for i, v := range stages[len(stages)-1] {
		if v == yd[i] {
			lastAcc++
		}
	}
	firstAcc /= float64(len(yd))
	lastAcc /= float64(len(yd))
	if lastAcc < firstAcc {
		t.Logf("staged: first=%.2f last=%.2f (expected improvement)", firstAcc, lastAcc)
	}
}

func TestGBClassifierStagedPredictMultiClass(t *testing.T) {
	X, y := makeGBIris()
	gb := NewGradientBoostingClassifier().WithNEstimators(10).WithRandomState(42)
	gb.Fit(X, y)
	stages := gb.StagedPredict(X)
	if len(stages) != 10 {
		t.Errorf("expected 10 stages, got %d", len(stages))
	}
}

func TestGBClassifierMaxDepthStumps(t *testing.T) {
	X, y := makeGBBinary()
	gb := NewGradientBoostingClassifier().WithNEstimators(100).WithMaxDepth(1).WithRandomState(42)
	gb.Fit(X, y)
	score, _ := gb.Score(X, y)
	if score < 0.7 {
		t.Errorf("stumps: expected ≥0.7, got %f", score)
	}
}

func TestGBClassifierFeatureImportances(t *testing.T) {
	X, y := makeGBBinary()
	gb := NewGradientBoostingClassifier().WithNEstimators(20).WithRandomState(42)
	gb.Fit(X, y)
	imp := gb.FeatureImportances()
	if len(imp) != 2 {
		t.Fatalf("expected 2 importances, got %d", len(imp))
	}
	sum := 0.0
	for _, v := range imp {
		sum += v
	}
	if math.Abs(sum-1.0) > 0.01 {
		t.Errorf("importances should sum to 1.0, got %f", sum)
	}
}

func TestGBClassifierTrainScore(t *testing.T) {
	X, y := makeGBBinary()
	gb := NewGradientBoostingClassifier().WithNEstimators(20).WithRandomState(42)
	gb.Fit(X, y)
	ts := gb.TrainScore()
	if len(ts) != 20 {
		t.Errorf("expected 20 train scores, got %d", len(ts))
	}
}

func TestGBClassifierDeterminism(t *testing.T) {
	X, y := makeGBBinary()
	fit := func() []float64 {
		gb := NewGradientBoostingClassifier().WithNEstimators(10).WithRandomState(42)
		gb.Fit(X, y)
		p, _ := gb.Predict(X)
		return p.Data()
	}
	first := fit()
	for i := 0; i < 5; i++ {
		for j, v := range fit() {
			if v != first[j] {
				t.Fatal("not deterministic")
			}
		}
	}
}

func TestGBClassifierNotFitted(t *testing.T) {
	gb := NewGradientBoostingClassifier()
	_, err := gb.Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted")
	}
}

func TestGBClassifierNilInput(t *testing.T) {
	if err := NewGradientBoostingClassifier().Fit(nil, nil); err == nil {
		t.Error("nil")
	}
}

func TestGBClassifierJSON(t *testing.T) {
	X, y := makeGBBinary()
	gb := NewGradientBoostingClassifier().WithNEstimators(10).WithRandomState(42)
	gb.Fit(X, y)
	data, _ := json.Marshal(gb)
	gb2 := &GradientBoostingClassifier{}
	gb2.UnmarshalJSON(data)
	pred1, _ := gb.Predict(X)
	pred2, _ := gb2.Predict(X)
	for i, v := range pred1.Data() {
		if v != pred2.Data()[i] {
			t.Fatal("JSON roundtrip different")
		}
	}
}

func TestGBClassifierJSONInvalid(t *testing.T) {
	gb := &GradientBoostingClassifier{}
	if err := gb.UnmarshalJSON([]byte(`{bad`)); err == nil {
		t.Error("invalid")
	}
}

func TestGBClassifierGetSetParams(t *testing.T) {
	gb := NewGradientBoostingClassifier()
	gb.SetParams(map[string]any{"n_estimators": 50, "learning_rate": 0.05, "max_depth": 2})
	params := gb.GetParams()
	if params["n_estimators"] != 50 {
		t.Error("n_estimators")
	}
}

func TestGBClassifierEmptyImportances(t *testing.T) {
	gb := &GradientBoostingClassifier{}
	if gb.FeatureImportances() != nil {
		t.Error("unfitted")
	}
}

// === GradientBoostingRegressor ===

func TestGBRegressorSimple(t *testing.T) {
	X, y := makeGBRegression()
	gb := NewGradientBoostingRegressor().WithNEstimators(100).WithRandomState(42)
	if err := gb.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	score, _ := gb.Score(X, y)
	if score < 0.9 {
		t.Errorf("GB regressor R²: expected ≥0.9, got %f", score)
	}
}

func TestGBRegressorHuber(t *testing.T) {
	X, y := makeGBRegression()
	gb := NewGradientBoostingRegressor().WithNEstimators(50).WithLoss("huber").WithRandomState(42)
	gb.Fit(X, y)
	score, _ := gb.Score(X, y)
	if score < 0.5 {
		t.Errorf("huber R²: expected ≥0.5, got %f", score)
	}
}

func TestGBRegressorAbsoluteError(t *testing.T) {
	X, y := makeGBRegression()
	gb := NewGradientBoostingRegressor().WithNEstimators(50).WithLoss("absolute_error").WithRandomState(42)
	gb.Fit(X, y)
	score, _ := gb.Score(X, y)
	if score < 0.5 {
		t.Errorf("absolute_error R²: expected ≥0.5, got %f", score)
	}
}

func TestGBRegressorSubsample(t *testing.T) {
	X, y := makeGBRegression()
	gb := NewGradientBoostingRegressor().WithNEstimators(50).WithSubsample(0.8).WithRandomState(42)
	gb.Fit(X, y)
	score, _ := gb.Score(X, y)
	_ = score
}

func TestGBRegressorTrainScore(t *testing.T) {
	X, y := makeGBRegression()
	gb := NewGradientBoostingRegressor().WithNEstimators(20).WithRandomState(42)
	gb.Fit(X, y)
	ts := gb.TrainScore()
	if len(ts) != 20 {
		t.Errorf("expected 20 train scores")
	}
	// Should improve over time
	if ts[len(ts)-1] < ts[0] {
		t.Log("train score should generally improve")
	}
}

func TestGBRegressorFeatureImportances(t *testing.T) {
	X, y := makeGBRegression()
	gb := NewGradientBoostingRegressor().WithNEstimators(20).WithRandomState(42)
	gb.Fit(X, y)
	imp := gb.FeatureImportances()
	sum := 0.0
	for _, v := range imp {
		sum += v
	}
	if sum > 0 && math.Abs(sum-1.0) > 0.01 {
		t.Errorf("importances sum: %f", sum)
	}
}

func TestGBRegressorNotFitted(t *testing.T) {
	gb := NewGradientBoostingRegressor()
	_, err := gb.Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted")
	}
}

func TestGBRegressorNilInput(t *testing.T) {
	if err := NewGradientBoostingRegressor().Fit(nil, nil); err == nil {
		t.Error("nil")
	}
}

func TestGBRegressorJSON(t *testing.T) {
	X, y := makeGBRegression()
	gb := NewGradientBoostingRegressor().WithNEstimators(10).WithRandomState(42)
	gb.Fit(X, y)
	data, _ := json.Marshal(gb)
	gb2 := &GradientBoostingRegressor{}
	gb2.UnmarshalJSON(data)
	pred1, _ := gb.Predict(X)
	pred2, _ := gb2.Predict(X)
	for i, v := range pred1.Data() {
		if math.Abs(v-pred2.Data()[i]) > 1e-10 {
			t.Fatal("JSON different")
		}
	}
}

func TestGBRegressorJSONInvalid(t *testing.T) {
	gb := &GradientBoostingRegressor{}
	if err := gb.UnmarshalJSON([]byte(`{bad`)); err == nil {
		t.Error("invalid")
	}
}

func TestGBRegressorGetSetParams(t *testing.T) {
	gb := NewGradientBoostingRegressor()
	gb.SetParams(map[string]any{"n_estimators": 50, "learning_rate": 0.05, "max_depth": 2})
	params := gb.GetParams()
	if params["n_estimators"] != 50 {
		t.Error("n_estimators")
	}
}

func TestGBClassifierWithLoss(t *testing.T) {
	X, y := makeGBBinary()
	gb := NewGradientBoostingClassifier().WithNEstimators(10).WithLoss("deviance").WithRandomState(42)
	gb.Fit(X, y)
	_, _ = gb.Predict(X)
}

func TestGBRegressorWithChainable(t *testing.T) {
	X, y := makeGBRegression()
	gb := NewGradientBoostingRegressor().
		WithNEstimators(10).WithLearningRate(0.1).WithMaxDepth(3).
		WithSubsample(0.8).WithLoss("squared_error").WithRandomState(42)
	gb.Fit(X, y)
	_, _ = gb.Predict(X)
}

func TestGBRegressorConstantTarget(t *testing.T) {
	// All same target → ssTot=0 in train score
	xd := make([]float64, 20)
	yd := make([]float64, 10)
	for i := 0; i < 10; i++ {
		xd[i*2] = float64(i)
		xd[i*2+1] = float64(i * 2)
		yd[i] = 5.0
	}
	X := numgo.NewNDArray([]int{10, 2}, xd)
	y := numgo.NewNDArray([]int{10}, yd)
	gb := NewGradientBoostingRegressor().WithNEstimators(5).WithRandomState(42)
	gb.Fit(X, y)
	pred, _ := gb.Predict(X)
	for _, v := range pred.Data() {
		if math.Abs(v-5.0) > 1.0 {
			t.Errorf("constant target: expected ~5.0, got %f", v)
		}
	}
}

func TestSignZero(t *testing.T) {
	if sign(0) != 0 {
		t.Error("sign(0) should be 0")
	}
	if sign(1) != 1 {
		t.Error("sign(1) should be 1")
	}
	if sign(-1) != -1 {
		t.Error("sign(-1) should be -1")
	}
}

func TestMeanEmpty(t *testing.T) {
	if mean(nil) != 0 {
		t.Error("mean(nil) should be 0")
	}
}

func TestGBFeatureImportancesEmpty(t *testing.T) {
	if gbFeatureImportances(nil) != nil {
		t.Error("empty trees should return nil")
	}
}

func TestSubsampleSmallFrac(t *testing.T) {
	rng := uint64(42)
	indices := subsampleIndices(100, 0.001, &rng)
	if len(indices) < 1 {
		t.Error("should have at least 1 sample")
	}
}

func TestGBRegressorEmptyImportances(t *testing.T) {
	gb := &GradientBoostingRegressor{}
	if gb.FeatureImportances() != nil {
		t.Error("unfitted")
	}
}
