package ensemble

import (
	"encoding/json"
	"errors"
	"fmt"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// --- stub classifier ---

// stubClassifier is a simple majority-class classifier.
type stubClassifier struct {
	majorityClass float64
	fitted        bool
}

func (s *stubClassifier) Fit(X, y *numgo.NDArray) error {
	counts := make(map[float64]int)
	for _, v := range y.Data() {
		counts[v]++
	}
	best, bestCnt := 0.0, -1
	for c, n := range counts {
		if n > bestCnt {
			best, bestCnt = c, n
		}
	}
	s.majorityClass = best
	s.fitted = true
	return nil
}

func (s *stubClassifier) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !s.fitted {
		return nil, base.ErrNotFitted
	}
	n := X.Shape()[0]
	data := make([]float64, n)
	for i := range data {
		data[i] = s.majorityClass
	}
	return numgo.NewNDArray([]int{n}, data), nil
}

func (s *stubClassifier) Score(X, y *numgo.NDArray) (float64, error) {
	pred, err := s.Predict(X)
	if err != nil {
		return 0, err
	}
	correct := 0
	pd, yd := pred.Data(), y.Data()
	for i := range pd {
		if pd[i] == yd[i] {
			correct++
		}
	}
	return float64(correct) / float64(len(pd)), nil
}

func (s *stubClassifier) GetParams() map[string]any      { return map[string]any{} }
func (s *stubClassifier) SetParams(map[string]any) error { return nil }

func stubFactory() base.Estimator { return &stubClassifier{} }

// --- helper ---

func makeClassData(n int) (*numgo.NDArray, *numgo.NDArray) {
	xData := make([]float64, n*2)
	yData := make([]float64, n)
	for i := 0; i < n; i++ {
		xData[i*2] = float64(i)
		xData[i*2+1] = float64(i) * 0.5
		if i%2 == 0 {
			yData[i] = 0
		} else {
			yData[i] = 1
		}
	}
	return numgo.NewNDArray([]int{n, 2}, xData), numgo.NewNDArray([]int{n}, yData)
}

// --- tests ---

func TestBaggingClassifier_FitPredict(t *testing.T) {
	X, y := makeClassData(20)
	b := NewBaggingClassifier(stubFactory).WithNEstimators(5)
	if err := b.Fit(X, y); err != nil {
		t.Fatalf("Fit: %v", err)
	}
	pred, err := b.Predict(X)
	if err != nil {
		t.Fatalf("Predict: %v", err)
	}
	if pred.Shape()[0] != 20 {
		t.Errorf("expected 20 predictions, got %d", pred.Shape()[0])
	}
}

func TestBaggingClassifier_PredictNotFitted(t *testing.T) {
	b := NewBaggingClassifier(stubFactory)
	X, _ := makeClassData(5)
	_, err := b.Predict(X)
	if !errors.Is(err, base.ErrNotFitted) {
		t.Errorf("expected ErrNotFitted, got %v", err)
	}
}

func TestBaggingClassifier_Score(t *testing.T) {
	X, y := makeClassData(20)
	b := NewBaggingClassifier(stubFactory).WithNEstimators(5)
	_ = b.Fit(X, y)
	score, err := b.Score(X, y)
	if err != nil {
		t.Fatalf("Score: %v", err)
	}
	if score < 0 || score > 1 {
		t.Errorf("score out of range: %f", score)
	}
}

func TestBaggingClassifier_MaxSamples(t *testing.T) {
	X, y := makeClassData(30)
	b := NewBaggingClassifier(stubFactory).WithMaxSamples(0.5).WithNEstimators(5)
	if err := b.Fit(X, y); err != nil {
		t.Fatalf("Fit with MaxSamples=0.5: %v", err)
	}
}

func TestBaggingClassifier_MaxFeatures(t *testing.T) {
	X, y := makeClassData(20)
	b := NewBaggingClassifier(stubFactory).WithMaxFeatures(0.5).WithNEstimators(5)
	if err := b.Fit(X, y); err != nil {
		t.Fatalf("Fit with MaxFeatures=0.5: %v", err)
	}
}

func TestBaggingClassifier_RandomState(t *testing.T) {
	X, y := makeClassData(20)
	b1 := NewBaggingClassifier(stubFactory).WithRandomState(42).WithNEstimators(5)
	b2 := NewBaggingClassifier(stubFactory).WithRandomState(42).WithNEstimators(5)
	_ = b1.Fit(X, y)
	_ = b2.Fit(X, y)
	p1, _ := b1.Predict(X)
	p2, _ := b2.Predict(X)
	d1, d2 := p1.Data(), p2.Data()
	for i := range d1 {
		if d1[i] != d2[i] {
			t.Error("same random state should produce same predictions")
		}
	}
}

func TestBaggingClassifier_GetParams(t *testing.T) {
	b := NewBaggingClassifier(stubFactory)
	p := b.GetParams()
	if p["n_estimators"] != 10 {
		t.Errorf("expected 10 estimators, got %v", p["n_estimators"])
	}
}

func TestBaggingClassifier_SetParams(t *testing.T) {
	b := NewBaggingClassifier(stubFactory)
	_ = b.SetParams(map[string]any{
		"n_estimators": 7,
		"max_samples":  0.8,
		"max_features": 0.6,
		"random_state": int64(99),
	})
	if b.NEstimators != 7 {
		t.Errorf("expected NEstimators=7, got %d", b.NEstimators)
	}
	if b.MaxSamples != 0.8 {
		t.Errorf("expected MaxSamples=0.8, got %f", b.MaxSamples)
	}
}

func TestBaggingClassifier_MarshalUnmarshal(t *testing.T) {
	X, y := makeClassData(10)
	b := NewBaggingClassifier(stubFactory).WithNEstimators(3)
	_ = b.Fit(X, y)
	data, err := json.Marshal(b)
	if err != nil {
		t.Fatalf("MarshalJSON: %v", err)
	}
	var b2 BaggingClassifier
	if err := json.Unmarshal(data, &b2); err != nil {
		t.Fatalf("UnmarshalJSON: %v", err)
	}
	if b2.NEstimators != 3 || !b2.fitted {
		t.Error("state not restored correctly")
	}
}

func TestBaggingClassifier_InvalidInput(t *testing.T) {
	b := NewBaggingClassifier(stubFactory)
	err := b.Fit(nil, nil)
	if err == nil {
		t.Error("expected error for nil input")
	}
}

func TestBaggingClassifier_InterfaceAssertions(t *testing.T) {
	b := NewBaggingClassifier(stubFactory)
	var _ base.Estimator = b
	var _ base.Predictor = b
	var _ base.Scorer = b
}

func TestBaggingClassifier_WithIntBuilder(t *testing.T) {
	b := NewBaggingClassifier(stubFactory)
	b2 := b.WithNEstimators(20).WithMaxSamples(0.9).WithMaxFeatures(0.9).WithRandomState(1)
	if b2.NEstimators != 20 || b2.MaxSamples != 0.9 || b2.MaxFeatures != 0.9 || b2.RandomState != 1 {
		t.Error("builder methods not working")
	}
}

func TestBaggingClassifier_SetParamsRandomStateAsInt(t *testing.T) {
	b := NewBaggingClassifier(stubFactory)
	_ = b.SetParams(map[string]any{"random_state": 77})
	if b.RandomState != 77 {
		t.Errorf("expected RandomState=77 (from int), got %d", b.RandomState)
	}
}

// failFactory returns an estimator whose Fit always fails.
type failEstimator struct{}

func (f *failEstimator) Fit(X, y *numgo.NDArray) error  { return fmt.Errorf("intentional fail") }
func (f *failEstimator) GetParams() map[string]any      { return nil }
func (f *failEstimator) SetParams(map[string]any) error { return nil }

func failFactory() base.Estimator { return &failEstimator{} }

func TestBaggingClassifier_FitEstimatorError(t *testing.T) {
	X, y := makeClassData(10)
	b := NewBaggingClassifier(failFactory).WithNEstimators(1)
	if err := b.Fit(X, y); err == nil {
		t.Error("expected error when base estimator Fit fails")
	}
}

func TestBaggingClassifier_UnmarshalInvalidJSON(t *testing.T) {
	var b BaggingClassifier
	if err := b.UnmarshalJSON([]byte(`not-json`)); err == nil {
		t.Error("expected error for invalid JSON")
	}
}
