package pipeline

import (
	"errors"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// mockTransformer doubles all values.
type mockTransformer struct {
	params map[string]any
	fitted bool
}

func (m *mockTransformer) Fit(X, y *numgo.NDArray) error    { m.fitted = true; return nil }
func (m *mockTransformer) GetParams() map[string]any        { return m.params }
func (m *mockTransformer) SetParams(p map[string]any) error { m.params = p; return nil }
func (m *mockTransformer) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !m.fitted {
		return nil, base.ErrNotFitted
	}
	d := X.Data()
	out := make([]float64, len(d))
	for i, v := range d {
		out[i] = v * 2
	}
	return numgo.NewNDArray(X.Shape(), out), nil
}
func (m *mockTransformer) FitTransform(X, y *numgo.NDArray) (*numgo.NDArray, error) {
	m.fitted = true
	return m.Transform(X)
}

// mockClassifier predicts all 1s.
type mockClassifier struct {
	params map[string]any
	fitted bool
}

func (m *mockClassifier) Fit(X, y *numgo.NDArray) error    { m.fitted = true; return nil }
func (m *mockClassifier) GetParams() map[string]any        { return m.params }
func (m *mockClassifier) SetParams(p map[string]any) error { m.params = p; return nil }
func (m *mockClassifier) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !m.fitted {
		return nil, base.ErrNotFitted
	}
	n := X.Shape()[0]
	return numgo.NewNDArray([]int{n}, make([]float64, n)), nil
}
func (m *mockClassifier) Score(X, y *numgo.NDArray) (float64, error) {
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

// mockFeatureNames implements FeatureNameProvider.
type mockFeatureNames struct {
	mockTransformer
}

func (m *mockFeatureNames) FeatureNamesOut() []string { return []string{"a", "b"} }

func makeXY() (*numgo.NDArray, *numgo.NDArray) {
	X := numgo.NewNDArray([]int{10, 2}, make([]float64, 20))
	y := numgo.NewNDArray([]int{10}, make([]float64, 10))
	return X, y
}

// === Pipeline ===

func TestPipelineFitPredict(t *testing.T) {
	p, err := NewPipeline(
		Step{Name: "scaler", Estimator: &mockTransformer{params: map[string]any{"with_mean": true}}},
		Step{Name: "clf", Estimator: &mockClassifier{params: map[string]any{"C": 1.0}}},
	)
	if err != nil {
		t.Fatal(err)
	}
	X, y := makeXY()
	if err := p.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	pred, err := p.Predict(X)
	if err != nil {
		t.Fatal(err)
	}
	if pred.Shape()[0] != 10 {
		t.Errorf("expected 10 predictions, got %d", pred.Shape()[0])
	}
}

func TestPipelineAllTransforms(t *testing.T) {
	p, err := NewPipeline(
		Step{Name: "t1", Estimator: &mockTransformer{params: map[string]any{}}},
		Step{Name: "t2", Estimator: &mockTransformer{params: map[string]any{}}},
	)
	if err != nil {
		t.Fatal(err)
	}
	X, y := makeXY()
	result, err := p.FitTransform(X, y)
	if err != nil {
		t.Fatal(err)
	}
	if result == nil {
		t.Error("FitTransform should return result")
	}
}

func TestPipelineTransformOnly(t *testing.T) {
	p, _ := NewPipeline(
		Step{Name: "t1", Estimator: &mockTransformer{params: map[string]any{}}},
	)
	X, y := makeXY()
	p.Fit(X, y)
	result, err := p.Transform(X)
	if err != nil {
		t.Fatal(err)
	}
	if result == nil {
		t.Error("Transform should return result")
	}
}

func TestPipelineGetParams(t *testing.T) {
	p, _ := NewPipeline(
		Step{Name: "scaler", Estimator: &mockTransformer{params: map[string]any{"with_mean": true}}},
		Step{Name: "clf", Estimator: &mockClassifier{params: map[string]any{"C": 1.0}}},
	)
	params := p.GetParams()
	if params["scaler__with_mean"] != true {
		t.Error("GetParams should return scaler__with_mean")
	}
	if params["clf__C"] != 1.0 {
		t.Error("GetParams should return clf__C")
	}
}

func TestPipelineSetParams(t *testing.T) {
	p, _ := NewPipeline(
		Step{Name: "clf", Estimator: &mockClassifier{params: map[string]any{"C": 1.0}}},
	)
	err := p.SetParams(map[string]any{"clf__C": 0.1})
	if err != nil {
		t.Fatal(err)
	}
}

func TestPipelineSetParamsInvalidKey(t *testing.T) {
	p, _ := NewPipeline(
		Step{Name: "clf", Estimator: &mockClassifier{params: map[string]any{}}},
	)
	err := p.SetParams(map[string]any{"badkey": 1.0})
	if err == nil {
		t.Error("invalid key without __ should error")
	}
}

func TestPipelineSetParamsUnknownStep(t *testing.T) {
	p, _ := NewPipeline(
		Step{Name: "clf", Estimator: &mockClassifier{params: map[string]any{}}},
	)
	err := p.SetParams(map[string]any{"unknown__C": 1.0})
	if err == nil {
		t.Error("unknown step should error")
	}
}

func TestPipelineNotFitted(t *testing.T) {
	p, _ := NewPipeline(
		Step{Name: "clf", Estimator: &mockClassifier{params: map[string]any{}}},
	)
	_, err := p.Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("Predict before Fit should return ErrNotFitted")
	}
	_, err = p.Transform(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("Transform before Fit should return ErrNotFitted")
	}
	_, err = p.Score(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}), numgo.NewNDArray([]int{1}, []float64{0}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("Score before Fit should return ErrNotFitted")
	}
}

func TestPipelineEmpty(t *testing.T) {
	_, err := NewPipeline()
	if err == nil {
		t.Error("empty pipeline should error")
	}
}

func TestPipelineNonTransformerMiddle(t *testing.T) {
	_, err := NewPipeline(
		Step{Name: "clf1", Estimator: &mockClassifier{params: map[string]any{}}},
		Step{Name: "clf2", Estimator: &mockClassifier{params: map[string]any{}}},
	)
	if err == nil {
		t.Error("non-Transformer in middle should error")
	}
}

func TestPipelineScore(t *testing.T) {
	p, _ := NewPipeline(
		Step{Name: "t", Estimator: &mockTransformer{params: map[string]any{}}},
		Step{Name: "clf", Estimator: &mockClassifier{params: map[string]any{}}},
	)
	X, y := makeXY()
	p.Fit(X, y)
	score, err := p.Score(X, y)
	if err != nil {
		t.Fatal(err)
	}
	if score < 0 || score > 1 {
		t.Errorf("score should be in [0,1], got %f", score)
	}
}

func TestPipelineFeatureNamesOut(t *testing.T) {
	p, _ := NewPipeline(
		Step{Name: "fn", Estimator: &mockFeatureNames{mockTransformer: mockTransformer{params: map[string]any{}}}},
	)
	names := p.FeatureNamesOut()
	if len(names) != 2 || names[0] != "a" {
		t.Error("FeatureNamesOut should return last step's names")
	}
}

func TestPipelineFeatureNamesOutNone(t *testing.T) {
	p, _ := NewPipeline(
		Step{Name: "t", Estimator: &mockTransformer{params: map[string]any{}}},
	)
	names := p.FeatureNamesOut()
	if names != nil {
		t.Error("no FeatureNameProvider should return nil")
	}
}

func TestPipelineTransformNonTransformerLast(t *testing.T) {
	p, _ := NewPipeline(
		Step{Name: "clf", Estimator: &mockClassifier{params: map[string]any{}}},
	)
	X, y := makeXY()
	p.Fit(X, y)
	_, err := p.Transform(X)
	if err == nil {
		t.Error("Transform with non-Transformer last step should error")
	}
}

func TestPipelinePredictNonPredictorLast(t *testing.T) {
	p, _ := NewPipeline(
		Step{Name: "t", Estimator: &mockTransformer{params: map[string]any{}}},
	)
	X, y := makeXY()
	p.Fit(X, y)
	_, err := p.Predict(X)
	if err == nil {
		t.Error("Predict with non-Predictor last step should error")
	}
}

func TestPipelineScoreNonScorerLast(t *testing.T) {
	p, _ := NewPipeline(
		Step{Name: "t", Estimator: &mockTransformer{params: map[string]any{}}},
	)
	X, y := makeXY()
	p.Fit(X, y)
	_, err := p.Score(X, y)
	if err == nil {
		t.Error("Score with non-Scorer last step should error")
	}
}

// === FeatureUnion ===

func TestFeatureUnionBasic(t *testing.T) {
	fu, err := NewFeatureUnion(
		Step{Name: "t1", Estimator: &mockTransformer{params: map[string]any{}}},
		Step{Name: "t2", Estimator: &mockTransformer{params: map[string]any{}}},
	)
	if err != nil {
		t.Fatal(err)
	}
	X := numgo.NewNDArray([]int{5, 3}, make([]float64, 15))
	y := numgo.NewNDArray([]int{5}, make([]float64, 5))

	result, err := fu.FitTransform(X, y)
	if err != nil {
		t.Fatal(err)
	}
	// 3 cols from t1 + 3 cols from t2 = 6 cols
	if result.Shape()[1] != 6 {
		t.Errorf("FeatureUnion: expected 6 cols, got %d", result.Shape()[1])
	}
}

func TestFeatureUnionNotFitted(t *testing.T) {
	fu, _ := NewFeatureUnion(
		Step{Name: "t", Estimator: &mockTransformer{params: map[string]any{}}},
	)
	_, err := fu.Transform(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("Transform before Fit should return ErrNotFitted")
	}
}

func TestFeatureUnionEmpty(t *testing.T) {
	_, err := NewFeatureUnion()
	if err == nil {
		t.Error("empty FeatureUnion should error")
	}
}

func TestFeatureUnionNonTransformer(t *testing.T) {
	_, err := NewFeatureUnion(
		Step{Name: "clf", Estimator: &mockClassifier{params: map[string]any{}}},
	)
	if err == nil {
		t.Error("non-Transformer in FeatureUnion should error")
	}
}

// failTransformer fails Transform.
type failTransformer struct {
	params map[string]any
	fitted bool
}

func (f *failTransformer) Fit(X, y *numgo.NDArray) error    { f.fitted = true; return nil }
func (f *failTransformer) GetParams() map[string]any        { return f.params }
func (f *failTransformer) SetParams(p map[string]any) error { f.params = p; return nil }
func (f *failTransformer) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	return nil, errors.New("transform failed")
}
func (f *failTransformer) FitTransform(X, y *numgo.NDArray) (*numgo.NDArray, error) {
	f.fitted = true
	return nil, errors.New("fit_transform failed")
}

func TestPipelineFitTransformFail(t *testing.T) {
	p, _ := NewPipeline(
		Step{Name: "fail", Estimator: &failTransformer{params: map[string]any{}}},
		Step{Name: "clf", Estimator: &mockClassifier{params: map[string]any{}}},
	)
	X, y := makeXY()
	err := p.Fit(X, y)
	if err == nil {
		t.Error("FitTransform failure should propagate")
	}
}

func TestPipelinePredictTransformFail(t *testing.T) {
	ft := &failTransformer{params: map[string]any{}, fitted: true}
	p := &Pipeline{
		steps: []Step{
			{Name: "fail", Estimator: ft},
			{Name: "clf", Estimator: &mockClassifier{params: map[string]any{}, fitted: true}},
		},
		fitted: true,
	}
	_, err := p.Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if err == nil {
		t.Error("Transform failure in Predict should propagate")
	}
}

func TestPipelineScoreTransformFail(t *testing.T) {
	ft := &failTransformer{params: map[string]any{}, fitted: true}
	p := &Pipeline{
		steps: []Step{
			{Name: "fail", Estimator: ft},
			{Name: "clf", Estimator: &mockClassifier{params: map[string]any{}, fitted: true}},
		},
		fitted: true,
	}
	_, err := p.Score(
		numgo.NewNDArray([]int{1, 2}, []float64{1, 2}),
		numgo.NewNDArray([]int{1}, []float64{0}),
	)
	if err == nil {
		t.Error("Transform failure in Score should propagate")
	}
}

func TestFeatureUnionFitFail(t *testing.T) {
	fu, _ := NewFeatureUnion(
		Step{Name: "fail", Estimator: &failTransformer{params: map[string]any{}}},
	)
	X, y := makeXY()
	err := fu.Fit(X, y)
	if err == nil {
		t.Error("FitTransform failure should propagate in FeatureUnion.Fit")
	}
}

func TestFeatureUnionTransformFail(t *testing.T) {
	ft := &failTransformer{params: map[string]any{}, fitted: true}
	fu := &FeatureUnion{
		transformers: []Step{{Name: "fail", Estimator: ft}},
		fitted:       true,
	}
	_, err := fu.Transform(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if err == nil {
		t.Error("Transform failure should propagate in FeatureUnion.Transform")
	}
}

// failFitEstimator fails on Fit.
type failFitEstimator struct {
	params map[string]any
}

func (f *failFitEstimator) Fit(X, y *numgo.NDArray) error    { return errors.New("fit failed") }
func (f *failFitEstimator) GetParams() map[string]any        { return f.params }
func (f *failFitEstimator) SetParams(p map[string]any) error { f.params = p; return nil }

func TestPipelineFitLastStepFail(t *testing.T) {
	p, _ := NewPipeline(
		Step{Name: "t", Estimator: &mockTransformer{params: map[string]any{}}},
		Step{Name: "fail", Estimator: &failFitEstimator{params: map[string]any{}}},
	)
	X, y := makeXY()
	err := p.Fit(X, y)
	if err == nil {
		t.Error("last step Fit failure should propagate")
	}
}

func TestPipelineFitTransformNonTransformer(t *testing.T) {
	// FitTransform with non-Transformer step → error
	p := &Pipeline{
		steps: []Step{
			{Name: "clf", Estimator: &mockClassifier{params: map[string]any{}}},
		},
	}
	X, y := makeXY()
	_, err := p.FitTransform(X, y)
	if err == nil {
		t.Error("FitTransform with non-Transformer should error")
	}
}

func TestPipelineTransformMiddleFail(t *testing.T) {
	ft := &failTransformer{params: map[string]any{}, fitted: true}
	t2 := &mockTransformer{params: map[string]any{}, fitted: true}
	p := &Pipeline{
		steps: []Step{
			{Name: "fail", Estimator: ft},
			{Name: "t2", Estimator: t2},
		},
		fitted: true,
	}
	_, err := p.Transform(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if err == nil {
		t.Error("Transform middle failure should propagate")
	}
}

func TestFeatureUnionGetParams(t *testing.T) {
	fu, _ := NewFeatureUnion(
		Step{Name: "t1", Estimator: &mockTransformer{params: map[string]any{"scale": true}}},
	)
	params := fu.GetParams()
	if params["t1__scale"] != true {
		t.Error("GetParams should return prefixed params")
	}
}

// failSetParamsTransformer fails SetParams
type failSetParamsTransformer struct {
	mockTransformer
}

func (f *failSetParamsTransformer) SetParams(p map[string]any) error {
	return errors.New("setparams failed")
}

func TestPipelineSetParamsStepError(t *testing.T) {
	p, _ := NewPipeline(
		Step{Name: "fail", Estimator: &failSetParamsTransformer{mockTransformer: mockTransformer{params: map[string]any{}}}},
	)
	err := p.SetParams(map[string]any{"fail__x": 1.0})
	if err == nil {
		t.Error("step SetParams failure should propagate")
	}
}

func TestPipelineFitTransformError(t *testing.T) {
	ft := &failTransformer{params: map[string]any{}}
	p := &Pipeline{
		steps: []Step{{Name: "ft", Estimator: ft}},
	}
	_, err := p.FitTransform(numgo.NewNDArray([]int{3, 2}, make([]float64, 6)), nil)
	if err == nil {
		t.Error("FitTransform error should propagate")
	}
}

func TestFeatureUnionFitTransformFail(t *testing.T) {
	fu, _ := NewFeatureUnion(
		Step{Name: "fail", Estimator: &failTransformer{params: map[string]any{}}},
	)
	_, err := fu.FitTransform(numgo.NewNDArray([]int{3, 2}, make([]float64, 6)), nil)
	if err == nil {
		t.Error("FitTransform failure should propagate from Fit")
	}
}

func TestFeatureUnionSetParams(t *testing.T) {
	fu, _ := NewFeatureUnion(
		Step{Name: "t", Estimator: &mockTransformer{params: map[string]any{}}},
	)
	err := fu.SetParams(map[string]any{"t__x": 1.0})
	if err != nil {
		t.Error("SetParams should not error")
	}
}

func TestFeatureUnion1DArrays(t *testing.T) {
	// Transform produces 1D arrays → hconcat treats as 1 column each
	t1 := &mock1DTransformer{fitted: true}
	fu := &FeatureUnion{
		transformers: []Step{{Name: "t1", Estimator: t1}},
		fitted:       true,
	}
	result, err := fu.Transform(numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3}))
	if err != nil {
		t.Fatal(err)
	}
	if result.Shape()[1] != 1 {
		t.Errorf("1D array should produce 1 column, got %d", result.Shape()[1])
	}
}

// mock1DTransformer returns a 1D array from Transform
type mock1DTransformer struct {
	fitted bool
	params map[string]any
}

func (m *mock1DTransformer) Fit(X, y *numgo.NDArray) error    { m.fitted = true; return nil }
func (m *mock1DTransformer) GetParams() map[string]any        { return m.params }
func (m *mock1DTransformer) SetParams(p map[string]any) error { m.params = p; return nil }
func (m *mock1DTransformer) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	n := X.Shape()[0]
	return numgo.NewNDArray([]int{n}, make([]float64, n)), nil
}
func (m *mock1DTransformer) FitTransform(X, y *numgo.NDArray) (*numgo.NDArray, error) {
	m.fitted = true
	return m.Transform(X)
}
