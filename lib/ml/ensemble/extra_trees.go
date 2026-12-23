// Package ensemble provides ensemble learning methods.
package ensemble

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/ml/tree"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// ExtraTreesClassifier implements Extremely Randomized Trees for classification.
// Unlike RandomForest it uses all training data (no bootstrap) and random feature
// subsets of size sqrt(n_features) per tree.
type ExtraTreesClassifier struct {
	NEstimators int
	MaxDepth    int
	MaxFeatures int // 0 = auto (sqrt(n_features))
	RandomState int64

	estimators []*tree.DecisionTreeClassifier
	featIdxs   [][]int
	nFeatures  int
	fitted     bool
	mixin      base.ClassifierMixin
}

// NewExtraTreesClassifier returns an ExtraTreesClassifier with sensible defaults.
func NewExtraTreesClassifier() *ExtraTreesClassifier {
	return &ExtraTreesClassifier{
		NEstimators: 100,
		RandomState: 42,
	}
}

// WithNEstimators sets the number of trees.
func (e *ExtraTreesClassifier) WithNEstimators(n int) *ExtraTreesClassifier {
	e.NEstimators = n
	return e
}

// WithMaxDepth sets the maximum depth per tree (0 = unlimited).
func (e *ExtraTreesClassifier) WithMaxDepth(d int) *ExtraTreesClassifier {
	e.MaxDepth = d
	return e
}

// WithMaxFeatures sets the maximum number of features per tree (0 = sqrt).
func (e *ExtraTreesClassifier) WithMaxFeatures(n int) *ExtraTreesClassifier {
	e.MaxFeatures = n
	return e
}

// WithRandomState sets the random seed.
func (e *ExtraTreesClassifier) WithRandomState(s int64) *ExtraTreesClassifier {
	e.RandomState = s
	return e
}

// clfMaxFeatures returns the effective max_features count for classifiers.
func (e *ExtraTreesClassifier) clfMaxFeatures(nFeats int) int {
	if e.MaxFeatures > 0 && e.MaxFeatures <= nFeats {
		return e.MaxFeatures
	}
	mf := int(math.Round(math.Sqrt(float64(nFeats))))
	if mf < 1 {
		mf = 1
	}
	if mf > nFeats {
		mf = nFeats
	}
	return mf
}

// Fit trains NEstimators decision trees, each on the full dataset with a random
// feature subset of size sqrt(n_features).
func (e *ExtraTreesClassifier) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, y); err != nil {
		return err
	}
	shape := X.Shape()
	nSamples, nFeats := shape[0], shape[1]
	e.nFeatures = nFeats

	maxFeats := e.clfMaxFeatures(nFeats)

	rng := rand.New(rand.NewSource(e.RandomState))
	xData := X.Data()
	yData := y.Data()

	e.estimators = make([]*tree.DecisionTreeClassifier, e.NEstimators)
	e.featIdxs = make([][]int, e.NEstimators)

	for i := 0; i < e.NEstimators; i++ {
		featPerm := rng.Perm(nFeats)
		featIdx := make([]int, maxFeats)
		copy(featIdx, featPerm[:maxFeats])
		e.featIdxs[i] = featIdx

		subX := make([]float64, nSamples*maxFeats)
		for r := 0; r < nSamples; r++ {
			for j, fi := range featIdx {
				subX[r*maxFeats+j] = xData[r*nFeats+fi]
			}
		}
		Xsub := numgo.NewNDArray([]int{nSamples, maxFeats}, subX)
		ysub := numgo.NewNDArray([]int{nSamples}, yData)

		dt := tree.NewDecisionTreeClassifier().
			WithMaxDepth(e.MaxDepth).
			WithMaxFeatures(maxFeats)
		if err := dt.Fit(Xsub, ysub); err != nil {
			return fmt.Errorf("extra_trees: estimator %d Fit failed: %w", i, err)
		}
		e.estimators[i] = dt
	}

	e.fitted = true
	return nil
}

// Predict returns majority-vote labels.
func (e *ExtraTreesClassifier) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !e.fitted {
		return nil, &base.NotFittedError{Name: "ExtraTreesClassifier"}
	}
	nSamples := X.Shape()[0]
	nFeats := X.Shape()[1]
	xData := X.Data()

	votes := make([]map[float64]int, nSamples)
	for i := range votes {
		votes[i] = make(map[float64]int)
	}

	for i, dt := range e.estimators {
		featIdx := e.featIdxs[i]
		mf := len(featIdx)
		subX := make([]float64, nSamples*mf)
		for r := 0; r < nSamples; r++ {
			for j, fi := range featIdx {
				if fi < nFeats {
					subX[r*mf+j] = xData[r*nFeats+fi]
				}
			}
		}
		Xsub := numgo.NewNDArray([]int{nSamples, mf}, subX)
		preds, err := dt.Predict(Xsub)
		if err != nil {
			return nil, fmt.Errorf("extra_trees: estimator %d Predict failed: %w", i, err)
		}
		pd := preds.Data()
		for r := 0; r < nSamples; r++ {
			votes[r][pd[r]]++
		}
	}

	result := make([]float64, nSamples)
	for r := 0; r < nSamples; r++ {
		bestLabel, bestCount := 0.0, -1
		for label, cnt := range votes[r] {
			if cnt > bestCount || (cnt == bestCount && label < bestLabel) {
				bestLabel, bestCount = label, cnt
			}
		}
		result[r] = bestLabel
	}
	return numgo.NewNDArray([]int{nSamples}, result), nil
}

// Score returns accuracy.
func (e *ExtraTreesClassifier) Score(X, y *numgo.NDArray) (float64, error) {
	return e.mixin.Score(e, X, y)
}

// GetParams returns hyperparameters.
func (e *ExtraTreesClassifier) GetParams() map[string]any {
	return map[string]any{
		"n_estimators": e.NEstimators,
		"max_depth":    e.MaxDepth,
		"max_features": e.MaxFeatures,
		"random_state": e.RandomState,
	}
}

// SetParams sets hyperparameters from a map.
func (e *ExtraTreesClassifier) SetParams(params map[string]any) error {
	if v, ok := params["n_estimators"]; ok {
		if n, ok := v.(int); ok {
			e.NEstimators = n
		}
	}
	if v, ok := params["max_depth"]; ok {
		if n, ok := v.(int); ok {
			e.MaxDepth = n
		}
	}
	if v, ok := params["max_features"]; ok {
		if n, ok := v.(int); ok {
			e.MaxFeatures = n
		}
	}
	if v, ok := params["random_state"]; ok {
		switch n := v.(type) {
		case int64:
			e.RandomState = n
		case int:
			e.RandomState = int64(n)
		}
	}
	return nil
}

// --- JSON serialization for ExtraTreesClassifier ---

type extraTreesClfState struct {
	NEstimators int     `json:"n_estimators"`
	MaxDepth    int     `json:"max_depth"`
	MaxFeatures int     `json:"max_features"`
	RandomState int64   `json:"random_state"`
	NFeatures   int     `json:"n_features"`
	FeatIdxs    [][]int `json:"feat_idxs"`
	Fitted      bool    `json:"fitted"`
}

// MarshalJSON serializes hyperparameters and feature indices (not tree weights).
func (e *ExtraTreesClassifier) MarshalJSON() ([]byte, error) {
	return json.Marshal(extraTreesClfState{
		NEstimators: e.NEstimators,
		MaxDepth:    e.MaxDepth,
		MaxFeatures: e.MaxFeatures,
		RandomState: e.RandomState,
		NFeatures:   e.nFeatures,
		FeatIdxs:    e.featIdxs,
		Fitted:      e.fitted,
	})
}

// UnmarshalJSON deserializes the state.
func (e *ExtraTreesClassifier) UnmarshalJSON(data []byte) error {
	var s extraTreesClfState
	if err := json.Unmarshal(data, &s); err != nil {
		return err
	}
	e.NEstimators = s.NEstimators
	e.MaxDepth = s.MaxDepth
	e.MaxFeatures = s.MaxFeatures
	e.RandomState = s.RandomState
	e.nFeatures = s.NFeatures
	e.featIdxs = s.FeatIdxs
	e.fitted = s.Fitted
	return nil
}

// --- ExtraTreesRegressor ---

// ExtraTreesRegressor implements Extremely Randomized Trees for regression.
type ExtraTreesRegressor struct {
	NEstimators int
	MaxDepth    int
	MaxFeatures int // 0 = auto (sqrt(n_features))
	RandomState int64

	estimators []*tree.DecisionTreeRegressor
	featIdxs   [][]int
	nFeatures  int
	fitted     bool
	mixin      base.RegressorMixin
}

// NewExtraTreesRegressor returns an ExtraTreesRegressor with sensible defaults.
func NewExtraTreesRegressor() *ExtraTreesRegressor {
	return &ExtraTreesRegressor{
		NEstimators: 100,
		RandomState: 42,
	}
}

// WithNEstimators sets the number of trees.
func (e *ExtraTreesRegressor) WithNEstimators(n int) *ExtraTreesRegressor {
	e.NEstimators = n
	return e
}

// WithMaxDepth sets the maximum depth per tree (0 = unlimited).
func (e *ExtraTreesRegressor) WithMaxDepth(d int) *ExtraTreesRegressor {
	e.MaxDepth = d
	return e
}

// WithMaxFeatures sets the maximum number of features per tree (0 = sqrt).
func (e *ExtraTreesRegressor) WithMaxFeatures(n int) *ExtraTreesRegressor {
	e.MaxFeatures = n
	return e
}

// WithRandomState sets the random seed.
func (e *ExtraTreesRegressor) WithRandomState(s int64) *ExtraTreesRegressor {
	e.RandomState = s
	return e
}

// regMaxFeatures returns the effective max_features count for regressors.
func (e *ExtraTreesRegressor) regMaxFeatures(nFeats int) int {
	if e.MaxFeatures > 0 && e.MaxFeatures <= nFeats {
		return e.MaxFeatures
	}
	mf := int(math.Round(math.Sqrt(float64(nFeats))))
	if mf < 1 {
		mf = 1
	}
	if mf > nFeats {
		mf = nFeats
	}
	return mf
}

// Fit trains NEstimators regression trees, each on the full dataset with a random
// feature subset of size sqrt(n_features).
func (e *ExtraTreesRegressor) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, y); err != nil {
		return err
	}
	shape := X.Shape()
	nSamples, nFeats := shape[0], shape[1]
	e.nFeatures = nFeats

	maxFeats := e.regMaxFeatures(nFeats)

	rng := rand.New(rand.NewSource(e.RandomState))
	xData := X.Data()
	yData := y.Data()

	e.estimators = make([]*tree.DecisionTreeRegressor, e.NEstimators)
	e.featIdxs = make([][]int, e.NEstimators)

	for i := 0; i < e.NEstimators; i++ {
		featPerm := rng.Perm(nFeats)
		featIdx := make([]int, maxFeats)
		copy(featIdx, featPerm[:maxFeats])
		e.featIdxs[i] = featIdx

		subX := make([]float64, nSamples*maxFeats)
		for r := 0; r < nSamples; r++ {
			for j, fi := range featIdx {
				subX[r*maxFeats+j] = xData[r*nFeats+fi]
			}
		}
		Xsub := numgo.NewNDArray([]int{nSamples, maxFeats}, subX)
		ysub := numgo.NewNDArray([]int{nSamples}, yData)

		dt := tree.NewDecisionTreeRegressor().
			WithMaxDepth(e.MaxDepth).
			WithMaxFeatures(maxFeats)
		if err := dt.Fit(Xsub, ysub); err != nil {
			return fmt.Errorf("extra_trees: estimator %d Fit failed: %w", i, err)
		}
		e.estimators[i] = dt
	}

	e.fitted = true
	return nil
}

// Predict returns the mean prediction across all trees.
func (e *ExtraTreesRegressor) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !e.fitted {
		return nil, &base.NotFittedError{Name: "ExtraTreesRegressor"}
	}
	nSamples := X.Shape()[0]
	nFeats := X.Shape()[1]
	xData := X.Data()

	sums := make([]float64, nSamples)
	for i, dt := range e.estimators {
		featIdx := e.featIdxs[i]
		mf := len(featIdx)
		subX := make([]float64, nSamples*mf)
		for r := 0; r < nSamples; r++ {
			for j, fi := range featIdx {
				if fi < nFeats {
					subX[r*mf+j] = xData[r*nFeats+fi]
				}
			}
		}
		Xsub := numgo.NewNDArray([]int{nSamples, mf}, subX)
		preds, err := dt.Predict(Xsub)
		if err != nil {
			return nil, fmt.Errorf("extra_trees: estimator %d Predict failed: %w", i, err)
		}
		pd := preds.Data()
		for r := 0; r < nSamples; r++ {
			sums[r] += pd[r]
		}
	}
	nEst := float64(e.NEstimators)
	for r := range sums {
		sums[r] /= nEst
	}
	return numgo.NewNDArray([]int{nSamples}, sums), nil
}

// Score returns R².
func (e *ExtraTreesRegressor) Score(X, y *numgo.NDArray) (float64, error) {
	return e.mixin.Score(e, X, y)
}

// GetParams returns hyperparameters.
func (e *ExtraTreesRegressor) GetParams() map[string]any {
	return map[string]any{
		"n_estimators": e.NEstimators,
		"max_depth":    e.MaxDepth,
		"max_features": e.MaxFeatures,
		"random_state": e.RandomState,
	}
}

// SetParams sets hyperparameters from a map.
func (e *ExtraTreesRegressor) SetParams(params map[string]any) error {
	if v, ok := params["n_estimators"]; ok {
		if n, ok := v.(int); ok {
			e.NEstimators = n
		}
	}
	if v, ok := params["max_depth"]; ok {
		if n, ok := v.(int); ok {
			e.MaxDepth = n
		}
	}
	if v, ok := params["max_features"]; ok {
		if n, ok := v.(int); ok {
			e.MaxFeatures = n
		}
	}
	if v, ok := params["random_state"]; ok {
		switch n := v.(type) {
		case int64:
			e.RandomState = n
		case int:
			e.RandomState = int64(n)
		}
	}
	return nil
}

// --- JSON serialization for ExtraTreesRegressor ---

type extraTreesRegState struct {
	NEstimators int     `json:"n_estimators"`
	MaxDepth    int     `json:"max_depth"`
	MaxFeatures int     `json:"max_features"`
	RandomState int64   `json:"random_state"`
	NFeatures   int     `json:"n_features"`
	FeatIdxs    [][]int `json:"feat_idxs"`
	Fitted      bool    `json:"fitted"`
}

// MarshalJSON serializes the regressor.
func (e *ExtraTreesRegressor) MarshalJSON() ([]byte, error) {
	return json.Marshal(extraTreesRegState{
		NEstimators: e.NEstimators,
		MaxDepth:    e.MaxDepth,
		MaxFeatures: e.MaxFeatures,
		RandomState: e.RandomState,
		NFeatures:   e.nFeatures,
		FeatIdxs:    e.featIdxs,
		Fitted:      e.fitted,
	})
}

// UnmarshalJSON deserializes the regressor.
func (e *ExtraTreesRegressor) UnmarshalJSON(data []byte) error {
	var s extraTreesRegState
	if err := json.Unmarshal(data, &s); err != nil {
		return err
	}
	e.NEstimators = s.NEstimators
	e.MaxDepth = s.MaxDepth
	e.MaxFeatures = s.MaxFeatures
	e.RandomState = s.RandomState
	e.nFeatures = s.NFeatures
	e.featIdxs = s.FeatIdxs
	e.fitted = s.Fitted
	return nil
}

// --- Interface assertions ---

var _ base.Estimator = (*ExtraTreesClassifier)(nil)
var _ base.Predictor = (*ExtraTreesClassifier)(nil)
var _ base.Scorer = (*ExtraTreesClassifier)(nil)

var _ base.Estimator = (*ExtraTreesRegressor)(nil)
var _ base.Predictor = (*ExtraTreesRegressor)(nil)
var _ base.Scorer = (*ExtraTreesRegressor)(nil)
