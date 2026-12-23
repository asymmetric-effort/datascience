// Package ensemble provides ensemble learning methods including BaggingClassifier.
package ensemble

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// estimatorFactory is a function that creates a new base estimator instance.
type estimatorFactory func() base.Estimator

// BaggingClassifier implements bootstrap aggregation over any base classifier.
// Each estimator is trained on a bootstrap sample with a random feature subset.
type BaggingClassifier struct {
	NEstimators int
	MaxSamples  float64 // fraction of training samples per estimator (0 < v ≤ 1.0)
	MaxFeatures float64 // fraction of features per estimator (0 < v ≤ 1.0)
	RandomState int64
	factory     estimatorFactory
	estimators  []base.Estimator
	featureIdxs [][]int // feature subset for each estimator
	nFeatures   int
	fitted      bool
	mixin       base.ClassifierMixin
}

// NewBaggingClassifier creates a BaggingClassifier using factory to produce base estimators.
// factory is called NEstimators times to create independent base models.
func NewBaggingClassifier(factory estimatorFactory) *BaggingClassifier {
	return &BaggingClassifier{
		NEstimators: 10,
		MaxSamples:  1.0,
		MaxFeatures: 1.0,
		RandomState: 42,
		factory:     factory,
	}
}

// WithNEstimators sets the number of base estimators.
func (b *BaggingClassifier) WithNEstimators(n int) *BaggingClassifier {
	b.NEstimators = n
	return b
}

// WithMaxSamples sets the fraction of samples for each bootstrap (0 < v ≤ 1.0).
func (b *BaggingClassifier) WithMaxSamples(f float64) *BaggingClassifier {
	b.MaxSamples = f
	return b
}

// WithMaxFeatures sets the fraction of features for each estimator (0 < v ≤ 1.0).
func (b *BaggingClassifier) WithMaxFeatures(f float64) *BaggingClassifier {
	b.MaxFeatures = f
	return b
}

// WithRandomState sets the random seed.
func (b *BaggingClassifier) WithRandomState(s int64) *BaggingClassifier {
	b.RandomState = s
	return b
}

// Fit trains NEstimators base classifiers on bootstrap samples.
func (b *BaggingClassifier) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, y); err != nil {
		return err
	}
	shape := X.Shape()
	nSamples, nFeats := shape[0], shape[1]
	b.nFeatures = nFeats

	nBootstrap := int(math.Ceil(b.MaxSamples * float64(nSamples)))
	if nBootstrap < 1 {
		nBootstrap = 1
	}
	nFeatSel := int(math.Ceil(b.MaxFeatures * float64(nFeats)))
	if nFeatSel < 1 {
		nFeatSel = 1
	}
	if nFeatSel > nFeats {
		nFeatSel = nFeats
	}

	rng := rand.New(rand.NewSource(b.RandomState))
	xData := X.Data()
	yData := y.Data()

	b.estimators = make([]base.Estimator, b.NEstimators)
	b.featureIdxs = make([][]int, b.NEstimators)

	for i := 0; i < b.NEstimators; i++ {
		// Bootstrap sample rows (with replacement).
		rowIdx := make([]int, nBootstrap)
		for j := range rowIdx {
			rowIdx[j] = rng.Intn(nSamples)
		}

		// Random feature subset (without replacement).
		featPerm := rng.Perm(nFeats)
		featIdx := make([]int, nFeatSel)
		copy(featIdx, featPerm[:nFeatSel])
		sort.Ints(featIdx)
		b.featureIdxs[i] = featIdx

		// Build sub-arrays.
		subX := make([]float64, nBootstrap*nFeatSel)
		subY := make([]float64, nBootstrap)
		for r, si := range rowIdx {
			for j, fi := range featIdx {
				subX[r*nFeatSel+j] = xData[si*nFeats+fi]
			}
			subY[r] = yData[si]
		}
		Xb := numgo.NewNDArray([]int{nBootstrap, nFeatSel}, subX)
		yb := numgo.NewNDArray([]int{nBootstrap}, subY)

		est := b.factory()
		if err := est.Fit(Xb, yb); err != nil {
			return fmt.Errorf("bagging: estimator %d Fit failed: %w", i, err)
		}
		b.estimators[i] = est
	}
	b.fitted = true
	return nil
}

// Predict returns the majority-vote label for each sample.
func (b *BaggingClassifier) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !b.fitted {
		return nil, &base.NotFittedError{Name: "BaggingClassifier"}
	}
	nSamples := X.Shape()[0]
	nFeats := X.Shape()[1]
	xData := X.Data()

	// Collect votes: map[sample] -> map[label] -> count.
	votes := make([]map[float64]int, nSamples)
	for i := range votes {
		votes[i] = make(map[float64]int)
	}

	for i, est := range b.estimators {
		featIdx := b.featureIdxs[i]
		nFeatSel := len(featIdx)
		subData := make([]float64, nSamples*nFeatSel)
		for r := 0; r < nSamples; r++ {
			for j, fi := range featIdx {
				if fi < nFeats {
					subData[r*nFeatSel+j] = xData[r*nFeats+fi]
				}
			}
		}
		Xs := numgo.NewNDArray([]int{nSamples, nFeatSel}, subData)
		pred, ok := est.(base.Predictor)
		if !ok {
			return nil, fmt.Errorf("bagging: estimator %d does not implement Predictor", i)
		}
		preds, err := pred.Predict(Xs)
		if err != nil {
			return nil, fmt.Errorf("bagging: estimator %d Predict failed: %w", i, err)
		}
		pData := preds.Data()
		for r := 0; r < nSamples; r++ {
			votes[r][pData[r]]++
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
func (b *BaggingClassifier) Score(X, y *numgo.NDArray) (float64, error) {
	return b.mixin.Score(b, X, y)
}

// GetParams returns hyperparameters.
func (b *BaggingClassifier) GetParams() map[string]any {
	return map[string]any{
		"n_estimators": b.NEstimators,
		"max_samples":  b.MaxSamples,
		"max_features": b.MaxFeatures,
		"random_state": b.RandomState,
	}
}

// SetParams sets hyperparameters from a map.
func (b *BaggingClassifier) SetParams(params map[string]any) error {
	if v, ok := params["n_estimators"]; ok {
		if n, ok := v.(int); ok {
			b.NEstimators = n
		}
	}
	if v, ok := params["max_samples"]; ok {
		if f, ok := v.(float64); ok {
			b.MaxSamples = f
		}
	}
	if v, ok := params["max_features"]; ok {
		if f, ok := v.(float64); ok {
			b.MaxFeatures = f
		}
	}
	if v, ok := params["random_state"]; ok {
		switch n := v.(type) {
		case int64:
			b.RandomState = n
		case int:
			b.RandomState = int64(n)
		}
	}
	return nil
}

// --- JSON serialization ---

type baggingState struct {
	NEstimators int     `json:"n_estimators"`
	MaxSamples  float64 `json:"max_samples"`
	MaxFeatures float64 `json:"max_features"`
	RandomState int64   `json:"random_state"`
	FeatureIdxs [][]int `json:"feature_idxs"`
	NFeatures   int     `json:"n_features"`
	Fitted      bool    `json:"fitted"`
}

// MarshalJSON serializes the BaggingClassifier (params + feature index; not estimators).
func (b *BaggingClassifier) MarshalJSON() ([]byte, error) {
	return json.Marshal(baggingState{
		NEstimators: b.NEstimators,
		MaxSamples:  b.MaxSamples,
		MaxFeatures: b.MaxFeatures,
		RandomState: b.RandomState,
		FeatureIdxs: b.featureIdxs,
		NFeatures:   b.nFeatures,
		Fitted:      b.fitted,
	})
}

// UnmarshalJSON deserializes the BaggingClassifier state.
func (b *BaggingClassifier) UnmarshalJSON(data []byte) error {
	var s baggingState
	if err := json.Unmarshal(data, &s); err != nil {
		return err
	}
	b.NEstimators = s.NEstimators
	b.MaxSamples = s.MaxSamples
	b.MaxFeatures = s.MaxFeatures
	b.RandomState = s.RandomState
	b.featureIdxs = s.FeatureIdxs
	b.nFeatures = s.NFeatures
	b.fitted = s.Fitted
	return nil
}

// --- Interface assertions ---

var _ base.Estimator = (*BaggingClassifier)(nil)
var _ base.Predictor = (*BaggingClassifier)(nil)
var _ base.Scorer = (*BaggingClassifier)(nil)
