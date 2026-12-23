// Package ensemble provides ensemble learning methods including AdaBoost and
// gradient boosting classifiers.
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

// stump wraps a fitted DecisionTreeClassifier (depth-1) together with its
// SAMME classifier weight (alpha) and the class set it was trained on.
type stump struct {
	Tree    *tree.DecisionTreeClassifier `json:"tree"`
	Alpha   float64                      `json:"alpha"`
	Classes []float64                    `json:"classes"`
}

// AdaBoostClassifier implements the SAMME (multi-class AdaBoost) algorithm.
// It trains a sequence of decision stumps (depth-1 trees) where each stump is
// fitted to a re-weighted version of the training set.  Final predictions are
// produced by a weighted majority vote across all stumps.
type AdaBoostClassifier struct {
	// Hyperparameters
	NEstimators  int     // number of weak learners (default 50)
	LearningRate float64 // shrinks each stump's contribution (default 1.0)
	RandomState  int64   // unused; reserved for future reproducibility

	// Fitted state
	stumps  []stump
	classes []float64
	nFeats  int
	fitted  bool
	mixin   base.ClassifierMixin
}

// NewAdaBoostClassifier returns an AdaBoostClassifier with default hyperparameters.
func NewAdaBoostClassifier() *AdaBoostClassifier {
	return &AdaBoostClassifier{NEstimators: 50, LearningRate: 1.0}
}

// --- Chainable setters -------------------------------------------------------

func (a *AdaBoostClassifier) WithNEstimators(n int) *AdaBoostClassifier {
	a.NEstimators = n
	return a
}
func (a *AdaBoostClassifier) WithLearningRate(lr float64) *AdaBoostClassifier {
	a.LearningRate = lr
	return a
}
func (a *AdaBoostClassifier) WithRandomState(rs int64) *AdaBoostClassifier {
	a.RandomState = rs
	return a
}

// --- Fit ---------------------------------------------------------------------

// Fit trains the AdaBoost ensemble on X (n×p) with class labels y (n,).
// SAMME algorithm:
//
//  1. Initialise uniform sample weights w_i = 1/n.
//  2. For each round t:
//     a. Fit a depth-1 tree to (X, y) with sample weights w.
//     b. Compute weighted error e_t = sum_{mis} w_i / sum w_i.
//     c. If e_t >= (1 - 1/K) skip (stump no better than chance).
//     d. alpha_t = LR * [log((1-e_t)/e_t) + log(K-1)]  (SAMME correction).
//     e. Update w_i *= exp(alpha_t) for misclassified samples; renormalise.
func (a *AdaBoostClassifier) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, y); err != nil {
		return err
	}
	shape := X.Shape()
	nSamples, nFeats := shape[0], shape[1]
	a.nFeats = nFeats
	yData := y.Data()

	// collect sorted unique classes
	classSet := make(map[float64]struct{})
	for _, v := range yData {
		classSet[v] = struct{}{}
	}
	a.classes = make([]float64, 0, len(classSet))
	for c := range classSet {
		a.classes = append(a.classes, c)
	}
	sortFloat64s(a.classes)
	nClasses := len(a.classes)
	if nClasses < 2 {
		return fmt.Errorf("adaboost: need at least 2 classes, got %d", nClasses)
	}

	// initialise uniform sample weights
	weights := make([]float64, nSamples)
	for i := range weights {
		weights[i] = 1.0 / float64(nSamples)
	}

	a.stumps = a.stumps[:0]
	upperBound := 1.0 - 1.0/float64(nClasses)      // random-chance threshold
	rng := rand.New(rand.NewSource(a.RandomState)) //nolint:gosec

	xData := X.Data()

	for t := 0; t < a.NEstimators; t++ {
		// Simulate sample weighting via weighted bootstrap: draw nSamples
		// indices with replacement proportional to current weights.  The
		// resulting bootstrap dataset naturally over-represents misclassified
		// samples from the previous round.
		cumW := make([]float64, nSamples)
		cumW[0] = weights[0]
		for i := 1; i < nSamples; i++ {
			cumW[i] = cumW[i-1] + weights[i]
		}
		total := cumW[nSamples-1]

		bootX := make([]float64, nSamples*nFeats)
		bootY := make([]float64, nSamples)
		for i := 0; i < nSamples; i++ {
			r := rng.Float64() * total
			// binary search for drawn index
			lo, hi := 0, nSamples-1
			for lo < hi {
				mid := (lo + hi) / 2
				if cumW[mid] < r {
					lo = mid + 1
				} else {
					hi = mid
				}
			}
			src := lo
			copy(bootX[i*nFeats:(i+1)*nFeats], xData[src*nFeats:(src+1)*nFeats])
			bootY[i] = yData[src]
		}
		Xboot := numgo.NewNDArray([]int{nSamples, nFeats}, bootX)
		yBoot := numgo.NewNDArray([]int{nSamples}, bootY)

		stumpClf := tree.NewDecisionTreeClassifier().WithMaxDepth(1)
		if err := stumpClf.Fit(Xboot, yBoot); err != nil {
			return fmt.Errorf("adaboost: stump %d fit failed: %w", t, err)
		}

		yPred, err := stumpClf.Predict(X)
		if err != nil {
			return fmt.Errorf("adaboost: stump %d predict failed: %w", t, err)
		}
		predData := yPred.Data()

		// weighted error
		var errSum, wSum float64
		for i, w := range weights {
			wSum += w
			if predData[i] != yData[i] {
				errSum += w
			}
		}
		e := errSum / wSum
		if e >= upperBound {
			// no better than chance; skip this stump
			continue
		}
		if e <= 0 {
			e = 1e-15 // avoid log(inf)
		}

		// SAMME alpha
		alpha := a.LearningRate * (math.Log((1.0-e)/e) + math.Log(float64(nClasses-1)))

		a.stumps = append(a.stumps, stump{
			Tree:    stumpClf,
			Alpha:   alpha,
			Classes: a.classes,
		})

		// update weights
		newSum := 0.0
		for i := range weights {
			if predData[i] != yData[i] {
				weights[i] *= math.Exp(alpha)
			}
			newSum += weights[i]
		}
		// renormalise
		for i := range weights {
			weights[i] /= newSum
		}
	}

	if len(a.stumps) == 0 {
		return fmt.Errorf("adaboost: all stumps were no better than chance; check data")
	}
	a.fitted = true
	return nil
}

// --- Predict -----------------------------------------------------------------

// Predict returns the winning class label for each sample using a weighted
// majority vote (SAMME: sum alpha * indicator(pred==k) per class k).
func (a *AdaBoostClassifier) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !a.fitted {
		return nil, &base.NotFittedError{Name: "AdaBoostClassifier"}
	}
	nSamples := X.Shape()[0]
	nClasses := len(a.classes)
	// classIdx maps class value -> column index
	classIdx := make(map[float64]int, nClasses)
	for i, c := range a.classes {
		classIdx[c] = i
	}

	// score[i * nClasses + k] accumulates weighted votes for sample i, class k
	scores := make([]float64, nSamples*nClasses)

	for _, s := range a.stumps {
		preds, err := s.Tree.Predict(X)
		if err != nil {
			return nil, err
		}
		predData := preds.Data()
		for i := 0; i < nSamples; i++ {
			if k, ok := classIdx[predData[i]]; ok {
				scores[i*nClasses+k] += s.Alpha
			}
		}
	}

	out := make([]float64, nSamples)
	for i := 0; i < nSamples; i++ {
		best, bestScore := 0, scores[i*nClasses]
		for k := 1; k < nClasses; k++ {
			if scores[i*nClasses+k] > bestScore {
				bestScore = scores[i*nClasses+k]
				best = k
			}
		}
		out[i] = a.classes[best]
	}
	return numgo.NewNDArray([]int{nSamples}, out), nil
}

// --- Score -------------------------------------------------------------------

// Score returns accuracy on (X, y).
func (a *AdaBoostClassifier) Score(X, y *numgo.NDArray) (float64, error) {
	return a.mixin.Score(a, X, y)
}

// --- FeatureImportances ------------------------------------------------------

// FeatureImportances returns the mean normalised feature importance across all
// fitted stumps.
func (a *AdaBoostClassifier) FeatureImportances() []float64 {
	if !a.fitted || len(a.stumps) == 0 || a.nFeats == 0 {
		return nil
	}
	imp := make([]float64, a.nFeats)
	for _, s := range a.stumps {
		fi := s.Tree.FeatureImportances()
		for f, v := range fi {
			if f < a.nFeats {
				imp[f] += v
			}
		}
	}
	n := float64(len(a.stumps))
	for f := range imp {
		imp[f] /= n
	}
	return imp
}

// --- GetParams / SetParams ---------------------------------------------------

// GetParams returns a map of hyperparameters.
func (a *AdaBoostClassifier) GetParams() map[string]any {
	return map[string]any{
		"n_estimators":  a.NEstimators,
		"learning_rate": a.LearningRate,
		"random_state":  a.RandomState,
	}
}

// SetParams updates hyperparameters from the supplied map.
func (a *AdaBoostClassifier) SetParams(params map[string]any) error {
	if v, ok := params["n_estimators"]; ok {
		switch n := v.(type) {
		case int:
			a.NEstimators = n
		case float64:
			a.NEstimators = int(n)
		default:
			return fmt.Errorf("adaboost: n_estimators must be int, got %T", v)
		}
	}
	if v, ok := params["learning_rate"]; ok {
		switch lr := v.(type) {
		case float64:
			a.LearningRate = lr
		case int:
			a.LearningRate = float64(lr)
		default:
			return fmt.Errorf("adaboost: learning_rate must be float64, got %T", v)
		}
	}
	if v, ok := params["random_state"]; ok {
		switch rs := v.(type) {
		case int64:
			a.RandomState = rs
		case int:
			a.RandomState = int64(rs)
		case float64:
			a.RandomState = int64(rs)
		default:
			return fmt.Errorf("adaboost: random_state must be int64, got %T", v)
		}
	}
	return nil
}

// --- JSON serialisation ------------------------------------------------------

type adaboostState struct {
	NEstimators  int       `json:"n_estimators"`
	LearningRate float64   `json:"learning_rate"`
	RandomState  int64     `json:"random_state"`
	Stumps       []stump   `json:"stumps"`
	Classes      []float64 `json:"classes"`
	NFeats       int       `json:"n_feats"`
	Fitted       bool      `json:"fitted"`
}

// MarshalJSON serialises the fitted classifier.
func (a *AdaBoostClassifier) MarshalJSON() ([]byte, error) {
	return json.Marshal(adaboostState{
		NEstimators:  a.NEstimators,
		LearningRate: a.LearningRate,
		RandomState:  a.RandomState,
		Stumps:       a.stumps,
		Classes:      a.classes,
		NFeats:       a.nFeats,
		Fitted:       a.fitted,
	})
}

// UnmarshalJSON deserialises the classifier.
func (a *AdaBoostClassifier) UnmarshalJSON(data []byte) error {
	var s adaboostState
	if err := json.Unmarshal(data, &s); err != nil {
		return err
	}
	a.NEstimators = s.NEstimators
	a.LearningRate = s.LearningRate
	a.RandomState = s.RandomState
	a.stumps = s.Stumps
	a.classes = s.Classes
	a.nFeats = s.NFeats
	a.fitted = s.Fitted
	return nil
}

// --- Interface assertions ----------------------------------------------------

var _ base.Estimator = (*AdaBoostClassifier)(nil)
var _ base.Predictor = (*AdaBoostClassifier)(nil)
var _ base.Scorer = (*AdaBoostClassifier)(nil)

// --- Helpers -----------------------------------------------------------------

// sortFloat64s sorts a []float64 in place (insertion sort; slices are small).
func sortFloat64s(s []float64) {
	for i := 1; i < len(s); i++ {
		key := s[i]
		j := i - 1
		for j >= 0 && s[j] > key {
			s[j+1] = s[j]
			j--
		}
		s[j+1] = key
	}
}
