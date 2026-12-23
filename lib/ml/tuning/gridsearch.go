// Package tuning provides hyperparameter tuning utilities.
package tuning

import (
	"fmt"
	"math"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/ml/selection"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// ScoringFunc computes a score given true and predicted labels.
type ScoringFunc func(yTrue, yPred *numgo.NDArray) (float64, error)

// CVResult holds results for one parameter combination.
type CVResult struct {
	Params    map[string]any
	MeanScore float64
	StdScore  float64
	Scores    []float64 // per-fold scores
}

// GridSearchConfig holds configuration.
type GridSearchConfig struct {
	CV      int // number of folds (default 5)
	Scoring ScoringFunc
	Refit   bool // refit best estimator on full data (default true)
}

// GridSearchCV performs exhaustive search over a parameter grid.
type GridSearchCV struct {
	estimator base.Estimator
	paramGrid map[string][]any
	config    GridSearchConfig
	results   []CVResult
	bestIdx   int
	fitted    bool
}

// NewGridSearchCV creates a grid search cross-validator.
func NewGridSearchCV(est base.Estimator, paramGrid map[string][]any) *GridSearchCV {
	return &GridSearchCV{
		estimator: est,
		paramGrid: paramGrid,
		config: GridSearchConfig{
			CV:    5,
			Refit: true,
		},
		bestIdx: -1,
	}
}

func (g *GridSearchCV) WithCV(cv int) *GridSearchCV {
	g.config.CV = cv
	return g
}

func (g *GridSearchCV) WithScoring(fn ScoringFunc) *GridSearchCV {
	g.config.Scoring = fn
	return g
}

func (g *GridSearchCV) WithRefit(refit bool) *GridSearchCV {
	g.config.Refit = refit
	return g
}

// Fit runs the grid search.
func (g *GridSearchCV) Fit(X, y *numgo.NDArray) error {
	if len(g.paramGrid) == 0 {
		return fmt.Errorf("tuning: empty param grid")
	}

	// paramCombinations always returns ≥1 combo when paramGrid is non-empty
	combos := paramCombinations(g.paramGrid)

	nSamples := X.Shape()[0]
	kf := selection.KFold{NSplits: g.config.CV, Shuffle: true, Seed: 0}
	folds, err := kf.Split(nSamples)
	if err != nil {
		return err
	}

	g.results = make([]CVResult, len(combos))

	for ci, params := range combos {
		scores := make([]float64, len(folds))
		for fi, fold := range folds {
			// Set params
			if err := g.estimator.SetParams(params); err != nil {
				return fmt.Errorf("tuning: SetParams failed: %w", err)
			}

			// Extract train/test data
			xTrain := extractRows(X, fold.TrainIdx)
			yTrain := extractElements(y, fold.TrainIdx)
			xTest := extractRows(X, fold.TestIdx)
			yTest := extractElements(y, fold.TestIdx)

			// Fit
			if err := g.estimator.Fit(xTrain, yTrain); err != nil {
				return fmt.Errorf("tuning: Fit failed: %w", err)
			}

			// Score
			score, err := g.score(xTest, yTest)
			if err != nil {
				return fmt.Errorf("tuning: scoring failed: %w", err)
			}
			scores[fi] = score
		}

		mean, std := meanStd(scores)
		g.results[ci] = CVResult{
			Params:    params,
			MeanScore: mean,
			StdScore:  std,
			Scores:    scores,
		}
	}

	// Find best
	g.bestIdx = 0
	for i := 1; i < len(g.results); i++ {
		if g.results[i].MeanScore > g.results[g.bestIdx].MeanScore {
			g.bestIdx = i
		}
	}

	// Refit on full data with best params
	if g.config.Refit {
		if err := g.estimator.SetParams(g.results[g.bestIdx].Params); err != nil {
			return err
		}
		if err := g.estimator.Fit(X, y); err != nil {
			return err
		}
	}

	g.fitted = true
	return nil
}

func (g *GridSearchCV) score(X, y *numgo.NDArray) (float64, error) {
	if g.config.Scoring != nil {
		pred, ok := g.estimator.(base.Predictor)
		if !ok {
			return 0, fmt.Errorf("tuning: estimator does not implement Predictor")
		}
		yPred, err := pred.Predict(X)
		if err != nil {
			return 0, err
		}
		return g.config.Scoring(y, yPred)
	}
	// Default: use Scorer interface
	scorer, ok := g.estimator.(base.Scorer)
	if !ok {
		return 0, fmt.Errorf("tuning: estimator does not implement Scorer and no scoring function provided")
	}
	return scorer.Score(X, y)
}

// BestParams returns the best parameter combination.
func (g *GridSearchCV) BestParams() (map[string]any, error) {
	if !g.fitted {
		return nil, base.ErrNotFitted
	}
	return g.results[g.bestIdx].Params, nil
}

// BestScore returns the highest mean CV score.
func (g *GridSearchCV) BestScore() (float64, error) {
	if !g.fitted {
		return 0, base.ErrNotFitted
	}
	return g.results[g.bestIdx].MeanScore, nil
}

// BestEstimator returns the estimator (refitted with best params if Refit=true).
func (g *GridSearchCV) BestEstimator() (base.Estimator, error) {
	if !g.fitted {
		return nil, base.ErrNotFitted
	}
	return g.estimator, nil
}

// CVResults returns all evaluation results.
func (g *GridSearchCV) CVResults() []CVResult {
	return g.results
}

// --- RandomizedSearchCV ---

// RandomizedSearchCV samples random parameter combinations.
type RandomizedSearchCV struct {
	estimator base.Estimator
	paramDist map[string][]any
	nIter     int
	config    GridSearchConfig
	results   []CVResult
	bestIdx   int
	fitted    bool
}

// NewRandomizedSearchCV creates a randomized search.
func NewRandomizedSearchCV(est base.Estimator, paramDist map[string][]any, nIter int) *RandomizedSearchCV {
	return &RandomizedSearchCV{
		estimator: est,
		paramDist: paramDist,
		nIter:     nIter,
		config: GridSearchConfig{
			CV:    5,
			Refit: true,
		},
		bestIdx: -1,
	}
}

func (r *RandomizedSearchCV) WithCV(cv int) *RandomizedSearchCV {
	r.config.CV = cv
	return r
}

func (r *RandomizedSearchCV) WithScoring(fn ScoringFunc) *RandomizedSearchCV {
	r.config.Scoring = fn
	return r
}

func (r *RandomizedSearchCV) WithRefit(refit bool) *RandomizedSearchCV {
	r.config.Refit = refit
	return r
}

// Fit runs the randomized search.
func (r *RandomizedSearchCV) Fit(X, y *numgo.NDArray) error {
	if len(r.paramDist) == 0 {
		return fmt.Errorf("tuning: empty param distribution")
	}
	if r.nIter <= 0 {
		return fmt.Errorf("tuning: nIter must be > 0")
	}

	// Sample nIter combinations
	combos := sampleCombinations(r.paramDist, r.nIter)

	nSamples := X.Shape()[0]
	kf := selection.KFold{NSplits: r.config.CV, Shuffle: true, Seed: 0}
	folds, err := kf.Split(nSamples)
	if err != nil {
		return err
	}

	r.results = make([]CVResult, len(combos))

	for ci, params := range combos {
		scores := make([]float64, len(folds))
		for fi, fold := range folds {
			if err := r.estimator.SetParams(params); err != nil {
				return err
			}
			xTrain := extractRows(X, fold.TrainIdx)
			yTrain := extractElements(y, fold.TrainIdx)
			xTest := extractRows(X, fold.TestIdx)
			yTest := extractElements(y, fold.TestIdx)

			if err := r.estimator.Fit(xTrain, yTrain); err != nil {
				return err
			}

			score, err := r.scoreEst(xTest, yTest)
			if err != nil {
				return err
			}
			scores[fi] = score
		}

		mean, std := meanStd(scores)
		r.results[ci] = CVResult{
			Params:    params,
			MeanScore: mean,
			StdScore:  std,
			Scores:    scores,
		}
	}

	r.bestIdx = 0
	for i := 1; i < len(r.results); i++ {
		if r.results[i].MeanScore > r.results[r.bestIdx].MeanScore {
			r.bestIdx = i
		}
	}

	if r.config.Refit {
		if err := r.estimator.SetParams(r.results[r.bestIdx].Params); err != nil {
			return err
		}
		if err := r.estimator.Fit(X, y); err != nil {
			return err
		}
	}

	r.fitted = true
	return nil
}

func (r *RandomizedSearchCV) scoreEst(X, y *numgo.NDArray) (float64, error) {
	if r.config.Scoring != nil {
		pred, ok := r.estimator.(base.Predictor)
		if !ok {
			return 0, fmt.Errorf("tuning: estimator does not implement Predictor")
		}
		yPred, err := pred.Predict(X)
		if err != nil {
			return 0, err
		}
		return r.config.Scoring(y, yPred)
	}
	scorer, ok := r.estimator.(base.Scorer)
	if !ok {
		return 0, fmt.Errorf("tuning: estimator not Scorer")
	}
	return scorer.Score(X, y)
}

func (r *RandomizedSearchCV) BestParams() (map[string]any, error) {
	if !r.fitted {
		return nil, base.ErrNotFitted
	}
	return r.results[r.bestIdx].Params, nil
}

func (r *RandomizedSearchCV) BestScore() (float64, error) {
	if !r.fitted {
		return 0, base.ErrNotFitted
	}
	return r.results[r.bestIdx].MeanScore, nil
}

// BestEstimator returns the estimator (refitted with best params if Refit=true).
func (r *RandomizedSearchCV) BestEstimator() (base.Estimator, error) {
	if !r.fitted {
		return nil, base.ErrNotFitted
	}
	return r.estimator, nil
}

func (r *RandomizedSearchCV) CVResults() []CVResult {
	return r.results
}

// --- Helpers ---

// paramCombinations generates all combinations of parameter values (Cartesian product).
func paramCombinations(grid map[string][]any) []map[string]any {
	// Sort keys for determinism
	keys := make([]string, 0, len(grid))
	for k := range grid {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	var result []map[string]any
	var generate func(idx int, current map[string]any)
	generate = func(idx int, current map[string]any) {
		if idx == len(keys) {
			combo := make(map[string]any, len(current))
			for k, v := range current {
				combo[k] = v
			}
			result = append(result, combo)
			return
		}
		key := keys[idx]
		for _, val := range grid[key] {
			current[key] = val
			generate(idx+1, current)
		}
	}
	generate(0, make(map[string]any))
	return result
}

// sampleCombinations generates nIter random combinations using deterministic PRNG.
func sampleCombinations(dist map[string][]any, nIter int) []map[string]any {
	keys := make([]string, 0, len(dist))
	for k := range dist {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	rng := uint64(42)
	combos := make([]map[string]any, nIter)
	for i := 0; i < nIter; i++ {
		combo := make(map[string]any)
		for _, k := range keys {
			vals := dist[k]
			rng = rng*6364136223846793005 + 1442695040888963407
			idx := int(rng>>33) % len(vals)
			combo[k] = vals[idx]
		}
		combos[i] = combo
	}
	return combos
}

func extractRows(X *numgo.NDArray, indices []int) *numgo.NDArray {
	shape := X.Shape()
	nCols := 1
	if len(shape) > 1 {
		nCols = shape[1]
	}
	data := X.Data()
	out := make([]float64, len(indices)*nCols)
	for i, idx := range indices {
		copy(out[i*nCols:(i+1)*nCols], data[idx*nCols:(idx+1)*nCols])
	}
	return numgo.NewNDArray([]int{len(indices), nCols}, out)
}

func extractElements(y *numgo.NDArray, indices []int) *numgo.NDArray {
	data := y.Data()
	out := make([]float64, len(indices))
	for i, idx := range indices {
		out[i] = data[idx]
	}
	return numgo.NewNDArray([]int{len(indices)}, out)
}

func meanStd(data []float64) (float64, float64) {
	n := float64(len(data))
	if n == 0 {
		return 0, 0
	}
	mean := 0.0
	for _, v := range data {
		mean += v
	}
	mean /= n
	variance := 0.0
	for _, v := range data {
		d := v - mean
		variance += d * d
	}
	variance /= n
	return mean, math.Sqrt(variance)
}
