// Package ensemble provides ensemble learning methods.
package ensemble

import (
	"encoding/json"
	"math"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/ml/tree"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// GradientBoostingClassifier implements gradient boosting for classification.
type GradientBoostingClassifier struct {
	NEstimators     int
	LearningRate    float64
	MaxDepth        int
	MinSamplesSplit int
	MinSamplesLeaf  int
	Subsample       float64 // fraction of samples per tree (1.0 = no subsampling)
	Loss            string  // "deviance" (log-loss) or "exponential"
	RandomState     int64

	trees      [][]*tree.DecisionTreeRegressor // [n_classes][n_estimators] for multi-class
	initPreds  []float64                       // initial predictions (log-odds per class)
	classes    []float64
	trainScore []float64
	fitted     bool
}

func NewGradientBoostingClassifier() *GradientBoostingClassifier {
	return &GradientBoostingClassifier{
		NEstimators:     100,
		LearningRate:    0.1,
		MaxDepth:        3,
		MinSamplesSplit: 2,
		MinSamplesLeaf:  1,
		Subsample:       1.0,
		Loss:            "deviance",
		RandomState:     42,
	}
}

func (gb *GradientBoostingClassifier) WithNEstimators(n int) *GradientBoostingClassifier {
	gb.NEstimators = n
	return gb
}
func (gb *GradientBoostingClassifier) WithLearningRate(lr float64) *GradientBoostingClassifier {
	gb.LearningRate = lr
	return gb
}
func (gb *GradientBoostingClassifier) WithMaxDepth(d int) *GradientBoostingClassifier {
	gb.MaxDepth = d
	return gb
}
func (gb *GradientBoostingClassifier) WithSubsample(s float64) *GradientBoostingClassifier {
	gb.Subsample = s
	return gb
}
func (gb *GradientBoostingClassifier) WithLoss(l string) *GradientBoostingClassifier {
	gb.Loss = l
	return gb
}
func (gb *GradientBoostingClassifier) WithRandomState(s int64) *GradientBoostingClassifier {
	gb.RandomState = s
	return gb
}

func (gb *GradientBoostingClassifier) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, y); err != nil {
		return err
	}
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	xd, yd := X.Data(), y.Data()

	classSet := make(map[float64]bool)
	for _, v := range yd {
		classSet[v] = true
	}
	gb.classes = make([]float64, 0, len(classSet))
	for c := range classSet {
		gb.classes = append(gb.classes, c)
	}
	sort.Float64s(gb.classes)
	nClasses := len(gb.classes)
	classIdx := make(map[float64]int, nClasses)
	for i, c := range gb.classes {
		classIdx[c] = i
	}

	rng := uint64(gb.RandomState)

	if nClasses == 2 {
		// Binary: single set of trees
		gb.initPreds = []float64{logOdds(yd, gb.classes[1])}
		F := make([]float64, n)
		for i := range F {
			F[i] = gb.initPreds[0]
		}

		gb.trees = make([][]*tree.DecisionTreeRegressor, 1)
		gb.trees[0] = make([]*tree.DecisionTreeRegressor, gb.NEstimators)
		gb.trainScore = make([]float64, gb.NEstimators)

		for t := 0; t < gb.NEstimators; t++ {
			// Negative gradient (pseudo-residuals)
			residuals := make([]float64, n)
			for i := 0; i < n; i++ {
				yi := 0.0
				if yd[i] == gb.classes[1] {
					yi = 1.0
				}
				residuals[i] = yi - sigmoid(F[i])
			}

			indices := subsampleIndices(n, gb.Subsample, &rng)
			dt := tree.NewDecisionTreeRegressor().
				WithMaxDepth(gb.MaxDepth).
				WithMinSamplesSplit(gb.MinSamplesSplit).
				WithMinSamplesLeaf(gb.MinSamplesLeaf)

			xSub := subsetRows(xd, indices, p)
			rSub := subsetElements(residuals, indices)
			dt.Fit(numgo.NewNDArray([]int{len(indices), p}, xSub),
				numgo.NewNDArray([]int{len(indices)}, rSub))
			gb.trees[0][t] = dt

			// Update F
			pred, _ := dt.Predict(X)
			pd := pred.Data()
			for i := 0; i < n; i++ {
				F[i] += gb.LearningRate * pd[i]
			}

			// Train score (accuracy)
			correct := 0
			for i := 0; i < n; i++ {
				if (sigmoid(F[i]) >= 0.5) == (yd[i] == gb.classes[1]) {
					correct++
				}
			}
			gb.trainScore[t] = float64(correct) / float64(n)
		}
	} else {
		// Multi-class: one set of trees per class
		gb.initPreds = make([]float64, nClasses)
		for ci, c := range gb.classes {
			count := 0
			for _, v := range yd {
				if v == c {
					count++
				}
			}
			gb.initPreds[ci] = math.Log(float64(count) / float64(n))
		}

		F := make([][]float64, nClasses)
		for ci := range F {
			F[ci] = make([]float64, n)
			for i := range F[ci] {
				F[ci][i] = gb.initPreds[ci]
			}
		}

		gb.trees = make([][]*tree.DecisionTreeRegressor, nClasses)
		for ci := range gb.trees {
			gb.trees[ci] = make([]*tree.DecisionTreeRegressor, gb.NEstimators)
		}
		gb.trainScore = make([]float64, gb.NEstimators)

		for t := 0; t < gb.NEstimators; t++ {
			probs := softmax(F, n, nClasses)
			indices := subsampleIndices(n, gb.Subsample, &rng)

			for ci := range gb.classes {
				residuals := make([]float64, n)
				for i := 0; i < n; i++ {
					target := 0.0
					if classIdx[yd[i]] == ci {
						target = 1.0
					}
					residuals[i] = target - probs[i*nClasses+ci]
				}

				dt := tree.NewDecisionTreeRegressor().
					WithMaxDepth(gb.MaxDepth).
					WithMinSamplesSplit(gb.MinSamplesSplit).
					WithMinSamplesLeaf(gb.MinSamplesLeaf)

				xSub := subsetRows(xd, indices, p)
				rSub := subsetElements(residuals, indices)
				dt.Fit(numgo.NewNDArray([]int{len(indices), p}, xSub),
					numgo.NewNDArray([]int{len(indices)}, rSub))
				gb.trees[ci][t] = dt

				pred, _ := dt.Predict(X)
				pd := pred.Data()
				for i := 0; i < n; i++ {
					F[ci][i] += gb.LearningRate * pd[i]
				}
			}

			// Train accuracy
			correct := 0
			for i := 0; i < n; i++ {
				bestClass, bestScore := 0, F[0][i]
				for ci := 1; ci < nClasses; ci++ {
					if F[ci][i] > bestScore {
						bestScore = F[ci][i]
						bestClass = ci
					}
				}
				if gb.classes[bestClass] == yd[i] {
					correct++
				}
			}
			gb.trainScore[t] = float64(correct) / float64(n)
		}
	}

	gb.fitted = true
	return nil
}

func (gb *GradientBoostingClassifier) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !gb.fitted {
		return nil, &base.NotFittedError{Name: "GradientBoostingClassifier"}
	}
	n := X.Shape()[0]
	nClasses := len(gb.classes)
	preds := make([]float64, n)

	if nClasses == 2 {
		F := make([]float64, n)
		for i := range F {
			F[i] = gb.initPreds[0]
		}
		for _, dt := range gb.trees[0] {
			pred, _ := dt.Predict(X)
			pd := pred.Data()
			for i := range F {
				F[i] += gb.LearningRate * pd[i]
			}
		}
		for i := 0; i < n; i++ {
			if sigmoid(F[i]) >= 0.5 {
				preds[i] = gb.classes[1]
			} else {
				preds[i] = gb.classes[0]
			}
		}
	} else {
		F := make([][]float64, nClasses)
		for ci := range F {
			F[ci] = make([]float64, n)
			for i := range F[ci] {
				F[ci][i] = gb.initPreds[ci]
			}
		}
		for ci := range gb.classes {
			for _, dt := range gb.trees[ci] {
				pred, _ := dt.Predict(X)
				pd := pred.Data()
				for i := range pd {
					F[ci][i] += gb.LearningRate * pd[i]
				}
			}
		}
		for i := 0; i < n; i++ {
			bestClass, bestScore := 0, F[0][i]
			for ci := 1; ci < nClasses; ci++ {
				if F[ci][i] > bestScore {
					bestScore = F[ci][i]
					bestClass = ci
				}
			}
			preds[i] = gb.classes[bestClass]
		}
	}
	return numgo.NewNDArray([]int{n}, preds), nil
}

func (gb *GradientBoostingClassifier) StagedPredict(X *numgo.NDArray) [][]float64 {
	n := X.Shape()[0]
	nClasses := len(gb.classes)
	stages := make([][]float64, gb.NEstimators)

	if nClasses == 2 {
		F := make([]float64, n)
		for i := range F {
			F[i] = gb.initPreds[0]
		}
		for t, dt := range gb.trees[0] {
			pred, _ := dt.Predict(X)
			pd := pred.Data()
			for i := range F {
				F[i] += gb.LearningRate * pd[i]
			}
			stagePreds := make([]float64, n)
			for i := 0; i < n; i++ {
				if sigmoid(F[i]) >= 0.5 {
					stagePreds[i] = gb.classes[1]
				} else {
					stagePreds[i] = gb.classes[0]
				}
			}
			stages[t] = stagePreds
		}
	} else {
		F := make([][]float64, nClasses)
		for ci := range F {
			F[ci] = make([]float64, n)
			for i := range F[ci] {
				F[ci][i] = gb.initPreds[ci]
			}
		}
		for t := 0; t < gb.NEstimators; t++ {
			for ci := range gb.classes {
				pred, _ := gb.trees[ci][t].Predict(X)
				pd := pred.Data()
				for i := range pd {
					F[ci][i] += gb.LearningRate * pd[i]
				}
			}
			stagePreds := make([]float64, n)
			for i := 0; i < n; i++ {
				bestClass, bestScore := 0, F[0][i]
				for ci := 1; ci < nClasses; ci++ {
					if F[ci][i] > bestScore {
						bestScore = F[ci][i]
						bestClass = ci
					}
				}
				stagePreds[i] = gb.classes[bestClass]
			}
			stages[t] = stagePreds
		}
	}
	return stages
}

func (gb *GradientBoostingClassifier) Score(X, y *numgo.NDArray) (float64, error) {
	return (base.ClassifierMixin{}).Score(gb, X, y)
}

func (gb *GradientBoostingClassifier) TrainScore() []float64 { return gb.trainScore }
func (gb *GradientBoostingClassifier) FeatureImportances() []float64 {
	return gbFeatureImportances(gb.trees)
}
func (gb *GradientBoostingClassifier) GetParams() map[string]any {
	return map[string]any{
		"n_estimators": gb.NEstimators, "learning_rate": gb.LearningRate,
		"max_depth": gb.MaxDepth, "subsample": gb.Subsample, "loss": gb.Loss,
	}
}
func (gb *GradientBoostingClassifier) SetParams(params map[string]any) error {
	if v, ok := params["n_estimators"]; ok {
		if n, ok := v.(int); ok {
			gb.NEstimators = n
		}
	}
	if v, ok := params["learning_rate"]; ok {
		if f, ok := v.(float64); ok {
			gb.LearningRate = f
		}
	}
	if v, ok := params["max_depth"]; ok {
		if n, ok := v.(int); ok {
			gb.MaxDepth = n
		}
	}
	return nil
}

func (gb *GradientBoostingClassifier) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		NEstimators  int                             `json:"n_estimators"`
		LearningRate float64                         `json:"learning_rate"`
		MaxDepth     int                             `json:"max_depth"`
		Trees        [][]*tree.DecisionTreeRegressor `json:"trees"`
		InitPreds    []float64                       `json:"init_preds"`
		Classes      []float64                       `json:"classes"`
		TrainScore   []float64                       `json:"train_score"`
		Fitted       bool                            `json:"fitted"`
	}{gb.NEstimators, gb.LearningRate, gb.MaxDepth, gb.trees, gb.initPreds, gb.classes, gb.trainScore, gb.fitted})
}

func (gb *GradientBoostingClassifier) UnmarshalJSON(data []byte) error {
	var aux struct {
		NEstimators  int                             `json:"n_estimators"`
		LearningRate float64                         `json:"learning_rate"`
		MaxDepth     int                             `json:"max_depth"`
		Trees        [][]*tree.DecisionTreeRegressor `json:"trees"`
		InitPreds    []float64                       `json:"init_preds"`
		Classes      []float64                       `json:"classes"`
		TrainScore   []float64                       `json:"train_score"`
		Fitted       bool                            `json:"fitted"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	gb.NEstimators = aux.NEstimators
	gb.LearningRate = aux.LearningRate
	gb.MaxDepth = aux.MaxDepth
	gb.trees = aux.Trees
	gb.initPreds = aux.InitPreds
	gb.classes = aux.Classes
	gb.trainScore = aux.TrainScore
	gb.fitted = aux.Fitted
	return nil
}

// --- GradientBoostingRegressor ---

type GradientBoostingRegressor struct {
	NEstimators     int
	LearningRate    float64
	MaxDepth        int
	MinSamplesSplit int
	MinSamplesLeaf  int
	Subsample       float64
	Loss            string // "squared_error", "huber", "absolute_error"
	RandomState     int64

	trees      []*tree.DecisionTreeRegressor
	initPred   float64
	trainScore []float64
	fitted     bool
}

func NewGradientBoostingRegressor() *GradientBoostingRegressor {
	return &GradientBoostingRegressor{
		NEstimators:     100,
		LearningRate:    0.1,
		MaxDepth:        3,
		MinSamplesSplit: 2,
		MinSamplesLeaf:  1,
		Subsample:       1.0,
		Loss:            "squared_error",
		RandomState:     42,
	}
}

func (gb *GradientBoostingRegressor) WithNEstimators(n int) *GradientBoostingRegressor {
	gb.NEstimators = n
	return gb
}
func (gb *GradientBoostingRegressor) WithLearningRate(lr float64) *GradientBoostingRegressor {
	gb.LearningRate = lr
	return gb
}
func (gb *GradientBoostingRegressor) WithMaxDepth(d int) *GradientBoostingRegressor {
	gb.MaxDepth = d
	return gb
}
func (gb *GradientBoostingRegressor) WithSubsample(s float64) *GradientBoostingRegressor {
	gb.Subsample = s
	return gb
}
func (gb *GradientBoostingRegressor) WithLoss(l string) *GradientBoostingRegressor {
	gb.Loss = l
	return gb
}
func (gb *GradientBoostingRegressor) WithRandomState(s int64) *GradientBoostingRegressor {
	gb.RandomState = s
	return gb
}

func (gb *GradientBoostingRegressor) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, y); err != nil {
		return err
	}
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	xd, yd := X.Data(), y.Data()

	// Initial prediction = mean
	gb.initPred = mean(yd)
	F := make([]float64, n)
	for i := range F {
		F[i] = gb.initPred
	}

	gb.trees = make([]*tree.DecisionTreeRegressor, gb.NEstimators)
	gb.trainScore = make([]float64, gb.NEstimators)
	rng := uint64(gb.RandomState)

	for t := 0; t < gb.NEstimators; t++ {
		residuals := make([]float64, n)
		for i := 0; i < n; i++ {
			switch gb.Loss {
			case "absolute_error":
				residuals[i] = sign(yd[i] - F[i])
			case "huber":
				diff := yd[i] - F[i]
				if math.Abs(diff) <= 1.0 {
					residuals[i] = diff
				} else {
					residuals[i] = sign(diff)
				}
			default: // squared_error
				residuals[i] = yd[i] - F[i]
			}
		}

		indices := subsampleIndices(n, gb.Subsample, &rng)
		dt := tree.NewDecisionTreeRegressor().
			WithMaxDepth(gb.MaxDepth).
			WithMinSamplesSplit(gb.MinSamplesSplit).
			WithMinSamplesLeaf(gb.MinSamplesLeaf)

		xSub := subsetRows(xd, indices, p)
		rSub := subsetElements(residuals, indices)
		dt.Fit(numgo.NewNDArray([]int{len(indices), p}, xSub),
			numgo.NewNDArray([]int{len(indices)}, rSub))
		gb.trees[t] = dt

		pred, _ := dt.Predict(X)
		pd := pred.Data()
		for i := 0; i < n; i++ {
			F[i] += gb.LearningRate * pd[i]
		}

		// Train R²
		yMean := mean(yd)
		ssRes, ssTot := 0.0, 0.0
		for i := 0; i < n; i++ {
			ssRes += (yd[i] - F[i]) * (yd[i] - F[i])
			ssTot += (yd[i] - yMean) * (yd[i] - yMean)
		}
		if ssTot > 0 {
			gb.trainScore[t] = 1 - ssRes/ssTot
		}
	}

	gb.fitted = true
	return nil
}

func (gb *GradientBoostingRegressor) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !gb.fitted {
		return nil, &base.NotFittedError{Name: "GradientBoostingRegressor"}
	}
	n := X.Shape()[0]
	F := make([]float64, n)
	for i := range F {
		F[i] = gb.initPred
	}
	for _, dt := range gb.trees {
		pred, _ := dt.Predict(X)
		pd := pred.Data()
		for i := range F {
			F[i] += gb.LearningRate * pd[i]
		}
	}
	return numgo.NewNDArray([]int{n}, F), nil
}

func (gb *GradientBoostingRegressor) Score(X, y *numgo.NDArray) (float64, error) {
	return (base.RegressorMixin{}).Score(gb, X, y)
}

func (gb *GradientBoostingRegressor) TrainScore() []float64 { return gb.trainScore }
func (gb *GradientBoostingRegressor) FeatureImportances() []float64 {
	if len(gb.trees) == 0 {
		return nil
	}
	nFeat := len(gb.trees[0].FeatureImportances())
	avg := make([]float64, nFeat)
	for _, dt := range gb.trees {
		imp := dt.FeatureImportances()
		for j := range avg {
			if j < len(imp) {
				avg[j] += imp[j]
			}
		}
	}
	sum := 0.0
	for j := range avg {
		avg[j] /= float64(len(gb.trees))
		sum += avg[j]
	}
	if sum > 0 {
		for j := range avg {
			avg[j] /= sum
		}
	}
	return avg
}

func (gb *GradientBoostingRegressor) GetParams() map[string]any {
	return map[string]any{
		"n_estimators": gb.NEstimators, "learning_rate": gb.LearningRate,
		"max_depth": gb.MaxDepth, "subsample": gb.Subsample, "loss": gb.Loss,
	}
}
func (gb *GradientBoostingRegressor) SetParams(params map[string]any) error {
	if v, ok := params["n_estimators"]; ok {
		if n, ok := v.(int); ok {
			gb.NEstimators = n
		}
	}
	if v, ok := params["learning_rate"]; ok {
		if f, ok := v.(float64); ok {
			gb.LearningRate = f
		}
	}
	if v, ok := params["max_depth"]; ok {
		if n, ok := v.(int); ok {
			gb.MaxDepth = n
		}
	}
	return nil
}

func (gb *GradientBoostingRegressor) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		NEstimators  int                           `json:"n_estimators"`
		LearningRate float64                       `json:"learning_rate"`
		Trees        []*tree.DecisionTreeRegressor `json:"trees"`
		InitPred     float64                       `json:"init_pred"`
		TrainScore   []float64                     `json:"train_score"`
		Fitted       bool                          `json:"fitted"`
	}{gb.NEstimators, gb.LearningRate, gb.trees, gb.initPred, gb.trainScore, gb.fitted})
}

func (gb *GradientBoostingRegressor) UnmarshalJSON(data []byte) error {
	var aux struct {
		NEstimators  int                           `json:"n_estimators"`
		LearningRate float64                       `json:"learning_rate"`
		Trees        []*tree.DecisionTreeRegressor `json:"trees"`
		InitPred     float64                       `json:"init_pred"`
		TrainScore   []float64                     `json:"train_score"`
		Fitted       bool                          `json:"fitted"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	gb.NEstimators = aux.NEstimators
	gb.LearningRate = aux.LearningRate
	gb.trees = aux.Trees
	gb.initPred = aux.InitPred
	gb.trainScore = aux.TrainScore
	gb.fitted = aux.Fitted
	return nil
}

// --- Helpers ---

func sigmoid(z float64) float64 {
	return 1.0 / (1.0 + math.Exp(-z))
}

func logOdds(yd []float64, posClass float64) float64 {
	pos, neg := 0, 0
	for _, v := range yd {
		if v == posClass {
			pos++
		} else {
			neg++
		}
	}
	if neg == 0 {
		return 10 // large positive
	}
	if pos == 0 {
		return -10
	}
	return math.Log(float64(pos) / float64(neg))
}

func softmax(F [][]float64, n, nClasses int) []float64 {
	probs := make([]float64, n*nClasses)
	for i := 0; i < n; i++ {
		maxF := F[0][i]
		for ci := 1; ci < nClasses; ci++ {
			if F[ci][i] > maxF {
				maxF = F[ci][i]
			}
		}
		sum := 0.0
		for ci := 0; ci < nClasses; ci++ {
			probs[i*nClasses+ci] = math.Exp(F[ci][i] - maxF)
			sum += probs[i*nClasses+ci]
		}
		for ci := 0; ci < nClasses; ci++ {
			probs[i*nClasses+ci] /= sum
		}
	}
	return probs
}

func sign(x float64) float64 {
	if x > 0 {
		return 1
	}
	if x < 0 {
		return -1
	}
	return 0
}

func mean(data []float64) float64 {
	if len(data) == 0 {
		return 0
	}
	sum := 0.0
	for _, v := range data {
		sum += v
	}
	return sum / float64(len(data))
}

func subsampleIndices(n int, frac float64, rng *uint64) []int {
	if frac >= 1.0 {
		indices := make([]int, n)
		for i := range indices {
			indices[i] = i
		}
		return indices
	}
	k := int(math.Round(float64(n) * frac))
	if k < 1 {
		k = 1
	}
	indices := make([]int, k)
	for i := range indices {
		*rng = *rng*6364136223846793005 + 1442695040888963407
		indices[i] = int(*rng>>33) % n
	}
	return indices
}

func subsetRows(xd []float64, indices []int, p int) []float64 {
	out := make([]float64, len(indices)*p)
	for i, idx := range indices {
		copy(out[i*p:(i+1)*p], xd[idx*p:(idx+1)*p])
	}
	return out
}

func subsetElements(yd []float64, indices []int) []float64 {
	out := make([]float64, len(indices))
	for i, idx := range indices {
		out[i] = yd[idx]
	}
	return out
}

func gbFeatureImportances(trees [][]*tree.DecisionTreeRegressor) []float64 {
	if len(trees) == 0 || len(trees[0]) == 0 {
		return nil
	}
	nFeat := len(trees[0][0].FeatureImportances())
	avg := make([]float64, nFeat)
	count := 0
	for _, classTree := range trees {
		for _, dt := range classTree {
			imp := dt.FeatureImportances()
			for j := range avg {
				if j < len(imp) {
					avg[j] += imp[j]
				}
			}
			count++
		}
	}
	sum := 0.0
	for j := range avg {
		avg[j] /= float64(count)
		sum += avg[j]
	}
	if sum > 0 {
		for j := range avg {
			avg[j] /= sum
		}
	}
	return avg
}

var _ base.Estimator = (*GradientBoostingClassifier)(nil)
var _ base.Predictor = (*GradientBoostingClassifier)(nil)
var _ base.Scorer = (*GradientBoostingClassifier)(nil)
var _ base.Estimator = (*GradientBoostingRegressor)(nil)
var _ base.Predictor = (*GradientBoostingRegressor)(nil)
var _ base.Scorer = (*GradientBoostingRegressor)(nil)
