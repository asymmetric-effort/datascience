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

// RandomForestClassifier implements a random forest for classification.
type RandomForestClassifier struct {
	NEstimators     int
	MaxDepth        int
	MinSamplesSplit int
	MinSamplesLeaf  int
	MaxFeatures     int // 0 = sqrt(n_features)
	Bootstrap       bool
	OOBScoreEnabled bool
	ClassWeight     string
	RandomState     int64

	trees    []*tree.DecisionTreeClassifier
	classes  []float64
	oobScore float64
	fitted   bool
}

func NewRandomForestClassifier() *RandomForestClassifier {
	return &RandomForestClassifier{
		NEstimators:     100,
		MaxDepth:        0,
		MinSamplesSplit: 2,
		MinSamplesLeaf:  1,
		Bootstrap:       true,
		RandomState:     42,
	}
}

func (rf *RandomForestClassifier) WithNEstimators(n int) *RandomForestClassifier {
	rf.NEstimators = n
	return rf
}
func (rf *RandomForestClassifier) WithMaxDepth(d int) *RandomForestClassifier {
	rf.MaxDepth = d
	return rf
}
func (rf *RandomForestClassifier) WithMaxFeatures(f int) *RandomForestClassifier {
	rf.MaxFeatures = f
	return rf
}
func (rf *RandomForestClassifier) WithOOBScore(b bool) *RandomForestClassifier {
	rf.OOBScoreEnabled = b
	return rf
}
func (rf *RandomForestClassifier) WithClassWeight(cw string) *RandomForestClassifier {
	rf.ClassWeight = cw
	return rf
}
func (rf *RandomForestClassifier) WithRandomState(s int64) *RandomForestClassifier {
	rf.RandomState = s
	return rf
}
func (rf *RandomForestClassifier) WithMinSamplesSplit(n int) *RandomForestClassifier {
	rf.MinSamplesSplit = n
	return rf
}
func (rf *RandomForestClassifier) WithMinSamplesLeaf(n int) *RandomForestClassifier {
	rf.MinSamplesLeaf = n
	return rf
}

func (rf *RandomForestClassifier) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, y); err != nil {
		return err
	}
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	xd, yd := X.Data(), y.Data()

	// Determine classes
	classSet := make(map[float64]bool)
	for _, v := range yd {
		classSet[v] = true
	}
	rf.classes = make([]float64, 0, len(classSet))
	for c := range classSet {
		rf.classes = append(rf.classes, c)
	}
	sort.Float64s(rf.classes)

	maxFeat := rf.MaxFeatures
	if maxFeat <= 0 {
		// sqrt(p) ≥ 1 for p ≥ 1 (ValidateInput ensures p ≥ 1)
		maxFeat = int(math.Sqrt(float64(p)))
	}

	rf.trees = make([]*tree.DecisionTreeClassifier, rf.NEstimators)
	rng := uint64(rf.RandomState)

	// OOB tracking
	var oobVotes []map[float64]int
	if rf.OOBScoreEnabled {
		oobVotes = make([]map[float64]int, n)
		for i := range oobVotes {
			oobVotes[i] = make(map[float64]int)
		}
	}

	for t := 0; t < rf.NEstimators; t++ {
		// Bootstrap sample
		var sampleIdx []int
		inBag := make(map[int]bool)
		if rf.Bootstrap {
			sampleIdx = bootstrapSample(n, &rng)
			for _, idx := range sampleIdx {
				inBag[idx] = true
			}
		} else {
			sampleIdx = make([]int, n)
			for i := range sampleIdx {
				sampleIdx[i] = i
				inBag[i] = true
			}
		}

		// Extract bootstrap data
		xBoot := extractRows(xd, sampleIdx, p)
		yBoot := extractElements(yd, sampleIdx)

		dt := tree.NewDecisionTreeClassifier().
			WithMaxDepth(rf.MaxDepth).
			WithMaxFeatures(maxFeat).
			WithMinSamplesSplit(rf.MinSamplesSplit).
			WithMinSamplesLeaf(rf.MinSamplesLeaf)
		if rf.ClassWeight != "" {
			dt = dt.WithClassWeight(rf.ClassWeight)
		}

		xArr := numgo.NewNDArray([]int{len(sampleIdx), p}, xBoot)
		yArr := numgo.NewNDArray([]int{len(sampleIdx)}, yBoot)
		dt.Fit(xArr, yArr)
		rf.trees[t] = dt

		// OOB predictions
		if rf.OOBScoreEnabled {
			for i := 0; i < n; i++ {
				if inBag[i] {
					continue
				}
				xi := numgo.NewNDArray([]int{1, p}, xd[i*p:(i+1)*p])
				pred, _ := dt.Predict(xi)
				oobVotes[i][pred.Data()[0]]++
			}
		}
	}

	// Compute OOB score
	if rf.OOBScoreEnabled {
		correct, total := 0, 0
		for i := 0; i < n; i++ {
			if len(oobVotes[i]) == 0 {
				continue
			}
			bestClass, bestCount := 0.0, 0
			for c, cnt := range oobVotes[i] {
				if cnt > bestCount {
					bestCount = cnt
					bestClass = c
				}
			}
			if bestClass == yd[i] {
				correct++
			}
			total++
		}
		if total > 0 {
			rf.oobScore = float64(correct) / float64(total)
		}
	}

	rf.fitted = true
	return nil
}

func (rf *RandomForestClassifier) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !rf.fitted {
		return nil, &base.NotFittedError{Name: "RandomForestClassifier"}
	}
	n := X.Shape()[0]
	preds := make([]float64, n)

	// Collect votes from all trees
	votes := make([]map[float64]int, n)
	for i := range votes {
		votes[i] = make(map[float64]int)
	}
	for _, dt := range rf.trees {
		pred, _ := dt.Predict(X)
		pd := pred.Data()
		for i, v := range pd {
			votes[i][v]++
		}
	}

	// Majority vote
	for i := 0; i < n; i++ {
		bestClass, bestCount := 0.0, 0
		for c, cnt := range votes[i] {
			if cnt > bestCount {
				bestCount = cnt
				bestClass = c
			}
		}
		preds[i] = bestClass
	}
	return numgo.NewNDArray([]int{n}, preds), nil
}

func (rf *RandomForestClassifier) Score(X, y *numgo.NDArray) (float64, error) {
	return (base.ClassifierMixin{}).Score(rf, X, y)
}

func (rf *RandomForestClassifier) OOBScore() float64  { return rf.oobScore }
func (rf *RandomForestClassifier) Classes() []float64 { return rf.classes }

func (rf *RandomForestClassifier) FeatureImportances() []float64 {
	if len(rf.trees) == 0 {
		return nil
	}
	imp0 := rf.trees[0].FeatureImportances()
	nFeat := len(imp0)
	avg := make([]float64, nFeat)
	for _, dt := range rf.trees {
		imp := dt.FeatureImportances()
		for j := range avg {
			if j < len(imp) {
				avg[j] += imp[j]
			}
		}
	}
	sum := 0.0
	for j := range avg {
		avg[j] /= float64(len(rf.trees))
		sum += avg[j]
	}
	if sum > 0 {
		for j := range avg {
			avg[j] /= sum
		}
	}
	return avg
}

func (rf *RandomForestClassifier) GetParams() map[string]any {
	return map[string]any{
		"n_estimators": rf.NEstimators, "max_depth": rf.MaxDepth,
		"max_features": rf.MaxFeatures, "bootstrap": rf.Bootstrap,
		"class_weight": rf.ClassWeight, "random_state": rf.RandomState,
	}
}

func (rf *RandomForestClassifier) SetParams(params map[string]any) error {
	if v, ok := params["n_estimators"]; ok {
		if n, ok := v.(int); ok {
			rf.NEstimators = n
		}
	}
	if v, ok := params["max_depth"]; ok {
		if n, ok := v.(int); ok {
			rf.MaxDepth = n
		}
	}
	if v, ok := params["max_features"]; ok {
		if n, ok := v.(int); ok {
			rf.MaxFeatures = n
		}
	}
	if v, ok := params["random_state"]; ok {
		if n, ok := v.(int64); ok {
			rf.RandomState = n
		}
	}
	return nil
}

func (rf *RandomForestClassifier) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		NEstimators int                            `json:"n_estimators"`
		Trees       []*tree.DecisionTreeClassifier `json:"trees"`
		Classes     []float64                      `json:"classes"`
		OOBScore    float64                        `json:"oob_score"`
		Fitted      bool                           `json:"fitted"`
	}{rf.NEstimators, rf.trees, rf.classes, rf.oobScore, rf.fitted})
}

func (rf *RandomForestClassifier) UnmarshalJSON(data []byte) error {
	var aux struct {
		NEstimators int                            `json:"n_estimators"`
		Trees       []*tree.DecisionTreeClassifier `json:"trees"`
		Classes     []float64                      `json:"classes"`
		OOBScore    float64                        `json:"oob_score"`
		Fitted      bool                           `json:"fitted"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	rf.NEstimators = aux.NEstimators
	rf.trees = aux.Trees
	rf.classes = aux.Classes
	rf.oobScore = aux.OOBScore
	rf.fitted = aux.Fitted
	return nil
}

// --- RandomForestRegressor ---

type RandomForestRegressor struct {
	NEstimators     int
	MaxDepth        int
	MinSamplesSplit int
	MinSamplesLeaf  int
	MaxFeatures     int // 0 = n_features (all)
	Bootstrap       bool
	OOBScoreEnabled bool
	RandomState     int64

	trees    []*tree.DecisionTreeRegressor
	oobScore float64
	fitted   bool
}

func NewRandomForestRegressor() *RandomForestRegressor {
	return &RandomForestRegressor{
		NEstimators:     100,
		MaxDepth:        0,
		MinSamplesSplit: 2,
		MinSamplesLeaf:  1,
		Bootstrap:       true,
		RandomState:     42,
	}
}

func (rf *RandomForestRegressor) WithNEstimators(n int) *RandomForestRegressor {
	rf.NEstimators = n
	return rf
}
func (rf *RandomForestRegressor) WithMaxDepth(d int) *RandomForestRegressor {
	rf.MaxDepth = d
	return rf
}
func (rf *RandomForestRegressor) WithMaxFeatures(f int) *RandomForestRegressor {
	rf.MaxFeatures = f
	return rf
}
func (rf *RandomForestRegressor) WithOOBScore(b bool) *RandomForestRegressor {
	rf.OOBScoreEnabled = b
	return rf
}
func (rf *RandomForestRegressor) WithRandomState(s int64) *RandomForestRegressor {
	rf.RandomState = s
	return rf
}

func (rf *RandomForestRegressor) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, y); err != nil {
		return err
	}
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	xd, yd := X.Data(), y.Data()

	maxFeat := rf.MaxFeatures
	if maxFeat <= 0 {
		maxFeat = p // regressor default: all features
	}

	rf.trees = make([]*tree.DecisionTreeRegressor, rf.NEstimators)
	rng := uint64(rf.RandomState)

	var oobPreds [][]float64
	var oobCounts []int
	if rf.OOBScoreEnabled {
		oobPreds = make([][]float64, n)
		oobCounts = make([]int, n)
		for i := range oobPreds {
			oobPreds[i] = []float64{}
		}
	}

	for t := 0; t < rf.NEstimators; t++ {
		var sampleIdx []int
		inBag := make(map[int]bool)
		if rf.Bootstrap {
			sampleIdx = bootstrapSample(n, &rng)
			for _, idx := range sampleIdx {
				inBag[idx] = true
			}
		} else {
			sampleIdx = make([]int, n)
			for i := range sampleIdx {
				sampleIdx[i] = i
				inBag[i] = true
			}
		}

		xBoot := extractRows(xd, sampleIdx, p)
		yBoot := extractElements(yd, sampleIdx)

		dt := tree.NewDecisionTreeRegressor().
			WithMaxDepth(rf.MaxDepth).
			WithMaxFeatures(maxFeat).
			WithMinSamplesSplit(rf.MinSamplesSplit).
			WithMinSamplesLeaf(rf.MinSamplesLeaf)

		xArr := numgo.NewNDArray([]int{len(sampleIdx), p}, xBoot)
		yArr := numgo.NewNDArray([]int{len(sampleIdx)}, yBoot)
		dt.Fit(xArr, yArr)
		rf.trees[t] = dt

		if rf.OOBScoreEnabled {
			for i := 0; i < n; i++ {
				if inBag[i] {
					continue
				}
				xi := numgo.NewNDArray([]int{1, p}, xd[i*p:(i+1)*p])
				pred, _ := dt.Predict(xi)
				oobPreds[i] = append(oobPreds[i], pred.Data()[0])
				oobCounts[i]++
			}
		}
	}

	if rf.OOBScoreEnabled {
		// Compute R² for OOB
		yMean := 0.0
		validCount := 0
		for i := 0; i < n; i++ {
			if oobCounts[i] > 0 {
				yMean += yd[i]
				validCount++
			}
		}
		if validCount > 0 {
			yMean /= float64(validCount)
			ssRes, ssTot := 0.0, 0.0
			for i := 0; i < n; i++ {
				if oobCounts[i] == 0 {
					continue
				}
				avg := 0.0
				for _, p := range oobPreds[i] {
					avg += p
				}
				avg /= float64(oobCounts[i])
				ssRes += (yd[i] - avg) * (yd[i] - avg)
				ssTot += (yd[i] - yMean) * (yd[i] - yMean)
			}
			if ssTot > 0 {
				rf.oobScore = 1 - ssRes/ssTot
			}
		}
	}

	rf.fitted = true
	return nil
}

func (rf *RandomForestRegressor) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !rf.fitted {
		return nil, &base.NotFittedError{Name: "RandomForestRegressor"}
	}
	n := X.Shape()[0]
	preds := make([]float64, n)

	for _, dt := range rf.trees {
		pred, _ := dt.Predict(X)
		pd := pred.Data()
		for i, v := range pd {
			preds[i] += v
		}
	}
	nTrees := float64(len(rf.trees))
	for i := range preds {
		preds[i] /= nTrees
	}
	return numgo.NewNDArray([]int{n}, preds), nil
}

func (rf *RandomForestRegressor) Score(X, y *numgo.NDArray) (float64, error) {
	return (base.RegressorMixin{}).Score(rf, X, y)
}

func (rf *RandomForestRegressor) OOBScore() float64 { return rf.oobScore }

func (rf *RandomForestRegressor) FeatureImportances() []float64 {
	if len(rf.trees) == 0 {
		return nil
	}
	imp0 := rf.trees[0].FeatureImportances()
	nFeat := len(imp0)
	avg := make([]float64, nFeat)
	for _, dt := range rf.trees {
		imp := dt.FeatureImportances()
		for j := range avg {
			if j < len(imp) {
				avg[j] += imp[j]
			}
		}
	}
	sum := 0.0
	for j := range avg {
		avg[j] /= float64(len(rf.trees))
		sum += avg[j]
	}
	if sum > 0 {
		for j := range avg {
			avg[j] /= sum
		}
	}
	return avg
}

func (rf *RandomForestRegressor) GetParams() map[string]any {
	return map[string]any{
		"n_estimators": rf.NEstimators, "max_depth": rf.MaxDepth,
		"max_features": rf.MaxFeatures, "bootstrap": rf.Bootstrap,
		"random_state": rf.RandomState,
	}
}

func (rf *RandomForestRegressor) SetParams(params map[string]any) error {
	if v, ok := params["n_estimators"]; ok {
		if n, ok := v.(int); ok {
			rf.NEstimators = n
		}
	}
	if v, ok := params["max_depth"]; ok {
		if n, ok := v.(int); ok {
			rf.MaxDepth = n
		}
	}
	return nil
}

func (rf *RandomForestRegressor) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		NEstimators int                           `json:"n_estimators"`
		Trees       []*tree.DecisionTreeRegressor `json:"trees"`
		OOBScore    float64                       `json:"oob_score"`
		Fitted      bool                          `json:"fitted"`
	}{rf.NEstimators, rf.trees, rf.oobScore, rf.fitted})
}

func (rf *RandomForestRegressor) UnmarshalJSON(data []byte) error {
	var aux struct {
		NEstimators int                           `json:"n_estimators"`
		Trees       []*tree.DecisionTreeRegressor `json:"trees"`
		OOBScore    float64                       `json:"oob_score"`
		Fitted      bool                          `json:"fitted"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	rf.NEstimators = aux.NEstimators
	rf.trees = aux.Trees
	rf.oobScore = aux.OOBScore
	rf.fitted = aux.Fitted
	return nil
}

// --- Helpers ---

func bootstrapSample(n int, rng *uint64) []int {
	sample := make([]int, n)
	for i := 0; i < n; i++ {
		*rng = *rng*6364136223846793005 + 1442695040888963407
		sample[i] = int(*rng>>33) % n
	}
	return sample
}

func extractRows(xd []float64, indices []int, p int) []float64 {
	out := make([]float64, len(indices)*p)
	for i, idx := range indices {
		copy(out[i*p:(i+1)*p], xd[idx*p:(idx+1)*p])
	}
	return out
}

func extractElements(yd []float64, indices []int) []float64 {
	out := make([]float64, len(indices))
	for i, idx := range indices {
		out[i] = yd[idx]
	}
	return out
}

var _ base.Estimator = (*RandomForestClassifier)(nil)
var _ base.Predictor = (*RandomForestClassifier)(nil)
var _ base.Scorer = (*RandomForestClassifier)(nil)
var _ base.Estimator = (*RandomForestRegressor)(nil)
var _ base.Predictor = (*RandomForestRegressor)(nil)
var _ base.Scorer = (*RandomForestRegressor)(nil)
