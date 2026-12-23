// Package tree provides decision tree classifiers and regressors.
// Both models use iterative (queue-based) tree construction and flat node slices.
package tree

import (
	"encoding/json"
	"fmt"
	"math"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// node is a single tree node stored in a flat slice. Leaves have left == -1.
type node struct {
	FeatureIdx int       `json:"f"`
	Threshold  float64   `json:"t"`
	Left       int       `json:"l"`
	Right      int       `json:"r"`
	Value      []float64 `json:"v"`
	IsLeaf     bool      `json:"leaf"`
	NSamples   int       `json:"n"`
	Impurity   float64   `json:"imp"`
}

// buildTask is a queue item for iterative tree construction.
type buildTask struct {
	nodeIdx int
	indices []int
	depth   int
}

// impurityFn is the signature for impurity calculators.
type impurityFn func(indices []int) float64

// bestSplit scans all features (up to maxFeats) for the split maximising gain.
// Returns feat index, threshold, and gain; feat == -1 means no valid split found.
func bestSplit(
	indices []int, xData []float64, nFeats, maxFeats, minLeaf int,
	parentImp float64, impFn impurityFn,
) (bestFeat int, bestThresh, bestGain float64) {
	bestFeat = -1
	n := len(indices)
	for f := 0; f < maxFeats; f++ {
		vals := make([]float64, n)
		for j, si := range indices {
			vals[j] = xData[si*nFeats+f]
		}
		sort.Float64s(vals)
		// deduplicate
		uniq := vals[:1:len(vals)]
		for k := 1; k < n; k++ {
			if vals[k] != vals[k-1] {
				uniq = append(uniq, vals[k])
			}
		}
		if len(uniq) < 2 {
			continue
		}
		for ti := 0; ti < len(uniq)-1; ti++ {
			thresh := (uniq[ti] + uniq[ti+1]) / 2.0
			var li, ri []int
			for _, si := range indices {
				if xData[si*nFeats+f] <= thresh {
					li = append(li, si)
				} else {
					ri = append(ri, si)
				}
			}
			if len(li) < minLeaf || len(ri) < minLeaf {
				continue
			}
			wL, wR := float64(len(li))/float64(n), float64(len(ri))/float64(n)
			gain := parentImp - wL*impFn(li) - wR*impFn(ri)
			if gain > bestGain {
				bestGain, bestFeat, bestThresh = gain, f, thresh
			}
		}
	}
	return
}

// featureImportances computes normalised impurity reduction from a node slice.
func featureImportances(nodes []node, nFeats int) []float64 {
	imp := make([]float64, nFeats)
	total := 0.0
	for _, nd := range nodes {
		if nd.IsLeaf {
			continue
		}
		left, right := nodes[nd.Left], nodes[nd.Right]
		d := float64(nd.NSamples)*nd.Impurity -
			float64(left.NSamples)*left.Impurity -
			float64(right.NSamples)*right.Impurity
		imp[nd.FeatureIdx] += d
		total += d
	}
	if total > 0 {
		for i := range imp {
			imp[i] /= total
		}
	}
	return imp
}

// traverse iteratively follows a sample from root to leaf, returning leaf index.
func traverse(nodes []node, xi []float64) int {
	cur := 0
	n := len(nodes)
	for cur >= 0 && cur < n && !nodes[cur].IsLeaf {
		nd := nodes[cur]
		if nd.FeatureIdx < 0 || nd.FeatureIdx >= len(xi) {
			return cur // malformed node — treat as leaf
		}
		if xi[nd.FeatureIdx] <= nd.Threshold {
			cur = nd.Left
		} else {
			cur = nd.Right
		}
		if cur < 0 || cur >= n {
			return 0 // out-of-bounds child — fall back to root
		}
	}
	if cur < 0 || cur >= n {
		return 0
	}
	return cur
}

// --- Classifier -----------------------------------------------------------

// DecisionTreeClassifier implements a CART-style decision tree for classification.
// Supported criteria: "gini" (default) and "entropy".
type DecisionTreeClassifier struct {
	Criterion       string // "gini" or "entropy"
	MaxDepth        int    // 0 = unlimited
	MinSamplesSplit int    // minimum samples required to split (default 2)
	MinSamplesLeaf  int    // minimum samples in a leaf (default 1)
	MaxFeatures     int    // 0 = all features
	ClassWeight     string // "" or "balanced"

	nodes   []node
	classes []float64
	nFeats  int
	fitted  bool
	mixin   base.ClassifierMixin
}

// NewDecisionTreeClassifier returns a classifier with default hyperparameters.
func NewDecisionTreeClassifier() *DecisionTreeClassifier {
	return &DecisionTreeClassifier{Criterion: "gini", MinSamplesSplit: 2, MinSamplesLeaf: 1}
}

func (dt *DecisionTreeClassifier) WithCriterion(c string) *DecisionTreeClassifier {
	dt.Criterion = c
	return dt
}
func (dt *DecisionTreeClassifier) WithMaxDepth(d int) *DecisionTreeClassifier {
	dt.MaxDepth = d
	return dt
}
func (dt *DecisionTreeClassifier) WithMinSamplesSplit(n int) *DecisionTreeClassifier {
	dt.MinSamplesSplit = n
	return dt
}
func (dt *DecisionTreeClassifier) WithMinSamplesLeaf(n int) *DecisionTreeClassifier {
	dt.MinSamplesLeaf = n
	return dt
}
func (dt *DecisionTreeClassifier) WithMaxFeatures(n int) *DecisionTreeClassifier {
	dt.MaxFeatures = n
	return dt
}
func (dt *DecisionTreeClassifier) WithClassWeight(cw string) *DecisionTreeClassifier {
	dt.ClassWeight = cw
	return dt
}

// Fit builds the decision tree from X (n×p) and class labels y (n,).
func (dt *DecisionTreeClassifier) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, y); err != nil {
		return err
	}
	shape := X.Shape()
	nSamples, nFeats := shape[0], shape[1]
	dt.nFeats = nFeats
	xData, yData := X.Data(), y.Data()

	// build class index
	classSet := make(map[float64]struct{})
	for _, v := range yData {
		classSet[v] = struct{}{}
	}
	dt.classes = make([]float64, 0, len(classSet))
	for c := range classSet {
		dt.classes = append(dt.classes, c)
	}
	sort.Float64s(dt.classes)
	nClasses := len(dt.classes)
	classIdx := make(map[float64]int, nClasses)
	for i, c := range dt.classes {
		classIdx[c] = i
	}

	// sample weights (balanced or uniform)
	sw := make([]float64, nSamples)
	for i := range sw {
		sw[i] = 1.0
	}
	if dt.ClassWeight == "balanced" {
		counts := make(map[float64]int)
		for _, v := range yData {
			counts[v]++
		}
		for i, v := range yData {
			sw[i] = float64(nSamples) / (float64(nClasses) * float64(counts[v]))
		}
	}

	maxFeats := nFeats
	if dt.MaxFeatures > 0 && dt.MaxFeatures < nFeats {
		maxFeats = dt.MaxFeatures
	}

	impFnFor := func(indices []int) float64 {
		return dt.impurity(indices, yData, classIdx, nClasses, sw)
	}
	leafVal := func(indices []int) []float64 {
		c := make([]float64, nClasses)
		for _, i := range indices {
			c[classIdx[yData[i]]] += sw[i]
		}
		return c
	}

	allIdx := make([]int, nSamples)
	for i := range allIdx {
		allIdx[i] = i
	}
	dt.nodes = make([]node, 1, 64)
	queue := []buildTask{{nodeIdx: 0, indices: allIdx, depth: 0}}

	for len(queue) > 0 {
		task := queue[0]
		queue = queue[1:]
		idx, indices, depth := task.nodeIdx, task.indices, task.depth
		n := len(indices)
		imp := impFnFor(indices)

		dt.nodes[idx] = node{
			NSamples: n, Impurity: imp, Left: -1, Right: -1,
			Value: leafVal(indices),
		}

		if imp == 0 || n < dt.MinSamplesSplit || (dt.MaxDepth > 0 && depth >= dt.MaxDepth) {
			dt.nodes[idx].IsLeaf = true
			continue
		}

		feat, thresh, gain := bestSplit(indices, xData, nFeats, maxFeats, dt.MinSamplesLeaf, imp, impFnFor)
		if feat < 0 || gain <= 0 {
			dt.nodes[idx].IsLeaf = true
			continue
		}

		var li, ri []int
		for _, si := range indices {
			if xData[si*nFeats+feat] <= thresh {
				li = append(li, si)
			} else {
				ri = append(ri, si)
			}
		}
		leftIdx, rightIdx := len(dt.nodes), len(dt.nodes)+1
		dt.nodes = append(dt.nodes, node{}, node{})
		dt.nodes[idx].FeatureIdx, dt.nodes[idx].Threshold = feat, thresh
		dt.nodes[idx].Left, dt.nodes[idx].Right = leftIdx, rightIdx

		queue = append(queue,
			buildTask{leftIdx, li, depth + 1},
			buildTask{rightIdx, ri, depth + 1},
		)
	}

	dt.fitted = true
	return nil
}

func (dt *DecisionTreeClassifier) impurity(indices []int, yData []float64, classIdx map[float64]int, nClasses int, sw []float64) float64 {
	counts := make([]float64, nClasses)
	total := 0.0
	for _, i := range indices {
		counts[classIdx[yData[i]]] += sw[i]
		total += sw[i]
	}
	// total > 0 guaranteed: indices always non-empty from split logic, weights ≥ 0
	if dt.Criterion == "entropy" {
		e := 0.0
		for _, c := range counts {
			if c > 0 {
				p := c / total
				e -= p * math.Log2(p)
			}
		}
		return e
	}
	// gini (default)
	g := 1.0
	for _, c := range counts {
		p := c / total
		g -= p * p
	}
	return g
}

// Predict returns the most probable class label for each sample.
func (dt *DecisionTreeClassifier) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !dt.fitted {
		return nil, &base.NotFittedError{Name: "DecisionTreeClassifier"}
	}
	nSamples := X.Shape()[0]
	xData := X.Data()
	preds := make([]float64, nSamples)
	for i := 0; i < nSamples; i++ {
		leaf := traverse(dt.nodes, xData[i*dt.nFeats:(i+1)*dt.nFeats])
		best, bestV := 0, dt.nodes[leaf].Value[0]
		for c, v := range dt.nodes[leaf].Value {
			if v > bestV {
				bestV, best = v, c
			}
		}
		preds[i] = dt.classes[best]
	}
	return numgo.NewNDArray([]int{nSamples}, preds), nil
}

// Score returns accuracy.
func (dt *DecisionTreeClassifier) Score(X, y *numgo.NDArray) (float64, error) {
	return dt.mixin.Score(dt, X, y)
}

// FeatureImportances returns normalized impurity reduction per feature.
func (dt *DecisionTreeClassifier) FeatureImportances() []float64 {
	return featureImportances(dt.nodes, dt.nFeats)
}

// GetParams returns hyperparameters as a map.
func (dt *DecisionTreeClassifier) GetParams() map[string]any {
	return map[string]any{
		"criterion": dt.Criterion, "max_depth": dt.MaxDepth,
		"min_samples_split": dt.MinSamplesSplit, "min_samples_leaf": dt.MinSamplesLeaf,
		"max_features": dt.MaxFeatures, "class_weight": dt.ClassWeight,
	}
}

// SetParams sets hyperparameters from a map. Returns an error for unknown criteria.
func (dt *DecisionTreeClassifier) SetParams(params map[string]any) error {
	if v, ok := params["criterion"]; ok {
		s, ok := v.(string)
		if !ok || (s != "gini" && s != "entropy") {
			return fmt.Errorf("tree: unknown classifier criterion %q; want \"gini\" or \"entropy\"", v)
		}
		dt.Criterion = s
	}
	if v, ok := params["max_depth"]; ok {
		if n, ok := v.(int); ok {
			dt.MaxDepth = n
		}
	}
	if v, ok := params["min_samples_split"]; ok {
		if n, ok := v.(int); ok {
			dt.MinSamplesSplit = n
		}
	}
	if v, ok := params["min_samples_leaf"]; ok {
		if n, ok := v.(int); ok {
			dt.MinSamplesLeaf = n
		}
	}
	if v, ok := params["max_features"]; ok {
		if n, ok := v.(int); ok {
			dt.MaxFeatures = n
		}
	}
	if v, ok := params["class_weight"]; ok {
		if s, ok := v.(string); ok {
			dt.ClassWeight = s
		}
	}
	return nil
}

type classifierState struct {
	Criterion       string    `json:"criterion"`
	MaxDepth        int       `json:"max_depth"`
	MinSamplesSplit int       `json:"min_samples_split"`
	MinSamplesLeaf  int       `json:"min_samples_leaf"`
	MaxFeatures     int       `json:"max_features"`
	ClassWeight     string    `json:"class_weight"`
	Classes         []float64 `json:"classes"`
	NFeats          int       `json:"n_feats"`
	Nodes           []node    `json:"nodes"`
	Fitted          bool      `json:"fitted"`
}

// MarshalJSON serializes the fitted classifier.
func (dt *DecisionTreeClassifier) MarshalJSON() ([]byte, error) {
	return json.Marshal(classifierState{
		Criterion: dt.Criterion, MaxDepth: dt.MaxDepth,
		MinSamplesSplit: dt.MinSamplesSplit, MinSamplesLeaf: dt.MinSamplesLeaf,
		MaxFeatures: dt.MaxFeatures, ClassWeight: dt.ClassWeight,
		Classes: dt.classes, NFeats: dt.nFeats, Nodes: dt.nodes, Fitted: dt.fitted,
	})
}

// UnmarshalJSON deserializes the classifier.
func (dt *DecisionTreeClassifier) UnmarshalJSON(data []byte) error {
	var s classifierState
	if err := json.Unmarshal(data, &s); err != nil {
		return err
	}
	dt.Criterion, dt.MaxDepth = s.Criterion, s.MaxDepth
	dt.MinSamplesSplit, dt.MinSamplesLeaf = s.MinSamplesSplit, s.MinSamplesLeaf
	dt.MaxFeatures, dt.ClassWeight = s.MaxFeatures, s.ClassWeight
	dt.classes, dt.nFeats, dt.nodes, dt.fitted = s.Classes, s.NFeats, s.Nodes, s.Fitted
	return nil
}

// --- Regressor -----------------------------------------------------------

// DecisionTreeRegressor implements a CART-style decision tree for regression.
// Supported criteria: "mse" (default) and "mae".
type DecisionTreeRegressor struct {
	Criterion       string // "mse" or "mae"
	MaxDepth        int
	MinSamplesSplit int
	MinSamplesLeaf  int
	MaxFeatures     int

	nodes  []node
	nFeats int
	fitted bool
	mixin  base.RegressorMixin
}

// NewDecisionTreeRegressor returns a regressor with default hyperparameters.
func NewDecisionTreeRegressor() *DecisionTreeRegressor {
	return &DecisionTreeRegressor{Criterion: "mse", MinSamplesSplit: 2, MinSamplesLeaf: 1}
}

func (dt *DecisionTreeRegressor) WithCriterion(c string) *DecisionTreeRegressor {
	dt.Criterion = c
	return dt
}
func (dt *DecisionTreeRegressor) WithMaxDepth(d int) *DecisionTreeRegressor {
	dt.MaxDepth = d
	return dt
}
func (dt *DecisionTreeRegressor) WithMinSamplesSplit(n int) *DecisionTreeRegressor {
	dt.MinSamplesSplit = n
	return dt
}
func (dt *DecisionTreeRegressor) WithMinSamplesLeaf(n int) *DecisionTreeRegressor {
	dt.MinSamplesLeaf = n
	return dt
}
func (dt *DecisionTreeRegressor) WithMaxFeatures(n int) *DecisionTreeRegressor {
	dt.MaxFeatures = n
	return dt
}

// Fit builds the regression tree from X (n×p) and targets y (n,).
func (dt *DecisionTreeRegressor) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, y); err != nil {
		return err
	}
	shape := X.Shape()
	nSamples, nFeats := shape[0], shape[1]
	dt.nFeats = nFeats
	xData, yData := X.Data(), y.Data()

	impFnFor := func(indices []int) float64 { return dt.impurity(indices, yData) }
	leafVal := func(indices []int) []float64 {
		s := 0.0
		for _, i := range indices {
			s += yData[i]
		}
		return []float64{s / float64(len(indices))}
	}

	maxFeats := nFeats
	if dt.MaxFeatures > 0 && dt.MaxFeatures < nFeats {
		maxFeats = dt.MaxFeatures
	}

	allIdx := make([]int, nSamples)
	for i := range allIdx {
		allIdx[i] = i
	}
	dt.nodes = make([]node, 1, 64)
	queue := []buildTask{{nodeIdx: 0, indices: allIdx, depth: 0}}

	for len(queue) > 0 {
		task := queue[0]
		queue = queue[1:]
		idx, indices, depth := task.nodeIdx, task.indices, task.depth
		n := len(indices)
		imp := impFnFor(indices)

		dt.nodes[idx] = node{
			NSamples: n, Impurity: imp, Left: -1, Right: -1,
			Value: leafVal(indices),
		}

		if imp < 1e-15 || n < dt.MinSamplesSplit || (dt.MaxDepth > 0 && depth >= dt.MaxDepth) {
			dt.nodes[idx].IsLeaf = true
			continue
		}

		feat, thresh, gain := bestSplit(indices, xData, nFeats, maxFeats, dt.MinSamplesLeaf, imp, impFnFor)
		if feat < 0 || gain <= 0 {
			dt.nodes[idx].IsLeaf = true
			continue
		}

		var li, ri []int
		for _, si := range indices {
			if xData[si*nFeats+feat] <= thresh {
				li = append(li, si)
			} else {
				ri = append(ri, si)
			}
		}
		leftIdx, rightIdx := len(dt.nodes), len(dt.nodes)+1
		dt.nodes = append(dt.nodes, node{}, node{})
		dt.nodes[idx].FeatureIdx, dt.nodes[idx].Threshold = feat, thresh
		dt.nodes[idx].Left, dt.nodes[idx].Right = leftIdx, rightIdx

		queue = append(queue,
			buildTask{leftIdx, li, depth + 1},
			buildTask{rightIdx, ri, depth + 1},
		)
	}

	dt.fitted = true
	return nil
}

func (dt *DecisionTreeRegressor) impurity(indices []int, yData []float64) float64 {
	// indices always non-empty from split logic
	n := len(indices)
	if dt.Criterion == "mae" {
		vals := make([]float64, n)
		for j, i := range indices {
			vals[j] = yData[i]
		}
		sort.Float64s(vals)
		var med float64
		if n%2 == 1 {
			med = vals[n/2]
		} else {
			med = (vals[n/2-1] + vals[n/2]) / 2.0
		}
		mae := 0.0
		for _, v := range vals {
			mae += math.Abs(v - med)
		}
		return mae / float64(n)
	}
	// mse (default): variance
	mean := 0.0
	for _, i := range indices {
		mean += yData[i]
	}
	mean /= float64(n)
	v := 0.0
	for _, i := range indices {
		d := yData[i] - mean
		v += d * d
	}
	return v / float64(n)
}

// Predict returns the predicted value for each sample.
func (dt *DecisionTreeRegressor) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !dt.fitted {
		return nil, &base.NotFittedError{Name: "DecisionTreeRegressor"}
	}
	nSamples := X.Shape()[0]
	xData := X.Data()
	preds := make([]float64, nSamples)
	for i := 0; i < nSamples; i++ {
		leaf := traverse(dt.nodes, xData[i*dt.nFeats:(i+1)*dt.nFeats])
		preds[i] = dt.nodes[leaf].Value[0]
	}
	return numgo.NewNDArray([]int{nSamples}, preds), nil
}

// Score returns R².
func (dt *DecisionTreeRegressor) Score(X, y *numgo.NDArray) (float64, error) {
	return dt.mixin.Score(dt, X, y)
}

// FeatureImportances returns normalized impurity reduction per feature.
func (dt *DecisionTreeRegressor) FeatureImportances() []float64 {
	return featureImportances(dt.nodes, dt.nFeats)
}

// GetParams returns hyperparameters as a map.
func (dt *DecisionTreeRegressor) GetParams() map[string]any {
	return map[string]any{
		"criterion": dt.Criterion, "max_depth": dt.MaxDepth,
		"min_samples_split": dt.MinSamplesSplit, "min_samples_leaf": dt.MinSamplesLeaf,
		"max_features": dt.MaxFeatures,
	}
}

// SetParams sets hyperparameters from a map. Returns an error for unknown criteria.
func (dt *DecisionTreeRegressor) SetParams(params map[string]any) error {
	if v, ok := params["criterion"]; ok {
		s, ok := v.(string)
		if !ok || (s != "mse" && s != "mae") {
			return fmt.Errorf("tree: unknown regressor criterion %q; want \"mse\" or \"mae\"", v)
		}
		dt.Criterion = s
	}
	if v, ok := params["max_depth"]; ok {
		if n, ok := v.(int); ok {
			dt.MaxDepth = n
		}
	}
	if v, ok := params["min_samples_split"]; ok {
		if n, ok := v.(int); ok {
			dt.MinSamplesSplit = n
		}
	}
	if v, ok := params["min_samples_leaf"]; ok {
		if n, ok := v.(int); ok {
			dt.MinSamplesLeaf = n
		}
	}
	if v, ok := params["max_features"]; ok {
		if n, ok := v.(int); ok {
			dt.MaxFeatures = n
		}
	}
	return nil
}

type regressorState struct {
	Criterion       string `json:"criterion"`
	MaxDepth        int    `json:"max_depth"`
	MinSamplesSplit int    `json:"min_samples_split"`
	MinSamplesLeaf  int    `json:"min_samples_leaf"`
	MaxFeatures     int    `json:"max_features"`
	NFeats          int    `json:"n_feats"`
	Nodes           []node `json:"nodes"`
	Fitted          bool   `json:"fitted"`
}

// MarshalJSON serializes the fitted regressor.
func (dt *DecisionTreeRegressor) MarshalJSON() ([]byte, error) {
	return json.Marshal(regressorState{
		Criterion: dt.Criterion, MaxDepth: dt.MaxDepth,
		MinSamplesSplit: dt.MinSamplesSplit, MinSamplesLeaf: dt.MinSamplesLeaf,
		MaxFeatures: dt.MaxFeatures, NFeats: dt.nFeats, Nodes: dt.nodes, Fitted: dt.fitted,
	})
}

// UnmarshalJSON deserializes the regressor.
func (dt *DecisionTreeRegressor) UnmarshalJSON(data []byte) error {
	var s regressorState
	if err := json.Unmarshal(data, &s); err != nil {
		return err
	}
	dt.Criterion, dt.MaxDepth = s.Criterion, s.MaxDepth
	dt.MinSamplesSplit, dt.MinSamplesLeaf = s.MinSamplesSplit, s.MinSamplesLeaf
	dt.MaxFeatures, dt.nFeats = s.MaxFeatures, s.NFeats
	dt.nodes, dt.fitted = s.Nodes, s.Fitted
	return nil
}

// --- Interface assertions ---

var _ base.Estimator = (*DecisionTreeClassifier)(nil)
var _ base.Predictor = (*DecisionTreeClassifier)(nil)
var _ base.Scorer = (*DecisionTreeClassifier)(nil)

var _ base.Estimator = (*DecisionTreeRegressor)(nil)
var _ base.Predictor = (*DecisionTreeRegressor)(nil)
var _ base.Scorer = (*DecisionTreeRegressor)(nil)
