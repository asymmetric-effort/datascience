// Package naive_bayes provides Naive Bayes classifiers.
package naive_bayes

import (
	"encoding/json"
	"math"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// GaussianNB implements Gaussian Naive Bayes.
type GaussianNB struct {
	VarSmoothing float64

	classPrior []float64   // log prior per class
	theta      [][]float64 // per-class feature means (n_classes × n_features)
	sigma      [][]float64 // per-class feature variances
	classes    []float64
	fitted     bool
}

func NewGaussianNB() *GaussianNB {
	return &GaussianNB{VarSmoothing: 1e-9}
}

func (g *GaussianNB) WithVarSmoothing(v float64) *GaussianNB { g.VarSmoothing = v; return g }

func (g *GaussianNB) Fit(X, y *numgo.NDArray) error {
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
	g.classes = make([]float64, 0, len(classSet))
	for c := range classSet {
		g.classes = append(g.classes, c)
	}
	sort.Float64s(g.classes)
	nClasses := len(g.classes)

	g.classPrior = make([]float64, nClasses)
	g.theta = make([][]float64, nClasses)
	g.sigma = make([][]float64, nClasses)

	for ci, c := range g.classes {
		var indices []int
		for i := 0; i < n; i++ {
			if yd[i] == c {
				indices = append(indices, i)
			}
		}
		nc := float64(len(indices))
		g.classPrior[ci] = math.Log(nc / float64(n))

		// Mean
		g.theta[ci] = make([]float64, p)
		for _, idx := range indices {
			for j := 0; j < p; j++ {
				g.theta[ci][j] += xd[idx*p+j]
			}
		}
		for j := range g.theta[ci] {
			g.theta[ci][j] /= nc
		}

		// Variance
		g.sigma[ci] = make([]float64, p)
		for _, idx := range indices {
			for j := 0; j < p; j++ {
				d := xd[idx*p+j] - g.theta[ci][j]
				g.sigma[ci][j] += d * d
			}
		}
		for j := range g.sigma[ci] {
			g.sigma[ci][j] = g.sigma[ci][j]/nc + g.VarSmoothing
		}
	}

	g.fitted = true
	return nil
}

func (g *GaussianNB) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !g.fitted {
		return nil, &base.NotFittedError{Name: "GaussianNB"}
	}
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	xd := X.Data()
	preds := make([]float64, n)

	for i := 0; i < n; i++ {
		bestClass, bestLogProb := 0, math.Inf(-1)
		for ci := range g.classes {
			logProb := g.classPrior[ci]
			for j := 0; j < p; j++ {
				x := xd[i*p+j]
				mu := g.theta[ci][j]
				sig2 := g.sigma[ci][j]
				logProb += -0.5*math.Log(2*math.Pi*sig2) - 0.5*(x-mu)*(x-mu)/sig2
			}
			if logProb > bestLogProb {
				bestLogProb = logProb
				bestClass = ci
			}
		}
		preds[i] = g.classes[bestClass]
	}
	return numgo.NewNDArray([]int{n}, preds), nil
}

func (g *GaussianNB) PredictProbability(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !g.fitted {
		return nil, &base.NotFittedError{Name: "GaussianNB"}
	}
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	xd := X.Data()
	nClasses := len(g.classes)
	probs := make([]float64, n*nClasses)

	for i := 0; i < n; i++ {
		logProbs := make([]float64, nClasses)
		maxLP := math.Inf(-1)
		for ci := range g.classes {
			lp := g.classPrior[ci]
			for j := 0; j < p; j++ {
				x := xd[i*p+j]
				mu := g.theta[ci][j]
				sig2 := g.sigma[ci][j]
				lp += -0.5*math.Log(2*math.Pi*sig2) - 0.5*(x-mu)*(x-mu)/sig2
			}
			logProbs[ci] = lp
			if lp > maxLP {
				maxLP = lp
			}
		}
		// Softmax
		sum := 0.0
		for ci := range logProbs {
			probs[i*nClasses+ci] = math.Exp(logProbs[ci] - maxLP)
			sum += probs[i*nClasses+ci]
		}
		for ci := range logProbs {
			probs[i*nClasses+ci] /= sum
		}
	}
	return numgo.NewNDArray([]int{n, nClasses}, probs), nil
}

func (g *GaussianNB) Score(X, y *numgo.NDArray) (float64, error) {
	return (base.ClassifierMixin{}).Score(g, X, y)
}

func (g *GaussianNB) Theta() [][]float64 { return g.theta }
func (g *GaussianNB) Sigma() [][]float64 { return g.sigma }
func (g *GaussianNB) Classes() []float64 { return g.classes }

func (g *GaussianNB) GetParams() map[string]any {
	return map[string]any{"var_smoothing": g.VarSmoothing}
}

func (g *GaussianNB) SetParams(params map[string]any) error {
	if v, ok := params["var_smoothing"]; ok {
		if f, ok := v.(float64); ok {
			g.VarSmoothing = f
		}
	}
	return nil
}

func (g *GaussianNB) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		VarSmoothing float64     `json:"var_smoothing"`
		ClassPrior   []float64   `json:"class_prior"`
		Theta        [][]float64 `json:"theta"`
		Sigma        [][]float64 `json:"sigma"`
		Classes      []float64   `json:"classes"`
		Fitted       bool        `json:"fitted"`
	}{g.VarSmoothing, g.classPrior, g.theta, g.sigma, g.classes, g.fitted})
}

func (g *GaussianNB) UnmarshalJSON(data []byte) error {
	var aux struct {
		VarSmoothing float64     `json:"var_smoothing"`
		ClassPrior   []float64   `json:"class_prior"`
		Theta        [][]float64 `json:"theta"`
		Sigma        [][]float64 `json:"sigma"`
		Classes      []float64   `json:"classes"`
		Fitted       bool        `json:"fitted"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	g.VarSmoothing = aux.VarSmoothing
	g.classPrior = aux.ClassPrior
	g.theta = aux.Theta
	g.sigma = aux.Sigma
	g.classes = aux.Classes
	g.fitted = aux.Fitted
	return nil
}

// --- MultinomialNB ---

type MultinomialNB struct {
	Alpha float64 // Laplace smoothing

	classPrior     []float64
	featureLogProb [][]float64 // (n_classes, n_features)
	classes        []float64
	fitted         bool
}

func NewMultinomialNB() *MultinomialNB {
	return &MultinomialNB{Alpha: 1.0}
}

func (m *MultinomialNB) WithAlpha(a float64) *MultinomialNB { m.Alpha = a; return m }

func (m *MultinomialNB) Fit(X, y *numgo.NDArray) error {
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
	m.classes = make([]float64, 0, len(classSet))
	for c := range classSet {
		m.classes = append(m.classes, c)
	}
	sort.Float64s(m.classes)
	nClasses := len(m.classes)

	m.classPrior = make([]float64, nClasses)
	m.featureLogProb = make([][]float64, nClasses)

	for ci, c := range m.classes {
		featureCount := make([]float64, p)
		classCount := 0
		for i := 0; i < n; i++ {
			if yd[i] == c {
				classCount++
				for j := 0; j < p; j++ {
					featureCount[j] += xd[i*p+j]
				}
			}
		}
		m.classPrior[ci] = math.Log(float64(classCount) / float64(n))

		totalCount := 0.0
		for _, fc := range featureCount {
			totalCount += fc
		}
		m.featureLogProb[ci] = make([]float64, p)
		for j := 0; j < p; j++ {
			m.featureLogProb[ci][j] = math.Log((featureCount[j] + m.Alpha) / (totalCount + m.Alpha*float64(p)))
		}
	}

	m.fitted = true
	return nil
}

func (m *MultinomialNB) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !m.fitted {
		return nil, &base.NotFittedError{Name: "MultinomialNB"}
	}
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	xd := X.Data()
	preds := make([]float64, n)

	for i := 0; i < n; i++ {
		bestClass, bestLP := 0, math.Inf(-1)
		for ci := range m.classes {
			lp := m.classPrior[ci]
			for j := 0; j < p; j++ {
				lp += xd[i*p+j] * m.featureLogProb[ci][j]
			}
			if lp > bestLP {
				bestLP = lp
				bestClass = ci
			}
		}
		preds[i] = m.classes[bestClass]
	}
	return numgo.NewNDArray([]int{n}, preds), nil
}

func (m *MultinomialNB) Score(X, y *numgo.NDArray) (float64, error) {
	return (base.ClassifierMixin{}).Score(m, X, y)
}

func (m *MultinomialNB) FeatureLogProb() [][]float64 { return m.featureLogProb }
func (m *MultinomialNB) Classes() []float64          { return m.classes }

func (m *MultinomialNB) GetParams() map[string]any {
	return map[string]any{"alpha": m.Alpha}
}

func (m *MultinomialNB) SetParams(params map[string]any) error {
	if v, ok := params["alpha"]; ok {
		if f, ok := v.(float64); ok {
			m.Alpha = f
		}
	}
	return nil
}

func (m *MultinomialNB) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Alpha          float64     `json:"alpha"`
		ClassPrior     []float64   `json:"class_prior"`
		FeatureLogProb [][]float64 `json:"feature_log_prob"`
		Classes        []float64   `json:"classes"`
		Fitted         bool        `json:"fitted"`
	}{m.Alpha, m.classPrior, m.featureLogProb, m.classes, m.fitted})
}

func (m *MultinomialNB) UnmarshalJSON(data []byte) error {
	var aux struct {
		Alpha          float64     `json:"alpha"`
		ClassPrior     []float64   `json:"class_prior"`
		FeatureLogProb [][]float64 `json:"feature_log_prob"`
		Classes        []float64   `json:"classes"`
		Fitted         bool        `json:"fitted"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	m.Alpha = aux.Alpha
	m.classPrior = aux.ClassPrior
	m.featureLogProb = aux.FeatureLogProb
	m.classes = aux.Classes
	m.fitted = aux.Fitted
	return nil
}

// --- BernoulliNB ---

type BernoulliNB struct {
	Alpha    float64
	Binarize float64 // threshold for binarizing features (0 = already binary)

	classPrior     []float64
	featureLogProb [][]float64
	classes        []float64
	fitted         bool
}

func NewBernoulliNB() *BernoulliNB {
	return &BernoulliNB{Alpha: 1.0, Binarize: 0.5}
}

func (b *BernoulliNB) WithAlpha(a float64) *BernoulliNB    { b.Alpha = a; return b }
func (b *BernoulliNB) WithBinarize(t float64) *BernoulliNB { b.Binarize = t; return b }

func (b *BernoulliNB) Fit(X, y *numgo.NDArray) error {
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
	b.classes = make([]float64, 0, len(classSet))
	for c := range classSet {
		b.classes = append(b.classes, c)
	}
	sort.Float64s(b.classes)
	nClasses := len(b.classes)

	b.classPrior = make([]float64, nClasses)
	b.featureLogProb = make([][]float64, nClasses)

	for ci, c := range b.classes {
		featureCount := make([]float64, p)
		classCount := 0
		for i := 0; i < n; i++ {
			if yd[i] == c {
				classCount++
				for j := 0; j < p; j++ {
					if xd[i*p+j] >= b.Binarize {
						featureCount[j]++
					}
				}
			}
		}
		b.classPrior[ci] = math.Log(float64(classCount) / float64(n))

		nc := float64(classCount)
		b.featureLogProb[ci] = make([]float64, p*2) // [p]logP(1) + [p]logP(0)
		for j := 0; j < p; j++ {
			prob1 := (featureCount[j] + b.Alpha) / (nc + 2*b.Alpha)
			b.featureLogProb[ci][j] = math.Log(prob1)
			b.featureLogProb[ci][p+j] = math.Log(1 - prob1)
		}
	}

	b.fitted = true
	return nil
}

func (b *BernoulliNB) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !b.fitted {
		return nil, &base.NotFittedError{Name: "BernoulliNB"}
	}
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	xd := X.Data()
	preds := make([]float64, n)

	for i := 0; i < n; i++ {
		bestClass, bestLP := 0, math.Inf(-1)
		for ci := range b.classes {
			lp := b.classPrior[ci]
			for j := 0; j < p; j++ {
				if xd[i*p+j] >= b.Binarize {
					lp += b.featureLogProb[ci][j]
				} else {
					lp += b.featureLogProb[ci][p+j]
				}
			}
			if lp > bestLP {
				bestLP = lp
				bestClass = ci
			}
		}
		preds[i] = b.classes[bestClass]
	}
	return numgo.NewNDArray([]int{n}, preds), nil
}

func (b *BernoulliNB) Score(X, y *numgo.NDArray) (float64, error) {
	return (base.ClassifierMixin{}).Score(b, X, y)
}

func (b *BernoulliNB) GetParams() map[string]any {
	return map[string]any{"alpha": b.Alpha, "binarize": b.Binarize}
}

func (b *BernoulliNB) SetParams(params map[string]any) error {
	if v, ok := params["alpha"]; ok {
		if f, ok := v.(float64); ok {
			b.Alpha = f
		}
	}
	if v, ok := params["binarize"]; ok {
		if f, ok := v.(float64); ok {
			b.Binarize = f
		}
	}
	return nil
}

func (b *BernoulliNB) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Alpha          float64     `json:"alpha"`
		Binarize       float64     `json:"binarize"`
		ClassPrior     []float64   `json:"class_prior"`
		FeatureLogProb [][]float64 `json:"feature_log_prob"`
		Classes        []float64   `json:"classes"`
		Fitted         bool        `json:"fitted"`
	}{b.Alpha, b.Binarize, b.classPrior, b.featureLogProb, b.classes, b.fitted})
}

func (b *BernoulliNB) UnmarshalJSON(data []byte) error {
	var aux struct {
		Alpha          float64     `json:"alpha"`
		Binarize       float64     `json:"binarize"`
		ClassPrior     []float64   `json:"class_prior"`
		FeatureLogProb [][]float64 `json:"feature_log_prob"`
		Classes        []float64   `json:"classes"`
		Fitted         bool        `json:"fitted"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	b.Alpha = aux.Alpha
	b.Binarize = aux.Binarize
	b.classPrior = aux.ClassPrior
	b.featureLogProb = aux.FeatureLogProb
	b.classes = aux.Classes
	b.fitted = aux.Fitted
	return nil
}

var _ base.Estimator = (*GaussianNB)(nil)
var _ base.Predictor = (*GaussianNB)(nil)
var _ base.Scorer = (*GaussianNB)(nil)
var _ base.ProbabilisticClassifier = (*GaussianNB)(nil)
var _ base.Estimator = (*MultinomialNB)(nil)
var _ base.Predictor = (*MultinomialNB)(nil)
var _ base.Scorer = (*MultinomialNB)(nil)
var _ base.Estimator = (*BernoulliNB)(nil)
var _ base.Predictor = (*BernoulliNB)(nil)
var _ base.Scorer = (*BernoulliNB)(nil)
