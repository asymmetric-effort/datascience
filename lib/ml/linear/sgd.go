package linear

import (
	"encoding/json"
	"math"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// SGDClassifier implements stochastic gradient descent for classification.
type SGDClassifier struct {
	Loss         string  // "hinge", "log_loss", "modified_huber"
	Penalty      string  // "l2", "l1", "elasticnet", "none"
	Alpha        float64 // regularization strength
	L1Ratio      float64 // for elasticnet
	MaxIter      int
	LearningRate string  // "constant", "optimal", "invscaling"
	Eta0         float64 // initial learning rate
	PowerT       float64 // exponent for invscaling
	ClassWeight  string  // "" or "balanced"
	RandomState  int64

	coef      [][]float64 // (n_classes_or_1, n_features)
	intercept []float64
	classes   []float64
	t         float64 // iteration counter for learning rate schedule
	fitted    bool
}

func NewSGDClassifier() *SGDClassifier {
	return &SGDClassifier{
		Loss:         "hinge",
		Penalty:      "l2",
		Alpha:        0.0001,
		L1Ratio:      0.15,
		MaxIter:      1000,
		LearningRate: "optimal",
		Eta0:         0.01,
		PowerT:       0.5,
		RandomState:  42,
	}
}

func (s *SGDClassifier) WithLoss(l string) *SGDClassifier          { s.Loss = l; return s }
func (s *SGDClassifier) WithPenalty(p string) *SGDClassifier       { s.Penalty = p; return s }
func (s *SGDClassifier) WithAlpha(a float64) *SGDClassifier        { s.Alpha = a; return s }
func (s *SGDClassifier) WithMaxIter(n int) *SGDClassifier          { s.MaxIter = n; return s }
func (s *SGDClassifier) WithLearningRate(lr string) *SGDClassifier { s.LearningRate = lr; return s }
func (s *SGDClassifier) WithEta0(e float64) *SGDClassifier         { s.Eta0 = e; return s }
func (s *SGDClassifier) WithClassWeight(cw string) *SGDClassifier  { s.ClassWeight = cw; return s }
func (s *SGDClassifier) WithRandomState(rs int64) *SGDClassifier   { s.RandomState = rs; return s }

func (s *SGDClassifier) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, y); err != nil {
		return err
	}
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	yd := y.Data()

	classSet := make(map[float64]bool)
	for _, v := range yd {
		classSet[v] = true
	}
	s.classes = make([]float64, 0, len(classSet))
	for c := range classSet {
		s.classes = append(s.classes, c)
	}
	sort.Float64s(s.classes)

	sampleWeights := computeWeights(yd, s.classes, s.ClassWeight, n)

	if len(s.classes) == 2 {
		w, b := s.fitBinarySGD(X.Data(), yd, sampleWeights, n, p, s.classes[1])
		s.coef = [][]float64{w}
		s.intercept = []float64{b}
	} else {
		s.coef = make([][]float64, len(s.classes))
		s.intercept = make([]float64, len(s.classes))
		for ci, c := range s.classes {
			w, b := s.fitBinarySGD(X.Data(), yd, sampleWeights, n, p, c)
			s.coef[ci] = w
			s.intercept[ci] = b
		}
	}
	s.fitted = true
	return nil
}

func (s *SGDClassifier) fitBinarySGD(xd, yd, sw []float64, n, p int, posClass float64) ([]float64, float64) {
	w := make([]float64, p)
	b := 0.0
	s.t = 1.0
	rng := uint64(s.RandomState)

	for epoch := 0; epoch < s.MaxIter; epoch++ {
		indices := permutation(n, &rng)
		for _, idx := range indices {
			xi := xd[idx*p : (idx+1)*p]
			yi := -1.0
			if yd[idx] == posClass {
				yi = 1.0
			}
			eta := s.getLearningRate()
			s.t++

			// Compute decision value
			decision := b
			for j := 0; j < p; j++ {
				decision += w[j] * xi[j]
			}

			// Gradient based on loss
			var dloss float64
			switch s.Loss {
			case "log_loss":
				p1 := sigmoid(yi * decision)
				dloss = -yi * (1 - p1)
			case "modified_huber":
				z := yi * decision
				if z >= 1 {
					dloss = 0
				} else if z <= -1 {
					dloss = -4 * yi
				} else {
					dloss = -2 * (1 - z) * yi
				}
			default: // hinge
				if yi*decision < 1 {
					dloss = -yi
				} else {
					dloss = 0
				}
			}

			dloss *= sw[idx]

			// Update weights
			for j := 0; j < p; j++ {
				grad := dloss*xi[j] + s.penaltyGrad(w[j])
				w[j] -= eta * grad
			}
			b -= eta * dloss
		}
	}
	return w, b
}

func (s *SGDClassifier) penaltyGrad(wj float64) float64 {
	switch s.Penalty {
	case "l1":
		return s.Alpha * sign(wj)
	case "elasticnet":
		return s.Alpha * (s.L1Ratio*sign(wj) + (1-s.L1Ratio)*wj)
	case "none":
		return 0
	default: // l2
		return s.Alpha * wj
	}
}

func (s *SGDClassifier) getLearningRate() float64 {
	switch s.LearningRate {
	case "constant":
		return s.Eta0
	case "invscaling":
		return s.Eta0 / math.Pow(s.t, s.PowerT)
	default: // optimal
		denom := s.Alpha * s.t
		if denom < 1e-15 {
			denom = 1e-15
		}
		return 1.0 / denom
	}
}

func (s *SGDClassifier) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !s.fitted {
		return nil, &base.NotFittedError{Name: "SGDClassifier"}
	}
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	xd := X.Data()
	preds := make([]float64, n)

	if len(s.classes) == 2 {
		for i := 0; i < n; i++ {
			d := s.intercept[0]
			for j := 0; j < p; j++ {
				d += s.coef[0][j] * xd[i*p+j]
			}
			if d >= 0 {
				preds[i] = s.classes[1]
			} else {
				preds[i] = s.classes[0]
			}
		}
	} else {
		for i := 0; i < n; i++ {
			bestClass, bestScore := 0, math.Inf(-1)
			for ci := range s.classes {
				d := s.intercept[ci]
				for j := 0; j < p; j++ {
					d += s.coef[ci][j] * xd[i*p+j]
				}
				if d > bestScore {
					bestScore = d
					bestClass = ci
				}
			}
			preds[i] = s.classes[bestClass]
		}
	}
	return numgo.NewNDArray([]int{n}, preds), nil
}

func (s *SGDClassifier) PartialFit(X, y *numgo.NDArray, classes []float64) error {
	if !s.fitted {
		if classes == nil {
			classSet := make(map[float64]bool)
			for _, v := range y.Data() {
				classSet[v] = true
			}
			s.classes = make([]float64, 0, len(classSet))
			for c := range classSet {
				s.classes = append(s.classes, c)
			}
			sort.Float64s(s.classes)
		} else {
			s.classes = classes
		}
		p := X.Shape()[1]
		if len(s.classes) == 2 {
			s.coef = [][]float64{make([]float64, p)}
			s.intercept = []float64{0}
		} else {
			s.coef = make([][]float64, len(s.classes))
			s.intercept = make([]float64, len(s.classes))
			for ci := range s.classes {
				s.coef[ci] = make([]float64, p)
			}
		}
		s.t = 1.0
		s.fitted = true
	}

	n, p := X.Shape()[0], X.Shape()[1]
	xd, yd := X.Data(), y.Data()
	sw := computeWeights(yd, s.classes, s.ClassWeight, n)

	if len(s.classes) == 2 {
		s.partialFitBinary(xd, yd, sw, n, p, s.classes[1], 0)
	} else {
		for ci, c := range s.classes {
			s.partialFitBinary(xd, yd, sw, n, p, c, ci)
		}
	}
	return nil
}

func (s *SGDClassifier) partialFitBinary(xd, yd, sw []float64, n, p int, posClass float64, ci int) {
	rng := uint64(s.RandomState + int64(s.t))
	indices := permutation(n, &rng)
	for _, idx := range indices {
		xi := xd[idx*p : (idx+1)*p]
		yi := -1.0
		if yd[idx] == posClass {
			yi = 1.0
		}
		eta := s.getLearningRate()
		s.t++

		decision := s.intercept[ci]
		for j := 0; j < p; j++ {
			decision += s.coef[ci][j] * xi[j]
		}

		var dloss float64
		switch s.Loss {
		case "log_loss":
			dloss = -yi * (1 - sigmoid(yi*decision))
		case "modified_huber":
			z := yi * decision
			if z >= 1 {
				dloss = 0
			} else if z <= -1 {
				dloss = -4 * yi
			} else {
				dloss = -2 * (1 - z) * yi
			}
		default:
			if yi*decision < 1 {
				dloss = -yi
			} else {
				dloss = 0
			}
		}
		dloss *= sw[idx]

		for j := 0; j < p; j++ {
			s.coef[ci][j] -= eta * (dloss*xi[j] + s.penaltyGrad(s.coef[ci][j]))
		}
		s.intercept[ci] -= eta * dloss
	}
}

func (s *SGDClassifier) Score(X, y *numgo.NDArray) (float64, error) {
	return (base.ClassifierMixin{}).Score(s, X, y)
}

func (s *SGDClassifier) GetParams() map[string]any {
	return map[string]any{
		"loss": s.Loss, "penalty": s.Penalty, "alpha": s.Alpha,
		"max_iter": s.MaxIter, "learning_rate": s.LearningRate,
		"eta0": s.Eta0, "class_weight": s.ClassWeight,
	}
}

func (s *SGDClassifier) SetParams(params map[string]any) error {
	if v, ok := params["loss"]; ok {
		if str, ok := v.(string); ok {
			s.Loss = str
		}
	}
	if v, ok := params["alpha"]; ok {
		if f, ok := v.(float64); ok {
			s.Alpha = f
		}
	}
	return nil
}

func (s *SGDClassifier) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Loss      string      `json:"loss"`
		Penalty   string      `json:"penalty"`
		Alpha     float64     `json:"alpha"`
		Coef      [][]float64 `json:"coef"`
		Intercept []float64   `json:"intercept"`
		Classes   []float64   `json:"classes"`
		T         float64     `json:"t"`
		Fitted    bool        `json:"fitted"`
	}{s.Loss, s.Penalty, s.Alpha, s.coef, s.intercept, s.classes, s.t, s.fitted})
}

func (s *SGDClassifier) UnmarshalJSON(data []byte) error {
	var aux struct {
		Loss      string      `json:"loss"`
		Penalty   string      `json:"penalty"`
		Alpha     float64     `json:"alpha"`
		Coef      [][]float64 `json:"coef"`
		Intercept []float64   `json:"intercept"`
		Classes   []float64   `json:"classes"`
		T         float64     `json:"t"`
		Fitted    bool        `json:"fitted"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	s.Loss = aux.Loss
	s.Penalty = aux.Penalty
	s.Alpha = aux.Alpha
	s.coef = aux.Coef
	s.intercept = aux.Intercept
	s.classes = aux.Classes
	s.t = aux.T
	s.fitted = aux.Fitted
	return nil
}

// --- SGDRegressor ---

// SGDRegressor implements stochastic gradient descent for regression.
type SGDRegressor struct {
	Loss         string // "squared_error", "huber", "epsilon_insensitive"
	Penalty      string // "l2", "l1", "elasticnet", "none"
	Alpha        float64
	L1Ratio      float64
	MaxIter      int
	LearningRate string
	Eta0         float64
	PowerT       float64
	Epsilon      float64 // for huber and epsilon_insensitive
	RandomState  int64

	coef      []float64
	intercept float64
	t         float64
	fitted    bool
}

func NewSGDRegressor() *SGDRegressor {
	return &SGDRegressor{
		Loss:         "squared_error",
		Penalty:      "l2",
		Alpha:        0.0001,
		L1Ratio:      0.15,
		MaxIter:      1000,
		LearningRate: "invscaling",
		Eta0:         0.01,
		PowerT:       0.25,
		Epsilon:      0.1,
		RandomState:  42,
	}
}

func (s *SGDRegressor) WithLoss(l string) *SGDRegressor          { s.Loss = l; return s }
func (s *SGDRegressor) WithAlpha(a float64) *SGDRegressor        { s.Alpha = a; return s }
func (s *SGDRegressor) WithMaxIter(n int) *SGDRegressor          { s.MaxIter = n; return s }
func (s *SGDRegressor) WithLearningRate(lr string) *SGDRegressor { s.LearningRate = lr; return s }
func (s *SGDRegressor) WithEta0(e float64) *SGDRegressor         { s.Eta0 = e; return s }
func (s *SGDRegressor) WithEpsilon(e float64) *SGDRegressor      { s.Epsilon = e; return s }

func (s *SGDRegressor) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, y); err != nil {
		return err
	}
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	xd, yd := X.Data(), y.Data()

	s.coef = make([]float64, p)
	s.intercept = 0
	s.t = 1.0
	rng := uint64(s.RandomState)

	for epoch := 0; epoch < s.MaxIter; epoch++ {
		indices := permutation(n, &rng)
		for _, idx := range indices {
			xi := xd[idx*p : (idx+1)*p]
			yi := yd[idx]
			eta := s.getRegressorLR()
			s.t++

			pred := s.intercept
			for j := 0; j < p; j++ {
				pred += s.coef[j] * xi[j]
			}
			residual := pred - yi

			var dloss float64
			switch s.Loss {
			case "huber":
				if math.Abs(residual) <= s.Epsilon {
					dloss = residual
				} else {
					dloss = s.Epsilon * sign(residual)
				}
			case "epsilon_insensitive":
				if math.Abs(residual) <= s.Epsilon {
					dloss = 0
				} else {
					dloss = sign(residual)
				}
			default: // squared_error
				dloss = residual
			}

			for j := 0; j < p; j++ {
				grad := dloss*xi[j] + s.regressorPenaltyGrad(s.coef[j])
				s.coef[j] -= eta * grad
			}
			s.intercept -= eta * dloss
		}
	}
	s.fitted = true
	return nil
}

func (s *SGDRegressor) regressorPenaltyGrad(wj float64) float64 {
	switch s.Penalty {
	case "l1":
		return s.Alpha * sign(wj)
	case "elasticnet":
		return s.Alpha * (s.L1Ratio*sign(wj) + (1-s.L1Ratio)*wj)
	case "none":
		return 0
	default:
		return s.Alpha * wj
	}
}

func (s *SGDRegressor) getRegressorLR() float64 {
	switch s.LearningRate {
	case "constant":
		return s.Eta0
	case "invscaling":
		return s.Eta0 / math.Pow(s.t, s.PowerT)
	default:
		denom := s.Alpha * s.t
		if denom < 1e-15 {
			denom = 1e-15
		}
		return 1.0 / denom
	}
}

func (s *SGDRegressor) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !s.fitted {
		return nil, &base.NotFittedError{Name: "SGDRegressor"}
	}
	return sgdPredictLinear(X, s.coef, s.intercept), nil
}

func (s *SGDRegressor) Score(X, y *numgo.NDArray) (float64, error) {
	return (base.RegressorMixin{}).Score(s, X, y)
}

func (s *SGDRegressor) Coefficients() []float64 { return s.coef }

func (s *SGDRegressor) GetParams() map[string]any {
	return map[string]any{
		"loss": s.Loss, "penalty": s.Penalty, "alpha": s.Alpha,
		"max_iter": s.MaxIter, "learning_rate": s.LearningRate,
		"eta0": s.Eta0, "epsilon": s.Epsilon,
	}
}

func (s *SGDRegressor) SetParams(params map[string]any) error {
	if v, ok := params["loss"]; ok {
		if str, ok := v.(string); ok {
			s.Loss = str
		}
	}
	if v, ok := params["alpha"]; ok {
		if f, ok := v.(float64); ok {
			s.Alpha = f
		}
	}
	return nil
}

func (s *SGDRegressor) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Loss      string    `json:"loss"`
		Coef      []float64 `json:"coef"`
		Intercept float64   `json:"intercept"`
		Fitted    bool      `json:"fitted"`
	}{s.Loss, s.coef, s.intercept, s.fitted})
}

func (s *SGDRegressor) UnmarshalJSON(data []byte) error {
	var aux struct {
		Loss      string    `json:"loss"`
		Coef      []float64 `json:"coef"`
		Intercept float64   `json:"intercept"`
		Fitted    bool      `json:"fitted"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	s.Loss = aux.Loss
	s.coef = aux.Coef
	s.intercept = aux.Intercept
	s.fitted = aux.Fitted
	return nil
}

// --- Helpers ---

// sgdPredictLinear computes X @ coef + intercept.
func sgdPredictLinear(X *numgo.NDArray, coef []float64, intercept float64) *numgo.NDArray {
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	xd := X.Data()
	out := make([]float64, n)
	for i := 0; i < n; i++ {
		out[i] = intercept
		for j := 0; j < p; j++ {
			out[i] += coef[j] * xd[i*p+j]
		}
	}
	return numgo.NewNDArray([]int{n}, out)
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

func permutation(n int, rng *uint64) []int {
	indices := make([]int, n)
	for i := range indices {
		indices[i] = i
	}
	for i := n - 1; i > 0; i-- {
		*rng = *rng*6364136223846793005 + 1442695040888963407
		j := int(*rng>>33) % (i + 1)
		indices[i], indices[j] = indices[j], indices[i]
	}
	return indices
}

func computeWeights(yd []float64, classes []float64, classWeight string, n int) []float64 {
	sw := make([]float64, n)
	for i := range sw {
		sw[i] = 1.0
	}
	if classWeight == "balanced" {
		counts := make(map[float64]int)
		for _, v := range yd {
			counts[v]++
		}
		for i, v := range yd {
			sw[i] = float64(n) / (float64(len(classes)) * float64(counts[v]))
		}
	}
	return sw
}

var _ base.Estimator = (*SGDClassifier)(nil)
var _ base.Predictor = (*SGDClassifier)(nil)
var _ base.Scorer = (*SGDClassifier)(nil)
var _ base.Estimator = (*SGDRegressor)(nil)
var _ base.Predictor = (*SGDRegressor)(nil)
var _ base.Scorer = (*SGDRegressor)(nil)
