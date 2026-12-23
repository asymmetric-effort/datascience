// Package svm provides Support Vector Machine classifiers and regressors.
package svm

import (
	"encoding/json"
	"math"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// LinearSVC implements a linear support vector classifier using SGD on the hinge loss.
type LinearSVC struct {
	C           float64
	MaxIter     int
	Tol         float64
	ClassWeight string
	RandomState int64

	coef      [][]float64 // (n_classes_or_1, n_features)
	intercept []float64
	classes   []float64
	fitted    bool
}

func NewLinearSVC() *LinearSVC {
	return &LinearSVC{C: 1.0, MaxIter: 1000, Tol: 1e-4, RandomState: 42}
}

func (s *LinearSVC) WithC(c float64) *LinearSVC           { s.C = c; return s }
func (s *LinearSVC) WithMaxIter(n int) *LinearSVC         { s.MaxIter = n; return s }
func (s *LinearSVC) WithClassWeight(cw string) *LinearSVC { s.ClassWeight = cw; return s }
func (s *LinearSVC) WithRandomState(rs int64) *LinearSVC  { s.RandomState = rs; return s }

func (s *LinearSVC) Fit(X, y *numgo.NDArray) error {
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
	s.classes = make([]float64, 0, len(classSet))
	for c := range classSet {
		s.classes = append(s.classes, c)
	}
	sort.Float64s(s.classes)

	sw := makeWeights(yd, s.classes, s.ClassWeight, n)

	if len(s.classes) == 2 {
		w, b := s.fitBinary(xd, yd, sw, n, p, s.classes[1])
		s.coef = [][]float64{w}
		s.intercept = []float64{b}
	} else {
		nC := len(s.classes)
		s.coef = make([][]float64, nC)
		s.intercept = make([]float64, nC)
		for ci, c := range s.classes {
			w, b := s.fitBinary(xd, yd, sw, n, p, c)
			s.coef[ci] = w
			s.intercept[ci] = b
		}
	}
	s.fitted = true
	return nil
}

func (s *LinearSVC) fitBinary(xd, yd, sw []float64, n, p int, posClass float64) ([]float64, float64) {
	w := make([]float64, p)
	b := 0.0
	lambda := 1.0 / s.C
	rng := uint64(s.RandomState)

	for epoch := 0; epoch < s.MaxIter; epoch++ {
		// Shuffle indices
		indices := make([]int, n)
		for i := range indices {
			indices[i] = i
		}
		for i := n - 1; i > 0; i-- {
			rng = rng*6364136223846793005 + 1442695040888963407
			j := int(rng>>33) % (i + 1)
			indices[i], indices[j] = indices[j], indices[i]
		}

		eta := 1.0 / (lambda * float64(epoch+1))

		for _, idx := range indices {
			xi := xd[idx*p : (idx+1)*p]
			yi := -1.0
			if yd[idx] == posClass {
				yi = 1.0
			}

			decision := b
			for j := 0; j < p; j++ {
				decision += w[j] * xi[j]
			}

			if yi*decision < 1 {
				for j := 0; j < p; j++ {
					w[j] = (1-eta*lambda)*w[j] + eta*yi*xi[j]*sw[idx]
				}
				b += eta * yi * sw[idx]
			} else {
				for j := 0; j < p; j++ {
					w[j] = (1 - eta*lambda) * w[j]
				}
			}
		}
	}
	return w, b
}

func (s *LinearSVC) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !s.fitted {
		return nil, &base.NotFittedError{Name: "LinearSVC"}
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

func (s *LinearSVC) DecisionFunction(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !s.fitted {
		return nil, &base.NotFittedError{Name: "LinearSVC"}
	}
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	xd := X.Data()

	if len(s.classes) == 2 {
		scores := make([]float64, n)
		for i := 0; i < n; i++ {
			d := s.intercept[0]
			for j := 0; j < p; j++ {
				d += s.coef[0][j] * xd[i*p+j]
			}
			scores[i] = d
		}
		return numgo.NewNDArray([]int{n}, scores), nil
	}
	nC := len(s.classes)
	scores := make([]float64, n*nC)
	for i := 0; i < n; i++ {
		for ci := range s.classes {
			d := s.intercept[ci]
			for j := 0; j < p; j++ {
				d += s.coef[ci][j] * xd[i*p+j]
			}
			scores[i*nC+ci] = d
		}
	}
	return numgo.NewNDArray([]int{n, nC}, scores), nil
}

func (s *LinearSVC) Score(X, y *numgo.NDArray) (float64, error) {
	return (base.ClassifierMixin{}).Score(s, X, y)
}

func (s *LinearSVC) Coefficients() [][]float64 { return s.coef }
func (s *LinearSVC) Intercept() []float64      { return s.intercept }
func (s *LinearSVC) Classes() []float64        { return s.classes }

func (s *LinearSVC) GetParams() map[string]any {
	return map[string]any{"C": s.C, "max_iter": s.MaxIter, "class_weight": s.ClassWeight}
}

func (s *LinearSVC) SetParams(params map[string]any) error {
	if v, ok := params["C"]; ok {
		if f, ok := v.(float64); ok {
			s.C = f
		}
	}
	if v, ok := params["max_iter"]; ok {
		if n, ok := v.(int); ok {
			s.MaxIter = n
		}
	}
	if v, ok := params["class_weight"]; ok {
		if str, ok := v.(string); ok {
			s.ClassWeight = str
		}
	}
	return nil
}

func (s *LinearSVC) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		C         float64     `json:"C"`
		Coef      [][]float64 `json:"coef"`
		Intercept []float64   `json:"intercept"`
		Classes   []float64   `json:"classes"`
		Fitted    bool        `json:"fitted"`
	}{s.C, s.coef, s.intercept, s.classes, s.fitted})
}

func (s *LinearSVC) UnmarshalJSON(data []byte) error {
	var aux struct {
		C         float64     `json:"C"`
		Coef      [][]float64 `json:"coef"`
		Intercept []float64   `json:"intercept"`
		Classes   []float64   `json:"classes"`
		Fitted    bool        `json:"fitted"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	s.C = aux.C
	s.coef = aux.Coef
	s.intercept = aux.Intercept
	s.classes = aux.Classes
	s.fitted = aux.Fitted
	return nil
}

func makeWeights(yd []float64, classes []float64, classWeight string, n int) []float64 {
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

var _ base.Estimator = (*LinearSVC)(nil)
var _ base.Predictor = (*LinearSVC)(nil)
var _ base.Scorer = (*LinearSVC)(nil)
