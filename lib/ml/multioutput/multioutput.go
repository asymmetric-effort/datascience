// Package multioutput provides multi-output wrappers for single-output estimators.
package multioutput

import (
	"encoding/json"
	"fmt"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// EstimatorFactory creates a new estimator instance.
type EstimatorFactory func() base.Estimator

// MultiOutputClassifier wraps a classifier to handle multi-target problems.
type MultiOutputClassifier struct {
	factory    EstimatorFactory
	estimators []base.Estimator
	nTargets   int
	fitted     bool
}

// NewMultiOutputClassifier creates a multi-output classifier wrapper.
func NewMultiOutputClassifier(factory EstimatorFactory) *MultiOutputClassifier {
	return &MultiOutputClassifier{factory: factory}
}

func (m *MultiOutputClassifier) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, nil); err != nil {
		return err
	}
	if y == nil {
		return &base.InvalidInputError{Msg: "y is nil"}
	}
	yShape := y.Shape()
	n := X.Shape()[0]
	if len(yShape) < 2 {
		// Single target → treat as 1 target
		m.nTargets = 1
		m.estimators = []base.Estimator{m.factory()}
		if err := m.estimators[0].Fit(X, y); err != nil {
			return err
		}
		m.fitted = true
		return nil
	}
	nTargets := yShape[1]
	m.nTargets = nTargets
	m.estimators = make([]base.Estimator, nTargets)
	yd := y.Data()

	for t := 0; t < nTargets; t++ {
		col := make([]float64, n)
		for i := 0; i < n; i++ {
			col[i] = yd[i*nTargets+t]
		}
		m.estimators[t] = m.factory()
		if err := m.estimators[t].Fit(X, numgo.NewNDArray([]int{n}, col)); err != nil {
			return fmt.Errorf("multioutput: target %d fit failed: %w", t, err)
		}
	}
	m.fitted = true
	return nil
}

func (m *MultiOutputClassifier) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !m.fitted {
		return nil, &base.NotFittedError{Name: "MultiOutputClassifier"}
	}
	n := X.Shape()[0]
	out := make([]float64, n*m.nTargets)
	for t := 0; t < m.nTargets; t++ {
		pred, ok := m.estimators[t].(base.Predictor)
		if !ok {
			return nil, fmt.Errorf("multioutput: estimator %d does not implement Predictor", t)
		}
		p, err := pred.Predict(X)
		if err != nil {
			return nil, err
		}
		pd := p.Data()
		for i := 0; i < n; i++ {
			out[i*m.nTargets+t] = pd[i]
		}
	}
	if m.nTargets == 1 {
		return numgo.NewNDArray([]int{n}, out), nil
	}
	return numgo.NewNDArray([]int{n, m.nTargets}, out), nil
}

func (m *MultiOutputClassifier) Score(X, y *numgo.NDArray) (float64, error) {
	if !m.fitted {
		return 0, &base.NotFittedError{Name: "MultiOutputClassifier"}
	}
	pred, err := m.Predict(X)
	if err != nil {
		return 0, err
	}
	pd := pred.Data()
	yd := y.Data()
	correct := 0
	total := len(pd)
	for i := range pd {
		if pd[i] == yd[i] {
			correct++
		}
	}
	return float64(correct) / float64(total), nil
}

func (m *MultiOutputClassifier) GetParams() map[string]any {
	if len(m.estimators) > 0 {
		params := make(map[string]any)
		for k, v := range m.estimators[0].GetParams() {
			params["estimator__"+k] = v
		}
		return params
	}
	return map[string]any{}
}

func (m *MultiOutputClassifier) SetParams(params map[string]any) error {
	for _, est := range m.estimators {
		stripped := make(map[string]any)
		for k, v := range params {
			if len(k) > 11 && k[:11] == "estimator__" {
				stripped[k[11:]] = v
			}
		}
		if err := est.SetParams(stripped); err != nil {
			return err
		}
	}
	return nil
}

// --- MultiOutputRegressor ---

type MultiOutputRegressor struct {
	factory    EstimatorFactory
	estimators []base.Estimator
	nTargets   int
	fitted     bool
}

func NewMultiOutputRegressor(factory EstimatorFactory) *MultiOutputRegressor {
	return &MultiOutputRegressor{factory: factory}
}

func (m *MultiOutputRegressor) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, nil); err != nil {
		return err
	}
	if y == nil {
		return &base.InvalidInputError{Msg: "y is nil"}
	}
	yShape := y.Shape()
	n := X.Shape()[0]
	if len(yShape) < 2 {
		m.nTargets = 1
		m.estimators = []base.Estimator{m.factory()}
		if err := m.estimators[0].Fit(X, y); err != nil {
			return err
		}
		m.fitted = true
		return nil
	}
	nTargets := yShape[1]
	m.nTargets = nTargets
	m.estimators = make([]base.Estimator, nTargets)
	yd := y.Data()

	for t := 0; t < nTargets; t++ {
		col := make([]float64, n)
		for i := 0; i < n; i++ {
			col[i] = yd[i*nTargets+t]
		}
		m.estimators[t] = m.factory()
		if err := m.estimators[t].Fit(X, numgo.NewNDArray([]int{n}, col)); err != nil {
			return fmt.Errorf("multioutput: target %d fit failed: %w", t, err)
		}
	}
	m.fitted = true
	return nil
}

func (m *MultiOutputRegressor) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !m.fitted {
		return nil, &base.NotFittedError{Name: "MultiOutputRegressor"}
	}
	n := X.Shape()[0]
	out := make([]float64, n*m.nTargets)
	for t := 0; t < m.nTargets; t++ {
		pred, ok := m.estimators[t].(base.Predictor)
		if !ok {
			return nil, fmt.Errorf("multioutput: estimator %d does not implement Predictor", t)
		}
		p, err := pred.Predict(X)
		if err != nil {
			return nil, err
		}
		pd := p.Data()
		for i := 0; i < n; i++ {
			out[i*m.nTargets+t] = pd[i]
		}
	}
	if m.nTargets == 1 {
		return numgo.NewNDArray([]int{n}, out), nil
	}
	return numgo.NewNDArray([]int{n, m.nTargets}, out), nil
}

func (m *MultiOutputRegressor) Score(X, y *numgo.NDArray) (float64, error) {
	if !m.fitted {
		return 0, &base.NotFittedError{Name: "MultiOutputRegressor"}
	}
	// Mean R² across targets
	pred, err := m.Predict(X)
	if err != nil {
		return 0, err
	}
	pd := pred.Data()
	yd := y.Data()
	n := X.Shape()[0]
	totalR2 := 0.0
	for t := 0; t < m.nTargets; t++ {
		mean := 0.0
		for i := 0; i < n; i++ {
			mean += yd[i*m.nTargets+t]
		}
		mean /= float64(n)
		ssRes, ssTot := 0.0, 0.0
		for i := 0; i < n; i++ {
			ssRes += (yd[i*m.nTargets+t] - pd[i*m.nTargets+t]) * (yd[i*m.nTargets+t] - pd[i*m.nTargets+t])
			ssTot += (yd[i*m.nTargets+t] - mean) * (yd[i*m.nTargets+t] - mean)
		}
		if ssTot > 0 {
			totalR2 += 1 - ssRes/ssTot
		}
	}
	return totalR2 / float64(m.nTargets), nil
}

func (m *MultiOutputRegressor) GetParams() map[string]any {
	if len(m.estimators) > 0 {
		params := make(map[string]any)
		for k, v := range m.estimators[0].GetParams() {
			params["estimator__"+k] = v
		}
		return params
	}
	return map[string]any{}
}

func (m *MultiOutputRegressor) SetParams(params map[string]any) error {
	for _, est := range m.estimators {
		stripped := make(map[string]any)
		for k, v := range params {
			if len(k) > 11 && k[:11] == "estimator__" {
				stripped[k[11:]] = v
			}
		}
		if err := est.SetParams(stripped); err != nil {
			return err
		}
	}
	return nil
}

// Suppress unused import warning
var _ = json.Marshal
