// Package base defines core interfaces and utilities for the ml package.
// All estimators, classifiers, regressors, and transformers implement
// these interfaces to enable interoperability with pipelines, cross-validation,
// and hyperparameter tuning.
package base

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"

	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// --- Core Interfaces ---

// Estimator can be fitted to data.
type Estimator interface {
	Fit(X, y *numgo.NDArray) error
	GetParams() map[string]any
	SetParams(params map[string]any) error
}

// Predictor can make predictions on new data.
type Predictor interface {
	Predict(X *numgo.NDArray) (*numgo.NDArray, error)
}

// Scorer can compute a score given data.
type Scorer interface {
	Score(X, y *numgo.NDArray) (float64, error)
}

// Transformer can transform data.
type Transformer interface {
	Transform(X *numgo.NDArray) (*numgo.NDArray, error)
	FitTransform(X, y *numgo.NDArray) (*numgo.NDArray, error)
}

// InverseTransformer can reverse a transformation.
type InverseTransformer interface {
	InverseTransform(X *numgo.NDArray) (*numgo.NDArray, error)
}

// ProbabilisticClassifier can predict class probabilities.
type ProbabilisticClassifier interface {
	PredictProbability(X *numgo.NDArray) (*numgo.NDArray, error)
}

// PartialFitter supports incremental/online learning.
type PartialFitter interface {
	PartialFit(X, y *numgo.NDArray) error
}

// FeatureNameProvider reports output feature names.
type FeatureNameProvider interface {
	FeatureNamesOut() []string
}

// Cloner can create a deep copy with the same parameters but unfitted state.
type Cloner interface {
	Clone() Estimator
}

// Clone creates a deep copy of an estimator with the same parameters but
// unfitted state. The estimator must implement the Cloner interface.
func Clone(est Estimator) (Estimator, error) {
	if c, ok := est.(Cloner); ok {
		return c.Clone(), nil
	}
	return nil, fmt.Errorf("ml: estimator %T does not implement Cloner; implement Clone() for deep copy support", est)
}

// --- Error Types ---

// ErrNotFitted is returned when Predict/Transform/Score is called before Fit.
var ErrNotFitted = errors.New("ml: model not fitted; call Fit() first")

// ErrInvalidParams is returned when SetParams receives invalid parameters.
var ErrInvalidParams = errors.New("ml: invalid parameters")

// ErrInvalidInput is returned when input data is invalid.
var ErrInvalidInput = errors.New("ml: invalid input data")

// NotFittedError provides a descriptive not-fitted error.
type NotFittedError struct {
	Name string
}

func (e *NotFittedError) Error() string {
	return fmt.Sprintf("ml: %s not fitted; call Fit() first", e.Name)
}

func (e *NotFittedError) Is(target error) bool {
	return target == ErrNotFitted
}

// InvalidInputError provides descriptive invalid-input errors.
type InvalidInputError struct {
	Msg string
}

func (e *InvalidInputError) Error() string {
	return fmt.Sprintf("ml: invalid input: %s", e.Msg)
}

func (e *InvalidInputError) Is(target error) bool {
	return target == ErrInvalidInput
}

// --- Mixins ---

// ClassifierMixin provides default Score() using accuracy.
type ClassifierMixin struct{}

// Score computes accuracy: fraction of correct predictions.
func (ClassifierMixin) Score(pred Predictor, X, y *numgo.NDArray) (float64, error) {
	yPred, err := pred.Predict(X)
	if err != nil {
		return 0, err
	}
	predData := yPred.Data()
	trueData := y.Data()
	if len(predData) != len(trueData) {
		return 0, &InvalidInputError{Msg: "prediction and truth lengths differ"}
	}
	correct := 0
	for i := range predData {
		if predData[i] == trueData[i] {
			correct++
		}
	}
	return float64(correct) / float64(len(predData)), nil
}

// RegressorMixin provides default Score() using R².
type RegressorMixin struct{}

// Score computes R² (coefficient of determination).
func (RegressorMixin) Score(pred Predictor, X, y *numgo.NDArray) (float64, error) {
	yPred, err := pred.Predict(X)
	if err != nil {
		return 0, err
	}
	predData := yPred.Data()
	trueData := y.Data()
	if len(predData) != len(trueData) {
		return 0, &InvalidInputError{Msg: "prediction and truth lengths differ"}
	}
	mean := 0.0
	for _, v := range trueData {
		mean += v
	}
	mean /= float64(len(trueData))

	ssRes, ssTot := 0.0, 0.0
	for i := range trueData {
		ssRes += (trueData[i] - predData[i]) * (trueData[i] - predData[i])
		ssTot += (trueData[i] - mean) * (trueData[i] - mean)
	}
	if ssTot == 0 {
		return 0, nil
	}
	return 1 - ssRes/ssTot, nil
}

// TransformerMixin provides default FitTransform().
type TransformerMixin struct{}

// --- Utilities ---

// IsFitted checks if an estimator has been fitted by probing for predictions.
// Returns true if Predict (for Predictor) or Transform (for Transformer) succeeds.
func IsFitted(est Estimator) bool {
	probe := numgo.NewNDArray([]int{1, 1}, []float64{0})
	if p, ok := est.(Predictor); ok {
		_, err := p.Predict(probe)
		return !errors.Is(err, ErrNotFitted)
	}
	if t, ok := est.(Transformer); ok {
		_, err := t.Transform(probe)
		return !errors.Is(err, ErrNotFitted)
	}
	return false
}

// ValidateInput checks X/y shape compatibility and detects NaN.
func ValidateInput(X, y *numgo.NDArray) error {
	if X == nil {
		return &InvalidInputError{Msg: "X is nil"}
	}
	xShape := X.Shape()
	if len(xShape) < 1 {
		return &InvalidInputError{Msg: "X has no dimensions"}
	}
	nSamples := xShape[0]

	if y != nil {
		yShape := y.Shape()
		if len(yShape) < 1 {
			return &InvalidInputError{Msg: "y has no dimensions"}
		}
		if yShape[0] != nSamples {
			return &InvalidInputError{
				Msg: fmt.Sprintf("X has %d samples but y has %d", nSamples, yShape[0]),
			}
		}
		// Check y for NaN
		for _, v := range y.Data() {
			if math.IsNaN(v) {
				return &InvalidInputError{Msg: "y contains NaN"}
			}
		}
	}

	// Check X for NaN
	for _, v := range X.Data() {
		if math.IsNaN(v) {
			return &InvalidInputError{Msg: "X contains NaN"}
		}
	}

	return nil
}

// ParamsToJSON serializes a parameter map to JSON bytes.
func ParamsToJSON(params map[string]any) ([]byte, error) {
	return json.Marshal(params)
}

// ParamsFromJSON deserializes JSON bytes to a parameter map.
func ParamsFromJSON(data []byte) (map[string]any, error) {
	var params map[string]any
	err := json.Unmarshal(data, &params)
	return params, err
}
