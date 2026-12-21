// Package base defines shared interfaces for transformers, estimators, and
// predictors used across lib/prep and lib/ml. It contains only contracts,
// error types, and small utilities — no business logic.
package base

import (
	"errors"
	"fmt"

	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// Transformer transforms input data without requiring a fit step.
type Transformer interface {
	Transform(X *numgo.NDArray) (*numgo.NDArray, error)
}

// FitTransformer learns parameters from training data and applies them to
// transform input data. The y parameter is variadic so that transformers
// (which don't need y) and estimators (which do) share one interface.
type FitTransformer interface {
	Transformer
	Fit(X *numgo.NDArray, y ...*numgo.NDArray) error
	FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error)
}

// InverseTransformer reverses a transformation, recovering the original data
// within floating-point tolerance.
type InverseTransformer interface {
	InverseTransform(X *numgo.NDArray) (*numgo.NDArray, error)
}

// FeatureNameProvider returns the names of the output features after fitting.
type FeatureNameProvider interface {
	FeatureNamesOut() ([]string, error)
}

// Serializable supports JSON serialization of fitted state.
type Serializable interface {
	MarshalJSON() ([]byte, error)
	UnmarshalJSON(data []byte) error
}

// NotFittedError is returned when Transform, Predict, or Score is called
// before Fit on an estimator or transformer.
type NotFittedError struct {
	Name string
}

func (e *NotFittedError) Error() string {
	return fmt.Sprintf("%s: model is not fitted; call Fit() before Transform/Predict", e.Name)
}

// ErrNotFitted creates a NotFittedError for the named estimator/transformer.
func ErrNotFitted(name string) error {
	return &NotFittedError{Name: name}
}

// InvalidInputError is returned when input data has invalid shape, type,
// or contains unexpected values.
type InvalidInputError struct {
	Detail string
}

func (e *InvalidInputError) Error() string {
	return fmt.Sprintf("invalid input: %s", e.Detail)
}

// ErrInvalidInput creates an InvalidInputError with the given detail message.
func ErrInvalidInput(detail string) error {
	return &InvalidInputError{Detail: detail}
}

// IsFitted returns true if the given FitTransformer has been fitted.
// It attempts a Transform on a minimal array; if it returns NotFittedError,
// the model is not fitted.
func IsFitted(ft FitTransformer) bool {
	probe := numgo.NewNDArray([]int{1, 1}, []float64{0})
	_, err := ft.Transform(probe)
	if err == nil {
		return true
	}
	var nfe *NotFittedError
	if errors.As(err, &nfe) {
		return false
	}
	// Other errors (e.g., shape mismatch) mean it IS fitted but input was wrong
	return true
}

// ValidateArray checks that an NDArray is non-nil and has at least one element.
func ValidateArray(X *numgo.NDArray) error {
	if X == nil {
		return ErrInvalidInput("input array is nil")
	}
	if X.Size() == 0 {
		return ErrInvalidInput("input array has 0 elements")
	}
	return nil
}
