package transform

import (
	"encoding/json"
	"math"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// MaxAbsScaler scales each feature by its maximum absolute value.
// Output is in [-1, 1]. No centering — preserves zeros/sparsity.
type MaxAbsScaler struct {
	maxAbs    []float64
	nFeatures int
	fitted    bool
}

// NewMaxAbsScaler creates a new MaxAbsScaler.
func NewMaxAbsScaler() *MaxAbsScaler {
	return &MaxAbsScaler{}
}

// Fit computes the maximum absolute value per feature.
func (s *MaxAbsScaler) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	if err := base.ValidateArray(X); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) != 2 {
		return base.ErrInvalidInput("MaxAbsScaler requires 2D input")
	}
	nSamples, nFeatures := shape[0], shape[1]
	s.nFeatures = nFeatures
	s.maxAbs = make([]float64, nFeatures)
	data := X.Data()

	for i := 0; i < nSamples; i++ {
		for j := 0; j < nFeatures; j++ {
			a := math.Abs(data[i*nFeatures+j])
			if a > s.maxAbs[j] {
				s.maxAbs[j] = a
			}
		}
	}

	// Avoid division by zero for all-zero columns
	for j := 0; j < nFeatures; j++ {
		if s.maxAbs[j] == 0 {
			s.maxAbs[j] = 1.0
		}
	}

	s.fitted = true
	return nil
}

// Transform scales input data by dividing by max absolute value.
func (s *MaxAbsScaler) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !s.fitted {
		return nil, base.ErrNotFitted("MaxAbsScaler")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	if len(shape) != 2 || shape[1] != s.nFeatures {
		return nil, base.ErrInvalidInput("shape mismatch: expected " +
			itoa(s.nFeatures) + " features, got " + itoa(shape[1]))
	}

	nSamples := shape[0]
	src := X.Data()
	out := make([]float64, len(src))

	for i := 0; i < nSamples; i++ {
		for j := 0; j < s.nFeatures; j++ {
			out[i*s.nFeatures+j] = src[i*s.nFeatures+j] / s.maxAbs[j]
		}
	}

	return numgo.NewNDArray([]int{nSamples, s.nFeatures}, out), nil
}

// FitTransform fits and transforms in one step.
func (s *MaxAbsScaler) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := s.Fit(X, y...); err != nil {
		return nil, err
	}
	return s.Transform(X)
}

// InverseTransform reverses the max absolute scaling.
func (s *MaxAbsScaler) InverseTransform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !s.fitted {
		return nil, base.ErrNotFitted("MaxAbsScaler")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	if len(shape) != 2 || shape[1] != s.nFeatures {
		return nil, base.ErrInvalidInput("shape mismatch for inverse transform")
	}

	nSamples := shape[0]
	src := X.Data()
	out := make([]float64, len(src))

	for i := 0; i < nSamples; i++ {
		for j := 0; j < s.nFeatures; j++ {
			out[i*s.nFeatures+j] = src[i*s.nFeatures+j] * s.maxAbs[j]
		}
	}

	return numgo.NewNDArray([]int{nSamples, s.nFeatures}, out), nil
}

// FeatureNamesOut returns input feature names unchanged.
func (s *MaxAbsScaler) FeatureNamesOut() ([]string, error) {
	if !s.fitted {
		return nil, base.ErrNotFitted("MaxAbsScaler")
	}
	names := make([]string, s.nFeatures)
	for i := range names {
		names[i] = "x" + itoa(i)
	}
	return names, nil
}

type maxAbsScalerJSON struct {
	MaxAbs    []float64 `json:"max_abs"`
	NFeatures int       `json:"n_features"`
	Fitted    bool      `json:"fitted"`
}

// MarshalJSON serializes the fitted scaler state.
func (s *MaxAbsScaler) MarshalJSON() ([]byte, error) {
	return json.Marshal(maxAbsScalerJSON{
		MaxAbs:    s.maxAbs,
		NFeatures: s.nFeatures,
		Fitted:    s.fitted,
	})
}

// UnmarshalJSON restores a fitted scaler from JSON.
func (s *MaxAbsScaler) UnmarshalJSON(data []byte) error {
	var v maxAbsScalerJSON
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	s.maxAbs = v.MaxAbs
	s.nFeatures = v.NFeatures
	s.fitted = v.Fitted
	return nil
}
