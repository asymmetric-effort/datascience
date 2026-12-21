// Package transform provides stateful data transformers that learn parameters
// from training data and apply them to transform input data.
package transform

import (
	"encoding/json"
	"math"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// StandardScaler standardizes features by removing the mean and scaling to
// unit variance: z = (x - mean) / std.
//
// Zero-variance features are set to 0 after mean subtraction (std treated as 1).
type StandardScaler struct {
	withMean  bool
	withStd   bool
	mean      []float64
	std       []float64
	nFeatures int
	fitted    bool
}

// NewStandardScaler creates a new StandardScaler with default options
// (center by mean, scale by std).
func NewStandardScaler() *StandardScaler {
	return &StandardScaler{withMean: true, withStd: true}
}

// WithMean sets whether to center features by subtracting the mean.
func (s *StandardScaler) WithMean(v bool) *StandardScaler {
	s.withMean = v
	return s
}

// WithStd sets whether to scale features by dividing by the standard deviation.
func (s *StandardScaler) WithStd(v bool) *StandardScaler {
	s.withStd = v
	return s
}

// Fit computes the mean and std of each feature from the training data.
func (s *StandardScaler) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	if err := base.ValidateArray(X); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) != 2 {
		return base.ErrInvalidInput("StandardScaler requires 2D input")
	}
	nSamples, nFeatures := shape[0], shape[1]
	s.nFeatures = nFeatures
	s.mean = make([]float64, nFeatures)
	s.std = make([]float64, nFeatures)

	data := X.Data()

	// Compute mean
	for i := 0; i < nSamples; i++ {
		for j := 0; j < nFeatures; j++ {
			s.mean[j] += data[i*nFeatures+j]
		}
	}
	for j := 0; j < nFeatures; j++ {
		s.mean[j] /= float64(nSamples)
	}

	// Compute std (population std, matching sklearn default)
	for i := 0; i < nSamples; i++ {
		for j := 0; j < nFeatures; j++ {
			diff := data[i*nFeatures+j] - s.mean[j]
			s.std[j] += diff * diff
		}
	}
	for j := 0; j < nFeatures; j++ {
		s.std[j] = math.Sqrt(s.std[j] / float64(nSamples))
		if s.std[j] == 0 {
			s.std[j] = 1.0 // avoid division by zero for constant features
		}
	}

	s.fitted = true
	return nil
}

// Transform applies the standardization to the input data.
func (s *StandardScaler) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !s.fitted {
		return nil, base.ErrNotFitted("StandardScaler")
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
			v := src[i*s.nFeatures+j]
			if s.withMean {
				v -= s.mean[j]
			}
			if s.withStd {
				v /= s.std[j]
			}
			out[i*s.nFeatures+j] = v
		}
	}

	return numgo.NewNDArray([]int{nSamples, s.nFeatures}, out), nil
}

// FitTransform fits and transforms in one step.
func (s *StandardScaler) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := s.Fit(X, y...); err != nil {
		return nil, err
	}
	return s.Transform(X)
}

// InverseTransform reverses the standardization.
func (s *StandardScaler) InverseTransform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !s.fitted {
		return nil, base.ErrNotFitted("StandardScaler")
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
			v := src[i*s.nFeatures+j]
			if s.withStd {
				v *= s.std[j]
			}
			if s.withMean {
				v += s.mean[j]
			}
			out[i*s.nFeatures+j] = v
		}
	}

	return numgo.NewNDArray([]int{nSamples, s.nFeatures}, out), nil
}

// FeatureNamesOut returns input feature names unchanged.
func (s *StandardScaler) FeatureNamesOut() ([]string, error) {
	if !s.fitted {
		return nil, base.ErrNotFitted("StandardScaler")
	}
	names := make([]string, s.nFeatures)
	for i := range names {
		names[i] = "x" + itoa(i)
	}
	return names, nil
}

type standardScalerJSON struct {
	WithMean  bool      `json:"with_mean"`
	WithStd   bool      `json:"with_std"`
	Mean      []float64 `json:"mean"`
	Std       []float64 `json:"std"`
	NFeatures int       `json:"n_features"`
	Fitted    bool      `json:"fitted"`
}

// MarshalJSON serializes the fitted scaler state.
func (s *StandardScaler) MarshalJSON() ([]byte, error) {
	return json.Marshal(standardScalerJSON{
		WithMean:  s.withMean,
		WithStd:   s.withStd,
		Mean:      s.mean,
		Std:       s.std,
		NFeatures: s.nFeatures,
		Fitted:    s.fitted,
	})
}

// UnmarshalJSON restores a fitted scaler from JSON.
func (s *StandardScaler) UnmarshalJSON(data []byte) error {
	var v standardScalerJSON
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	s.withMean = v.WithMean
	s.withStd = v.WithStd
	s.mean = v.Mean
	s.std = v.Std
	s.nFeatures = v.NFeatures
	s.fitted = v.Fitted
	return nil
}

// itoa is a simple int-to-string without importing strconv.
func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	neg := false
	if n < 0 {
		neg = true
		n = -n
	}
	digits := make([]byte, 0, 10)
	for n > 0 {
		digits = append(digits, byte('0'+n%10))
		n /= 10
	}
	if neg {
		digits = append(digits, '-')
	}
	// reverse
	for i, j := 0, len(digits)-1; i < j; i, j = i+1, j-1 {
		digits[i], digits[j] = digits[j], digits[i]
	}
	return string(digits)
}
