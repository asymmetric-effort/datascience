package transform

import (
	"encoding/json"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// MinMaxScaler scales features to a given range (default [0, 1]).
//
// Transform: X_scaled = (X - X_min) / (X_max - X_min) * (range_max - range_min) + range_min
//
// Constant features (min == max) are set to range_min.
type MinMaxScaler struct {
	rangeMin  float64
	rangeMax  float64
	dataMin   []float64
	dataMax   []float64
	nFeatures int
	fitted    bool
}

// NewMinMaxScaler creates a new MinMaxScaler scaling to [0, 1].
func NewMinMaxScaler() *MinMaxScaler {
	return &MinMaxScaler{rangeMin: 0, rangeMax: 1}
}

// WithFeatureRange sets the target range for scaling.
func (s *MinMaxScaler) WithFeatureRange(min, max float64) *MinMaxScaler {
	s.rangeMin = min
	s.rangeMax = max
	return s
}

// Fit computes the per-feature min and max from the training data.
func (s *MinMaxScaler) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	if err := base.ValidateArray(X); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) != 2 {
		return base.ErrInvalidInput("MinMaxScaler requires 2D input")
	}
	nSamples, nFeatures := shape[0], shape[1]
	s.nFeatures = nFeatures

	data := X.Data()
	s.dataMin = make([]float64, nFeatures)
	s.dataMax = make([]float64, nFeatures)

	// Initialize with first row
	for j := 0; j < nFeatures; j++ {
		s.dataMin[j] = data[j]
		s.dataMax[j] = data[j]
	}

	// Scan remaining rows
	for i := 1; i < nSamples; i++ {
		for j := 0; j < nFeatures; j++ {
			v := data[i*nFeatures+j]
			if v < s.dataMin[j] {
				s.dataMin[j] = v
			}
			if v > s.dataMax[j] {
				s.dataMax[j] = v
			}
		}
	}

	s.fitted = true
	return nil
}

// Transform scales the input data to the configured range.
func (s *MinMaxScaler) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !s.fitted {
		return nil, base.ErrNotFitted("MinMaxScaler")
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
	rangeSpan := s.rangeMax - s.rangeMin

	for i := 0; i < nSamples; i++ {
		for j := 0; j < s.nFeatures; j++ {
			dataSpan := s.dataMax[j] - s.dataMin[j]
			v := src[i*s.nFeatures+j]
			if dataSpan == 0 {
				out[i*s.nFeatures+j] = s.rangeMin
			} else {
				out[i*s.nFeatures+j] = (v-s.dataMin[j])/dataSpan*rangeSpan + s.rangeMin
			}
		}
	}

	return numgo.NewNDArray([]int{nSamples, s.nFeatures}, out), nil
}

// FitTransform fits and transforms in one step.
func (s *MinMaxScaler) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := s.Fit(X, y...); err != nil {
		return nil, err
	}
	return s.Transform(X)
}

// InverseTransform reverses the min-max scaling.
func (s *MinMaxScaler) InverseTransform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !s.fitted {
		return nil, base.ErrNotFitted("MinMaxScaler")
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
	rangeSpan := s.rangeMax - s.rangeMin

	for i := 0; i < nSamples; i++ {
		for j := 0; j < s.nFeatures; j++ {
			dataSpan := s.dataMax[j] - s.dataMin[j]
			v := src[i*s.nFeatures+j]
			if rangeSpan == 0 {
				out[i*s.nFeatures+j] = s.dataMin[j]
			} else {
				out[i*s.nFeatures+j] = (v-s.rangeMin)/rangeSpan*dataSpan + s.dataMin[j]
			}
		}
	}

	return numgo.NewNDArray([]int{nSamples, s.nFeatures}, out), nil
}

// FeatureNamesOut returns input feature names unchanged.
func (s *MinMaxScaler) FeatureNamesOut() ([]string, error) {
	if !s.fitted {
		return nil, base.ErrNotFitted("MinMaxScaler")
	}
	names := make([]string, s.nFeatures)
	for i := range names {
		names[i] = "x" + itoa(i)
	}
	return names, nil
}

type minMaxScalerJSON struct {
	RangeMin  float64   `json:"range_min"`
	RangeMax  float64   `json:"range_max"`
	DataMin   []float64 `json:"data_min"`
	DataMax   []float64 `json:"data_max"`
	NFeatures int       `json:"n_features"`
	Fitted    bool      `json:"fitted"`
}

// MarshalJSON serializes the fitted scaler state.
func (s *MinMaxScaler) MarshalJSON() ([]byte, error) {
	return json.Marshal(minMaxScalerJSON{
		RangeMin:  s.rangeMin,
		RangeMax:  s.rangeMax,
		DataMin:   s.dataMin,
		DataMax:   s.dataMax,
		NFeatures: s.nFeatures,
		Fitted:    s.fitted,
	})
}

// UnmarshalJSON restores a fitted scaler from JSON.
func (s *MinMaxScaler) UnmarshalJSON(data []byte) error {
	var v minMaxScalerJSON
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	s.rangeMin = v.RangeMin
	s.rangeMax = v.RangeMax
	s.dataMin = v.DataMin
	s.dataMax = v.DataMax
	s.nFeatures = v.NFeatures
	s.fitted = v.Fitted
	return nil
}
