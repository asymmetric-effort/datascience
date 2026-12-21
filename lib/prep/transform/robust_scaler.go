package transform

import (
	"encoding/json"
	"math"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
	"github.com/asymmetric-effort/datascience/lib/scigo"
)

// RobustScaler scales features using statistics that are robust to outliers.
// It centers by median and scales by the interquartile range (IQR = Q3 - Q1).
type RobustScaler struct {
	withCentering bool
	withScaling   bool
	qLow          float64
	qHigh         float64
	median        []float64
	iqr           []float64
	nFeatures     int
	fitted        bool
}

// NewRobustScaler creates a new RobustScaler with default options
// (center by median, scale by IQR with quantile range 25-75).
func NewRobustScaler() *RobustScaler {
	return &RobustScaler{withCentering: true, withScaling: true, qLow: 25.0, qHigh: 75.0}
}

// WithCentering sets whether to center features by subtracting the median.
func (s *RobustScaler) WithCentering(v bool) *RobustScaler {
	s.withCentering = v
	return s
}

// WithScaling sets whether to scale features by dividing by the IQR.
func (s *RobustScaler) WithScaling(v bool) *RobustScaler {
	s.withScaling = v
	return s
}

// WithQuantileRange sets the quantile range used for scaling (default 25.0, 75.0).
func (s *RobustScaler) WithQuantileRange(low, high float64) *RobustScaler {
	s.qLow = low
	s.qHigh = high
	return s
}

// Fit computes the median and IQR of each feature from the training data.
func (s *RobustScaler) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	if err := base.ValidateArray(X); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) != 2 {
		return base.ErrInvalidInput("RobustScaler requires 2D input")
	}
	nSamples, nFeatures := shape[0], shape[1]
	s.nFeatures = nFeatures
	s.median = make([]float64, nFeatures)
	s.iqr = make([]float64, nFeatures)
	data := X.Data()

	for j := 0; j < nFeatures; j++ {
		col := make([]float64, nSamples)
		for i := 0; i < nSamples; i++ {
			col[i] = data[i*nFeatures+j]
		}
		sort.Float64s(col)
		s.median[j] = percentile(col, 50.0)
		if s.qLow == 25.0 && s.qHigh == 75.0 {
			// Use scigo.IQR for the default quantile range
			s.iqr[j] = scigo.IQR(col)
		} else {
			qLow := percentile(col, s.qLow)
			qHigh := percentile(col, s.qHigh)
			s.iqr[j] = qHigh - qLow
		}
		if s.iqr[j] == 0 {
			s.iqr[j] = 1.0
		}
	}

	s.fitted = true
	return nil
}

// percentile computes the p-th percentile of a sorted slice using linear interpolation.
func percentile(sorted []float64, p float64) float64 {
	n := len(sorted)
	if n == 0 {
		return 0
	}
	if n == 1 {
		return sorted[0]
	}
	k := (p / 100.0) * float64(n-1)
	f := math.Floor(k)
	c := math.Ceil(k)
	if f == c {
		return sorted[int(f)]
	}
	return sorted[int(f)]*(c-k) + sorted[int(c)]*(k-f)
}

// Transform applies the robust scaling to the input data.
func (s *RobustScaler) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !s.fitted {
		return nil, base.ErrNotFitted("RobustScaler")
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
			if s.withCentering {
				v -= s.median[j]
			}
			if s.withScaling {
				v /= s.iqr[j]
			}
			out[i*s.nFeatures+j] = v
		}
	}

	return numgo.NewNDArray([]int{nSamples, s.nFeatures}, out), nil
}

// FitTransform fits and transforms in one step.
func (s *RobustScaler) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := s.Fit(X, y...); err != nil {
		return nil, err
	}
	return s.Transform(X)
}

// InverseTransform reverses the robust scaling.
func (s *RobustScaler) InverseTransform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !s.fitted {
		return nil, base.ErrNotFitted("RobustScaler")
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
			if s.withScaling {
				v *= s.iqr[j]
			}
			if s.withCentering {
				v += s.median[j]
			}
			out[i*s.nFeatures+j] = v
		}
	}

	return numgo.NewNDArray([]int{nSamples, s.nFeatures}, out), nil
}

// FeatureNamesOut returns input feature names unchanged.
func (s *RobustScaler) FeatureNamesOut() ([]string, error) {
	if !s.fitted {
		return nil, base.ErrNotFitted("RobustScaler")
	}
	names := make([]string, s.nFeatures)
	for i := range names {
		names[i] = "x" + itoa(i)
	}
	return names, nil
}

type robustScalerJSON struct {
	WithCentering bool      `json:"with_centering"`
	WithScaling   bool      `json:"with_scaling"`
	QLow          float64   `json:"q_low"`
	QHigh         float64   `json:"q_high"`
	Median        []float64 `json:"median"`
	IQR           []float64 `json:"iqr"`
	NFeatures     int       `json:"n_features"`
	Fitted        bool      `json:"fitted"`
}

// MarshalJSON serializes the fitted scaler state.
func (s *RobustScaler) MarshalJSON() ([]byte, error) {
	return json.Marshal(robustScalerJSON{
		WithCentering: s.withCentering,
		WithScaling:   s.withScaling,
		QLow:          s.qLow,
		QHigh:         s.qHigh,
		Median:        s.median,
		IQR:           s.iqr,
		NFeatures:     s.nFeatures,
		Fitted:        s.fitted,
	})
}

// UnmarshalJSON restores a fitted scaler from JSON.
func (s *RobustScaler) UnmarshalJSON(data []byte) error {
	var v robustScalerJSON
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	s.withCentering = v.WithCentering
	s.withScaling = v.WithScaling
	s.qLow = v.QLow
	s.qHigh = v.QHigh
	s.median = v.Median
	s.iqr = v.IQR
	s.nFeatures = v.NFeatures
	s.fitted = v.Fitted
	return nil
}
