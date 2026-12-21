package transform

import (
	"encoding/json"
	"math"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// ImputeStrategy defines how missing values are filled.
type ImputeStrategy int

const (
	// ImputeMean fills with the column mean (default).
	ImputeMean ImputeStrategy = iota
	// ImputeMedian fills with the column median.
	ImputeMedian
	// ImputeMostFrequent fills with the most frequent value in the column.
	ImputeMostFrequent
	// ImputeConstant fills with a user-specified constant value.
	ImputeConstant
)

// AllNaNAction defines behavior when an entire column is NaN.
type AllNaNAction int

const (
	// AllNaNError returns an error if any column is entirely NaN (default).
	AllNaNError AllNaNAction = iota
	// AllNaNFillConstant fills all-NaN columns with fill_value (or 0).
	AllNaNFillConstant
)

// SimpleImputer fills missing (NaN) values with computed statistics or a constant.
//
// During Fit, per-column fill values are computed from non-NaN values.
// During Transform, NaN values are replaced with the learned fill values.
type SimpleImputer struct {
	strategy     ImputeStrategy
	fillValue    float64
	addIndicator bool
	allNaNAction AllNaNAction
	statistics   []float64 // per-column fill values learned during Fit
	nFeatures    int
	fitted       bool
}

// NewSimpleImputer creates a new SimpleImputer with default strategy (mean).
func NewSimpleImputer() *SimpleImputer {
	return &SimpleImputer{strategy: ImputeMean, allNaNAction: AllNaNError}
}

// WithStrategy sets the imputation strategy.
func (s *SimpleImputer) WithStrategy(strategy ImputeStrategy) *SimpleImputer {
	s.strategy = strategy
	return s
}

// WithFillValue sets the fill value used when strategy is ImputeConstant.
func (s *SimpleImputer) WithFillValue(v float64) *SimpleImputer {
	s.fillValue = v
	return s
}

// WithAddIndicator sets whether to add boolean indicator columns for imputed values.
func (s *SimpleImputer) WithAddIndicator(v bool) *SimpleImputer {
	s.addIndicator = v
	return s
}

// WithAllNaNAction sets behavior when an entire column is NaN.
func (s *SimpleImputer) WithAllNaNAction(action AllNaNAction) *SimpleImputer {
	s.allNaNAction = action
	return s
}

// Fit computes per-column fill values from non-NaN values in the training data.
func (s *SimpleImputer) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	if err := base.ValidateArray(X); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) != 2 {
		return base.ErrInvalidInput("SimpleImputer requires 2D input")
	}
	nSamples, nFeatures := shape[0], shape[1]
	s.nFeatures = nFeatures
	s.statistics = make([]float64, nFeatures)
	data := X.Data()

	for j := 0; j < nFeatures; j++ {
		// Collect non-NaN values for this column
		valid := make([]float64, 0, nSamples)
		for i := 0; i < nSamples; i++ {
			v := data[i*nFeatures+j]
			if !math.IsNaN(v) {
				valid = append(valid, v)
			}
		}

		if len(valid) == 0 {
			// All-NaN column
			switch s.allNaNAction {
			case AllNaNError:
				return base.ErrInvalidInput("column " + itoa(j) + " is entirely NaN")
			case AllNaNFillConstant:
				s.statistics[j] = s.fillValue
				continue
			}
		}

		switch s.strategy {
		case ImputeMean:
			sum := 0.0
			for _, v := range valid {
				sum += v
			}
			s.statistics[j] = sum / float64(len(valid))

		case ImputeMedian:
			sort.Float64s(valid)
			n := len(valid)
			if n%2 == 0 {
				s.statistics[j] = (valid[n/2-1] + valid[n/2]) / 2
			} else {
				s.statistics[j] = valid[n/2]
			}

		case ImputeMostFrequent:
			// Count frequencies
			counts := make(map[float64]int)
			for _, v := range valid {
				counts[v]++
			}
			maxCount := 0
			mostFreq := valid[0]
			for v, c := range counts {
				if c > maxCount || (c == maxCount && v < mostFreq) {
					maxCount = c
					mostFreq = v
				}
			}
			s.statistics[j] = mostFreq

		case ImputeConstant:
			s.statistics[j] = s.fillValue
		}
	}

	s.fitted = true
	return nil
}

// Transform replaces NaN values with the learned fill values.
func (s *SimpleImputer) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !s.fitted {
		return nil, base.ErrNotFitted("SimpleImputer")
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
	copy(out, src)

	// Track which values were imputed (for add_indicator)
	var indicators []float64
	if s.addIndicator {
		indicators = make([]float64, nSamples*s.nFeatures)
	}

	for i := 0; i < nSamples; i++ {
		for j := 0; j < s.nFeatures; j++ {
			idx := i*s.nFeatures + j
			if math.IsNaN(out[idx]) {
				out[idx] = s.statistics[j]
				if s.addIndicator {
					indicators[idx] = 1.0
				}
			}
		}
	}

	if s.addIndicator {
		// Concatenate indicator columns to the right of the imputed data
		totalCols := s.nFeatures * 2
		combined := make([]float64, nSamples*totalCols)
		for i := 0; i < nSamples; i++ {
			for j := 0; j < s.nFeatures; j++ {
				combined[i*totalCols+j] = out[i*s.nFeatures+j]
				combined[i*totalCols+s.nFeatures+j] = indicators[i*s.nFeatures+j]
			}
		}
		return numgo.NewNDArray([]int{nSamples, totalCols}, combined), nil
	}

	return numgo.NewNDArray([]int{nSamples, s.nFeatures}, out), nil
}

// FitTransform fits and transforms in one step.
func (s *SimpleImputer) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := s.Fit(X, y...); err != nil {
		return nil, err
	}
	return s.Transform(X)
}

// Statistics returns the per-column fill values learned during Fit.
func (s *SimpleImputer) Statistics() []float64 {
	if !s.fitted {
		return nil
	}
	out := make([]float64, len(s.statistics))
	copy(out, s.statistics)
	return out
}

// FeatureNamesOut returns output feature names. If add_indicator is true,
// indicator column names are appended.
func (s *SimpleImputer) FeatureNamesOut() ([]string, error) {
	if !s.fitted {
		return nil, base.ErrNotFitted("SimpleImputer")
	}
	names := make([]string, 0, s.nFeatures*2)
	for i := 0; i < s.nFeatures; i++ {
		names = append(names, "x"+itoa(i))
	}
	if s.addIndicator {
		for i := 0; i < s.nFeatures; i++ {
			names = append(names, "x"+itoa(i)+"_missing")
		}
	}
	return names, nil
}

type simpleImputerJSON struct {
	Strategy     ImputeStrategy `json:"strategy"`
	FillValue    float64        `json:"fill_value"`
	AddIndicator bool           `json:"add_indicator"`
	AllNaNAction AllNaNAction   `json:"all_nan_action"`
	Statistics   []float64      `json:"statistics"`
	NFeatures    int            `json:"n_features"`
	Fitted       bool           `json:"fitted"`
}

// MarshalJSON serializes the fitted imputer state.
func (s *SimpleImputer) MarshalJSON() ([]byte, error) {
	return json.Marshal(simpleImputerJSON{
		Strategy:     s.strategy,
		FillValue:    s.fillValue,
		AddIndicator: s.addIndicator,
		AllNaNAction: s.allNaNAction,
		Statistics:   s.statistics,
		NFeatures:    s.nFeatures,
		Fitted:       s.fitted,
	})
}

// UnmarshalJSON restores a fitted imputer from JSON.
func (s *SimpleImputer) UnmarshalJSON(data []byte) error {
	var v simpleImputerJSON
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	s.strategy = v.Strategy
	s.fillValue = v.FillValue
	s.addIndicator = v.AddIndicator
	s.allNaNAction = v.AllNaNAction
	s.statistics = v.Statistics
	s.nFeatures = v.NFeatures
	s.fitted = v.Fitted
	return nil
}
