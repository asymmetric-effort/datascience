package transform

import (
	"encoding/json"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// FrequencyEncoder encodes categories by their training-set frequency.
// Each category is mapped to its relative frequency (count / total) in [0, 1].
type FrequencyEncoder struct {
	frequencies  []map[string]float64 // per-column category→frequency
	nFeatures    int
	unseenAction UnseenAction
	unseenValue  float64 // value for unseen categories when UnseenIgnore
	fitted       bool
}

// NewFrequencyEncoder creates a new FrequencyEncoder with error on unseen.
func NewFrequencyEncoder() *FrequencyEncoder {
	return &FrequencyEncoder{unseenAction: UnseenError}
}

// WithUnseenAction sets the behavior for unseen categories.
func (e *FrequencyEncoder) WithUnseenAction(a UnseenAction) *FrequencyEncoder {
	e.unseenAction = a
	return e
}

// WithUnseenValue sets the value used for unseen categories when action is Ignore.
func (e *FrequencyEncoder) WithUnseenValue(v float64) *FrequencyEncoder {
	e.unseenValue = v
	return e
}

// FitStrings learns category frequencies from string columns.
func (e *FrequencyEncoder) FitStrings(columns [][]string) error {
	if len(columns) == 0 {
		return base.ErrInvalidInput("FrequencyEncoder requires at least one column")
	}
	nRows := len(columns[0])
	for _, col := range columns {
		if len(col) != nRows {
			return base.ErrInvalidInput("all columns must have the same length")
		}
	}
	if nRows == 0 {
		return base.ErrInvalidInput("FrequencyEncoder requires at least one row")
	}

	e.nFeatures = len(columns)
	e.frequencies = make([]map[string]float64, e.nFeatures)

	for j := 0; j < e.nFeatures; j++ {
		counts := make(map[string]int)
		for _, v := range columns[j] {
			counts[v]++
		}
		e.frequencies[j] = make(map[string]float64, len(counts))
		for cat, count := range counts {
			e.frequencies[j][cat] = float64(count) / float64(nRows)
		}
	}

	e.fitted = true
	return nil
}

// TransformStrings encodes string columns to frequency values.
func (e *FrequencyEncoder) TransformStrings(columns [][]string) (*numgo.NDArray, error) {
	if !e.fitted {
		return nil, base.ErrNotFitted("FrequencyEncoder")
	}
	if len(columns) != e.nFeatures {
		return nil, base.ErrInvalidInput("expected " + itoa(e.nFeatures) +
			" columns, got " + itoa(len(columns)))
	}
	nRows := len(columns[0])
	out := make([]float64, nRows*e.nFeatures)

	for j := 0; j < e.nFeatures; j++ {
		if len(columns[j]) != nRows {
			return nil, base.ErrInvalidInput("column length mismatch")
		}
		for i := 0; i < nRows; i++ {
			freq, ok := e.frequencies[j][columns[j][i]]
			if !ok {
				switch e.unseenAction {
				case UnseenError:
					return nil, base.ErrInvalidInput("unseen category in column " +
						itoa(j) + ": " + columns[j][i])
				default:
					out[i*e.nFeatures+j] = e.unseenValue
					continue
				}
			}
			out[i*e.nFeatures+j] = freq
		}
	}

	return numgo.NewNDArray([]int{nRows, e.nFeatures}, out), nil
}

// Fit satisfies FitTransformer via NDArray (treats float values as string categories).
func (e *FrequencyEncoder) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	if err := base.ValidateArray(X); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) != 2 {
		return base.ErrInvalidInput("FrequencyEncoder requires 2D input")
	}
	nRows, nCols := shape[0], shape[1]
	data := X.Data()
	columns := make([][]string, nCols)
	for j := 0; j < nCols; j++ {
		columns[j] = make([]string, nRows)
		for i := 0; i < nRows; i++ {
			columns[j][i] = formatFloat(data[i*nCols+j])
		}
	}
	return e.FitStrings(columns)
}

// Transform satisfies FitTransformer via NDArray.
func (e *FrequencyEncoder) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !e.fitted {
		return nil, base.ErrNotFitted("FrequencyEncoder")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	if len(shape) != 2 || shape[1] != e.nFeatures {
		return nil, base.ErrInvalidInput("shape mismatch")
	}
	nRows, nCols := shape[0], shape[1]
	data := X.Data()
	columns := make([][]string, nCols)
	for j := 0; j < nCols; j++ {
		columns[j] = make([]string, nRows)
		for i := 0; i < nRows; i++ {
			columns[j][i] = formatFloat(data[i*nCols+j])
		}
	}
	return e.TransformStrings(columns)
}

// FitTransform fits and transforms in one step.
func (e *FrequencyEncoder) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := e.Fit(X, y...); err != nil {
		return nil, err
	}
	return e.Transform(X)
}

// FeatureNamesOut returns input feature names unchanged.
func (e *FrequencyEncoder) FeatureNamesOut() ([]string, error) {
	if !e.fitted {
		return nil, base.ErrNotFitted("FrequencyEncoder")
	}
	names := make([]string, e.nFeatures)
	for i := range names {
		names[i] = "x" + itoa(i)
	}
	return names, nil
}

type frequencyEncoderJSON struct {
	Frequencies  []map[string]float64 `json:"frequencies"`
	NFeatures    int                  `json:"n_features"`
	UnseenAction UnseenAction         `json:"unseen_action"`
	UnseenValue  float64              `json:"unseen_value"`
	Fitted       bool                 `json:"fitted"`
}

func (e *FrequencyEncoder) MarshalJSON() ([]byte, error) {
	return json.Marshal(frequencyEncoderJSON{
		Frequencies: e.frequencies, NFeatures: e.nFeatures,
		UnseenAction: e.unseenAction, UnseenValue: e.unseenValue, Fitted: e.fitted,
	})
}

func (e *FrequencyEncoder) UnmarshalJSON(data []byte) error {
	var v frequencyEncoderJSON
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	e.frequencies = v.Frequencies
	e.nFeatures = v.NFeatures
	e.unseenAction = v.UnseenAction
	e.unseenValue = v.UnseenValue
	e.fitted = v.Fitted
	return nil
}
