package transform

import (
	"encoding/json"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// DropMode controls which binary column to drop per feature.
type DropMode int

const (
	// DropNone keeps all binary columns (default).
	DropNone DropMode = iota
	// DropFirst drops the first category's column per feature to avoid collinearity.
	DropFirst
	// DropIfBinary drops one column only for 2-category features; keeps all for 3+.
	DropIfBinary
)

// OneHotEncoder encodes integer-coded categorical features as binary indicator
// columns. Each feature with n categories produces n (or n-1) binary columns.
//
// Input is a 2D NDArray where each column contains integer category codes
// (0 to n_categories-1). Use LabelEncoder or OrdinalEncoder first to convert
// strings to integers.
type OneHotEncoder struct {
	categories   [][]int // per-feature sorted category values
	nFeatures    int
	dropMode     DropMode
	unseenAction UnseenAction
	featureNames []string // input feature names (optional, for output naming)
	fitted       bool
}

// NewOneHotEncoder creates a new OneHotEncoder with default options.
func NewOneHotEncoder() *OneHotEncoder {
	return &OneHotEncoder{dropMode: DropNone, unseenAction: UnseenError}
}

// WithDrop sets the drop mode for collinearity avoidance.
func (e *OneHotEncoder) WithDrop(mode DropMode) *OneHotEncoder {
	e.dropMode = mode
	return e
}

// WithUnseenAction sets behavior for unseen categories during Transform.
func (e *OneHotEncoder) WithUnseenAction(action UnseenAction) *OneHotEncoder {
	e.unseenAction = action
	return e
}

// WithFeatureNames sets optional input feature names for generating output names.
func (e *OneHotEncoder) WithFeatureNames(names []string) *OneHotEncoder {
	e.featureNames = names
	return e
}

// Fit learns the unique categories per feature from training data.
func (e *OneHotEncoder) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	if err := base.ValidateArray(X); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) != 2 {
		return base.ErrInvalidInput("OneHotEncoder requires 2D input")
	}
	nSamples, nFeatures := shape[0], shape[1]
	e.nFeatures = nFeatures
	e.categories = make([][]int, nFeatures)
	data := X.Data()

	for j := 0; j < nFeatures; j++ {
		seen := make(map[int]bool)
		for i := 0; i < nSamples; i++ {
			v := int(data[i*nFeatures+j])
			seen[v] = true
		}
		cats := make([]int, 0, len(seen))
		for c := range seen {
			cats = append(cats, c)
		}
		sort.Ints(cats)
		e.categories[j] = cats
	}

	e.fitted = true
	return nil
}

// outputColsPerFeature returns the number of output columns for feature j.
func (e *OneHotEncoder) outputColsPerFeature(j int) int {
	n := len(e.categories[j])
	switch e.dropMode {
	case DropFirst:
		if n > 1 {
			return n - 1
		}
		return n
	case DropIfBinary:
		if n == 2 {
			return 1
		}
		return n
	default:
		return n
	}
}

// totalOutputCols returns total number of output columns across all features.
func (e *OneHotEncoder) totalOutputCols() int {
	total := 0
	for j := 0; j < e.nFeatures; j++ {
		total += e.outputColsPerFeature(j)
	}
	return total
}

// catIndex returns the index of value v in feature j's categories, or -1.
func (e *OneHotEncoder) catIndex(j, v int) int {
	for i, c := range e.categories[j] {
		if c == v {
			return i
		}
	}
	return -1
}

// Transform encodes the input as binary indicator columns.
func (e *OneHotEncoder) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !e.fitted {
		return nil, base.ErrNotFitted("OneHotEncoder")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	if len(shape) != 2 || shape[1] != e.nFeatures {
		return nil, base.ErrInvalidInput("shape mismatch: expected " +
			itoa(e.nFeatures) + " features, got " + itoa(shape[1]))
	}

	nSamples := shape[0]
	nOutCols := e.totalOutputCols()
	out := make([]float64, nSamples*nOutCols)
	data := X.Data()

	for i := 0; i < nSamples; i++ {
		col := 0
		for j := 0; j < e.nFeatures; j++ {
			v := int(data[i*e.nFeatures+j])
			catIdx := e.catIndex(j, v)

			if catIdx == -1 {
				// Unseen category
				switch e.unseenAction {
				case UnseenError:
					return nil, base.ErrInvalidInput("unseen category " +
						itoa(v) + " in feature " + itoa(j))
				case UnseenIgnore:
					// All zeros for this feature's columns
					col += e.outputColsPerFeature(j)
					continue
				}
			}

			nCats := len(e.categories[j])
			outCols := e.outputColsPerFeature(j)

			switch e.dropMode {
			case DropFirst:
				if nCats > 1 && catIdx > 0 {
					out[i*nOutCols+col+catIdx-1] = 1.0
				}
				// catIdx==0 means the dropped category — all zeros
			case DropIfBinary:
				if nCats == 2 {
					// Only keep the second category's column
					if catIdx == 1 {
						out[i*nOutCols+col] = 1.0
					}
				} else {
					if catIdx >= 0 {
						out[i*nOutCols+col+catIdx] = 1.0
					}
				}
			default: // DropNone
				if catIdx >= 0 {
					out[i*nOutCols+col+catIdx] = 1.0
				}
			}

			col += outCols
		}
	}

	return numgo.NewNDArray([]int{nSamples, nOutCols}, out), nil
}

// FitTransform fits and transforms in one step.
func (e *OneHotEncoder) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := e.Fit(X, y...); err != nil {
		return nil, err
	}
	return e.Transform(X)
}

// InverseTransform converts binary indicator columns back to integer codes.
func (e *OneHotEncoder) InverseTransform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !e.fitted {
		return nil, base.ErrNotFitted("OneHotEncoder")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	nOutCols := e.totalOutputCols()
	if len(shape) != 2 || shape[1] != nOutCols {
		return nil, base.ErrInvalidInput("shape mismatch: expected " +
			itoa(nOutCols) + " columns for inverse, got " + itoa(shape[1]))
	}

	nSamples := shape[0]
	out := make([]float64, nSamples*e.nFeatures)
	data := X.Data()

	for i := 0; i < nSamples; i++ {
		col := 0
		for j := 0; j < e.nFeatures; j++ {
			nCats := len(e.categories[j])
			outCols := e.outputColsPerFeature(j)

			found := false
			switch e.dropMode {
			case DropFirst:
				// If all zeros in this feature's columns → it's the dropped (first) category
				allZero := true
				for k := 0; k < outCols; k++ {
					if data[i*nOutCols+col+k] == 1.0 {
						out[i*e.nFeatures+j] = float64(e.categories[j][k+1]) // +1 because first is dropped
						allZero = false
						found = true
						break
					}
				}
				if allZero {
					out[i*e.nFeatures+j] = float64(e.categories[j][0])
					found = true
				}
			case DropIfBinary:
				if nCats == 2 {
					if data[i*nOutCols+col] == 1.0 {
						out[i*e.nFeatures+j] = float64(e.categories[j][1])
					} else {
						out[i*e.nFeatures+j] = float64(e.categories[j][0])
					}
					found = true
				} else {
					for k := 0; k < outCols; k++ {
						if data[i*nOutCols+col+k] == 1.0 {
							out[i*e.nFeatures+j] = float64(e.categories[j][k])
							found = true
							break
						}
					}
				}
			default: // DropNone
				for k := 0; k < outCols; k++ {
					if data[i*nOutCols+col+k] == 1.0 {
						out[i*e.nFeatures+j] = float64(e.categories[j][k])
						found = true
						break
					}
				}
			}

			if !found {
				// All zeros — could be unseen-ignore case; default to first category
				out[i*e.nFeatures+j] = float64(e.categories[j][0])
			}

			col += outCols
		}
	}

	return numgo.NewNDArray([]int{nSamples, e.nFeatures}, out), nil
}

// FeatureNamesOut generates output feature names in "feature_category" format.
func (e *OneHotEncoder) FeatureNamesOut() ([]string, error) {
	if !e.fitted {
		return nil, base.ErrNotFitted("OneHotEncoder")
	}

	var names []string
	for j := 0; j < e.nFeatures; j++ {
		prefix := "x" + itoa(j)
		if j < len(e.featureNames) {
			prefix = e.featureNames[j]
		}

		startIdx := 0
		if e.dropMode == DropFirst && len(e.categories[j]) > 1 {
			startIdx = 1
		}
		if e.dropMode == DropIfBinary && len(e.categories[j]) == 2 {
			names = append(names, prefix+"_"+itoa(e.categories[j][1]))
			continue
		}

		for k := startIdx; k < len(e.categories[j]); k++ {
			names = append(names, prefix+"_"+itoa(e.categories[j][k]))
		}
	}

	return names, nil
}

type oneHotEncoderJSON struct {
	Categories   [][]int      `json:"categories"`
	NFeatures    int          `json:"n_features"`
	DropMode     DropMode     `json:"drop_mode"`
	UnseenAction UnseenAction `json:"unseen_action"`
	FeatureNames []string     `json:"feature_names"`
	Fitted       bool         `json:"fitted"`
}

// MarshalJSON serializes the fitted encoder state.
func (e *OneHotEncoder) MarshalJSON() ([]byte, error) {
	return json.Marshal(oneHotEncoderJSON{
		Categories:   e.categories,
		NFeatures:    e.nFeatures,
		DropMode:     e.dropMode,
		UnseenAction: e.unseenAction,
		FeatureNames: e.featureNames,
		Fitted:       e.fitted,
	})
}

// UnmarshalJSON restores a fitted encoder from JSON.
func (e *OneHotEncoder) UnmarshalJSON(data []byte) error {
	var v oneHotEncoderJSON
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	e.categories = v.Categories
	e.nFeatures = v.NFeatures
	e.dropMode = v.DropMode
	e.unseenAction = v.UnseenAction
	e.featureNames = v.FeatureNames
	e.fitted = v.Fitted
	return nil
}
