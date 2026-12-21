package transform

import (
	"encoding/json"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// OrdinalEncoder encodes multiple categorical columns as ordinal integers.
// Each column maintains its own category-to-integer mapping.
// Categories are sorted alphabetically within each column for deterministic encoding.
type OrdinalEncoder struct {
	categories   [][]string       // per-column category lists (sorted)
	catToIndex   []map[string]int // per-column category→index maps
	nFeatures    int
	unseenAction UnseenAction
	encodedValue float64
	fitted       bool
}

// NewOrdinalEncoder creates a new OrdinalEncoder with default options (error on unseen).
func NewOrdinalEncoder() *OrdinalEncoder {
	return &OrdinalEncoder{unseenAction: UnseenError}
}

// WithUnseenAction sets the behavior for unseen categories during Transform.
func (e *OrdinalEncoder) WithUnseenAction(action UnseenAction) *OrdinalEncoder {
	e.unseenAction = action
	return e
}

// WithEncodedValue sets the value used for unseen categories when
// UnseenUseEncodedValue action is set.
func (e *OrdinalEncoder) WithEncodedValue(v float64) *OrdinalEncoder {
	e.encodedValue = v
	return e
}

// FitStringColumns learns the category vocabulary from string columns.
// columns is a [][]string where columns[j] contains all values for column j.
func (e *OrdinalEncoder) FitStringColumns(columns [][]string) error {
	if len(columns) == 0 {
		return base.ErrInvalidInput("OrdinalEncoder requires at least one column")
	}
	nRows := len(columns[0])
	for _, col := range columns {
		if len(col) != nRows {
			return base.ErrInvalidInput("all columns must have the same length")
		}
	}
	if nRows == 0 {
		return base.ErrInvalidInput("OrdinalEncoder requires at least one row")
	}

	e.nFeatures = len(columns)
	e.categories = make([][]string, e.nFeatures)
	e.catToIndex = make([]map[string]int, e.nFeatures)

	for j := 0; j < e.nFeatures; j++ {
		seen := make(map[string]bool)
		for _, v := range columns[j] {
			seen[v] = true
		}
		cats := make([]string, 0, len(seen))
		for c := range seen {
			cats = append(cats, c)
		}
		sort.Strings(cats)
		e.categories[j] = cats
		e.catToIndex[j] = make(map[string]int, len(cats))
		for i, c := range cats {
			e.catToIndex[j][c] = i
		}
	}

	e.fitted = true
	return nil
}

// TransformStringColumns encodes string columns to integer codes.
// Returns a 2D float64 array (nRows × nColumns).
func (e *OrdinalEncoder) TransformStringColumns(columns [][]string) (*numgo.NDArray, error) {
	if !e.fitted {
		return nil, base.ErrNotFitted("OrdinalEncoder")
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
			idx, ok := e.catToIndex[j][columns[j][i]]
			if !ok {
				switch e.unseenAction {
				case UnseenError:
					return nil, base.ErrInvalidInput("unseen category in column " +
						itoa(j) + ": " + columns[j][i])
				case UnseenIgnore:
					out[i*e.nFeatures+j] = -1
				case UnseenUseEncodedValue:
					out[i*e.nFeatures+j] = e.encodedValue
				}
			} else {
				out[i*e.nFeatures+j] = float64(idx)
			}
		}
	}

	return numgo.NewNDArray([]int{nRows, e.nFeatures}, out), nil
}

// InverseTransformStringColumns converts integer codes back to string categories.
func (e *OrdinalEncoder) InverseTransformStringColumns(X *numgo.NDArray) ([][]string, error) {
	if !e.fitted {
		return nil, base.ErrNotFitted("OrdinalEncoder")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	if len(shape) != 2 || shape[1] != e.nFeatures {
		return nil, base.ErrInvalidInput("shape mismatch for inverse transform")
	}

	nRows := shape[0]
	data := X.Data()
	columns := make([][]string, e.nFeatures)
	for j := 0; j < e.nFeatures; j++ {
		columns[j] = make([]string, nRows)
	}

	for i := 0; i < nRows; i++ {
		for j := 0; j < e.nFeatures; j++ {
			idx := int(data[i*e.nFeatures+j])
			if idx < 0 || idx >= len(e.categories[j]) {
				return nil, base.ErrInvalidInput("invalid code " + itoa(idx) +
					" in column " + itoa(j))
			}
			columns[j][i] = e.categories[j][idx]
		}
	}

	return columns, nil
}

// Categories returns the learned categories per column.
func (e *OrdinalEncoder) Categories() [][]string {
	if !e.fitted {
		return nil
	}
	out := make([][]string, len(e.categories))
	for j, cats := range e.categories {
		out[j] = make([]string, len(cats))
		copy(out[j], cats)
	}
	return out
}

// Fit satisfies the FitTransformer interface. Treats each column of the 2D
// NDArray as numeric categorical values (formatted as strings).
func (e *OrdinalEncoder) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	if err := base.ValidateArray(X); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) != 2 {
		return base.ErrInvalidInput("OrdinalEncoder.Fit requires 2D input")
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
	return e.FitStringColumns(columns)
}

// Transform satisfies the FitTransformer interface.
func (e *OrdinalEncoder) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !e.fitted {
		return nil, base.ErrNotFitted("OrdinalEncoder")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	if len(shape) != 2 || shape[1] != e.nFeatures {
		return nil, base.ErrInvalidInput("shape mismatch: expected " +
			itoa(e.nFeatures) + " features")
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
	return e.TransformStringColumns(columns)
}

// FitTransform fits and transforms in one step.
func (e *OrdinalEncoder) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := e.Fit(X, y...); err != nil {
		return nil, err
	}
	return e.Transform(X)
}

// InverseTransform reverses the encoding via NDArray interface.
func (e *OrdinalEncoder) InverseTransform(X *numgo.NDArray) (*numgo.NDArray, error) {
	cols, err := e.InverseTransformStringColumns(X)
	if err != nil {
		return nil, err
	}
	nRows := len(cols[0])
	out := make([]float64, nRows*e.nFeatures)
	for i := 0; i < nRows; i++ {
		for j := 0; j < e.nFeatures; j++ {
			out[i*e.nFeatures+j] = parseFloat(cols[j][i])
		}
	}
	return numgo.NewNDArray([]int{nRows, e.nFeatures}, out), nil
}

// FeatureNamesOut returns input feature names unchanged.
func (e *OrdinalEncoder) FeatureNamesOut() ([]string, error) {
	if !e.fitted {
		return nil, base.ErrNotFitted("OrdinalEncoder")
	}
	names := make([]string, e.nFeatures)
	for i := range names {
		names[i] = "x" + itoa(i)
	}
	return names, nil
}

type ordinalEncoderJSON struct {
	Categories   [][]string   `json:"categories"`
	UnseenAction UnseenAction `json:"unseen_action"`
	NFeatures    int          `json:"n_features"`
	Fitted       bool         `json:"fitted"`
}

// MarshalJSON serializes the fitted encoder state.
func (e *OrdinalEncoder) MarshalJSON() ([]byte, error) {
	return json.Marshal(ordinalEncoderJSON{
		Categories:   e.categories,
		UnseenAction: e.unseenAction,
		NFeatures:    e.nFeatures,
		Fitted:       e.fitted,
	})
}

// UnmarshalJSON restores a fitted encoder from JSON.
func (e *OrdinalEncoder) UnmarshalJSON(data []byte) error {
	var v ordinalEncoderJSON
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	e.categories = v.Categories
	e.unseenAction = v.UnseenAction
	e.nFeatures = v.NFeatures
	e.fitted = v.Fitted
	e.catToIndex = make([]map[string]int, e.nFeatures)
	for j, cats := range e.categories {
		e.catToIndex[j] = make(map[string]int, len(cats))
		for i, c := range cats {
			e.catToIndex[j][c] = i
		}
	}
	return nil
}
