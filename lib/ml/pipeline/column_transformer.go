// Package pipeline provides Pipeline, FeatureUnion, and ColumnTransformer
// for composing ML workflows.
package pipeline

import (
	"encoding/json"
	"fmt"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// TransformerSpec pairs a named transformer with the column indices it handles.
type TransformerSpec struct {
	Name        string
	Transformer base.Estimator
	Columns     []int
}

// ColumnTransformer routes column subsets to different transformers and
// concatenates their outputs column-wise.
type ColumnTransformer struct {
	transformers []TransformerSpec
	remainder    string // "drop" (default) or "passthrough"
	nFeatures    int
	fitted       bool
}

// NewColumnTransformer creates a ColumnTransformer from a slice of TransformerSpecs.
// Each spec must implement base.Transformer.
func NewColumnTransformer(transformers []TransformerSpec) (*ColumnTransformer, error) {
	if len(transformers) == 0 {
		return nil, fmt.Errorf("column_transformer: empty transformers list")
	}
	for _, spec := range transformers {
		if _, ok := spec.Transformer.(base.Transformer); !ok {
			return nil, fmt.Errorf("column_transformer: spec %q must implement Transformer", spec.Name)
		}
		if len(spec.Columns) == 0 {
			return nil, fmt.Errorf("column_transformer: spec %q has no columns", spec.Name)
		}
	}
	return &ColumnTransformer{transformers: transformers, remainder: "drop"}, nil
}

// WithRemainder sets the strategy for unspecified columns: "drop" or "passthrough".
func (ct *ColumnTransformer) WithRemainder(strategy string) *ColumnTransformer {
	ct.remainder = strategy
	return ct
}

// Fit fits each transformer on its designated column subset.
func (ct *ColumnTransformer) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, nil); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) < 2 {
		return &base.InvalidInputError{Msg: "ColumnTransformer requires 2D input"}
	}
	ct.nFeatures = shape[1]

	for _, spec := range ct.transformers {
		sub, err := ct.extractColumns(X, spec.Columns)
		if err != nil {
			return fmt.Errorf("column_transformer: spec %q: %w", spec.Name, err)
		}
		t := spec.Transformer.(base.Transformer)
		if _, err := t.FitTransform(sub, y); err != nil {
			return fmt.Errorf("column_transformer: spec %q FitTransform failed: %w", spec.Name, err)
		}
	}
	ct.fitted = true
	return nil
}

// Transform applies each fitted transformer to its column subset and hconcats results.
func (ct *ColumnTransformer) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !ct.fitted {
		return nil, &base.NotFittedError{Name: "ColumnTransformer"}
	}
	shape := X.Shape()
	if len(shape) < 2 {
		return nil, &base.InvalidInputError{Msg: "ColumnTransformer requires 2D input"}
	}

	var outputs []*numgo.NDArray

	for _, spec := range ct.transformers {
		sub, err := ct.extractColumns(X, spec.Columns)
		if err != nil {
			return nil, fmt.Errorf("column_transformer: spec %q: %w", spec.Name, err)
		}
		t := spec.Transformer.(base.Transformer)
		out, err := t.Transform(sub)
		if err != nil {
			return nil, fmt.Errorf("column_transformer: spec %q Transform failed: %w", spec.Name, err)
		}
		outputs = append(outputs, out)
	}

	if ct.remainder == "passthrough" {
		used := ct.usedColumns()
		var passCols []int
		for c := 0; c < ct.nFeatures; c++ {
			if !used[c] {
				passCols = append(passCols, c)
			}
		}
		if len(passCols) > 0 {
			pass, err := ct.extractColumns(X, passCols)
			if err != nil {
				return nil, err
			}
			outputs = append(outputs, pass)
		}
	}

	if len(outputs) == 0 {
		nRows := shape[0]
		return numgo.NewNDArray([]int{nRows, 0}, nil), nil
	}
	return hconcat(outputs), nil
}

// FitTransform fits and transforms in one step.
func (ct *ColumnTransformer) FitTransform(X, y *numgo.NDArray) (*numgo.NDArray, error) {
	if err := ct.Fit(X, y); err != nil {
		return nil, err
	}
	return ct.Transform(X)
}

// GetParams returns hyperparameters.
func (ct *ColumnTransformer) GetParams() map[string]any {
	return map[string]any{
		"remainder": ct.remainder,
	}
}

// SetParams sets hyperparameters.
func (ct *ColumnTransformer) SetParams(params map[string]any) error {
	if v, ok := params["remainder"]; ok {
		s, ok := v.(string)
		if !ok || (s != "drop" && s != "passthrough") {
			return fmt.Errorf("column_transformer: remainder must be \"drop\" or \"passthrough\"")
		}
		ct.remainder = s
	}
	return nil
}

// extractColumns extracts a subset of columns from X into a new NDArray.
func (ct *ColumnTransformer) extractColumns(X *numgo.NDArray, cols []int) (*numgo.NDArray, error) {
	shape := X.Shape()
	nRows, nCols := shape[0], shape[1]
	for _, c := range cols {
		if c < 0 || c >= nCols {
			return nil, fmt.Errorf("column index %d out of range [0, %d)", c, nCols)
		}
	}
	nOut := len(cols)
	data := make([]float64, nRows*nOut)
	xData := X.Data()
	for r := 0; r < nRows; r++ {
		for j, c := range cols {
			data[r*nOut+j] = xData[r*nCols+c]
		}
	}
	return numgo.NewNDArray([]int{nRows, nOut}, data), nil
}

// usedColumns returns a set of column indices already claimed by transformers.
func (ct *ColumnTransformer) usedColumns() map[int]bool {
	used := make(map[int]bool)
	for _, spec := range ct.transformers {
		for _, c := range spec.Columns {
			used[c] = true
		}
	}
	return used
}

// --- JSON serialization ---

type columnTransformerState struct {
	Remainder string `json:"remainder"`
	NFeatures int    `json:"n_features"`
	Fitted    bool   `json:"fitted"`
}

// MarshalJSON serializes the ColumnTransformer state (params only; fitted transformers are excluded).
func (ct *ColumnTransformer) MarshalJSON() ([]byte, error) {
	return json.Marshal(columnTransformerState{
		Remainder: ct.remainder,
		NFeatures: ct.nFeatures,
		Fitted:    ct.fitted,
	})
}

// UnmarshalJSON deserializes the ColumnTransformer state.
func (ct *ColumnTransformer) UnmarshalJSON(data []byte) error {
	var s columnTransformerState
	if err := json.Unmarshal(data, &s); err != nil {
		return err
	}
	ct.remainder = s.Remainder
	ct.nFeatures = s.NFeatures
	ct.fitted = s.Fitted
	return nil
}

// --- Interface assertions ---

var _ base.Estimator = (*ColumnTransformer)(nil)
var _ base.Transformer = (*ColumnTransformer)(nil)
