package transform

import (
	"encoding/json"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// UnseenAction defines behavior when unseen categories are encountered during Transform.
type UnseenAction int

const (
	// UnseenError returns an error for unseen categories (default).
	UnseenError UnseenAction = iota
	// UnseenIgnore maps unseen categories to -1.
	UnseenIgnore
	// UnseenUseEncodedValue maps unseen categories to a user-specified encoded value.
	UnseenUseEncodedValue
)

// LabelEncoder encodes string labels as contiguous integers (0 to n_classes-1).
// Labels are sorted alphabetically to ensure deterministic encoding.
//
// The encoder works via a two-step process:
//  1. Fit: provide labels as a 1D NDArray of float64 (representing string indices or raw values).
//     Alternatively, use FitStrings for direct string input.
//  2. Transform: maps values to their integer codes.
//
// For string-based workflows, use FitStrings/TransformStrings/InverseTransformStrings.
type LabelEncoder struct {
	classes      []string
	classToIndex map[string]int
	unseenAction UnseenAction
	encodedValue int
	fitted       bool
}

// NewLabelEncoder creates a new LabelEncoder with default options (error on unseen).
func NewLabelEncoder() *LabelEncoder {
	return &LabelEncoder{unseenAction: UnseenError}
}

// WithUnseenAction sets the behavior for unseen categories during Transform.
func (e *LabelEncoder) WithUnseenAction(action UnseenAction) *LabelEncoder {
	e.unseenAction = action
	return e
}

// WithEncodedValue sets the value used for unseen categories when
// UnseenUseEncodedValue action is set.
func (e *LabelEncoder) WithEncodedValue(v int) *LabelEncoder {
	e.encodedValue = v
	return e
}

// FitStrings learns the label vocabulary from string labels.
func (e *LabelEncoder) FitStrings(labels []string) error {
	if len(labels) == 0 {
		return base.ErrInvalidInput("LabelEncoder requires at least one label")
	}

	// Collect unique labels
	seen := make(map[string]bool)
	for _, l := range labels {
		seen[l] = true
	}

	e.classes = make([]string, 0, len(seen))
	for l := range seen {
		e.classes = append(e.classes, l)
	}
	sort.Strings(e.classes)

	e.classToIndex = make(map[string]int, len(e.classes))
	for i, c := range e.classes {
		e.classToIndex[c] = i
	}

	e.fitted = true
	return nil
}

// TransformStrings encodes string labels to integer codes.
func (e *LabelEncoder) TransformStrings(labels []string) ([]int, error) {
	if !e.fitted {
		return nil, base.ErrNotFitted("LabelEncoder")
	}

	result := make([]int, len(labels))
	for i, l := range labels {
		idx, ok := e.classToIndex[l]
		if !ok {
			switch e.unseenAction {
			case UnseenError:
				return nil, base.ErrInvalidInput("unseen label: " + l)
			case UnseenIgnore:
				result[i] = -1
			case UnseenUseEncodedValue:
				result[i] = e.encodedValue
			}
		} else {
			result[i] = idx
		}
	}
	return result, nil
}

// InverseTransformStrings converts integer codes back to string labels.
func (e *LabelEncoder) InverseTransformStrings(codes []int) ([]string, error) {
	if !e.fitted {
		return nil, base.ErrNotFitted("LabelEncoder")
	}

	result := make([]string, len(codes))
	for i, c := range codes {
		if c < 0 || c >= len(e.classes) {
			return nil, base.ErrInvalidInput("invalid code: " + itoa(c))
		}
		result[i] = e.classes[c]
	}
	return result, nil
}

// Classes returns the learned class labels in sorted order.
func (e *LabelEncoder) Classes() []string {
	if !e.fitted {
		return nil
	}
	out := make([]string, len(e.classes))
	copy(out, e.classes)
	return out
}

// Fit satisfies the FitTransformer interface. Treats the 1D NDArray values
// as float64 labels (useful for numeric categorical variables).
func (e *LabelEncoder) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	if err := base.ValidateArray(X); err != nil {
		return err
	}
	if X.Ndim() != 1 {
		return base.ErrInvalidInput("LabelEncoder.Fit requires 1D input")
	}
	data := X.Data()
	labels := make([]string, len(data))
	for i, v := range data {
		labels[i] = formatFloat(v)
	}
	return e.FitStrings(labels)
}

// Transform satisfies the FitTransformer interface. Maps float64 values to
// their integer codes as a 1D NDArray.
func (e *LabelEncoder) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !e.fitted {
		return nil, base.ErrNotFitted("LabelEncoder")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	if X.Ndim() != 1 {
		return nil, base.ErrInvalidInput("LabelEncoder.Transform requires 1D input")
	}
	data := X.Data()
	labels := make([]string, len(data))
	for i, v := range data {
		labels[i] = formatFloat(v)
	}
	codes, err := e.TransformStrings(labels)
	if err != nil {
		return nil, err
	}
	out := make([]float64, len(codes))
	for i, c := range codes {
		out[i] = float64(c)
	}
	return numgo.NewNDArray([]int{len(out)}, out), nil
}

// FitTransform fits and transforms in one step.
func (e *LabelEncoder) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := e.Fit(X, y...); err != nil {
		return nil, err
	}
	return e.Transform(X)
}

// InverseTransform converts a 1D NDArray of integer codes back to float64 label values.
func (e *LabelEncoder) InverseTransform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !e.fitted {
		return nil, base.ErrNotFitted("LabelEncoder")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	data := X.Data()
	codes := make([]int, len(data))
	for i, v := range data {
		codes[i] = int(v)
	}
	labels, err := e.InverseTransformStrings(codes)
	if err != nil {
		return nil, err
	}
	// Parse labels back to float64
	out := make([]float64, len(labels))
	for i, l := range labels {
		out[i] = parseFloat(l)
	}
	return numgo.NewNDArray([]int{len(out)}, out), nil
}

// FeatureNamesOut returns a single feature name.
func (e *LabelEncoder) FeatureNamesOut() ([]string, error) {
	if !e.fitted {
		return nil, base.ErrNotFitted("LabelEncoder")
	}
	return []string{"encoded"}, nil
}

type labelEncoderJSON struct {
	Classes      []string     `json:"classes"`
	UnseenAction UnseenAction `json:"unseen_action"`
	EncodedValue int          `json:"encoded_value"`
	Fitted       bool         `json:"fitted"`
}

// MarshalJSON serializes the fitted encoder state.
func (e *LabelEncoder) MarshalJSON() ([]byte, error) {
	return json.Marshal(labelEncoderJSON{
		Classes:      e.classes,
		UnseenAction: e.unseenAction,
		EncodedValue: e.encodedValue,
		Fitted:       e.fitted,
	})
}

// UnmarshalJSON restores a fitted encoder from JSON.
func (e *LabelEncoder) UnmarshalJSON(data []byte) error {
	var v labelEncoderJSON
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	e.classes = v.Classes
	e.unseenAction = v.UnseenAction
	e.encodedValue = v.EncodedValue
	e.fitted = v.Fitted
	e.classToIndex = make(map[string]int, len(e.classes))
	for i, c := range e.classes {
		e.classToIndex[c] = i
	}
	return nil
}
