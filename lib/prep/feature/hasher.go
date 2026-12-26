package feature

import (
	"encoding/json"
	"hash/fnv"
	"strconv"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// FeatureHasher encodes high-cardinality categorical features using the
// hashing trick. Each feature value is hashed to an index in a fixed-size
// output vector, avoiding the need to maintain a vocabulary.
//
// This is useful for categorical features with many unique values where
// OneHotEncoder would produce prohibitively wide output.
type FeatureHasher struct {
	NFeatures int  // output dimensionality (default 256)
	Alternate bool // use signed hashing (alternating +1/-1) for collision mitigation
	fitted    bool
	nInput    int
}

// NewFeatureHasher creates a FeatureHasher with the given output size.
func NewFeatureHasher(nFeatures int) *FeatureHasher {
	if nFeatures <= 0 {
		nFeatures = 256
	}
	return &FeatureHasher{NFeatures: nFeatures}
}

// WithAlternate enables signed hashing where the sign bit of the hash
// determines +1 or -1, reducing collision bias.
func (fh *FeatureHasher) WithAlternate(alt bool) *FeatureHasher {
	fh.Alternate = alt
	return fh
}

// Fit records the input dimensions. FeatureHasher is stateless in terms
// of vocabulary, but Fit is required to satisfy the FitTransformer interface.
func (fh *FeatureHasher) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	if err := base.ValidateArray(X); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) < 2 {
		fh.nInput = 1
	} else {
		fh.nInput = shape[1]
	}
	fh.fitted = true
	return nil
}

// Transform hashes each feature value to an output column index.
// Each row in X is treated as a set of feature values. The output
// is a dense matrix of shape (nSamples, NFeatures).
func (fh *FeatureHasher) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !fh.fitted {
		return nil, &base.NotFittedError{Name: "FeatureHasher"}
	}
	shape := X.Shape()
	nSamples := shape[0]
	nCols := 1
	if len(shape) >= 2 {
		nCols = shape[1]
	}
	data := X.Data()

	out := make([]float64, nSamples*fh.NFeatures)
	for i := 0; i < nSamples; i++ {
		for j := 0; j < nCols; j++ {
			val := data[i*nCols+j]
			// Create a feature string "col:value" for hashing
			key := strconv.Itoa(j) + ":" + strconv.FormatFloat(val, 'g', -1, 64)
			h := fnv.New32a()
			h.Write([]byte(key))
			hashVal := h.Sum32()
			idx := int(hashVal) % fh.NFeatures
			if idx < 0 {
				idx += fh.NFeatures
			}
			if fh.Alternate {
				// Use high bit for sign
				if hashVal&1 == 0 {
					out[i*fh.NFeatures+idx] += 1
				} else {
					out[i*fh.NFeatures+idx] -= 1
				}
			} else {
				out[i*fh.NFeatures+idx] += 1
			}
		}
	}

	return numgo.NewNDArray([]int{nSamples, fh.NFeatures}, out), nil
}

// FitTransform fits and transforms in one step.
func (fh *FeatureHasher) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := fh.Fit(X); err != nil {
		return nil, err
	}
	return fh.Transform(X)
}

// GetParams returns the transformer parameters.
func (fh *FeatureHasher) GetParams() map[string]any {
	return map[string]any{
		"n_features": fh.NFeatures,
		"alternate":  fh.Alternate,
	}
}

// SetParams sets transformer parameters.
func (fh *FeatureHasher) SetParams(params map[string]any) error {
	if v, ok := params["n_features"]; ok {
		if n, ok := v.(float64); ok {
			fh.NFeatures = int(n)
		}
	}
	if v, ok := params["alternate"]; ok {
		if b, ok := v.(bool); ok {
			fh.Alternate = b
		}
	}
	return nil
}

type featureHasherState struct {
	NFeatures int  `json:"n_features"`
	Alternate bool `json:"alternate"`
	Fitted    bool `json:"fitted"`
	NInput    int  `json:"n_input"`
}

// MarshalJSON serializes the FeatureHasher state.
func (fh *FeatureHasher) MarshalJSON() ([]byte, error) {
	return json.Marshal(featureHasherState{
		NFeatures: fh.NFeatures,
		Alternate: fh.Alternate,
		Fitted:    fh.fitted,
		NInput:    fh.nInput,
	})
}

// UnmarshalJSON deserializes the FeatureHasher state.
func (fh *FeatureHasher) UnmarshalJSON(data []byte) error {
	var s featureHasherState
	if err := json.Unmarshal(data, &s); err != nil {
		return err
	}
	fh.NFeatures = s.NFeatures
	fh.Alternate = s.Alternate
	fh.fitted = s.Fitted
	fh.nInput = s.NInput
	return nil
}

// IsFitted returns true if Fit has been called.
func (fh *FeatureHasher) IsFitted() bool { return fh.fitted }

// InputFeatures returns the number of input features seen during Fit.
func (fh *FeatureHasher) InputFeatures() int { return fh.nInput }

// NaN handling: NaN values hash to their string representation "NaN",
// which produces a consistent output index. No special handling needed.

var _ base.FitTransformer = (*FeatureHasher)(nil)
var _ = (*FeatureHasher)(nil).MarshalJSON
var _ = (*FeatureHasher)(nil).UnmarshalJSON
