package feature

import (
	"encoding/json"
	"strconv"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// InteractionFeatures generates pairwise interaction terms (products) between
// all pairs of input features. For 3 features [x0, x1, x2], it produces
// [x0*x1, x0*x2, x1*x2].
type InteractionFeatures struct {
	nInputFeatures int
	pairs          [][2]int // pairs of feature indices
	fitted         bool
}

// NewInteractionFeatures creates a new InteractionFeatures transformer.
func NewInteractionFeatures() *InteractionFeatures {
	return &InteractionFeatures{}
}

// Fit computes the set of feature pairs.
func (f *InteractionFeatures) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	if err := base.ValidateArray(X); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) != 2 {
		return base.ErrInvalidInput("InteractionFeatures requires 2D input")
	}
	nF := shape[1]
	if nF < 2 {
		return base.ErrInvalidInput("InteractionFeatures requires at least 2 features")
	}
	f.nInputFeatures = nF
	f.pairs = nil
	for i := 0; i < nF; i++ {
		for j := i + 1; j < nF; j++ {
			f.pairs = append(f.pairs, [2]int{i, j})
		}
	}
	f.fitted = true
	return nil
}

// Transform generates interaction features.
func (f *InteractionFeatures) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !f.fitted {
		return nil, base.ErrNotFitted("InteractionFeatures")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	if len(shape) != 2 || shape[1] != f.nInputFeatures {
		return nil, base.ErrInvalidInput("shape mismatch: expected " +
			strconv.Itoa(f.nInputFeatures) + " features")
	}

	nSamples := shape[0]
	nPairs := len(f.pairs)
	src := X.Data()
	out := make([]float64, nSamples*nPairs)

	for i := 0; i < nSamples; i++ {
		for j, pair := range f.pairs {
			out[i*nPairs+j] = src[i*f.nInputFeatures+pair[0]] * src[i*f.nInputFeatures+pair[1]]
		}
	}

	return numgo.NewNDArray([]int{nSamples, nPairs}, out), nil
}

// FitTransform fits and transforms in one step.
func (f *InteractionFeatures) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := f.Fit(X, y...); err != nil {
		return nil, err
	}
	return f.Transform(X)
}

// FeatureNamesOut returns interaction feature names like "x0*x1".
func (f *InteractionFeatures) FeatureNamesOut() ([]string, error) {
	if !f.fitted {
		return nil, base.ErrNotFitted("InteractionFeatures")
	}
	names := make([]string, len(f.pairs))
	for i, pair := range f.pairs {
		names[i] = "x" + strconv.Itoa(pair[0]) + "*x" + strconv.Itoa(pair[1])
	}
	return names, nil
}

type interactionFeaturesJSON struct {
	NInputFeatures int      `json:"n_input_features"`
	Pairs          [][2]int `json:"pairs"`
	Fitted         bool     `json:"fitted"`
}

// MarshalJSON serializes the fitted transformer.
func (f *InteractionFeatures) MarshalJSON() ([]byte, error) {
	return json.Marshal(interactionFeaturesJSON{
		NInputFeatures: f.nInputFeatures,
		Pairs:          f.pairs,
		Fitted:         f.fitted,
	})
}

// UnmarshalJSON restores a fitted transformer.
func (f *InteractionFeatures) UnmarshalJSON(data []byte) error {
	var v interactionFeaturesJSON
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	f.nInputFeatures = v.NInputFeatures
	f.pairs = v.Pairs
	f.fitted = v.Fitted
	return nil
}
