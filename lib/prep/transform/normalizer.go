package transform

import (
	"encoding/json"
	"math"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// NormType defines the row-wise normalization method.
type NormType int

const (
	// NormL2 normalizes each row to unit Euclidean norm (default).
	NormL2 NormType = iota
	// NormL1 normalizes each row so the sum of absolute values equals 1.
	NormL1
	// NormMax normalizes each row so the maximum absolute value equals 1.
	NormMax
)

// Normalizer normalizes each row (sample) independently to unit norm.
// It is stateless — Fit is a no-op. Transform can be called without Fit.
// No InverseTransform because normalization is not uniquely invertible
// (the original magnitude is lost).
type Normalizer struct {
	norm      NormType
	nFeatures int
	fitted    bool
}

// NewNormalizer creates a new Normalizer with L2 norm (default).
func NewNormalizer() *Normalizer {
	return &Normalizer{norm: NormL2}
}

// WithNorm sets the normalization type.
func (n *Normalizer) WithNorm(norm NormType) *Normalizer {
	n.norm = norm
	return n
}

// Fit is a no-op — Normalizer is stateless. It records nFeatures for
// FeatureNamesOut and marks the transformer as fitted.
func (n *Normalizer) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	if err := base.ValidateArray(X); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) != 2 {
		return base.ErrInvalidInput("Normalizer requires 2D input")
	}
	n.nFeatures = shape[1]
	n.fitted = true
	return nil
}

// Transform normalizes each row to unit norm.
// Can be called without Fit (stateless).
func (n *Normalizer) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	if len(shape) != 2 {
		return nil, base.ErrInvalidInput("Normalizer requires 2D input")
	}

	nSamples, nFeatures := shape[0], shape[1]
	src := X.Data()
	out := make([]float64, len(src))

	for i := 0; i < nSamples; i++ {
		rowStart := i * nFeatures
		norm := n.computeNorm(src[rowStart : rowStart+nFeatures])

		if norm == 0 {
			// All-zero row: leave as zeros (no division by zero)
			copy(out[rowStart:rowStart+nFeatures], src[rowStart:rowStart+nFeatures])
		} else {
			for j := 0; j < nFeatures; j++ {
				out[rowStart+j] = src[rowStart+j] / norm
			}
		}
	}

	if !n.fitted {
		n.nFeatures = nFeatures
	}

	return numgo.NewNDArray([]int{nSamples, nFeatures}, out), nil
}

// computeNorm computes the norm of a row based on the configured norm type.
func (n *Normalizer) computeNorm(row []float64) float64 {
	switch n.norm {
	case NormL1:
		sum := 0.0
		for _, v := range row {
			sum += math.Abs(v)
		}
		return sum
	case NormMax:
		maxAbs := 0.0
		for _, v := range row {
			a := math.Abs(v)
			if a > maxAbs {
				maxAbs = a
			}
		}
		return maxAbs
	default: // NormL2
		sumSq := 0.0
		for _, v := range row {
			sumSq += v * v
		}
		return math.Sqrt(sumSq)
	}
}

// FitTransform fits (no-op) and transforms.
func (n *Normalizer) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := n.Fit(X, y...); err != nil {
		return nil, err
	}
	return n.Transform(X)
}

// FeatureNamesOut returns input feature names unchanged.
func (n *Normalizer) FeatureNamesOut() ([]string, error) {
	if !n.fitted && n.nFeatures == 0 {
		return nil, base.ErrNotFitted("Normalizer")
	}
	names := make([]string, n.nFeatures)
	for i := range names {
		names[i] = "x" + itoa(i)
	}
	return names, nil
}

type normalizerJSON struct {
	Norm      NormType `json:"norm"`
	NFeatures int      `json:"n_features"`
	Fitted    bool     `json:"fitted"`
}

// MarshalJSON serializes the normalizer configuration.
func (n *Normalizer) MarshalJSON() ([]byte, error) {
	return json.Marshal(normalizerJSON{
		Norm:      n.norm,
		NFeatures: n.nFeatures,
		Fitted:    n.fitted,
	})
}

// UnmarshalJSON restores a normalizer from JSON.
func (n *Normalizer) UnmarshalJSON(data []byte) error {
	var v normalizerJSON
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	n.norm = v.Norm
	n.nFeatures = v.NFeatures
	n.fitted = v.Fitted
	return nil
}
