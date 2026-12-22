// Package feature provides feature engineering transformers that create
// new features from existing ones.
package feature

import (
	"encoding/json"
	"math"
	"strconv"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// PolynomialFeatures generates polynomial and interaction features up to a
// given degree. For 2 features [x1, x2] with degree=2 and include_bias=true:
// [1, x1, x2, x1^2, x1*x2, x2^2]
type PolynomialFeatures struct {
	degree          int
	interactionOnly bool
	includeBias     bool
	nInputFeatures  int
	powers          [][]int  // each row is the exponent vector for one output feature
	names           []string // generated feature names
	fitted          bool
}

// NewPolynomialFeatures creates a new PolynomialFeatures with degree=2,
// include_bias=true, interaction_only=false.
func NewPolynomialFeatures() *PolynomialFeatures {
	return &PolynomialFeatures{degree: 2, includeBias: true}
}

// WithDegree sets the maximum polynomial degree.
func (p *PolynomialFeatures) WithDegree(d int) *PolynomialFeatures {
	p.degree = d
	return p
}

// WithInteractionOnly sets whether to include only interaction terms (no x^n).
func (p *PolynomialFeatures) WithInteractionOnly(v bool) *PolynomialFeatures {
	p.interactionOnly = v
	return p
}

// WithIncludeBias sets whether to include a bias (constant 1) column.
func (p *PolynomialFeatures) WithIncludeBias(v bool) *PolynomialFeatures {
	p.includeBias = v
	return p
}

// Fit computes the set of polynomial terms based on input dimensions.
func (p *PolynomialFeatures) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	if err := base.ValidateArray(X); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) != 2 {
		return base.ErrInvalidInput("PolynomialFeatures requires 2D input")
	}
	p.nInputFeatures = shape[1]
	p.powers = nil
	p.names = nil

	// Generate all exponent combinations with total degree <= p.degree
	nF := p.nInputFeatures
	p.generatePowers(make([]int, nF), 0, p.degree)

	// Generate feature names
	p.names = make([]string, len(p.powers))
	for i, pw := range p.powers {
		p.names[i] = p.powerToName(pw)
	}

	p.fitted = true
	return nil
}

// generatePowers recursively (via iterative stack) generates all exponent vectors.
func (p *PolynomialFeatures) generatePowers(current []int, featureIdx, remainingDegree int) {
	nF := len(current)

	if featureIdx == nF {
		totalDeg := 0
		maxSingle := 0
		nonZeroCount := 0
		for _, e := range current {
			totalDeg += e
			if e > maxSingle {
				maxSingle = e
			}
			if e > 0 {
				nonZeroCount++
			}
		}

		// Skip degree 0 (bias) if not included
		if totalDeg == 0 && !p.includeBias {
			return
		}

		// interaction_only: skip terms where any single exponent > 1
		if p.interactionOnly && maxSingle > 1 {
			return
		}

		pw := make([]int, nF)
		copy(pw, current)
		p.powers = append(p.powers, pw)
		return
	}

	// For the last feature, it gets whatever remains
	maxExp := remainingDegree
	for exp := 0; exp <= maxExp; exp++ {
		current[featureIdx] = exp
		p.generatePowers(current, featureIdx+1, remainingDegree-exp)
	}
	current[featureIdx] = 0
}

// powerToName converts an exponent vector to a feature name.
func (p *PolynomialFeatures) powerToName(pw []int) string {
	totalDeg := 0
	for _, e := range pw {
		totalDeg += e
	}
	if totalDeg == 0 {
		return "1"
	}

	name := ""
	for i, e := range pw {
		if e == 0 {
			continue
		}
		if name != "" {
			name += " "
		}
		fname := "x" + strconv.Itoa(i)
		if e == 1 {
			name += fname
		} else {
			name += fname + "^" + strconv.Itoa(e)
		}
	}
	return name
}

// Transform generates polynomial features for the input data.
func (p *PolynomialFeatures) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !p.fitted {
		return nil, base.ErrNotFitted("PolynomialFeatures")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	if len(shape) != 2 || shape[1] != p.nInputFeatures {
		return nil, base.ErrInvalidInput("shape mismatch: expected " +
			strconv.Itoa(p.nInputFeatures) + " features, got " + strconv.Itoa(shape[1]))
	}

	nSamples := shape[0]
	nOutFeatures := len(p.powers)
	src := X.Data()
	out := make([]float64, nSamples*nOutFeatures)

	for i := 0; i < nSamples; i++ {
		for j, pw := range p.powers {
			val := 1.0
			for k, exp := range pw {
				if exp > 0 {
					val *= math.Pow(src[i*p.nInputFeatures+k], float64(exp))
				}
			}
			out[i*nOutFeatures+j] = val
		}
	}

	return numgo.NewNDArray([]int{nSamples, nOutFeatures}, out), nil
}

// FitTransform fits and transforms in one step.
func (p *PolynomialFeatures) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := p.Fit(X, y...); err != nil {
		return nil, err
	}
	return p.Transform(X)
}

// FeatureNamesOut returns the generated feature names.
func (p *PolynomialFeatures) FeatureNamesOut() ([]string, error) {
	if !p.fitted {
		return nil, base.ErrNotFitted("PolynomialFeatures")
	}
	out := make([]string, len(p.names))
	copy(out, p.names)
	return out, nil
}

// NOutputFeatures returns the number of output features.
func (p *PolynomialFeatures) NOutputFeatures() int {
	return len(p.powers)
}

type polynomialFeaturesJSON struct {
	Degree          int      `json:"degree"`
	InteractionOnly bool     `json:"interaction_only"`
	IncludeBias     bool     `json:"include_bias"`
	NInputFeatures  int      `json:"n_input_features"`
	Powers          [][]int  `json:"powers"`
	Names           []string `json:"names"`
	Fitted          bool     `json:"fitted"`
}

// MarshalJSON serializes the fitted transformer.
func (p *PolynomialFeatures) MarshalJSON() ([]byte, error) {
	return json.Marshal(polynomialFeaturesJSON{
		Degree:          p.degree,
		InteractionOnly: p.interactionOnly,
		IncludeBias:     p.includeBias,
		NInputFeatures:  p.nInputFeatures,
		Powers:          p.powers,
		Names:           p.names,
		Fitted:          p.fitted,
	})
}

// UnmarshalJSON restores a fitted transformer.
func (p *PolynomialFeatures) UnmarshalJSON(data []byte) error {
	var v polynomialFeaturesJSON
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	p.degree = v.Degree
	p.interactionOnly = v.InteractionOnly
	p.includeBias = v.IncludeBias
	p.nInputFeatures = v.NInputFeatures
	p.powers = v.Powers
	p.names = v.Names
	p.fitted = v.Fitted
	return nil
}
