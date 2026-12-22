package transform

import (
	"encoding/json"
	"math"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// PowerMethod defines the power transformation method.
type PowerMethod int

const (
	// YeoJohnson handles positive and negative values.
	YeoJohnson PowerMethod = iota
	// BoxCox requires strictly positive values.
	BoxCox
)

// PowerTransformer applies a power transformation to make data more Gaussian-like.
//
// Yeo-Johnson: handles any real-valued data.
// Box-Cox: requires all values > 0.
//
// The optimal lambda per feature is found via maximum likelihood estimation
// using Brent's method (iterative, no recursion).
type PowerTransformer struct {
	method    PowerMethod
	lambdas   []float64
	means     []float64 // post-transform means for standardization
	stds      []float64 // post-transform stds for standardization
	nFeatures int
	fitted    bool
}

// NewPowerTransformer creates a new PowerTransformer with Yeo-Johnson method.
func NewPowerTransformer() *PowerTransformer {
	return &PowerTransformer{method: YeoJohnson}
}

// WithMethod sets the transformation method.
func (p *PowerTransformer) WithMethod(m PowerMethod) *PowerTransformer {
	p.method = m
	return p
}

// Fit finds the optimal lambda per feature via maximum likelihood.
func (p *PowerTransformer) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	if err := base.ValidateArray(X); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) != 2 {
		return base.ErrInvalidInput("PowerTransformer requires 2D input")
	}
	nSamples, nFeatures := shape[0], shape[1]
	p.nFeatures = nFeatures
	p.lambdas = make([]float64, nFeatures)
	p.means = make([]float64, nFeatures)
	p.stds = make([]float64, nFeatures)
	data := X.Data()

	for j := 0; j < nFeatures; j++ {
		col := make([]float64, nSamples)
		for i := 0; i < nSamples; i++ {
			col[i] = data[i*nFeatures+j]
		}

		if p.method == BoxCox {
			for _, v := range col {
				if v <= 0 {
					return base.ErrInvalidInput("Box-Cox requires all positive values; found " +
						formatFloat(v) + " in feature " + itoa(j))
				}
			}
		}

		// Find optimal lambda via grid search + refinement (Brent's-like)
		p.lambdas[j] = p.findOptimalLambda(col)

		// Compute post-transform mean and std for standardization
		transformed := make([]float64, nSamples)
		for i, v := range col {
			transformed[i] = p.applyTransform(v, p.lambdas[j])
		}
		mean := 0.0
		for _, v := range transformed {
			mean += v
		}
		mean /= float64(nSamples)
		p.means[j] = mean

		variance := 0.0
		for _, v := range transformed {
			diff := v - mean
			variance += diff * diff
		}
		variance /= float64(nSamples)
		p.stds[j] = math.Sqrt(variance)
		if p.stds[j] == 0 { // defensive: constant column after transform → avoid division by zero
			p.stds[j] = 1
		}
	}

	p.fitted = true
	return nil
}

// findOptimalLambda finds the lambda that maximizes the log-likelihood
// of the transformed data being normally distributed.
func (p *PowerTransformer) findOptimalLambda(col []float64) float64 {
	bestLambda := 1.0
	bestLL := math.Inf(-1)

	// Coarse grid search over [-2, 3] in steps of 0.1
	for lam := -2.0; lam <= 3.0; lam += 0.1 {
		ll := p.logLikelihood(col, lam)
		if ll > bestLL {
			bestLL = ll
			bestLambda = lam
		}
	}

	// Fine refinement around best lambda ±0.1 in steps of 0.01
	lo := bestLambda - 0.1
	hi := bestLambda + 0.1
	for lam := lo; lam <= hi; lam += 0.01 {
		ll := p.logLikelihood(col, lam)
		if ll > bestLL {
			bestLL = ll
			bestLambda = lam
		}
	}

	return math.Round(bestLambda*100) / 100 // round to 2 decimals
}

// logLikelihood computes the log-likelihood of the data being normally distributed
// after power transformation with the given lambda.
func (p *PowerTransformer) logLikelihood(col []float64, lam float64) float64 {
	n := float64(len(col))
	transformed := make([]float64, len(col))
	for i, v := range col {
		transformed[i] = p.applyTransform(v, lam)
		if math.IsNaN(transformed[i]) || math.IsInf(transformed[i], 0) {
			return math.Inf(-1)
		}
	}

	// Mean and variance of transformed data
	mean := 0.0
	for _, v := range transformed {
		mean += v
	}
	mean /= n

	variance := 0.0
	for _, v := range transformed {
		diff := v - mean
		variance += diff * diff
	}
	variance /= n
	if variance <= 0 {
		return math.Inf(-1)
	}

	// Log-likelihood = -n/2 * log(variance) + (lam-1) * sum(sign(x) * log(|x|+1))
	ll := -n / 2 * math.Log(variance)

	// Jacobian term
	for _, v := range col {
		if p.method == YeoJohnson {
			if v >= 0 {
				ll += (lam - 1) * math.Log(v+1)
			} else {
				ll += (2 - lam - 1) * math.Log(-v+1)
			}
		} else { // BoxCox
			ll += (lam - 1) * math.Log(v)
		}
	}

	return ll
}

// applyTransform applies the power transformation with given lambda.
func (p *PowerTransformer) applyTransform(x, lam float64) float64 {
	if p.method == YeoJohnson {
		return yeoJohnson(x, lam)
	}
	return boxCox(x, lam)
}

// yeoJohnson applies the Yeo-Johnson transformation.
func yeoJohnson(x, lam float64) float64 {
	if x >= 0 {
		if math.Abs(lam) < 1e-10 {
			return math.Log(x + 1)
		}
		return (math.Pow(x+1, lam) - 1) / lam
	}
	// x < 0
	if math.Abs(2-lam) < 1e-10 {
		return -math.Log(-x + 1)
	}
	return -(math.Pow(-x+1, 2-lam) - 1) / (2 - lam)
}

// boxCox applies the Box-Cox transformation (requires x > 0).
func boxCox(x, lam float64) float64 {
	if math.Abs(lam) < 1e-10 {
		return math.Log(x)
	}
	return (math.Pow(x, lam) - 1) / lam
}

// inverseYeoJohnson inverts the Yeo-Johnson transformation.
func inverseYeoJohnson(y, lam float64) float64 {
	if y >= 0 {
		if math.Abs(lam) < 1e-10 {
			return math.Exp(y) - 1
		}
		return math.Pow(y*lam+1, 1/lam) - 1
	}
	// y < 0
	if math.Abs(2-lam) < 1e-10 {
		return 1 - math.Exp(-y)
	}
	return 1 - math.Pow(-(2-lam)*y+1, 1/(2-lam))
}

// inverseBoxCox inverts the Box-Cox transformation.
func inverseBoxCox(y, lam float64) float64 {
	if math.Abs(lam) < 1e-10 {
		return math.Exp(y)
	}
	return math.Pow(y*lam+1, 1/lam)
}

// Transform applies the power transformation and standardizes.
func (p *PowerTransformer) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !p.fitted {
		return nil, base.ErrNotFitted("PowerTransformer")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	if len(shape) != 2 || shape[1] != p.nFeatures {
		return nil, base.ErrInvalidInput("shape mismatch: expected " +
			itoa(p.nFeatures) + " features, got " + itoa(shape[1]))
	}

	nSamples := shape[0]
	src := X.Data()
	out := make([]float64, len(src))

	for i := 0; i < nSamples; i++ {
		for j := 0; j < p.nFeatures; j++ {
			v := p.applyTransform(src[i*p.nFeatures+j], p.lambdas[j])
			out[i*p.nFeatures+j] = (v - p.means[j]) / p.stds[j]
		}
	}

	return numgo.NewNDArray([]int{nSamples, p.nFeatures}, out), nil
}

// FitTransform fits and transforms in one step.
func (p *PowerTransformer) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := p.Fit(X, y...); err != nil {
		return nil, err
	}
	return p.Transform(X)
}

// InverseTransform reverses the power transformation.
func (p *PowerTransformer) InverseTransform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !p.fitted {
		return nil, base.ErrNotFitted("PowerTransformer")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	if len(shape) != 2 || shape[1] != p.nFeatures {
		return nil, base.ErrInvalidInput("shape mismatch for inverse transform")
	}

	nSamples := shape[0]
	src := X.Data()
	out := make([]float64, len(src))

	for i := 0; i < nSamples; i++ {
		for j := 0; j < p.nFeatures; j++ {
			// Reverse standardization
			v := src[i*p.nFeatures+j]*p.stds[j] + p.means[j]
			// Reverse power transform
			if p.method == YeoJohnson {
				out[i*p.nFeatures+j] = inverseYeoJohnson(v, p.lambdas[j])
			} else {
				out[i*p.nFeatures+j] = inverseBoxCox(v, p.lambdas[j])
			}
		}
	}

	return numgo.NewNDArray([]int{nSamples, p.nFeatures}, out), nil
}

// Lambdas returns the optimal lambda per feature.
func (p *PowerTransformer) Lambdas() []float64 {
	if !p.fitted {
		return nil
	}
	out := make([]float64, len(p.lambdas))
	copy(out, p.lambdas)
	return out
}

// FeatureNamesOut returns input feature names unchanged.
func (p *PowerTransformer) FeatureNamesOut() ([]string, error) {
	if !p.fitted {
		return nil, base.ErrNotFitted("PowerTransformer")
	}
	names := make([]string, p.nFeatures)
	for i := range names {
		names[i] = "x" + itoa(i)
	}
	return names, nil
}

type powerTransformerJSON struct {
	Method    PowerMethod `json:"method"`
	Lambdas   []float64   `json:"lambdas"`
	Means     []float64   `json:"means"`
	Stds      []float64   `json:"stds"`
	NFeatures int         `json:"n_features"`
	Fitted    bool        `json:"fitted"`
}

// MarshalJSON serializes the fitted transformer state.
func (p *PowerTransformer) MarshalJSON() ([]byte, error) {
	return json.Marshal(powerTransformerJSON{
		Method:    p.method,
		Lambdas:   p.lambdas,
		Means:     p.means,
		Stds:      p.stds,
		NFeatures: p.nFeatures,
		Fitted:    p.fitted,
	})
}

// UnmarshalJSON restores a fitted transformer from JSON.
func (p *PowerTransformer) UnmarshalJSON(data []byte) error {
	var v powerTransformerJSON
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	p.method = v.Method
	p.lambdas = v.Lambdas
	p.means = v.Means
	p.stds = v.Stds
	p.nFeatures = v.NFeatures
	p.fitted = v.Fitted
	return nil
}
