package transform

import (
	"encoding/json"
	"math"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// OutputDistribution defines the target distribution for QuantileTransformer.
type OutputDistribution int

const (
	// DistUniform maps to uniform [0, 1].
	DistUniform OutputDistribution = iota
	// DistNormal maps to standard normal (mean=0, std=1) via inverse CDF.
	DistNormal
)

// QuantileTransformer maps features to a specified distribution (uniform or normal)
// using rank-based quantile transformation.
//
// During Fit, per-feature quantiles are computed from non-NaN values.
// During Transform, each value is mapped to its quantile rank, then
// optionally transformed to normal via the inverse CDF (probit function).
type QuantileTransformer struct {
	nQuantiles         int
	outputDistribution OutputDistribution
	quantiles          [][]float64 // per-feature quantile values (nQuantiles+1 points)
	nFeatures          int
	fitted             bool
}

// NewQuantileTransformer creates a new QuantileTransformer with defaults
// (1000 quantiles, uniform output).
func NewQuantileTransformer() *QuantileTransformer {
	return &QuantileTransformer{nQuantiles: 1000, outputDistribution: DistUniform}
}

// WithNQuantiles sets the number of quantiles to compute.
func (t *QuantileTransformer) WithNQuantiles(n int) *QuantileTransformer {
	t.nQuantiles = n
	return t
}

// WithOutputDistribution sets the target distribution.
func (t *QuantileTransformer) WithOutputDistribution(d OutputDistribution) *QuantileTransformer {
	t.outputDistribution = d
	return t
}

// Fit computes per-feature quantiles from training data.
func (t *QuantileTransformer) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	if err := base.ValidateArray(X); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) != 2 {
		return base.ErrInvalidInput("QuantileTransformer requires 2D input")
	}
	nSamples, nFeatures := shape[0], shape[1]
	t.nFeatures = nFeatures
	data := X.Data()

	// Clamp nQuantiles to nSamples
	nQ := t.nQuantiles
	if nQ > nSamples {
		nQ = nSamples
	}

	t.quantiles = make([][]float64, nFeatures)
	for j := 0; j < nFeatures; j++ {
		col := make([]float64, nSamples)
		for i := 0; i < nSamples; i++ {
			col[i] = data[i*nFeatures+j]
		}
		sort.Float64s(col)

		// Compute quantile values at evenly spaced percentiles
		t.quantiles[j] = make([]float64, nQ+1)
		for k := 0; k <= nQ; k++ {
			p := float64(k) / float64(nQ)
			idx := p * float64(nSamples-1)
			lo := int(math.Floor(idx))
			hi := int(math.Ceil(idx))
			if lo == hi {
				t.quantiles[j][k] = col[lo]
			} else {
				frac := idx - float64(lo)
				t.quantiles[j][k] = col[lo]*(1-frac) + col[hi]*frac
			}
		}
	}

	t.fitted = true
	return nil
}

// Transform maps values to their quantile rank, then optionally to normal.
func (t *QuantileTransformer) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !t.fitted {
		return nil, base.ErrNotFitted("QuantileTransformer")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	if len(shape) != 2 || shape[1] != t.nFeatures {
		return nil, base.ErrInvalidInput("shape mismatch: expected " +
			itoa(t.nFeatures) + " features, got " + itoa(shape[1]))
	}

	nSamples := shape[0]
	src := X.Data()
	out := make([]float64, len(src))

	for i := 0; i < nSamples; i++ {
		for j := 0; j < t.nFeatures; j++ {
			v := src[i*t.nFeatures+j]
			q := t.valueToQuantile(j, v)
			if t.outputDistribution == DistNormal {
				// Clamp to avoid ±Inf from probit at 0 or 1
				q = math.Max(1e-7, math.Min(1-1e-7, q))
				q = probit(q)
			}
			out[i*t.nFeatures+j] = q
		}
	}

	return numgo.NewNDArray([]int{nSamples, t.nFeatures}, out), nil
}

// valueToQuantile maps a value to its quantile rank [0, 1] using linear interpolation
// in the learned quantile table.
func (t *QuantileTransformer) valueToQuantile(feature int, value float64) float64 {
	qvals := t.quantiles[feature]
	n := len(qvals)

	if value <= qvals[0] {
		return 0.0
	}
	if value >= qvals[n-1] {
		return 1.0
	}

	// Binary search for the interval
	lo, hi := 0, n-1
	for lo < hi-1 {
		mid := (lo + hi) / 2
		if qvals[mid] <= value {
			lo = mid
		} else {
			hi = mid
		}
	}

	// Linear interpolation within interval
	span := qvals[hi] - qvals[lo]
	if span == 0 { // defensive: adjacent quantile values identical (e.g., constant-value data)
		return float64(lo) / float64(n-1)
	}
	frac := (value - qvals[lo]) / span
	return (float64(lo) + frac) / float64(n-1)
}

// probit is the inverse CDF of the standard normal distribution.
// Approximation using rational function (Abramowitz and Stegun).
func probit(p float64) float64 {
	if p <= 0 {
		return math.Inf(-1)
	}
	if p >= 1 {
		return math.Inf(1)
	}
	if p == 0.5 {
		return 0.0
	}
	if p > 0.5 {
		return -probit(1 - p)
	}

	// Rational approximation for 0 < p <= 0.5
	tt := math.Sqrt(-2.0 * math.Log(p))
	c0 := 2.515517
	c1 := 0.802853
	c2 := 0.010328
	d1 := 1.432788
	d2 := 0.189269
	d3 := 0.001308

	return -(tt - (c0+c1*tt+c2*tt*tt)/(1+d1*tt+d2*tt*tt+d3*tt*tt*tt))
}

// FitTransform fits and transforms in one step.
func (t *QuantileTransformer) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := t.Fit(X, y...); err != nil {
		return nil, err
	}
	return t.Transform(X)
}

// InverseTransform maps quantile values back to the original scale.
func (t *QuantileTransformer) InverseTransform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !t.fitted {
		return nil, base.ErrNotFitted("QuantileTransformer")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	if len(shape) != 2 || shape[1] != t.nFeatures {
		return nil, base.ErrInvalidInput("shape mismatch for inverse transform")
	}

	nSamples := shape[0]
	src := X.Data()
	out := make([]float64, len(src))

	for i := 0; i < nSamples; i++ {
		for j := 0; j < t.nFeatures; j++ {
			v := src[i*t.nFeatures+j]
			if t.outputDistribution == DistNormal {
				// Convert from normal to uniform via CDF
				v = normalCDF(v)
			}
			out[i*t.nFeatures+j] = t.quantileToValue(j, v)
		}
	}

	return numgo.NewNDArray([]int{nSamples, t.nFeatures}, out), nil
}

// quantileToValue maps a quantile rank [0, 1] back to a value via interpolation.
func (t *QuantileTransformer) quantileToValue(feature int, q float64) float64 {
	qvals := t.quantiles[feature]
	n := len(qvals)

	q = math.Max(0, math.Min(1, q))
	pos := q * float64(n-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))

	if lo == hi || lo >= n-1 {
		if lo >= n { // defensive: lo is clamped by q ∈ [0,1] so lo < n, but guard anyway
			lo = n - 1
		}
		return qvals[lo]
	}

	frac := pos - float64(lo)
	return qvals[lo]*(1-frac) + qvals[hi]*frac
}

// normalCDF is the cumulative distribution function of the standard normal.
func normalCDF(x float64) float64 {
	return 0.5 * (1 + math.Erf(x/math.Sqrt2))
}

// FeatureNamesOut returns input feature names unchanged.
func (t *QuantileTransformer) FeatureNamesOut() ([]string, error) {
	if !t.fitted {
		return nil, base.ErrNotFitted("QuantileTransformer")
	}
	names := make([]string, t.nFeatures)
	for i := range names {
		names[i] = "x" + itoa(i)
	}
	return names, nil
}

type quantileTransformerJSON struct {
	NQuantiles         int                `json:"n_quantiles"`
	OutputDistribution OutputDistribution `json:"output_distribution"`
	Quantiles          [][]float64        `json:"quantiles"`
	NFeatures          int                `json:"n_features"`
	Fitted             bool               `json:"fitted"`
}

// MarshalJSON serializes the fitted transformer state.
func (t *QuantileTransformer) MarshalJSON() ([]byte, error) {
	return json.Marshal(quantileTransformerJSON{
		NQuantiles:         t.nQuantiles,
		OutputDistribution: t.outputDistribution,
		Quantiles:          t.quantiles,
		NFeatures:          t.nFeatures,
		Fitted:             t.fitted,
	})
}

// UnmarshalJSON restores a fitted transformer from JSON.
func (t *QuantileTransformer) UnmarshalJSON(data []byte) error {
	var v quantileTransformerJSON
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	t.nQuantiles = v.NQuantiles
	t.outputDistribution = v.OutputDistribution
	t.quantiles = v.Quantiles
	t.nFeatures = v.NFeatures
	t.fitted = v.Fitted
	return nil
}
