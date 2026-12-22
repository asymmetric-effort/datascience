package feature

import (
	"encoding/json"
	"math"
	"sort"
	"strconv"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// BinStrategy defines the binning strategy.
type BinStrategy int

const (
	// BinUniform creates equal-width bins.
	BinUniform BinStrategy = iota
	// BinQuantile creates equal-frequency bins.
	BinQuantile
	// BinKMeans creates bins aligned with 1D k-means cluster centers.
	BinKMeans
)

// BinEncode defines the output encoding.
type BinEncode int

const (
	// EncodeOrdinal outputs bin indices as integers (default).
	EncodeOrdinal BinEncode = iota
	// EncodeOneHot outputs one-hot encoded binary indicators per bin.
	EncodeOneHot
)

// KBinsDiscretizer bins continuous features into discrete intervals.
type KBinsDiscretizer struct {
	nBins     int
	strategy  BinStrategy
	encode    BinEncode
	binEdges  [][]float64 // per-feature bin edges (nBins+1 values)
	nFeatures int
	fitted    bool
}

// NewKBinsDiscretizer creates a new KBinsDiscretizer with 5 bins, uniform strategy.
func NewKBinsDiscretizer() *KBinsDiscretizer {
	return &KBinsDiscretizer{nBins: 5, strategy: BinUniform, encode: EncodeOrdinal}
}

// WithNBins sets the number of bins.
func (d *KBinsDiscretizer) WithNBins(n int) *KBinsDiscretizer {
	d.nBins = n
	return d
}

// WithStrategy sets the binning strategy.
func (d *KBinsDiscretizer) WithStrategy(s BinStrategy) *KBinsDiscretizer {
	d.strategy = s
	return d
}

// WithEncode sets the output encoding.
func (d *KBinsDiscretizer) WithEncode(e BinEncode) *KBinsDiscretizer {
	d.encode = e
	return d
}

// Fit computes bin edges per feature from training data.
func (d *KBinsDiscretizer) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	if err := base.ValidateArray(X); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) != 2 {
		return base.ErrInvalidInput("KBinsDiscretizer requires 2D input")
	}
	if d.nBins < 2 {
		return base.ErrInvalidInput("n_bins must be >= 2")
	}
	nSamples, nFeatures := shape[0], shape[1]
	d.nFeatures = nFeatures
	d.binEdges = make([][]float64, nFeatures)
	data := X.Data()

	for j := 0; j < nFeatures; j++ {
		col := make([]float64, nSamples)
		for i := 0; i < nSamples; i++ {
			col[i] = data[i*nFeatures+j]
		}
		sort.Float64s(col)

		switch d.strategy {
		case BinUniform:
			d.binEdges[j] = uniformBinEdges(col[0], col[len(col)-1], d.nBins)
		case BinQuantile:
			d.binEdges[j] = quantileBinEdges(col, d.nBins)
		case BinKMeans:
			d.binEdges[j] = kmeansBinEdges(col, d.nBins)
		}
	}

	d.fitted = true
	return nil
}

// uniformBinEdges creates nBins equal-width bins between min and max.
func uniformBinEdges(min, max float64, nBins int) []float64 {
	edges := make([]float64, nBins+1)
	step := (max - min) / float64(nBins)
	for i := 0; i <= nBins; i++ {
		edges[i] = min + float64(i)*step
	}
	return edges
}

// quantileBinEdges creates nBins equal-frequency bins from sorted data.
func quantileBinEdges(sorted []float64, nBins int) []float64 {
	n := len(sorted)
	edges := make([]float64, nBins+1)
	edges[0] = sorted[0]
	edges[nBins] = sorted[n-1]
	for i := 1; i < nBins; i++ {
		p := float64(i) / float64(nBins)
		idx := p * float64(n-1)
		lo := int(math.Floor(idx))
		hi := int(math.Ceil(idx))
		if lo == hi {
			edges[i] = sorted[lo]
		} else {
			frac := idx - float64(lo)
			edges[i] = sorted[lo]*(1-frac) + sorted[hi]*frac
		}
	}
	return edges
}

// kmeansBinEdges creates bins aligned with 1D k-means cluster centers.
func kmeansBinEdges(sorted []float64, nBins int) []float64 {
	n := len(sorted)
	// Initialize centers evenly
	centers := make([]float64, nBins)
	for i := 0; i < nBins; i++ {
		p := (float64(i) + 0.5) / float64(nBins)
		idx := int(p * float64(n-1))
		centers[i] = sorted[idx]
	}

	// Run Lloyd's algorithm (iterative, max 100 iterations)
	for iter := 0; iter < 100; iter++ {
		// Assign each point to nearest center
		sums := make([]float64, nBins)
		counts := make([]int, nBins)
		for _, v := range sorted {
			bestK := 0
			bestDist := math.Abs(v - centers[0])
			for k := 1; k < nBins; k++ {
				dist := math.Abs(v - centers[k])
				if dist < bestDist {
					bestDist = dist
					bestK = k
				}
			}
			sums[bestK] += v
			counts[bestK]++
		}

		// Update centers
		converged := true
		for k := 0; k < nBins; k++ {
			if counts[k] > 0 {
				newCenter := sums[k] / float64(counts[k])
				if math.Abs(newCenter-centers[k]) > 1e-10 {
					converged = false
				}
				centers[k] = newCenter
			}
		}
		if converged {
			break
		}
	}

	// Sort centers and compute edges as midpoints between adjacent centers
	sort.Float64s(centers)
	edges := make([]float64, nBins+1)
	edges[0] = sorted[0]
	edges[nBins] = sorted[len(sorted)-1]
	for i := 1; i < nBins; i++ {
		edges[i] = (centers[i-1] + centers[i]) / 2
	}
	return edges
}

// Transform assigns each value to its bin index.
func (d *KBinsDiscretizer) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !d.fitted {
		return nil, base.ErrNotFitted("KBinsDiscretizer")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	if len(shape) != 2 || shape[1] != d.nFeatures {
		return nil, base.ErrInvalidInput("shape mismatch: expected " +
			strconv.Itoa(d.nFeatures) + " features")
	}

	nSamples := shape[0]
	src := X.Data()

	if d.encode == EncodeOneHot {
		return d.transformOneHot(nSamples, src)
	}
	return d.transformOrdinal(nSamples, src)
}

func (d *KBinsDiscretizer) transformOrdinal(nSamples int, src []float64) (*numgo.NDArray, error) {
	out := make([]float64, nSamples*d.nFeatures)
	for i := 0; i < nSamples; i++ {
		for j := 0; j < d.nFeatures; j++ {
			v := src[i*d.nFeatures+j]
			out[i*d.nFeatures+j] = float64(d.findBin(j, v))
		}
	}
	return numgo.NewNDArray([]int{nSamples, d.nFeatures}, out), nil
}

func (d *KBinsDiscretizer) transformOneHot(nSamples int, src []float64) (*numgo.NDArray, error) {
	nOutCols := d.nFeatures * d.nBins
	out := make([]float64, nSamples*nOutCols)
	for i := 0; i < nSamples; i++ {
		for j := 0; j < d.nFeatures; j++ {
			v := src[i*d.nFeatures+j]
			binIdx := d.findBin(j, v)
			out[i*nOutCols+j*d.nBins+binIdx] = 1.0
		}
	}
	return numgo.NewNDArray([]int{nSamples, nOutCols}, out), nil
}

// findBin returns the bin index (0 to nBins-1) for a value in feature j.
func (d *KBinsDiscretizer) findBin(feature int, value float64) int {
	edges := d.binEdges[feature]
	for k := 1; k < len(edges); k++ {
		if value <= edges[k] {
			return k - 1
		}
	}
	return len(edges) - 2 // last bin
}

// FitTransform fits and transforms in one step.
func (d *KBinsDiscretizer) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := d.Fit(X, y...); err != nil {
		return nil, err
	}
	return d.Transform(X)
}

// BinEdges returns the computed bin edges per feature.
func (d *KBinsDiscretizer) BinEdges() [][]float64 {
	if !d.fitted {
		return nil
	}
	out := make([][]float64, len(d.binEdges))
	for i, edges := range d.binEdges {
		out[i] = make([]float64, len(edges))
		copy(out[i], edges)
	}
	return out
}

// FeatureNamesOut returns output feature names.
func (d *KBinsDiscretizer) FeatureNamesOut() ([]string, error) {
	if !d.fitted {
		return nil, base.ErrNotFitted("KBinsDiscretizer")
	}
	if d.encode == EncodeOneHot {
		names := make([]string, d.nFeatures*d.nBins)
		for j := 0; j < d.nFeatures; j++ {
			for k := 0; k < d.nBins; k++ {
				names[j*d.nBins+k] = "x" + strconv.Itoa(j) + "_bin" + strconv.Itoa(k)
			}
		}
		return names, nil
	}
	names := make([]string, d.nFeatures)
	for i := range names {
		names[i] = "x" + strconv.Itoa(i)
	}
	return names, nil
}

type kBinsDiscretizerJSON struct {
	NBins     int         `json:"n_bins"`
	Strategy  BinStrategy `json:"strategy"`
	Encode    BinEncode   `json:"encode"`
	BinEdges  [][]float64 `json:"bin_edges"`
	NFeatures int         `json:"n_features"`
	Fitted    bool        `json:"fitted"`
}

// MarshalJSON serializes the fitted discretizer.
func (d *KBinsDiscretizer) MarshalJSON() ([]byte, error) {
	return json.Marshal(kBinsDiscretizerJSON{
		NBins:     d.nBins,
		Strategy:  d.strategy,
		Encode:    d.encode,
		BinEdges:  d.binEdges,
		NFeatures: d.nFeatures,
		Fitted:    d.fitted,
	})
}

// UnmarshalJSON restores a fitted discretizer.
func (d *KBinsDiscretizer) UnmarshalJSON(data []byte) error {
	var v kBinsDiscretizerJSON
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	d.nBins = v.NBins
	d.strategy = v.Strategy
	d.encode = v.Encode
	d.binEdges = v.BinEdges
	d.nFeatures = v.NFeatures
	d.fitted = v.Fitted
	return nil
}
