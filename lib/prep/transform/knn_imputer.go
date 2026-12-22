package transform

import (
	"encoding/json"
	"math"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// KNNWeightType defines how neighbor values are weighted.
type KNNWeightType int

const (
	// KNNUniform weights all neighbors equally.
	KNNUniform KNNWeightType = iota
	// KNNDistance weights neighbors inversely by distance.
	KNNDistance
)

// KNNImputer fills missing (NaN) values using K-nearest neighbors.
// For each sample with missing values, it finds the K nearest neighbors
// (computed on non-missing features) and fills the missing values with
// the (weighted) average of the neighbors' values.
type KNNImputer struct {
	nNeighbors int
	weights    KNNWeightType
	trainData  []float64 // flattened training data for neighbor queries
	nSamples   int
	nFeatures  int
	fitted     bool
}

// NewKNNImputer creates a new KNNImputer with k=5, uniform weights.
func NewKNNImputer() *KNNImputer {
	return &KNNImputer{nNeighbors: 5, weights: KNNUniform}
}

// WithNNeighbors sets the number of neighbors to use.
func (imp *KNNImputer) WithNNeighbors(k int) *KNNImputer {
	imp.nNeighbors = k
	return imp
}

// WithWeights sets the neighbor weighting strategy.
func (imp *KNNImputer) WithWeights(w KNNWeightType) *KNNImputer {
	imp.weights = w
	return imp
}

// Fit stores the training data for neighbor queries.
func (imp *KNNImputer) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	if err := base.ValidateArray(X); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) != 2 {
		return base.ErrInvalidInput("KNNImputer requires 2D input")
	}
	imp.nSamples = shape[0]
	imp.nFeatures = shape[1]
	// Store a copy of the training data
	src := X.Data()
	imp.trainData = make([]float64, len(src))
	copy(imp.trainData, src)
	imp.fitted = true
	return nil
}

// Transform fills NaN values using K-nearest neighbors from training data.
func (imp *KNNImputer) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !imp.fitted {
		return nil, base.ErrNotFitted("KNNImputer")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	if len(shape) != 2 || shape[1] != imp.nFeatures {
		return nil, base.ErrInvalidInput("shape mismatch: expected " +
			itoa(imp.nFeatures) + " features")
	}

	nSamples := shape[0]
	src := X.Data()
	out := make([]float64, len(src))
	copy(out, src)

	for i := 0; i < nSamples; i++ {
		// Find which features are missing for this sample
		missingCols := make([]int, 0)
		for j := 0; j < imp.nFeatures; j++ {
			if math.IsNaN(out[i*imp.nFeatures+j]) {
				missingCols = append(missingCols, j)
			}
		}
		if len(missingCols) == 0 {
			continue
		}

		// If all features missing, fill with column means from training data
		if len(missingCols) == imp.nFeatures {
			for j := 0; j < imp.nFeatures; j++ {
				out[i*imp.nFeatures+j] = imp.columnMean(j)
			}
			continue
		}

		// Find K nearest neighbors using non-missing features
		k := imp.nNeighbors
		if k > imp.nSamples {
			k = imp.nSamples
		}
		neighborIdx, neighborDist := imp.findNeighbors(out[i*imp.nFeatures:(i+1)*imp.nFeatures], k)

		// Fill missing values from neighbors
		for _, j := range missingCols {
			out[i*imp.nFeatures+j] = imp.weightedAverage(neighborIdx, neighborDist, j)
		}
	}

	return numgo.NewNDArray([]int{nSamples, imp.nFeatures}, out), nil
}

// columnMean computes the mean of a training column, excluding NaN.
func (imp *KNNImputer) columnMean(j int) float64 {
	sum, count := 0.0, 0
	for i := 0; i < imp.nSamples; i++ {
		v := imp.trainData[i*imp.nFeatures+j]
		if !math.IsNaN(v) {
			sum += v
			count++
		}
	}
	if count == 0 {
		return 0
	}
	return sum / float64(count)
}

// findNeighbors finds the K nearest training samples to the query,
// using only non-NaN features for distance computation.
func (imp *KNNImputer) findNeighbors(query []float64, k int) ([]int, []float64) {
	type idxDist struct {
		idx  int
		dist float64
	}
	dists := make([]idxDist, 0, imp.nSamples)

	for ti := 0; ti < imp.nSamples; ti++ {
		d := imp.pairwiseDistance(query, imp.trainData[ti*imp.nFeatures:(ti+1)*imp.nFeatures])
		if !math.IsNaN(d) {
			dists = append(dists, idxDist{ti, d})
		}
	}

	// Partial sort to find top-k (insertion sort for simplicity, iterative)
	for i := 1; i < len(dists); i++ {
		key := dists[i]
		j := i - 1
		for j >= 0 && dists[j].dist > key.dist {
			dists[j+1] = dists[j]
			j--
		}
		dists[j+1] = key
	}

	if k > len(dists) { // defensive: fewer valid neighbors than k (e.g., all distances NaN)
		k = len(dists)
	}

	indices := make([]int, k)
	distances := make([]float64, k)
	for i := 0; i < k; i++ {
		indices[i] = dists[i].idx
		distances[i] = dists[i].dist
	}
	return indices, distances
}

// pairwiseDistance computes Euclidean distance using only shared non-NaN features.
func (imp *KNNImputer) pairwiseDistance(a, b []float64) float64 {
	sumSq := 0.0
	count := 0
	for j := 0; j < imp.nFeatures; j++ {
		if !math.IsNaN(a[j]) && !math.IsNaN(b[j]) {
			diff := a[j] - b[j]
			sumSq += diff * diff
			count++
		}
	}
	if count == 0 {
		return math.NaN()
	}
	return math.Sqrt(sumSq / float64(count))
}

// weightedAverage computes the imputed value for a feature from neighbors.
func (imp *KNNImputer) weightedAverage(indices []int, distances []float64, feature int) float64 {
	sum, weightSum := 0.0, 0.0

	for i, idx := range indices {
		v := imp.trainData[idx*imp.nFeatures+feature]
		if math.IsNaN(v) {
			continue
		}

		var w float64
		switch imp.weights {
		case KNNDistance:
			if distances[i] == 0 {
				return v // exact match
			}
			w = 1.0 / distances[i]
		default:
			w = 1.0
		}
		sum += v * w
		weightSum += w
	}

	if weightSum == 0 {
		return imp.columnMean(feature)
	}
	return sum / weightSum
}

// FitTransform fits and transforms in one step.
func (imp *KNNImputer) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := imp.Fit(X, y...); err != nil {
		return nil, err
	}
	return imp.Transform(X)
}

// FeatureNamesOut returns input feature names unchanged.
func (imp *KNNImputer) FeatureNamesOut() ([]string, error) {
	if !imp.fitted {
		return nil, base.ErrNotFitted("KNNImputer")
	}
	names := make([]string, imp.nFeatures)
	for i := range names {
		names[i] = "x" + itoa(i)
	}
	return names, nil
}

type knnImputerJSON struct {
	NNeighbors int           `json:"n_neighbors"`
	Weights    KNNWeightType `json:"weights"`
	TrainData  []float64     `json:"train_data"`
	NSamples   int           `json:"n_samples"`
	NFeatures  int           `json:"n_features"`
	Fitted     bool          `json:"fitted"`
}

func (imp *KNNImputer) MarshalJSON() ([]byte, error) {
	return json.Marshal(knnImputerJSON{
		NNeighbors: imp.nNeighbors, Weights: imp.weights,
		TrainData: imp.trainData, NSamples: imp.nSamples,
		NFeatures: imp.nFeatures, Fitted: imp.fitted,
	})
}

func (imp *KNNImputer) UnmarshalJSON(data []byte) error {
	var v knnImputerJSON
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	imp.nNeighbors = v.NNeighbors
	imp.weights = v.Weights
	imp.trainData = v.TrainData
	imp.nSamples = v.NSamples
	imp.nFeatures = v.NFeatures
	imp.fitted = v.Fitted
	return nil
}
