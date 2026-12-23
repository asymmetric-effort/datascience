// Package cluster provides clustering algorithms.
package cluster

import (
	"encoding/json"
	"math"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// KMeans implements k-means clustering with k-means++ initialization.
type KMeans struct {
	NClusters   int
	MaxIter     int
	NInit       int // number of random restarts (pick best inertia)
	Tol         float64
	RandomState int64

	centers [][]float64
	labels  []float64
	inertia float64
	nIter   int
	fitted  bool
}

func NewKMeans(nClusters int) *KMeans {
	return &KMeans{
		NClusters:   nClusters,
		MaxIter:     300,
		NInit:       10,
		Tol:         1e-4,
		RandomState: 42,
	}
}

func (km *KMeans) WithMaxIter(n int) *KMeans       { km.MaxIter = n; return km }
func (km *KMeans) WithNInit(n int) *KMeans         { km.NInit = n; return km }
func (km *KMeans) WithTol(t float64) *KMeans       { km.Tol = t; return km }
func (km *KMeans) WithRandomState(s int64) *KMeans { km.RandomState = s; return km }

func (km *KMeans) Fit(X, _ *numgo.NDArray) error {
	if X == nil {
		return &base.InvalidInputError{Msg: "X is nil"}
	}
	xShape := X.Shape()
	if len(xShape) < 2 {
		return &base.InvalidInputError{Msg: "X must be 2D"}
	}
	n, p := xShape[0], xShape[1]
	xd := X.Data()

	bestInertia := math.Inf(1)
	var bestCenters [][]float64
	var bestLabels []float64
	var bestNIter int

	for init := 0; init < km.NInit; init++ {
		seed := km.RandomState + int64(init)
		centers := kppInit(xd, n, p, km.NClusters, seed)
		labels := make([]float64, n)
		var inertia float64
		var nIter int

		for iter := 0; iter < km.MaxIter; iter++ {
			nIter = iter + 1
			// Assign
			inertia = 0
			for i := 0; i < n; i++ {
				xi := xd[i*p : (i+1)*p]
				bestK, bestDist := 0, math.Inf(1)
				for k := 0; k < km.NClusters; k++ {
					d := euclideanDist(xi, centers[k])
					if d < bestDist {
						bestDist = d
						bestK = k
					}
				}
				labels[i] = float64(bestK)
				inertia += bestDist * bestDist
			}

			// Update centers
			newCenters := make([][]float64, km.NClusters)
			counts := make([]int, km.NClusters)
			for k := 0; k < km.NClusters; k++ {
				newCenters[k] = make([]float64, p)
			}
			for i := 0; i < n; i++ {
				k := int(labels[i])
				for j := 0; j < p; j++ {
					newCenters[k][j] += xd[i*p+j]
				}
				counts[k]++
			}
			for k := 0; k < km.NClusters; k++ {
				if counts[k] > 0 {
					for j := 0; j < p; j++ {
						newCenters[k][j] /= float64(counts[k])
					}
				} else {
					// Reinitialize empty cluster to random point
					rng := uint64(seed + int64(iter*km.NClusters+k))
					rng = rng*6364136223846793005 + 1442695040888963407
					idx := int(rng>>33) % n
					copy(newCenters[k], xd[idx*p:(idx+1)*p])
				}
			}

			// Check convergence
			maxShift := 0.0
			for k := 0; k < km.NClusters; k++ {
				shift := euclideanDist(centers[k], newCenters[k])
				if shift > maxShift {
					maxShift = shift
				}
			}
			centers = newCenters
			if maxShift < km.Tol {
				break
			}
		}

		if inertia < bestInertia {
			bestInertia = inertia
			bestCenters = centers
			bestLabels = make([]float64, n)
			copy(bestLabels, labels)
			bestNIter = nIter
		}
	}

	km.centers = bestCenters
	km.labels = bestLabels
	km.inertia = bestInertia
	km.nIter = bestNIter
	km.fitted = true
	return nil
}

func (km *KMeans) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !km.fitted {
		return nil, &base.NotFittedError{Name: "KMeans"}
	}
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	xd := X.Data()
	labels := make([]float64, n)
	for i := 0; i < n; i++ {
		xi := xd[i*p : (i+1)*p]
		bestK, bestDist := 0, math.Inf(1)
		for k := 0; k < km.NClusters; k++ {
			d := euclideanDist(xi, km.centers[k])
			if d < bestDist {
				bestDist = d
				bestK = k
			}
		}
		labels[i] = float64(bestK)
	}
	return numgo.NewNDArray([]int{n}, labels), nil
}

func (km *KMeans) Labels() []float64           { return km.labels }
func (km *KMeans) ClusterCenters() [][]float64 { return km.centers }
func (km *KMeans) Inertia() float64            { return km.inertia }
func (km *KMeans) NIter() int                  { return km.nIter }

func (km *KMeans) Score(X, _ *numgo.NDArray) (float64, error) {
	if !km.fitted {
		return 0, &base.NotFittedError{Name: "KMeans"}
	}
	// Negative inertia (sklearn convention: higher is better)
	return -km.inertia, nil
}

func (km *KMeans) GetParams() map[string]any {
	return map[string]any{
		"n_clusters": km.NClusters, "max_iter": km.MaxIter,
		"n_init": km.NInit, "random_state": km.RandomState,
	}
}

func (km *KMeans) SetParams(params map[string]any) error {
	if v, ok := params["n_clusters"]; ok {
		if n, ok := v.(int); ok {
			km.NClusters = n
		}
	}
	if v, ok := params["max_iter"]; ok {
		if n, ok := v.(int); ok {
			km.MaxIter = n
		}
	}
	if v, ok := params["n_init"]; ok {
		if n, ok := v.(int); ok {
			km.NInit = n
		}
	}
	return nil
}

func (km *KMeans) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		NClusters int         `json:"n_clusters"`
		Centers   [][]float64 `json:"centers"`
		Labels    []float64   `json:"labels"`
		Inertia   float64     `json:"inertia"`
		NIter     int         `json:"n_iter"`
		Fitted    bool        `json:"fitted"`
	}{km.NClusters, km.centers, km.labels, km.inertia, km.nIter, km.fitted})
}

func (km *KMeans) UnmarshalJSON(data []byte) error {
	var aux struct {
		NClusters int         `json:"n_clusters"`
		Centers   [][]float64 `json:"centers"`
		Labels    []float64   `json:"labels"`
		Inertia   float64     `json:"inertia"`
		NIter     int         `json:"n_iter"`
		Fitted    bool        `json:"fitted"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	km.NClusters = aux.NClusters
	km.centers = aux.Centers
	km.labels = aux.Labels
	km.inertia = aux.Inertia
	km.nIter = aux.NIter
	km.fitted = aux.Fitted
	return nil
}

// --- MiniBatchKMeans ---

type MiniBatchKMeans struct {
	NClusters   int
	BatchSize   int
	MaxIter     int
	RandomState int64

	centers [][]float64
	labels  []float64
	inertia float64
	nIter   int
	counts  []int // per-center sample counts for running average
	fitted  bool
}

func NewMiniBatchKMeans(nClusters int) *MiniBatchKMeans {
	return &MiniBatchKMeans{
		NClusters:   nClusters,
		BatchSize:   100,
		MaxIter:     100,
		RandomState: 42,
	}
}

func (mb *MiniBatchKMeans) WithBatchSize(b int) *MiniBatchKMeans     { mb.BatchSize = b; return mb }
func (mb *MiniBatchKMeans) WithMaxIter(n int) *MiniBatchKMeans       { mb.MaxIter = n; return mb }
func (mb *MiniBatchKMeans) WithRandomState(s int64) *MiniBatchKMeans { mb.RandomState = s; return mb }

func (mb *MiniBatchKMeans) Fit(X, _ *numgo.NDArray) error {
	if X == nil {
		return &base.InvalidInputError{Msg: "X is nil"}
	}
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	xd := X.Data()

	mb.centers = kppInit(xd, n, p, mb.NClusters, mb.RandomState)
	mb.counts = make([]int, mb.NClusters)
	rng := uint64(mb.RandomState)

	for iter := 0; iter < mb.MaxIter; iter++ {
		mb.nIter = iter + 1
		// Sample batch
		batchSize := mb.BatchSize
		if batchSize > n {
			batchSize = n
		}
		batchIdx := make([]int, batchSize)
		for i := range batchIdx {
			rng = rng*6364136223846793005 + 1442695040888963407
			batchIdx[i] = int(rng>>33) % n
		}

		// Assign batch
		batchLabels := make([]int, batchSize)
		for bi, idx := range batchIdx {
			xi := xd[idx*p : (idx+1)*p]
			bestK, bestDist := 0, math.Inf(1)
			for k := 0; k < mb.NClusters; k++ {
				d := euclideanDist(xi, mb.centers[k])
				if d < bestDist {
					bestDist = d
					bestK = k
				}
			}
			batchLabels[bi] = bestK
		}

		// Update centers with running average
		for bi, idx := range batchIdx {
			k := batchLabels[bi]
			mb.counts[k]++
			eta := 1.0 / float64(mb.counts[k])
			xi := xd[idx*p : (idx+1)*p]
			for j := 0; j < p; j++ {
				mb.centers[k][j] = (1-eta)*mb.centers[k][j] + eta*xi[j]
			}
		}
	}

	// Final labels and inertia
	mb.labels = make([]float64, n)
	mb.inertia = 0
	for i := 0; i < n; i++ {
		xi := xd[i*p : (i+1)*p]
		bestK, bestDist := 0, math.Inf(1)
		for k := 0; k < mb.NClusters; k++ {
			d := euclideanDist(xi, mb.centers[k])
			if d < bestDist {
				bestDist = d
				bestK = k
			}
		}
		mb.labels[i] = float64(bestK)
		mb.inertia += bestDist * bestDist
	}

	mb.fitted = true
	return nil
}

func (mb *MiniBatchKMeans) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !mb.fitted {
		return nil, &base.NotFittedError{Name: "MiniBatchKMeans"}
	}
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	xd := X.Data()
	labels := make([]float64, n)
	for i := 0; i < n; i++ {
		xi := xd[i*p : (i+1)*p]
		bestK, bestDist := 0, math.Inf(1)
		for k := 0; k < mb.NClusters; k++ {
			d := euclideanDist(xi, mb.centers[k])
			if d < bestDist {
				bestDist = d
				bestK = k
			}
		}
		labels[i] = float64(bestK)
	}
	return numgo.NewNDArray([]int{n}, labels), nil
}

func (mb *MiniBatchKMeans) PartialFit(X *numgo.NDArray) error {
	if X == nil {
		return &base.InvalidInputError{Msg: "X is nil"}
	}
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	xd := X.Data()

	if !mb.fitted {
		mb.centers = kppInit(xd, n, p, mb.NClusters, mb.RandomState)
		mb.counts = make([]int, mb.NClusters)
		mb.fitted = true
	}

	for i := 0; i < n; i++ {
		xi := xd[i*p : (i+1)*p]
		bestK, bestDist := 0, math.Inf(1)
		for k := 0; k < mb.NClusters; k++ {
			d := euclideanDist(xi, mb.centers[k])
			if d < bestDist {
				bestDist = d
				bestK = k
			}
		}
		mb.counts[bestK]++
		eta := 1.0 / float64(mb.counts[bestK])
		for j := 0; j < p; j++ {
			mb.centers[bestK][j] = (1-eta)*mb.centers[bestK][j] + eta*xi[j]
		}
	}
	return nil
}

func (mb *MiniBatchKMeans) Labels() []float64           { return mb.labels }
func (mb *MiniBatchKMeans) ClusterCenters() [][]float64 { return mb.centers }
func (mb *MiniBatchKMeans) Inertia() float64            { return mb.inertia }

func (mb *MiniBatchKMeans) GetParams() map[string]any {
	return map[string]any{
		"n_clusters": mb.NClusters, "batch_size": mb.BatchSize, "max_iter": mb.MaxIter,
	}
}

func (mb *MiniBatchKMeans) SetParams(params map[string]any) error {
	if v, ok := params["n_clusters"]; ok {
		if n, ok := v.(int); ok {
			mb.NClusters = n
		}
	}
	if v, ok := params["batch_size"]; ok {
		if n, ok := v.(int); ok {
			mb.BatchSize = n
		}
	}
	return nil
}

// --- Helpers ---

func kppInit(xd []float64, n, p, k int, seed int64) [][]float64 {
	rng := uint64(seed)
	centers := make([][]float64, k)

	// First center: random point
	rng = rng*6364136223846793005 + 1442695040888963407
	idx := int(rng>>33) % n
	centers[0] = make([]float64, p)
	copy(centers[0], xd[idx*p:(idx+1)*p])

	// Remaining: proportional to squared distance
	dists := make([]float64, n)
	for ci := 1; ci < k; ci++ {
		totalDist := 0.0
		for i := 0; i < n; i++ {
			xi := xd[i*p : (i+1)*p]
			minDist := math.Inf(1)
			for j := 0; j < ci; j++ {
				d := euclideanDist(xi, centers[j])
				if d < minDist {
					minDist = d
				}
			}
			dists[i] = minDist * minDist
			totalDist += dists[i]
		}
		// Weighted random selection
		rng = rng*6364136223846793005 + 1442695040888963407
		threshold := float64(rng>>33) / float64(1<<31) * totalDist
		cumDist := 0.0
		chosen := 0
		for i := 0; i < n; i++ {
			cumDist += dists[i]
			if cumDist >= threshold {
				chosen = i
				break
			}
		}
		centers[ci] = make([]float64, p)
		copy(centers[ci], xd[chosen*p:(chosen+1)*p])
	}
	return centers
}

func euclideanDist(a, b []float64) float64 {
	sum := 0.0
	for i := range a {
		d := a[i] - b[i]
		sum += d * d
	}
	return math.Sqrt(sum)
}

var _ base.Estimator = (*KMeans)(nil)
var _ base.Predictor = (*KMeans)(nil)
var _ base.Scorer = (*KMeans)(nil)
var _ base.Estimator = (*MiniBatchKMeans)(nil)
var _ base.Predictor = (*MiniBatchKMeans)(nil)
