// Package cluster provides clustering algorithms.
package cluster

import (
	"math"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// DBSCAN implements density-based spatial clustering.
type DBSCAN struct {
	Eps        float64
	MinSamples int
	Metric     string // "euclidean" (default)

	labels        []float64
	coreSampleIdx []int
	nClusters     int
	fitted        bool
}

func NewDBSCAN(eps float64, minSamples int) *DBSCAN {
	return &DBSCAN{Eps: eps, MinSamples: minSamples, Metric: "euclidean"}
}

func (d *DBSCAN) WithMetric(m string) *DBSCAN { d.Metric = m; return d }

func (d *DBSCAN) Fit(X, _ *numgo.NDArray) error {
	if X == nil {
		return &base.InvalidInputError{Msg: "X is nil"}
	}
	xShape := X.Shape()
	if len(xShape) < 2 {
		return &base.InvalidInputError{Msg: "X must be 2D"}
	}
	n, p := xShape[0], xShape[1]
	xd := X.Data()

	// Find neighbors for each point
	neighbors := make([][]int, n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			if i == j {
				continue
			}
			dist := eucDist(xd, i, j, p)
			if dist <= d.Eps {
				neighbors[i] = append(neighbors[i], j)
			}
		}
	}

	// Identify core points
	isCore := make([]bool, n)
	d.coreSampleIdx = nil
	for i := 0; i < n; i++ {
		if len(neighbors[i])+1 >= d.MinSamples { // +1 for the point itself
			isCore[i] = true
			d.coreSampleIdx = append(d.coreSampleIdx, i)
		}
	}

	// Cluster assignment
	d.labels = make([]float64, n)
	for i := range d.labels {
		d.labels[i] = -1 // noise
	}

	clusterID := 0
	for i := 0; i < n; i++ {
		if !isCore[i] || d.labels[i] != -1 {
			continue
		}
		// BFS expand cluster
		d.labels[i] = float64(clusterID)
		queue := make([]int, 0, len(neighbors[i]))
		queue = append(queue, neighbors[i]...)
		for len(queue) > 0 {
			j := queue[0]
			queue = queue[1:]
			if d.labels[j] == -1 {
				d.labels[j] = float64(clusterID)
			} else if d.labels[j] != -1 {
				continue
			}
			if isCore[j] {
				for _, k := range neighbors[j] {
					if d.labels[k] == -1 {
						queue = append(queue, k)
					}
				}
			}
		}
		clusterID++
	}
	d.nClusters = clusterID

	d.fitted = true
	return nil
}

func (d *DBSCAN) Labels() []float64        { return d.labels }
func (d *DBSCAN) CoreSampleIndices() []int { return d.coreSampleIdx }
func (d *DBSCAN) NClusters() int           { return d.nClusters }

func (d *DBSCAN) GetParams() map[string]any {
	return map[string]any{"eps": d.Eps, "min_samples": d.MinSamples, "metric": d.Metric}
}

func (d *DBSCAN) SetParams(params map[string]any) error {
	if v, ok := params["eps"]; ok {
		if f, ok := v.(float64); ok {
			d.Eps = f
		}
	}
	if v, ok := params["min_samples"]; ok {
		if n, ok := v.(int); ok {
			d.MinSamples = n
		}
	}
	return nil
}

func eucDist(xd []float64, i, j, p int) float64 {
	sum := 0.0
	for k := 0; k < p; k++ {
		d := xd[i*p+k] - xd[j*p+k]
		sum += d * d
	}
	return math.Sqrt(sum)
}

var _ base.Estimator = (*DBSCAN)(nil)
