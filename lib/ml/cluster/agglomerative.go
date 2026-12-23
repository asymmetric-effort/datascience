// Package cluster provides clustering algorithms including AgglomerativeClustering.
package cluster

import (
	"encoding/json"
	"fmt"
	"math"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// AgglomerativeClustering implements bottom-up hierarchical clustering.
// Supported linkage strategies: "ward", "complete", "single", "average".
type AgglomerativeClustering struct {
	NClusters int
	Linkage   string // "ward", "complete", "single", "average"

	labels []int
	fitted bool
}

// NewAgglomerativeClustering creates an AgglomerativeClustering with default parameters.
func NewAgglomerativeClustering(nClusters int) *AgglomerativeClustering {
	return &AgglomerativeClustering{
		NClusters: nClusters,
		Linkage:   "ward",
	}
}

// WithLinkage sets the linkage strategy.
func (a *AgglomerativeClustering) WithLinkage(linkage string) *AgglomerativeClustering {
	a.Linkage = linkage
	return a
}

// Fit performs hierarchical clustering on X (n_samples × n_features).
func (a *AgglomerativeClustering) Fit(X, _ *numgo.NDArray) error {
	if err := base.ValidateInput(X, nil); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) < 2 {
		return &base.InvalidInputError{Msg: "AgglomerativeClustering requires 2D input"}
	}
	nSamples, nFeats := shape[0], shape[1]

	if a.NClusters < 1 {
		return fmt.Errorf("agglomerative: n_clusters must be >= 1, got %d", a.NClusters)
	}
	if a.NClusters > nSamples {
		return fmt.Errorf("agglomerative: n_clusters (%d) > n_samples (%d)", a.NClusters, nSamples)
	}

	xData := X.Data()

	// clusterMembers[i] = list of original sample indices in cluster i.
	clusterMembers := make([][]int, nSamples)
	for i := range clusterMembers {
		clusterMembers[i] = []int{i}
	}

	// active tracks which cluster IDs are still alive.
	active := make([]bool, nSamples)
	for i := range active {
		active[i] = true
	}

	// clusterCentroid[i] = mean feature vector for cluster i (used for ward linkage).
	clusterCentroid := make([][]float64, nSamples)
	for i := 0; i < nSamples; i++ {
		centroid := make([]float64, nFeats)
		copy(centroid, xData[i*nFeats:(i+1)*nFeats])
		clusterCentroid[i] = centroid
	}

	nActive := nSamples
	for nActive > a.NClusters {
		bestI, bestJ, bestDist := 0, 1, math.Inf(1)

		// Find the two closest clusters.
		activeList := make([]int, 0, nActive)
		for i := 0; i < len(active); i++ {
			if active[i] {
				activeList = append(activeList, i)
			}
		}

		for ai := 0; ai < len(activeList); ai++ {
			for aj := ai + 1; aj < len(activeList); aj++ {
				i, j := activeList[ai], activeList[aj]
				d := a.clusterDistance(
					clusterMembers[i], clusterMembers[j],
					clusterCentroid[i], clusterCentroid[j],
					xData, nFeats,
				)
				if d < bestDist {
					bestDist = d
					bestI, bestJ = i, j
				}
			}
		}

		// Merge j into i.
		clusterMembers[bestI] = append(clusterMembers[bestI], clusterMembers[bestJ]...)
		active[bestJ] = false

		// Recompute centroid for the merged cluster.
		newCentroid := make([]float64, nFeats)
		for _, si := range clusterMembers[bestI] {
			for f := 0; f < nFeats; f++ {
				newCentroid[f] += xData[si*nFeats+f]
			}
		}
		n := float64(len(clusterMembers[bestI]))
		for f := range newCentroid {
			newCentroid[f] /= n
		}
		clusterCentroid[bestI] = newCentroid

		nActive--
	}

	// Assign labels.
	a.labels = make([]int, nSamples)
	labelID := 0
	for i := 0; i < len(active); i++ {
		if active[i] {
			for _, si := range clusterMembers[i] {
				a.labels[si] = labelID
			}
			labelID++
		}
	}

	a.fitted = true
	return nil
}

// clusterDistance computes linkage distance between two clusters.
func (a *AgglomerativeClustering) clusterDistance(
	membI, membJ []int,
	centI, centJ []float64,
	xData []float64, nFeats int,
) float64 {
	switch a.Linkage {
	case "single":
		minD := math.Inf(1)
		for _, si := range membI {
			for _, sj := range membJ {
				d := euclidean(xData[si*nFeats:(si+1)*nFeats], xData[sj*nFeats:(sj+1)*nFeats])
				if d < minD {
					minD = d
				}
			}
		}
		return minD

	case "complete":
		maxD := 0.0
		for _, si := range membI {
			for _, sj := range membJ {
				d := euclidean(xData[si*nFeats:(si+1)*nFeats], xData[sj*nFeats:(sj+1)*nFeats])
				if d > maxD {
					maxD = d
				}
			}
		}
		return maxD

	case "average":
		sum := 0.0
		for _, si := range membI {
			for _, sj := range membJ {
				sum += euclidean(xData[si*nFeats:(si+1)*nFeats], xData[sj*nFeats:(sj+1)*nFeats])
			}
		}
		return sum / float64(len(membI)*len(membJ))

	default: // "ward"
		// Ward: increase in total within-cluster variance when merging.
		// Simplified: use centroid distance weighted by merged size.
		nI := float64(len(membI))
		nJ := float64(len(membJ))
		return math.Sqrt(nI*nJ/(nI+nJ)) * euclidean(centI, centJ)
	}
}

// euclidean computes the Euclidean distance between two feature vectors.
func euclidean(a, b []float64) float64 {
	sum := 0.0
	for i := range a {
		d := a[i] - b[i]
		sum += d * d
	}
	return math.Sqrt(sum)
}

// Labels returns the cluster label for each sample (available after Fit).
func (a *AgglomerativeClustering) Labels() []int {
	return a.labels
}

// Predict returns labels as an NDArray (compatible with base.Predictor).
func (a *AgglomerativeClustering) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !a.fitted {
		return nil, &base.NotFittedError{Name: "AgglomerativeClustering"}
	}
	// For agglomerative clustering, Predict assigns each point to its nearest centroid.
	// We just return the labels from Fit if the shapes match.
	if X.Shape()[0] == len(a.labels) {
		data := make([]float64, len(a.labels))
		for i, l := range a.labels {
			data[i] = float64(l)
		}
		return numgo.NewNDArray([]int{len(a.labels)}, data), nil
	}
	return nil, fmt.Errorf("agglomerative: Predict only supports training data; use Labels() accessor")
}

// GetParams returns hyperparameters.
func (a *AgglomerativeClustering) GetParams() map[string]any {
	return map[string]any{
		"n_clusters": a.NClusters,
		"linkage":    a.Linkage,
	}
}

// SetParams sets hyperparameters.
func (a *AgglomerativeClustering) SetParams(params map[string]any) error {
	if v, ok := params["n_clusters"]; ok {
		if n, ok := v.(int); ok {
			a.NClusters = n
		}
	}
	if v, ok := params["linkage"]; ok {
		if s, ok := v.(string); ok {
			valid := map[string]bool{"ward": true, "complete": true, "single": true, "average": true}
			if !valid[s] {
				return fmt.Errorf("agglomerative: unknown linkage %q", s)
			}
			a.Linkage = s
		}
	}
	return nil
}

// --- JSON serialization ---

type agglomerativeState struct {
	NClusters int    `json:"n_clusters"`
	Linkage   string `json:"linkage"`
	Labels    []int  `json:"labels"`
	Fitted    bool   `json:"fitted"`
}

// MarshalJSON serializes the AgglomerativeClustering.
func (a *AgglomerativeClustering) MarshalJSON() ([]byte, error) {
	return json.Marshal(agglomerativeState{
		NClusters: a.NClusters,
		Linkage:   a.Linkage,
		Labels:    a.labels,
		Fitted:    a.fitted,
	})
}

// UnmarshalJSON deserializes the AgglomerativeClustering.
func (a *AgglomerativeClustering) UnmarshalJSON(data []byte) error {
	var s agglomerativeState
	if err := json.Unmarshal(data, &s); err != nil {
		return err
	}
	a.NClusters = s.NClusters
	a.Linkage = s.Linkage
	a.labels = s.Labels
	a.fitted = s.Fitted
	return nil
}

// --- Interface assertions ---

var _ base.Estimator = (*AgglomerativeClustering)(nil)
var _ base.Predictor = (*AgglomerativeClustering)(nil)
