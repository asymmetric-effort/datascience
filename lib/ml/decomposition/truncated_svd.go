// Package decomposition provides matrix decomposition algorithms including
// TruncatedSVD and KernelPCA.
package decomposition

import (
	"encoding/json"
	"fmt"
	"math"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// TruncatedSVD performs dimensionality reduction via truncated SVD.
// Unlike PCA, it does NOT center the data first, making it suitable for
// sparse matrices and non-centered data.
type TruncatedSVD struct {
	NComponents int
	NIter       int // Jacobi iterations (default 100)

	components             *numgo.NDArray // shape (n_components, n_features)
	explainedVariance      []float64
	explainedVarianceRatio []float64
	nFeatures              int
	fitted                 bool
}

// NewTruncatedSVD creates a TruncatedSVD with default parameters.
func NewTruncatedSVD(nComponents int) *TruncatedSVD {
	return &TruncatedSVD{NComponents: nComponents, NIter: 100}
}

// WithNIter sets the number of Jacobi iterations.
func (t *TruncatedSVD) WithNIter(n int) *TruncatedSVD {
	t.NIter = n
	return t
}

// Fit computes the truncated SVD of X (without centering).
func (t *TruncatedSVD) Fit(X, _ *numgo.NDArray) error {
	if err := base.ValidateInput(X, nil); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) < 2 {
		return &base.InvalidInputError{Msg: "TruncatedSVD requires 2D input"}
	}
	nSamples, nFeats := shape[0], shape[1]
	t.nFeatures = nFeats

	k := t.NComponents
	if k > nFeats {
		k = nFeats
	}
	if k > nSamples {
		k = nSamples
	}
	t.NComponents = k

	// Compute X^T X (nFeats x nFeats) — no centering.
	XT, err := numgo.Matmul(X.T(), X)
	if err != nil {
		return fmt.Errorf("truncated_svd: computing X^T X: %w", err)
	}

	// Eigendecomposition of X^T X using Jacobi method.
	eigvals, eigvecs, err := jacobiEig(XT, t.NIter)
	if err != nil {
		return fmt.Errorf("truncated_svd: eigendecomposition: %w", err)
	}

	// Sort eigenvalues descending.
	idx := argsortDesc(eigvals)

	// Store top-k components (rows of components matrix = eigenvectors as rows).
	compData := make([]float64, k*nFeats)
	t.explainedVariance = make([]float64, k)
	for i := 0; i < k; i++ {
		ei := idx[i]
		t.explainedVariance[i] = math.Max(0, eigvals[ei]) / float64(nSamples)
		for j := 0; j < nFeats; j++ {
			compData[i*nFeats+j] = eigvecs[j][ei]
		}
	}
	t.components = numgo.NewNDArray([]int{k, nFeats}, compData)

	// Explained variance ratio.
	totalVar := 0.0
	for _, ev := range eigvals {
		if ev > 0 {
			totalVar += ev
		}
	}
	t.explainedVarianceRatio = make([]float64, k)
	if totalVar > 0 {
		for i, ev := range t.explainedVariance {
			t.explainedVarianceRatio[i] = ev * float64(nSamples) / totalVar
		}
	}

	t.fitted = true
	return nil
}

// Transform projects X onto the top-k right singular vectors.
func (t *TruncatedSVD) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !t.fitted {
		return nil, &base.NotFittedError{Name: "TruncatedSVD"}
	}
	// X @ components.T
	ct := t.components.T()
	return numgo.Matmul(X, ct)
}

// FitTransform fits and transforms in one step.
func (t *TruncatedSVD) FitTransform(X, y *numgo.NDArray) (*numgo.NDArray, error) {
	if err := t.Fit(X, y); err != nil {
		return nil, err
	}
	return t.Transform(X)
}

// Components returns the top-k right singular vectors (shape: n_components × n_features).
func (t *TruncatedSVD) Components() *numgo.NDArray {
	return t.components
}

// ExplainedVarianceRatio returns the fraction of variance explained by each component.
func (t *TruncatedSVD) ExplainedVarianceRatio() []float64 {
	return t.explainedVarianceRatio
}

// GetParams returns hyperparameters.
func (t *TruncatedSVD) GetParams() map[string]any {
	return map[string]any{
		"n_components": t.NComponents,
		"n_iter":       t.NIter,
	}
}

// SetParams sets hyperparameters.
func (t *TruncatedSVD) SetParams(params map[string]any) error {
	if v, ok := params["n_components"]; ok {
		if n, ok := v.(int); ok {
			t.NComponents = n
		}
	}
	if v, ok := params["n_iter"]; ok {
		if n, ok := v.(int); ok {
			t.NIter = n
		}
	}
	return nil
}

// --- JSON serialization ---

type truncatedSVDState struct {
	NComponents            int       `json:"n_components"`
	NIter                  int       `json:"n_iter"`
	ComponentsShape        []int     `json:"components_shape"`
	ComponentsData         []float64 `json:"components_data"`
	ExplainedVariance      []float64 `json:"explained_variance"`
	ExplainedVarianceRatio []float64 `json:"explained_variance_ratio"`
	NFeatures              int       `json:"n_features"`
	Fitted                 bool      `json:"fitted"`
}

// MarshalJSON serializes the fitted TruncatedSVD.
func (t *TruncatedSVD) MarshalJSON() ([]byte, error) {
	s := truncatedSVDState{
		NComponents:            t.NComponents,
		NIter:                  t.NIter,
		ExplainedVariance:      t.explainedVariance,
		ExplainedVarianceRatio: t.explainedVarianceRatio,
		NFeatures:              t.nFeatures,
		Fitted:                 t.fitted,
	}
	if t.components != nil {
		s.ComponentsShape = t.components.Shape()
		s.ComponentsData = t.components.Data()
	}
	return json.Marshal(s)
}

// UnmarshalJSON deserializes the TruncatedSVD.
func (t *TruncatedSVD) UnmarshalJSON(data []byte) error {
	var s truncatedSVDState
	if err := json.Unmarshal(data, &s); err != nil {
		return err
	}
	t.NComponents = s.NComponents
	t.NIter = s.NIter
	t.explainedVariance = s.ExplainedVariance
	t.explainedVarianceRatio = s.ExplainedVarianceRatio
	t.nFeatures = s.NFeatures
	t.fitted = s.Fitted
	if len(s.ComponentsShape) > 0 && len(s.ComponentsData) > 0 {
		t.components = numgo.NewNDArray(s.ComponentsShape, s.ComponentsData)
	}
	return nil
}

// --- Shared utilities ---

// jacobiEig computes eigenvalues and eigenvectors of a symmetric matrix
// using the Jacobi rotation method. Returns (eigenvalues, eigenvectors as column slices).
func jacobiEig(A *numgo.NDArray, maxIter int) ([]float64, [][]float64, error) {
	n := A.Shape()[0]
	// Copy A into a 2D slice.
	a := make([][]float64, n)
	for i := range a {
		a[i] = make([]float64, n)
		for j := 0; j < n; j++ {
			a[i][j] = A.Get(i, j)
		}
	}
	// Initialize eigenvectors as identity.
	v := make([][]float64, n)
	for i := range v {
		v[i] = make([]float64, n)
		v[i][i] = 1.0
	}

	for iter := 0; iter < maxIter; iter++ {
		// Find pivot (largest off-diagonal).
		p, q, maxOff := 0, 1, 0.0
		for i := 0; i < n; i++ {
			for j := i + 1; j < n; j++ {
				if math.Abs(a[i][j]) > maxOff {
					maxOff = math.Abs(a[i][j])
					p, q = i, j
				}
			}
		}
		if maxOff < 1e-12 {
			break
		}
		// Compute rotation angle.
		theta := 0.5 * math.Atan2(2*a[p][q], a[q][q]-a[p][p])
		c, s := math.Cos(theta), math.Sin(theta)

		// Update a: A' = J^T A J
		newA := make([][]float64, n)
		for i := range newA {
			newA[i] = make([]float64, n)
			copy(newA[i], a[i])
		}
		for i := 0; i < n; i++ {
			if i == p || i == q {
				continue
			}
			newA[i][p] = c*a[i][p] + s*a[i][q]
			newA[p][i] = newA[i][p]
			newA[i][q] = -s*a[i][p] + c*a[i][q]
			newA[q][i] = newA[i][q]
		}
		newA[p][p] = c*c*a[p][p] + 2*s*c*a[p][q] + s*s*a[q][q]
		newA[q][q] = s*s*a[p][p] - 2*s*c*a[p][q] + c*c*a[q][q]
		newA[p][q] = 0
		newA[q][p] = 0
		a = newA

		// Update eigenvectors: V' = V J
		for i := 0; i < n; i++ {
			vp := v[i][p]
			vq := v[i][q]
			v[i][p] = c*vp + s*vq
			v[i][q] = -s*vp + c*vq
		}
	}

	eigvals := make([]float64, n)
	for i := range eigvals {
		eigvals[i] = a[i][i]
	}
	return eigvals, v, nil
}

// argsortDesc returns indices that sort vals in descending order.
func argsortDesc(vals []float64) []int {
	idx := make([]int, len(vals))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(i, j int) bool {
		return vals[idx[i]] > vals[idx[j]]
	})
	return idx
}

// --- Interface assertions ---

var _ base.Estimator = (*TruncatedSVD)(nil)
var _ base.Transformer = (*TruncatedSVD)(nil)
