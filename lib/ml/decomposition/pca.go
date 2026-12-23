// Package decomposition provides dimensionality reduction methods.
package decomposition

import (
	"encoding/json"
	"math"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// PCA implements Principal Component Analysis via eigendecomposition of the covariance matrix.
type PCA struct {
	NComponents       int     // number of components (0 = all)
	VarianceThreshold float64 // if > 0 and < 1, select components explaining this fraction

	components        [][]float64 // (n_components, n_features)
	explainedVariance []float64
	explainedVarRatio []float64
	singularValues    []float64
	mean              []float64
	nComponents       int
	nFeatures         int
	fitted            bool
}

func NewPCA(nComponents int) *PCA {
	return &PCA{NComponents: nComponents}
}

func (p *PCA) WithVarianceThreshold(t float64) *PCA { p.VarianceThreshold = t; return p }

func (p *PCA) Fit(X, _ *numgo.NDArray) error {
	if err := base.ValidateInput(X, nil); err != nil {
		return err
	}
	xShape := X.Shape()
	n, feat := xShape[0], xShape[1]
	xd := X.Data()
	p.nFeatures = feat

	// Compute mean
	p.mean = make([]float64, feat)
	for i := 0; i < n; i++ {
		for j := 0; j < feat; j++ {
			p.mean[j] += xd[i*feat+j]
		}
	}
	for j := range p.mean {
		p.mean[j] /= float64(n)
	}

	// Center data
	centered := make([]float64, n*feat)
	for i := 0; i < n; i++ {
		for j := 0; j < feat; j++ {
			centered[i*feat+j] = xd[i*feat+j] - p.mean[j]
		}
	}

	// Covariance matrix: C = X'X / (n-1)
	cov := make([]float64, feat*feat)
	for i := 0; i < n; i++ {
		for j := 0; j < feat; j++ {
			for k := 0; k <= j; k++ {
				v := centered[i*feat+j] * centered[i*feat+k]
				cov[j*feat+k] += v
				if j != k {
					cov[k*feat+j] += v
				}
			}
		}
	}
	divisor := float64(n - 1)
	if divisor <= 0 {
		divisor = 1
	}
	for i := range cov {
		cov[i] /= divisor
	}

	// Eigendecomposition via power iteration
	eigvals, eigvecs := eigenDecomp(cov, feat)

	// Sort by eigenvalue descending
	type eigPair struct {
		val float64
		vec []float64
	}
	pairs := make([]eigPair, feat)
	for i := 0; i < feat; i++ {
		vec := make([]float64, feat)
		for j := 0; j < feat; j++ {
			vec[j] = eigvecs[i*feat+j]
		}
		pairs[i] = eigPair{val: eigvals[i], vec: vec}
	}
	sort.SliceStable(pairs, func(a, b int) bool {
		return pairs[a].val > pairs[b].val
	})

	// Total variance
	totalVar := 0.0
	for _, ep := range pairs {
		if ep.val > 0 {
			totalVar += ep.val
		}
	}

	// Determine n_components
	nComp := p.NComponents
	if p.VarianceThreshold > 0 && p.VarianceThreshold < 1 {
		cumVar := 0.0
		nComp = 0
		for _, ep := range pairs {
			cumVar += ep.val
			nComp++
			if totalVar > 0 && cumVar/totalVar >= p.VarianceThreshold {
				break
			}
		}
	}
	if nComp <= 0 || nComp > feat {
		nComp = feat
	}
	p.nComponents = nComp

	// Store results
	p.components = make([][]float64, nComp)
	p.explainedVariance = make([]float64, nComp)
	p.explainedVarRatio = make([]float64, nComp)
	p.singularValues = make([]float64, nComp)
	for i := 0; i < nComp; i++ {
		p.components[i] = pairs[i].vec
		ev := pairs[i].val
		if ev < 0 {
			ev = 0
		}
		p.explainedVariance[i] = ev
		if totalVar > 0 {
			p.explainedVarRatio[i] = ev / totalVar
		}
		p.singularValues[i] = math.Sqrt(ev * divisor)
	}

	p.fitted = true
	return nil
}

func (p *PCA) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !p.fitted {
		return nil, &base.NotFittedError{Name: "PCA"}
	}
	xShape := X.Shape()
	n, feat := xShape[0], xShape[1]
	xd := X.Data()
	out := make([]float64, n*p.nComponents)
	for i := 0; i < n; i++ {
		for c := 0; c < p.nComponents; c++ {
			dot := 0.0
			for j := 0; j < feat; j++ {
				dot += (xd[i*feat+j] - p.mean[j]) * p.components[c][j]
			}
			out[i*p.nComponents+c] = dot
		}
	}
	return numgo.NewNDArray([]int{n, p.nComponents}, out), nil
}

func (p *PCA) FitTransform(X, y *numgo.NDArray) (*numgo.NDArray, error) {
	if err := p.Fit(X, y); err != nil {
		return nil, err
	}
	return p.Transform(X)
}

func (p *PCA) InverseTransform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !p.fitted {
		return nil, &base.NotFittedError{Name: "PCA"}
	}
	xShape := X.Shape()
	n, nComp := xShape[0], xShape[1]
	xd := X.Data()
	out := make([]float64, n*p.nFeatures)
	for i := 0; i < n; i++ {
		for j := 0; j < p.nFeatures; j++ {
			val := p.mean[j]
			for c := 0; c < nComp; c++ {
				val += xd[i*nComp+c] * p.components[c][j]
			}
			out[i*p.nFeatures+j] = val
		}
	}
	return numgo.NewNDArray([]int{n, p.nFeatures}, out), nil
}

func (p *PCA) Components() [][]float64           { return p.components }
func (p *PCA) ExplainedVariance() []float64      { return p.explainedVariance }
func (p *PCA) ExplainedVarianceRatio() []float64 { return p.explainedVarRatio }
func (p *PCA) SingularValues() []float64         { return p.singularValues }
func (p *PCA) Mean() []float64                   { return p.mean }
func (p *PCA) NComponentsOut() int               { return p.nComponents }

func (p *PCA) GetParams() map[string]any {
	return map[string]any{"n_components": p.NComponents, "variance_threshold": p.VarianceThreshold}
}

func (p *PCA) SetParams(params map[string]any) error {
	if v, ok := params["n_components"]; ok {
		if n, ok := v.(int); ok {
			p.NComponents = n
		}
	}
	if v, ok := params["variance_threshold"]; ok {
		if f, ok := v.(float64); ok {
			p.VarianceThreshold = f
		}
	}
	return nil
}

func (p *PCA) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		NComponents       int         `json:"n_components"`
		Components        [][]float64 `json:"components"`
		ExplainedVariance []float64   `json:"explained_variance"`
		ExplainedVarRatio []float64   `json:"explained_var_ratio"`
		SingularValues    []float64   `json:"singular_values"`
		Mean              []float64   `json:"mean"`
		NComp             int         `json:"n_comp"`
		NFeatures         int         `json:"n_features"`
		Fitted            bool        `json:"fitted"`
	}{p.NComponents, p.components, p.explainedVariance, p.explainedVarRatio,
		p.singularValues, p.mean, p.nComponents, p.nFeatures, p.fitted})
}

func (p *PCA) UnmarshalJSON(data []byte) error {
	var aux struct {
		NComponents       int         `json:"n_components"`
		Components        [][]float64 `json:"components"`
		ExplainedVariance []float64   `json:"explained_variance"`
		ExplainedVarRatio []float64   `json:"explained_var_ratio"`
		SingularValues    []float64   `json:"singular_values"`
		Mean              []float64   `json:"mean"`
		NComp             int         `json:"n_comp"`
		NFeatures         int         `json:"n_features"`
		Fitted            bool        `json:"fitted"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	p.NComponents = aux.NComponents
	p.components = aux.Components
	p.explainedVariance = aux.ExplainedVariance
	p.explainedVarRatio = aux.ExplainedVarRatio
	p.singularValues = aux.SingularValues
	p.mean = aux.Mean
	p.nComponents = aux.NComp
	p.nFeatures = aux.NFeatures
	p.fitted = aux.Fitted
	return nil
}

// --- Eigendecomposition via Jacobi method (iterative, no recursion) ---

func eigenDecomp(cov []float64, n int) ([]float64, []float64) {
	// Jacobi eigenvalue algorithm
	a := make([]float64, n*n)
	copy(a, cov)
	v := make([]float64, n*n) // eigenvectors
	for i := 0; i < n; i++ {
		v[i*n+i] = 1
	}

	for iter := 0; iter < 100*n*n; iter++ {
		// Find largest off-diagonal element
		maxVal := 0.0
		p, q := 0, 1
		for i := 0; i < n; i++ {
			for j := i + 1; j < n; j++ {
				if math.Abs(a[i*n+j]) > maxVal {
					maxVal = math.Abs(a[i*n+j])
					p, q = i, j
				}
			}
		}
		if maxVal < 1e-12 {
			break
		}

		// Compute rotation
		theta := 0.5 * math.Atan2(2*a[p*n+q], a[p*n+p]-a[q*n+q])
		c := math.Cos(theta)
		s := math.Sin(theta)

		// Apply rotation to A
		newA := make([]float64, n*n)
		copy(newA, a)
		for i := 0; i < n; i++ {
			if i != p && i != q {
				newA[i*n+p] = c*a[i*n+p] + s*a[i*n+q]
				newA[p*n+i] = newA[i*n+p]
				newA[i*n+q] = -s*a[i*n+p] + c*a[i*n+q]
				newA[q*n+i] = newA[i*n+q]
			}
		}
		newA[p*n+p] = c*c*a[p*n+p] + 2*s*c*a[p*n+q] + s*s*a[q*n+q]
		newA[q*n+q] = s*s*a[p*n+p] - 2*s*c*a[p*n+q] + c*c*a[q*n+q]
		newA[p*n+q] = 0
		newA[q*n+p] = 0
		a = newA

		// Update eigenvectors
		for i := 0; i < n; i++ {
			vip := v[i*n+p]
			viq := v[i*n+q]
			v[i*n+p] = c*vip + s*viq
			v[i*n+q] = -s*vip + c*viq
		}
	}

	eigenvalues := make([]float64, n)
	for i := 0; i < n; i++ {
		eigenvalues[i] = a[i*n+i]
	}
	return eigenvalues, v
}

var _ base.Estimator = (*PCA)(nil)
var _ base.Transformer = (*PCA)(nil)
var _ base.InverseTransformer = (*PCA)(nil)
