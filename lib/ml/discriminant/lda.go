// Package discriminant provides linear and quadratic discriminant analysis classifiers.
package discriminant

import (
	"encoding/json"
	"fmt"
	"math"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// LinearDiscriminantAnalysis implements Fisher's Linear Discriminant Analysis.
//
// LDA finds a linear projection that maximises between-class scatter relative
// to within-class scatter, enabling both supervised dimensionality reduction
// and nearest-centroid classification in the projected space.
//
// The number of usable discriminant components is at most min(n_classes-1,
// n_features).  Setting NComponents = 0 selects that maximum automatically.
type LinearDiscriminantAnalysis struct {
	// NComponents is the number of discriminant components to keep.
	// 0 means use min(n_classes-1, n_features).
	NComponents int

	// fitted state
	scalings               []float64 // projection matrix, shape [nFeatures, nComponents]
	explainedVarianceRatio []float64
	classMeans             [][]float64 // [nClasses][nFeatures] – in original space
	projectedMeans         [][]float64 // [nClasses][nComponents]
	classes                []float64   // sorted unique class labels
	nFeatures              int
	nComponents            int // resolved component count after Fit
	globalMean             []float64
	fitted                 bool
}

// NewLDA returns a LinearDiscriminantAnalysis with default settings.
func NewLDA() *LinearDiscriminantAnalysis {
	return &LinearDiscriminantAnalysis{}
}

// --- Interface assertions --------------------------------------------------

var _ base.Estimator = (*LinearDiscriminantAnalysis)(nil)
var _ base.Predictor = (*LinearDiscriminantAnalysis)(nil)
var _ base.Scorer = (*LinearDiscriminantAnalysis)(nil)
var _ base.Transformer = (*LinearDiscriminantAnalysis)(nil)

// --- Accessors ------------------------------------------------------------

// Scalings returns the projection matrix of shape [nFeatures, nComponents].
// Each column is a discriminant axis.  Returns nil if not fitted.
func (l *LinearDiscriminantAnalysis) Scalings() []float64 {
	if !l.fitted {
		return nil
	}
	out := make([]float64, len(l.scalings))
	copy(out, l.scalings)
	return out
}

// ExplainedVarianceRatio returns the fraction of between-class variance
// explained by each discriminant component.  Returns nil if not fitted.
func (l *LinearDiscriminantAnalysis) ExplainedVarianceRatio() []float64 {
	if !l.fitted {
		return nil
	}
	out := make([]float64, len(l.explainedVarianceRatio))
	copy(out, l.explainedVarianceRatio)
	return out
}

// Classes returns the sorted unique class labels seen during Fit.
// Returns nil if not fitted.
func (l *LinearDiscriminantAnalysis) Classes() []float64 {
	if !l.fitted {
		return nil
	}
	out := make([]float64, len(l.classes))
	copy(out, l.classes)
	return out
}

// --- GetParams / SetParams ------------------------------------------------

// GetParams returns a map of hyperparameters.
func (l *LinearDiscriminantAnalysis) GetParams() map[string]any {
	return map[string]any{
		"n_components": l.NComponents,
	}
}

// SetParams updates hyperparameters from the supplied map.
func (l *LinearDiscriminantAnalysis) SetParams(params map[string]any) error {
	if v, ok := params["n_components"]; ok {
		switch n := v.(type) {
		case int:
			l.NComponents = n
		case float64:
			l.NComponents = int(n)
		default:
			return fmt.Errorf("%w: n_components must be int", base.ErrInvalidParams)
		}
	}
	return nil
}

// --- Fit ------------------------------------------------------------------

// Fit computes the LDA projection from labelled data X (shape [n, p]) and y
// (shape [n]).  Labels in y should be integer-valued floats (0, 1, 2, …).
func (l *LinearDiscriminantAnalysis) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, y); err != nil {
		return err
	}
	xShape := X.Shape()
	if len(xShape) != 2 {
		return &base.InvalidInputError{Msg: "X must be 2D"}
	}
	n, p := xShape[0], xShape[1]
	xd := X.Data()
	yd := y.Data()

	// --- 1. Identify classes and their indices ----------------------------
	classSet := map[float64]struct{}{}
	for _, v := range yd {
		classSet[v] = struct{}{}
	}
	classes := make([]float64, 0, len(classSet))
	for c := range classSet {
		classes = append(classes, c)
	}
	sort.Float64s(classes)
	nClasses := len(classes)
	if nClasses < 2 {
		return &base.InvalidInputError{Msg: "LDA requires at least 2 classes"}
	}

	// Map label → class index
	classIdx := make(map[float64]int, nClasses)
	for i, c := range classes {
		classIdx[c] = i
	}

	// Resolve component count
	maxComp := nClasses - 1
	if p < maxComp {
		maxComp = p
	}
	nComp := l.NComponents
	if nComp <= 0 || nComp > maxComp {
		nComp = maxComp
	}

	// --- 2. Per-class sample counts and means ----------------------------
	counts := make([]int, nClasses)
	for _, v := range yd {
		counts[classIdx[v]]++
	}

	classMeans := make([][]float64, nClasses)
	for k := range classMeans {
		classMeans[k] = make([]float64, p)
	}
	for i := 0; i < n; i++ {
		k := classIdx[yd[i]]
		for j := 0; j < p; j++ {
			classMeans[k][j] += xd[i*p+j]
		}
	}
	for k := 0; k < nClasses; k++ {
		for j := 0; j < p; j++ {
			classMeans[k][j] /= float64(counts[k])
		}
	}

	// Global mean
	globalMean := make([]float64, p)
	for k := 0; k < nClasses; k++ {
		for j := 0; j < p; j++ {
			globalMean[j] += float64(counts[k]) * classMeans[k][j]
		}
	}
	for j := 0; j < p; j++ {
		globalMean[j] /= float64(n)
	}

	// --- 3. Within-class scatter Sw (p × p) ------------------------------
	sw := make([]float64, p*p)
	for i := 0; i < n; i++ {
		k := classIdx[yd[i]]
		diff := make([]float64, p)
		for j := 0; j < p; j++ {
			diff[j] = xd[i*p+j] - classMeans[k][j]
		}
		for a := 0; a < p; a++ {
			for b := 0; b < p; b++ {
				sw[a*p+b] += diff[a] * diff[b]
			}
		}
	}

	// --- 4. Between-class scatter Sb (p × p) -----------------------------
	sb := make([]float64, p*p)
	for k := 0; k < nClasses; k++ {
		diff := make([]float64, p)
		for j := 0; j < p; j++ {
			diff[j] = classMeans[k][j] - globalMean[j]
		}
		nk := float64(counts[k])
		for a := 0; a < p; a++ {
			for b := 0; b < p; b++ {
				sb[a*p+b] += nk * diff[a] * diff[b]
			}
		}
	}

	// --- 5. Generalised eigendecomposition Sb w = λ Sw w -----------------
	//
	// Strategy: regularise Sw then solve Sw^{-1} Sb v = λ v via the standard
	// eigendecomposition of Sw^{-1} Sb using our Jacobi-style helper.
	//
	// Add a small ridge to Sw for numerical stability.
	const ridge = 1e-6
	for j := 0; j < p; j++ {
		sw[j*p+j] += ridge
	}

	swArr := numgo.NewNDArray([]int{p, p}, sw)
	swInv, err := numgo.Inv(swArr)
	if err != nil {
		return fmt.Errorf("lda: failed to invert within-class scatter: %w", err)
	}

	sbArr := numgo.NewNDArray([]int{p, p}, sb)
	mat, err := numgo.Matmul(swInv, sbArr)
	if err != nil {
		return fmt.Errorf("lda: matmul Sw^{-1} Sb failed: %w", err)
	}

	// Eigendecompose Sw^{-1} Sb
	eigVals, eigVecs, err := ldaJacobiEig(mat.Data(), p)
	if err != nil {
		return fmt.Errorf("lda: eigendecomposition failed: %w", err)
	}

	// Sort by descending eigenvalue
	indices := make([]int, p)
	for i := range indices {
		indices[i] = i
	}
	sort.Slice(indices, func(a, b int) bool {
		return eigVals[indices[a]] > eigVals[indices[b]]
	})

	// Keep only nComp components (top eigenvalues)
	// Clamp to p in case nComp > p
	if nComp > p {
		nComp = p
	}

	// Build scalings matrix [p × nComp]
	scalings := make([]float64, p*nComp)
	selectedEigVals := make([]float64, nComp)
	for c := 0; c < nComp; c++ {
		idx := indices[c]
		selectedEigVals[c] = eigVals[idx]
		for j := 0; j < p; j++ {
			scalings[j*nComp+c] = eigVecs[j*p+idx]
		}
	}

	// Explained variance ratio from eigenvalues (only positive ones)
	totalEig := 0.0
	for _, v := range selectedEigVals {
		if v > 0 {
			totalEig += v
		}
	}
	evr := make([]float64, nComp)
	if totalEig > 0 {
		for c, v := range selectedEigVals {
			if v > 0 {
				evr[c] = v / totalEig
			}
		}
	}

	// --- 6. Project class means into discriminant space ------------------
	projectedMeans := make([][]float64, nClasses)
	for k := 0; k < nClasses; k++ {
		pm := make([]float64, nComp)
		for c := 0; c < nComp; c++ {
			for j := 0; j < p; j++ {
				pm[c] += (classMeans[k][j] - globalMean[j]) * scalings[j*nComp+c]
			}
		}
		projectedMeans[k] = pm
	}

	// Store fitted state
	l.scalings = scalings
	l.explainedVarianceRatio = evr
	l.classMeans = classMeans
	l.projectedMeans = projectedMeans
	l.classes = classes
	l.nFeatures = p
	l.nComponents = nComp
	l.globalMean = globalMean
	l.fitted = true
	return nil
}

// --- Transform ------------------------------------------------------------

// Transform projects X (shape [n, p]) onto the discriminant components,
// returning an array of shape [n, nComponents].
func (l *LinearDiscriminantAnalysis) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !l.fitted {
		return nil, &base.NotFittedError{Name: "LinearDiscriminantAnalysis"}
	}
	if X == nil {
		return nil, &base.InvalidInputError{Msg: "X is nil"}
	}
	xShape := X.Shape()
	if len(xShape) != 2 {
		return nil, &base.InvalidInputError{Msg: "X must be 2D"}
	}
	n, p := xShape[0], xShape[1]
	if p != l.nFeatures {
		return nil, &base.InvalidInputError{
			Msg: fmt.Sprintf("X has %d features but model was fitted with %d", p, l.nFeatures),
		}
	}
	xd := X.Data()
	out := make([]float64, n*l.nComponents)
	for i := 0; i < n; i++ {
		for c := 0; c < l.nComponents; c++ {
			sum := 0.0
			for j := 0; j < p; j++ {
				sum += (xd[i*p+j] - l.globalMean[j]) * l.scalings[j*l.nComponents+c]
			}
			out[i*l.nComponents+c] = sum
		}
	}
	return numgo.NewNDArray([]int{n, l.nComponents}, out), nil
}

// FitTransform fits the model to X, y then transforms X.
func (l *LinearDiscriminantAnalysis) FitTransform(X, y *numgo.NDArray) (*numgo.NDArray, error) {
	if err := l.Fit(X, y); err != nil {
		return nil, err
	}
	return l.Transform(X)
}

// --- Predict --------------------------------------------------------------

// Predict classifies each row of X by finding the nearest projected class
// centroid (Euclidean distance in discriminant space).
func (l *LinearDiscriminantAnalysis) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !l.fitted {
		return nil, &base.NotFittedError{Name: "LinearDiscriminantAnalysis"}
	}
	Xproj, err := l.Transform(X)
	if err != nil {
		return nil, err
	}
	n := Xproj.Shape()[0]
	xd := Xproj.Data()
	labels := make([]float64, n)
	nClasses := len(l.classes)
	for i := 0; i < n; i++ {
		bestDist := math.Inf(1)
		bestClass := l.classes[0]
		for k := 0; k < nClasses; k++ {
			d := 0.0
			for c := 0; c < l.nComponents; c++ {
				diff := xd[i*l.nComponents+c] - l.projectedMeans[k][c]
				d += diff * diff
			}
			if d < bestDist {
				bestDist = d
				bestClass = l.classes[k]
			}
		}
		labels[i] = bestClass
	}
	return numgo.NewNDArray([]int{n}, labels), nil
}

// --- Score ----------------------------------------------------------------

// Score returns the mean accuracy on (X, y).
func (l *LinearDiscriminantAnalysis) Score(X, y *numgo.NDArray) (float64, error) {
	return (base.ClassifierMixin{}).Score(l, X, y)
}

// --- JSON -----------------------------------------------------------------

type ldaJSON struct {
	NComponents            int         `json:"n_components"`
	Scalings               []float64   `json:"scalings,omitempty"`
	ExplainedVarianceRatio []float64   `json:"explained_variance_ratio,omitempty"`
	ClassMeans             [][]float64 `json:"class_means,omitempty"`
	ProjectedMeans         [][]float64 `json:"projected_means,omitempty"`
	Classes                []float64   `json:"classes,omitempty"`
	NFeatures              int         `json:"n_features"`
	NComponentsFitted      int         `json:"n_components_fitted"`
	GlobalMean             []float64   `json:"global_mean,omitempty"`
	Fitted                 bool        `json:"fitted"`
}

// MarshalJSON serialises the fitted model.
func (l *LinearDiscriminantAnalysis) MarshalJSON() ([]byte, error) {
	return json.Marshal(ldaJSON{
		NComponents:            l.NComponents,
		Scalings:               l.scalings,
		ExplainedVarianceRatio: l.explainedVarianceRatio,
		ClassMeans:             l.classMeans,
		ProjectedMeans:         l.projectedMeans,
		Classes:                l.classes,
		NFeatures:              l.nFeatures,
		NComponentsFitted:      l.nComponents,
		GlobalMean:             l.globalMean,
		Fitted:                 l.fitted,
	})
}

// UnmarshalJSON restores a serialised model.
func (l *LinearDiscriminantAnalysis) UnmarshalJSON(data []byte) error {
	var aux ldaJSON
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	l.NComponents = aux.NComponents
	l.scalings = aux.Scalings
	l.explainedVarianceRatio = aux.ExplainedVarianceRatio
	l.classMeans = aux.ClassMeans
	l.projectedMeans = aux.ProjectedMeans
	l.classes = aux.Classes
	l.nFeatures = aux.NFeatures
	l.nComponents = aux.NComponentsFitted
	l.globalMean = aux.GlobalMean
	l.fitted = aux.Fitted
	return nil
}

// --- Jacobi eigendecomposition helper ------------------------------------
//
// ldaJacobiEig computes eigenvalues and eigenvectors of a real symmetric
// n×n matrix A (stored row-major in flat slice) using the classical Jacobi
// rotation method.  Returns (eigenvalues [n], eigenvectors [n*n] row-major,
// error).  The eigenvector for eigenvalue i is column i of the returned
// matrix (row-major: eigenvecs[j*n+i]).

const (
	jacobiMaxIter = 500
	jacobiEps     = 1e-12
)

func ldaJacobiEig(A []float64, n int) (vals []float64, vecs []float64, err error) {
	// Work on a copy so we don't modify caller's data
	a := make([]float64, n*n)
	copy(a, A)

	// Symmetrise in case of floating-point asymmetry
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			avg := (a[i*n+j] + a[j*n+i]) * 0.5
			a[i*n+j] = avg
			a[j*n+i] = avg
		}
	}

	// Initialise eigenvectors as identity
	v := make([]float64, n*n)
	for i := 0; i < n; i++ {
		v[i*n+i] = 1.0
	}

	for iter := 0; iter < jacobiMaxIter; iter++ {
		// Find the off-diagonal element with maximum absolute value
		maxVal := 0.0
		p, q := 0, 1
		for i := 0; i < n-1; i++ {
			for j := i + 1; j < n; j++ {
				if av := math.Abs(a[i*n+j]); av > maxVal {
					maxVal = av
					p, q = i, j
				}
			}
		}
		if maxVal < jacobiEps {
			break
		}

		// Compute rotation angle
		app := a[p*n+p]
		aqq := a[q*n+q]
		apq := a[p*n+q]

		theta := 0.0
		if math.Abs(app-aqq) < jacobiEps {
			theta = math.Pi / 4.0
		} else {
			theta = 0.5 * math.Atan2(2.0*apq, app-aqq)
		}
		c := math.Cos(theta)
		s := math.Sin(theta)

		// Update matrix A via Jacobi rotation J^T A J
		newApp := c*c*app + 2*s*c*apq + s*s*aqq
		newAqq := s*s*app - 2*s*c*apq + c*c*aqq
		a[p*n+p] = newApp
		a[q*n+q] = newAqq
		a[p*n+q] = 0
		a[q*n+p] = 0

		for r := 0; r < n; r++ {
			if r == p || r == q {
				continue
			}
			arp := a[r*n+p]
			arq := a[r*n+q]
			a[r*n+p] = c*arp + s*arq
			a[p*n+r] = a[r*n+p]
			a[r*n+q] = -s*arp + c*arq
			a[q*n+r] = a[r*n+q]
		}

		// Accumulate rotations into eigenvectors
		for r := 0; r < n; r++ {
			vrp := v[r*n+p]
			vrq := v[r*n+q]
			v[r*n+p] = c*vrp + s*vrq
			v[r*n+q] = -s*vrp + c*vrq
		}
	}

	// Eigenvalues are the diagonal
	vals = make([]float64, n)
	for i := 0; i < n; i++ {
		vals[i] = a[i*n+i]
	}
	return vals, v, nil
}
