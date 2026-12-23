// Package cluster provides unsupervised clustering algorithms.
package cluster

import (
	"encoding/json"
	"math"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// GaussianMixture fits a mixture of Gaussians via the EM algorithm.
// It uses a diagonal covariance approximation (per-component per-feature variance)
// to avoid full matrix inversion.
type GaussianMixture struct {
	// Hyperparameters (exported for JSON / GetParams)
	NComponents    int
	MaxIter        int
	Tol            float64
	NInit          int
	RandomState    int
	CovarianceType string

	// Fitted parameters
	means     [][]float64 // [k][d]
	variances [][]float64 // [k][d] – diagonal covariance
	weights   []float64   // [k]
	nIter     int
	converged bool
	fitted    bool
	nFeatures int
}

// NewGaussianMixture returns a GaussianMixture with sensible defaults.
func NewGaussianMixture(nComponents int) *GaussianMixture {
	return &GaussianMixture{
		NComponents:    nComponents,
		MaxIter:        300,
		Tol:            1e-4,
		NInit:          1,
		RandomState:    0,
		CovarianceType: "full",
	}
}

// --- Chainable setters ---

func (g *GaussianMixture) WithMaxIter(n int) *GaussianMixture     { g.MaxIter = n; return g }
func (g *GaussianMixture) WithTol(t float64) *GaussianMixture     { g.Tol = t; return g }
func (g *GaussianMixture) WithNInit(n int) *GaussianMixture       { g.NInit = n; return g }
func (g *GaussianMixture) WithRandomState(s int) *GaussianMixture { g.RandomState = s; return g }
func (g *GaussianMixture) WithCovarianceType(t string) *GaussianMixture {
	g.CovarianceType = t
	return g
}

// --- Accessors ---

// Means returns a copy of the fitted component means [k][d].
func (g *GaussianMixture) Means() [][]float64 {
	if !g.fitted {
		return nil
	}
	out := make([][]float64, g.NComponents)
	for k := range out {
		out[k] = make([]float64, g.nFeatures)
		copy(out[k], g.means[k])
	}
	return out
}

// Covariances returns a copy of the fitted diagonal variances [k][d].
func (g *GaussianMixture) Covariances() [][]float64 {
	if !g.fitted {
		return nil
	}
	out := make([][]float64, g.NComponents)
	for k := range out {
		out[k] = make([]float64, g.nFeatures)
		copy(out[k], g.variances[k])
	}
	return out
}

// Weights returns a copy of the fitted mixing weights [k].
func (g *GaussianMixture) Weights() []float64 {
	if !g.fitted {
		return nil
	}
	w := make([]float64, g.NComponents)
	copy(w, g.weights)
	return w
}

// NIter returns the number of EM iterations performed during the last fit.
func (g *GaussianMixture) NIter() int { return g.nIter }

// Converged reports whether the last fit converged within tolerance.
func (g *GaussianMixture) Converged() bool { return g.converged }

// --- EM internals ---

// lcgNext is a minimal LCG pseudo-random generator seeded by RandomState.
// Returns the next value and the updated state.
func lcgNext(state uint64) uint64 {
	// Numerical Recipes LCG constants
	return state*6364136223846793005 + 1442695040888963407
}

// initMeansKMeansPlusPlus selects k initial means using k-means++ style seeding.
// Uses a deterministic LCG seeded by g.RandomState for reproducibility.
func (g *GaussianMixture) initMeansKMeansPlusPlus(X []float64, n, d, k int) [][]float64 {
	state := uint64(g.RandomState + 1) // avoid 0 seed

	// Pick first center uniformly at random.
	state = lcgNext(state)
	firstIdx := int(state>>33) % n

	centers := make([][]float64, k)
	centers[0] = make([]float64, d)
	copy(centers[0], X[firstIdx*d:(firstIdx+1)*d])

	// For each subsequent center, pick proportional to squared distance.
	minDist := make([]float64, n)
	for i := range minDist {
		minDist[i] = math.MaxFloat64
	}

	for c := 1; c < k; c++ {
		// Update min distances to nearest chosen center.
		total := 0.0
		for i := 0; i < n; i++ {
			d2 := squaredDistDiag(X[i*d:], centers[c-1], d)
			if d2 < minDist[i] {
				minDist[i] = d2
			}
			total += minDist[i]
		}

		// Build cumulative weights and pick.
		state = lcgNext(state)
		r := float64(state>>11) / float64(1<<53) * total // uniform in [0,total)

		cumulative := 0.0
		chosen := n - 1
		for i := 0; i < n; i++ {
			cumulative += minDist[i]
			if cumulative >= r {
				chosen = i
				break
			}
		}
		centers[c] = make([]float64, d)
		copy(centers[c], X[chosen*d:(chosen+1)*d])
	}
	return centers
}

// squaredDistDiag computes the squared Euclidean distance between two d-vectors.
func squaredDistDiag(a, b []float64, d int) float64 {
	s := 0.0
	for j := 0; j < d; j++ {
		diff := a[j] - b[j]
		s += diff * diff
	}
	return s
}

// logProbDiag computes the log probability of x under component k (diagonal Gaussian).
// logProb = -0.5 * sum_j[ log(2π var_j) + (x_j - mu_j)^2 / var_j ]
func (g *GaussianMixture) logProbDiag(x []float64, k int) float64 {
	d := g.nFeatures
	lp := 0.0
	for j := 0; j < d; j++ {
		v := g.variances[k][j]
		diff := x[j] - g.means[k][j]
		lp += -0.5 * (math.Log(2*math.Pi*v) + diff*diff/v)
	}
	return lp
}

// eStep computes log responsibilities and returns them along with per-sample log-likelihood.
// logResp[i][k] = log w_k + logProb(x_i | k) − log sum_k' (w_k' * prob(x_i|k'))
func (g *GaussianMixture) eStep(X []float64, n int) (logResp [][]float64, logLik float64) {
	logResp = make([][]float64, n)
	k := g.NComponents
	for i := 0; i < n; i++ {
		xi := X[i*g.nFeatures : (i+1)*g.nFeatures]
		lps := make([]float64, k)
		for c := 0; c < k; c++ {
			lps[c] = math.Log(g.weights[c]) + g.logProbDiag(xi, c)
		}
		// log-sum-exp for numerical stability
		lse := logSumExp(lps)
		logLik += lse
		resp := make([]float64, k)
		for c := 0; c < k; c++ {
			resp[c] = lps[c] - lse
		}
		logResp[i] = resp
	}
	logLik /= float64(n)
	return
}

// mStep updates weights, means, and variances from log responsibilities.
func (g *GaussianMixture) mStep(X []float64, n int, logResp [][]float64) {
	k := g.NComponents
	d := g.nFeatures
	nk := make([]float64, k) // effective number of points per component

	// Accumulate
	newMeans := make([][]float64, k)
	newVar := make([][]float64, k)
	for c := 0; c < k; c++ {
		newMeans[c] = make([]float64, d)
		newVar[c] = make([]float64, d)
	}

	for i := 0; i < n; i++ {
		xi := X[i*d : (i+1)*d]
		for c := 0; c < k; c++ {
			r := math.Exp(logResp[i][c])
			nk[c] += r
			for j := 0; j < d; j++ {
				newMeans[c][j] += r * xi[j]
			}
		}
	}

	// Normalise means
	for c := 0; c < k; c++ {
		if nk[c] < 1e-10 {
			nk[c] = 1e-10
		}
		for j := 0; j < d; j++ {
			newMeans[c][j] /= nk[c]
		}
	}

	// Accumulate variances
	for i := 0; i < n; i++ {
		xi := X[i*d : (i+1)*d]
		for c := 0; c < k; c++ {
			r := math.Exp(logResp[i][c])
			for j := 0; j < d; j++ {
				diff := xi[j] - newMeans[c][j]
				newVar[c][j] += r * diff * diff
			}
		}
	}

	totalN := float64(n)
	for c := 0; c < k; c++ {
		g.weights[c] = nk[c] / totalN
		for j := 0; j < d; j++ {
			v := newVar[c][j] / nk[c]
			if v < 1e-6 {
				v = 1e-6 // regularise
			}
			g.variances[c][j] = v
		}
		copy(g.means[c], newMeans[c])
	}
}

// logSumExp computes log(sum(exp(a))) stably.
func logSumExp(a []float64) float64 {
	if len(a) == 0 {
		return math.Inf(-1)
	}
	maxA := a[0]
	for _, v := range a[1:] {
		if v > maxA {
			maxA = v
		}
	}
	if math.IsInf(maxA, -1) {
		return maxA
	}
	s := 0.0
	for _, v := range a {
		s += math.Exp(v - maxA)
	}
	return maxA + math.Log(s)
}

// --- Fit ---

// Fit trains the Gaussian mixture model using the EM algorithm.
// The y parameter is ignored (unsupervised).
func (g *GaussianMixture) Fit(X, _ *numgo.NDArray) error {
	if X == nil {
		return &base.InvalidInputError{Msg: "X is nil"}
	}
	xShape := X.Shape()
	if len(xShape) < 2 {
		return &base.InvalidInputError{Msg: "X must be 2-D"}
	}
	n, d := xShape[0], xShape[1]
	if n < g.NComponents {
		return &base.InvalidInputError{Msg: "n_samples < n_components"}
	}
	if g.NComponents < 1 {
		return &base.InvalidInputError{Msg: "n_components must be >= 1"}
	}

	xData := X.Data()
	g.nFeatures = d

	bestLogLik := math.Inf(-1)
	var bestMeans, bestVar [][]float64
	var bestWeights []float64
	bestNIter := 0
	bestConverged := false

	nInits := g.NInit
	if nInits < 1 {
		nInits = 1
	}

	for init := 0; init < nInits; init++ {
		// Use a different seed per init
		savedRS := g.RandomState
		g.RandomState += init

		// Initialise parameters
		means := g.initMeansKMeansPlusPlus(xData, n, d, g.NComponents)
		variances := make([][]float64, g.NComponents)
		for k := 0; k < g.NComponents; k++ {
			variances[k] = make([]float64, d)
			for j := 0; j < d; j++ {
				variances[k][j] = 1.0 // identity covariance
			}
		}
		weights := make([]float64, g.NComponents)
		for k := range weights {
			weights[k] = 1.0 / float64(g.NComponents)
		}

		g.means = means
		g.variances = variances
		g.weights = weights

		prevLogLik := math.Inf(-1)
		converged := false
		nIter := 0

		for iter := 0; iter < g.MaxIter; iter++ {
			nIter = iter + 1
			logResp, logLik := g.eStep(xData, n)
			g.mStep(xData, n, logResp)

			if math.Abs(logLik-prevLogLik) < g.Tol {
				converged = true
				break
			}
			prevLogLik = logLik
		}

		// Final E-step log-likelihood
		_, finalLL := g.eStep(xData, n)

		if finalLL > bestLogLik {
			bestLogLik = finalLL
			// Deep-copy current parameters (g.fitted not yet true, so copy directly)
			bestMeans = make([][]float64, g.NComponents)
			for c := range bestMeans {
				bestMeans[c] = make([]float64, d)
				copy(bestMeans[c], g.means[c])
			}
			bestVar = make([][]float64, g.NComponents)
			for c := range bestVar {
				bestVar[c] = make([]float64, d)
				copy(bestVar[c], g.variances[c])
			}
			bestWeights = make([]float64, g.NComponents)
			copy(bestWeights, g.weights)
			bestNIter = nIter
			bestConverged = converged
		}

		g.RandomState = savedRS
	}

	g.means = bestMeans
	g.variances = bestVar
	g.weights = bestWeights
	g.nIter = bestNIter
	g.converged = bestConverged
	g.fitted = true
	return nil
}

// --- Predict ---

// responsibilities computes normalised responsibilities for each sample.
// Returns [n][k] in probability space.
func (g *GaussianMixture) responsibilities(X []float64, n int) [][]float64 {
	k := g.NComponents
	resp := make([][]float64, n)
	for i := 0; i < n; i++ {
		xi := X[i*g.nFeatures : (i+1)*g.nFeatures]
		lps := make([]float64, k)
		for c := 0; c < k; c++ {
			lps[c] = math.Log(g.weights[c]) + g.logProbDiag(xi, c)
		}
		lse := logSumExp(lps)
		row := make([]float64, k)
		for c := 0; c < k; c++ {
			row[c] = math.Exp(lps[c] - lse)
		}
		resp[i] = row
	}
	return resp
}

// Predict returns hard cluster labels (argmax responsibility) for X.
func (g *GaussianMixture) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if X == nil {
		return nil, &base.InvalidInputError{Msg: "X is nil"}
	}
	if !g.fitted {
		return nil, &base.NotFittedError{Name: "GaussianMixture"}
	}
	xShape := X.Shape()
	if len(xShape) < 2 {
		return nil, &base.InvalidInputError{Msg: "X must be 2-D"}
	}
	n := xShape[0]
	xData := X.Data()
	resp := g.responsibilities(xData, n)

	labels := make([]float64, n)
	for i := 0; i < n; i++ {
		best := 0
		for c := 1; c < g.NComponents; c++ {
			if resp[i][c] > resp[i][best] {
				best = c
			}
		}
		labels[i] = float64(best)
	}
	return numgo.NewNDArray([]int{n}, labels), nil
}

// PredictProbability returns soft assignments (responsibilities) for X.
// Output shape: [n, k].
func (g *GaussianMixture) PredictProbability(X *numgo.NDArray) (*numgo.NDArray, error) {
	if X == nil {
		return nil, &base.InvalidInputError{Msg: "X is nil"}
	}
	if !g.fitted {
		return nil, &base.NotFittedError{Name: "GaussianMixture"}
	}
	xShape := X.Shape()
	if len(xShape) < 2 {
		return nil, &base.InvalidInputError{Msg: "X must be 2-D"}
	}
	n := xShape[0]
	k := g.NComponents
	xData := X.Data()
	resp := g.responsibilities(xData, n)

	flat := make([]float64, n*k)
	for i := 0; i < n; i++ {
		for c := 0; c < k; c++ {
			flat[i*k+c] = resp[i][c]
		}
	}
	return numgo.NewNDArray([]int{n, k}, flat), nil
}

// ScoreSamples returns the per-sample log-likelihood under the mixture.
func (g *GaussianMixture) ScoreSamples(X *numgo.NDArray) ([]float64, error) {
	if X == nil {
		return nil, &base.InvalidInputError{Msg: "X is nil"}
	}
	if !g.fitted {
		return nil, &base.NotFittedError{Name: "GaussianMixture"}
	}
	xShape := X.Shape()
	if len(xShape) < 2 {
		return nil, &base.InvalidInputError{Msg: "X must be 2-D"}
	}
	n := xShape[0]
	k := g.NComponents
	xData := X.Data()
	out := make([]float64, n)
	for i := 0; i < n; i++ {
		xi := xData[i*g.nFeatures : (i+1)*g.nFeatures]
		lps := make([]float64, k)
		for c := 0; c < k; c++ {
			lps[c] = math.Log(g.weights[c]) + g.logProbDiag(xi, c)
		}
		out[i] = logSumExp(lps)
	}
	return out, nil
}

// Score returns the mean log-likelihood of X under the fitted mixture.
// The y parameter is ignored.
func (g *GaussianMixture) Score(X, _ *numgo.NDArray) (float64, error) {
	ll, err := g.ScoreSamples(X)
	if err != nil {
		return 0, err
	}
	sum := 0.0
	for _, v := range ll {
		sum += v
	}
	return sum / float64(len(ll)), nil
}

// --- GetParams / SetParams ---

// GetParams returns hyperparameters as a map.
func (g *GaussianMixture) GetParams() map[string]any {
	return map[string]any{
		"n_components":    g.NComponents,
		"max_iter":        g.MaxIter,
		"tol":             g.Tol,
		"n_init":          g.NInit,
		"random_state":    g.RandomState,
		"covariance_type": g.CovarianceType,
	}
}

// SetParams updates hyperparameters from a map.
func (g *GaussianMixture) SetParams(params map[string]any) error {
	if v, ok := params["n_components"]; ok {
		switch n := v.(type) {
		case int:
			g.NComponents = n
		case float64:
			g.NComponents = int(n)
		}
	}
	if v, ok := params["max_iter"]; ok {
		switch n := v.(type) {
		case int:
			g.MaxIter = n
		case float64:
			g.MaxIter = int(n)
		}
	}
	if v, ok := params["tol"]; ok {
		if f, ok := v.(float64); ok {
			g.Tol = f
		}
	}
	if v, ok := params["n_init"]; ok {
		switch n := v.(type) {
		case int:
			g.NInit = n
		case float64:
			g.NInit = int(n)
		}
	}
	if v, ok := params["random_state"]; ok {
		switch n := v.(type) {
		case int:
			g.RandomState = n
		case float64:
			g.RandomState = int(n)
		}
	}
	if v, ok := params["covariance_type"]; ok {
		if s, ok := v.(string); ok {
			g.CovarianceType = s
		}
	}
	return nil
}

// --- JSON ---

type gmmJSON struct {
	NComponents    int         `json:"n_components"`
	MaxIter        int         `json:"max_iter"`
	Tol            float64     `json:"tol"`
	NInit          int         `json:"n_init"`
	RandomState    int         `json:"random_state"`
	CovarianceType string      `json:"covariance_type"`
	NFeatures      int         `json:"n_features"`
	Means          [][]float64 `json:"means"`
	Variances      [][]float64 `json:"variances"`
	Weights        []float64   `json:"weights"`
	NIter          int         `json:"n_iter"`
	Converged      bool        `json:"converged"`
	Fitted         bool        `json:"fitted"`
}

// MarshalJSON serialises the GaussianMixture to JSON.
func (g *GaussianMixture) MarshalJSON() ([]byte, error) {
	return json.Marshal(gmmJSON{
		NComponents:    g.NComponents,
		MaxIter:        g.MaxIter,
		Tol:            g.Tol,
		NInit:          g.NInit,
		RandomState:    g.RandomState,
		CovarianceType: g.CovarianceType,
		NFeatures:      g.nFeatures,
		Means:          g.means,
		Variances:      g.variances,
		Weights:        g.weights,
		NIter:          g.nIter,
		Converged:      g.converged,
		Fitted:         g.fitted,
	})
}

// UnmarshalJSON deserialises the GaussianMixture from JSON.
func (g *GaussianMixture) UnmarshalJSON(data []byte) error {
	var aux gmmJSON
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	g.NComponents = aux.NComponents
	g.MaxIter = aux.MaxIter
	g.Tol = aux.Tol
	g.NInit = aux.NInit
	g.RandomState = aux.RandomState
	g.CovarianceType = aux.CovarianceType
	g.nFeatures = aux.NFeatures
	g.means = aux.Means
	g.variances = aux.Variances
	g.weights = aux.Weights
	g.nIter = aux.NIter
	g.converged = aux.Converged
	g.fitted = aux.Fitted
	return nil
}

// --- Interface assertions ---

var _ base.Estimator = (*GaussianMixture)(nil)
var _ base.Predictor = (*GaussianMixture)(nil)
var _ base.Scorer = (*GaussianMixture)(nil)

// suppress unused imports
var _ = sort.Float64s
