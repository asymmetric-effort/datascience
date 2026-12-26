// Package svm provides Support Vector Machine implementations including SVC with kernels.
package svm

import (
	"encoding/json"
	"fmt"
	"math"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// SVC implements a Support Vector Classifier with kernel support.
// For non-linear kernels, it uses a simplified SMO-inspired dual coordinate
// ascent algorithm. Supported kernels: "linear", "rbf", "poly".
type SVC struct {
	C       float64 // regularisation parameter (default 1.0)
	Kernel  string  // "linear", "rbf", "poly"
	Gamma   float64 // RBF/poly parameter; 0 = auto (1/n_features)
	Degree  int     // polynomial degree (default 3)
	Coef0   float64 // poly bias (default 1.0)
	MaxIter int     // SMO iterations (default 1000)
	Tol     float64 // convergence tolerance (default 1e-3)

	alphas    []float64   // dual coefficients (n_support_vectors)
	svIndices []int       // support vector indices into training data
	svX       [][]float64 // support vector feature rows
	svY       []float64   // support vector labels (+1/-1)
	bias      float64
	classes   []float64 // exactly 2 classes
	nFeatures int
	fitted    bool
	mixin     base.ClassifierMixin
}

// NewSVC creates an SVC with default hyperparameters.
func NewSVC() *SVC {
	return &SVC{
		C:       1.0,
		Kernel:  "rbf",
		Degree:  3,
		Coef0:   1.0,
		MaxIter: 1000,
		Tol:     1e-3,
	}
}

// WithC sets the regularisation parameter.
func (s *SVC) WithC(c float64) *SVC { s.C = c; return s }

// WithKernel sets the kernel type.
func (s *SVC) WithKernel(k string) *SVC { s.Kernel = k; return s }

// WithGamma sets gamma for RBF/poly kernels.
func (s *SVC) WithGamma(g float64) *SVC { s.Gamma = g; return s }

// WithDegree sets the polynomial degree.
func (s *SVC) WithDegree(d int) *SVC { s.Degree = d; return s }

// WithMaxIter sets the maximum number of SMO iterations.
func (s *SVC) WithMaxIter(n int) *SVC { s.MaxIter = n; return s }

// Fit trains the SVC using a simplified SMO algorithm.
func (s *SVC) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, y); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) < 2 {
		return &base.InvalidInputError{Msg: "SVC requires 2D input"}
	}
	nSamples, nFeats := shape[0], shape[1]
	s.nFeatures = nFeats

	yData := y.Data()
	xData := X.Data()

	// Identify classes (must be exactly 2 for binary SVC).
	classSet := make(map[float64]bool)
	for _, v := range yData {
		classSet[v] = true
	}
	if len(classSet) != 2 {
		return fmt.Errorf("svm: SVC supports binary classification only; got %d classes", len(classSet))
	}
	s.classes = make([]float64, 0, 2)
	for c := range classSet {
		s.classes = append(s.classes, c)
	}
	if s.classes[0] > s.classes[1] {
		s.classes[0], s.classes[1] = s.classes[1], s.classes[0]
	}

	// Map labels to +1/-1.
	yBin := make([]float64, nSamples)
	for i, v := range yData {
		if v == s.classes[1] {
			yBin[i] = 1.0
		} else {
			yBin[i] = -1.0
		}
	}

	gamma := s.Gamma
	if gamma == 0 {
		gamma = 1.0 / float64(nFeats)
	}

	// Pre-compute kernel matrix.
	K := make([]float64, nSamples*nSamples)
	for i := 0; i < nSamples; i++ {
		for j := i; j < nSamples; j++ {
			k := s.kernelVal(xData[i*nFeats:(i+1)*nFeats], xData[j*nFeats:(j+1)*nFeats], gamma)
			K[i*nSamples+j] = k
			K[j*nSamples+i] = k
		}
	}

	// SMO: simplified coordinate ascent in dual.
	alpha := make([]float64, nSamples)
	for iter := 0; iter < s.MaxIter; iter++ {
		maxViolation := 0.0
		for i := 0; i < nSamples; i++ {
			// Compute decision value f(i) = sum_j alpha_j * y_j * K(j,i) + bias
			fi := s.decisionValueFromAlpha(alpha, yBin, K, nSamples, i) + s.bias

			// KKT violation for sample i.
			yi := yBin[i]
			violation := 0.0
			if alpha[i] < s.C-1e-8 {
				violation = math.Max(violation, yi*fi-1)
			}
			if alpha[i] > 1e-8 {
				violation = math.Max(violation, 1-yi*fi)
			}
			if violation > maxViolation {
				maxViolation = violation
			}

			// Working set: pick worst violating pair (simplified: just update i).
			// Update alpha[i] via Newton step on the dual.
			kii := K[i*nSamples+i]
			if kii < 1e-12 {
				continue
			}
			oldAlpha := alpha[i]
			alpha[i] += yi * (1 - yi*fi) / kii
			alpha[i] = math.Max(0, math.Min(s.C, alpha[i]))

			// Update bias.
			s.bias += yi * (alpha[i] - oldAlpha) * kii
		}
		if maxViolation < s.Tol {
			break
		}
	}

	// Recompute bias from support vectors.
	s.bias = 0
	svCount := 0
	for i := 0; i < nSamples; i++ {
		if alpha[i] > 1e-8 {
			fi := s.decisionValueFromAlpha(alpha, yBin, K, nSamples, i)
			s.bias += yBin[i] - fi
			svCount++
		}
	}
	if svCount > 0 {
		s.bias /= float64(svCount)
	}

	// Store support vectors.
	s.alphas = nil
	s.svX = nil
	s.svY = nil
	s.svIndices = nil
	for i := 0; i < nSamples; i++ {
		if alpha[i] > 1e-8 {
			s.alphas = append(s.alphas, alpha[i]*yBin[i])
			row := make([]float64, nFeats)
			copy(row, xData[i*nFeats:(i+1)*nFeats])
			s.svX = append(s.svX, row)
			s.svY = append(s.svY, yBin[i])
			s.svIndices = append(s.svIndices, i)
		}
	}

	s.fitted = true
	return nil
}

// decisionValueFromAlpha computes the raw decision value for sample i.
func (s *SVC) decisionValueFromAlpha(alpha, yBin, K []float64, n, i int) float64 {
	val := 0.0
	for j := 0; j < n; j++ {
		if alpha[j] > 0 {
			val += alpha[j] * yBin[j] * K[j*n+i]
		}
	}
	return val
}

// kernelVal computes the kernel function between two vectors.
func (s *SVC) kernelVal(a, b []float64, gamma float64) float64 {
	switch s.Kernel {
	case "rbf":
		sq := 0.0
		for i := range a {
			d := a[i] - b[i]
			sq += d * d
		}
		return math.Exp(-gamma * sq)
	case "poly":
		dot := 0.0
		for i := range a {
			dot += a[i] * b[i]
		}
		return math.Pow(gamma*dot+s.Coef0, float64(s.Degree))
	default: // "linear"
		dot := 0.0
		for i := range a {
			dot += a[i] * b[i]
		}
		return dot
	}
}

// DecisionFunction computes the raw decision scores for each sample in X.
func (s *SVC) DecisionFunction(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !s.fitted {
		return nil, &base.NotFittedError{Name: "SVC"}
	}
	nSamples := X.Shape()[0]
	xData := X.Data()
	gamma := s.Gamma
	if gamma == 0 {
		gamma = 1.0 / float64(s.nFeatures)
	}

	scores := make([]float64, nSamples)
	for i := 0; i < nSamples; i++ {
		xi := xData[i*s.nFeatures : (i+1)*s.nFeatures]
		val := s.bias
		for k, sv := range s.svX {
			val += s.alphas[k] * s.kernelVal(xi, sv, gamma)
		}
		scores[i] = val
	}
	return numgo.NewNDArray([]int{nSamples}, scores), nil
}

// Predict classifies each sample in X.
func (s *SVC) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	scores, err := s.DecisionFunction(X)
	if err != nil {
		return nil, err
	}
	nSamples := X.Shape()[0]
	sData := scores.Data()
	labels := make([]float64, nSamples)
	for i, v := range sData {
		if v >= 0 {
			labels[i] = s.classes[1]
		} else {
			labels[i] = s.classes[0]
		}
	}
	return numgo.NewNDArray([]int{nSamples}, labels), nil
}

// Score returns accuracy.
func (s *SVC) Score(X, y *numgo.NDArray) (float64, error) {
	return s.mixin.Score(s, X, y)
}

// GetParams returns hyperparameters.
func (s *SVC) GetParams() map[string]any {
	return map[string]any{
		"C":        s.C,
		"kernel":   s.Kernel,
		"gamma":    s.Gamma,
		"degree":   s.Degree,
		"coef0":    s.Coef0,
		"max_iter": s.MaxIter,
		"tol":      s.Tol,
	}
}

// SetParams sets hyperparameters.
func (s *SVC) SetParams(params map[string]any) error {
	if v, ok := params["C"]; ok {
		if f, ok := v.(float64); ok {
			s.C = f
		}
	}
	if v, ok := params["kernel"]; ok {
		if str, ok := v.(string); ok {
			if str != "linear" && str != "rbf" && str != "poly" {
				return fmt.Errorf("svm: unknown kernel %q", str)
			}
			s.Kernel = str
		}
	}
	if v, ok := params["gamma"]; ok {
		if f, ok := v.(float64); ok {
			s.Gamma = f
		}
	}
	if v, ok := params["degree"]; ok {
		if n, ok := v.(int); ok {
			s.Degree = n
		}
	}
	if v, ok := params["coef0"]; ok {
		if f, ok := v.(float64); ok {
			s.Coef0 = f
		}
	}
	if v, ok := params["max_iter"]; ok {
		if n, ok := v.(int); ok {
			s.MaxIter = n
		}
	}
	if v, ok := params["tol"]; ok {
		if f, ok := v.(float64); ok {
			s.Tol = f
		}
	}
	return nil
}

// --- Support vector accessors ---

// SupportVectors returns the support vector feature rows.
// Returns nil if the model has not been fitted.
func (s *SVC) SupportVectors() [][]float64 {
	if !s.fitted {
		return nil
	}
	out := make([][]float64, len(s.svX))
	for i, row := range s.svX {
		out[i] = append([]float64(nil), row...)
	}
	return out
}

// NSupportVectors returns the number of support vectors.
func (s *SVC) NSupportVectors() int {
	return len(s.svX)
}

// SupportVectorIndices returns the indices of support vectors in the training data.
func (s *SVC) SupportVectorIndices() []int {
	return append([]int(nil), s.svIndices...)
}

// --- JSON serialization ---

type svcState struct {
	C         float64     `json:"C"`
	Kernel    string      `json:"kernel"`
	Gamma     float64     `json:"gamma"`
	Degree    int         `json:"degree"`
	Coef0     float64     `json:"coef0"`
	MaxIter   int         `json:"max_iter"`
	Tol       float64     `json:"tol"`
	Alphas    []float64   `json:"alphas"`
	SvX       [][]float64 `json:"sv_x"`
	SvY       []float64   `json:"sv_y"`
	SvIndices []int       `json:"sv_indices"`
	Bias      float64     `json:"bias"`
	Classes   []float64   `json:"classes"`
	NFeatures int         `json:"n_features"`
	Fitted    bool        `json:"fitted"`
}

// MarshalJSON serializes the SVC.
func (s *SVC) MarshalJSON() ([]byte, error) {
	return json.Marshal(svcState{
		C: s.C, Kernel: s.Kernel, Gamma: s.Gamma,
		Degree: s.Degree, Coef0: s.Coef0, MaxIter: s.MaxIter, Tol: s.Tol,
		Alphas: s.alphas, SvX: s.svX, SvY: s.svY, SvIndices: s.svIndices,
		Bias: s.bias, Classes: s.classes, NFeatures: s.nFeatures, Fitted: s.fitted,
	})
}

// UnmarshalJSON deserializes the SVC.
func (s *SVC) UnmarshalJSON(data []byte) error {
	var st svcState
	if err := json.Unmarshal(data, &st); err != nil {
		return err
	}
	s.C, s.Kernel, s.Gamma = st.C, st.Kernel, st.Gamma
	s.Degree, s.Coef0, s.MaxIter, s.Tol = st.Degree, st.Coef0, st.MaxIter, st.Tol
	s.alphas, s.svX, s.svY, s.svIndices = st.Alphas, st.SvX, st.SvY, st.SvIndices
	s.bias, s.classes, s.nFeatures, s.fitted = st.Bias, st.Classes, st.NFeatures, st.Fitted
	return nil
}

// --- Interface assertions ---

var _ base.Estimator = (*SVC)(nil)
var _ base.Predictor = (*SVC)(nil)
var _ base.Scorer = (*SVC)(nil)
