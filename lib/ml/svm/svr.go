// Package svm provides Support Vector Machine implementations.
package svm

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// SVR implements Support Vector Regression using SGD on the epsilon-insensitive loss.
// Only the "linear" kernel is supported.
// The loss is: max(0, |f(x) - y| - epsilon), where f(x) = w·x + b.
// Gradient step (w.r.t. w): 0 if |residual| ≤ epsilon, else C * sign(residual).
type SVR struct {
	C           float64 // regularisation parameter (default 1.0)
	Epsilon     float64 // epsilon-tube width (default 0.1)
	Kernel      string  // "linear" only
	MaxIter     int     // number of SGD passes (default 1000)
	RandomState int64   // seed for shuffling

	coef      []float64 // weight vector (n_features)
	intercept float64
	nFeatures int
	fitted    bool
	mixin     base.RegressorMixin
}

// NewSVR creates an SVR with default hyperparameters.
func NewSVR() *SVR {
	return &SVR{
		C:       1.0,
		Epsilon: 0.1,
		Kernel:  "linear",
		MaxIter: 1000,
	}
}

// WithC sets the regularisation parameter.
func (s *SVR) WithC(c float64) *SVR { s.C = c; return s }

// WithEpsilon sets the epsilon-tube width.
func (s *SVR) WithEpsilon(e float64) *SVR { s.Epsilon = e; return s }

// WithKernel sets the kernel type ("linear" only).
func (s *SVR) WithKernel(k string) *SVR { s.Kernel = k; return s }

// WithMaxIter sets the maximum number of SGD passes over the data.
func (s *SVR) WithMaxIter(n int) *SVR { s.MaxIter = n; return s }

// WithRandomState sets the random seed for SGD sample shuffling.
func (s *SVR) WithRandomState(seed int64) *SVR { s.RandomState = seed; return s }

// Fit trains the SVR on X (n×p) and targets y (n,).
// Uses SGD with epsilon-insensitive loss and L2 regularisation.
func (s *SVR) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, y); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) < 2 {
		return &base.InvalidInputError{Msg: "SVR requires 2D input"}
	}
	nSamples, nFeats := shape[0], shape[1]
	s.nFeatures = nFeats

	xData := X.Data()
	yData := y.Data()

	// Initialise weights to zero.
	s.coef = make([]float64, nFeats)
	s.intercept = 0.0

	rng := rand.New(rand.NewSource(s.RandomState))
	indices := make([]int, nSamples)
	for i := range indices {
		indices[i] = i
	}

	// Use a constant learning rate. The gradient of the primal SVR objective
	// for a single sample i is:
	//   dL/dw = C*w + C*sign(pred-y)*x_i  (if |pred-y| > eps, else C*w)
	//   dL/db = C*sign(pred-y)             (if |pred-y| > eps, else 0)
	// We use eta=0.01 which works well across a wide range of data scales.
	eta := 0.01

	for iter := 0; iter < s.MaxIter; iter++ {
		// Shuffle indices for stochastic update.
		for i := nSamples - 1; i > 0; i-- {
			j := rng.Intn(i + 1)
			indices[i], indices[j] = indices[j], indices[i]
		}

		for _, i := range indices {
			xi := xData[i*nFeats : (i+1)*nFeats]
			// Compute prediction.
			pred := s.intercept
			for f, w := range s.coef {
				pred += w * xi[f]
			}
			residual := pred - yData[i]

			// L2 regularisation gradient.
			for f := range s.coef {
				s.coef[f] -= eta * s.C * s.coef[f]
			}

			// Epsilon-insensitive loss gradient.
			if math.Abs(residual) > s.Epsilon {
				sign := 1.0
				if residual < 0 {
					sign = -1.0
				}
				for f := range s.coef {
					s.coef[f] -= eta * sign * xi[f]
				}
				s.intercept -= eta * sign
			}
		}
	}

	s.fitted = true
	return nil
}

// Predict computes linear predictions w·x + b for each sample in X.
func (s *SVR) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !s.fitted {
		return nil, &base.NotFittedError{Name: "SVR"}
	}
	nSamples := X.Shape()[0]
	xData := X.Data()
	preds := make([]float64, nSamples)
	for i := 0; i < nSamples; i++ {
		xi := xData[i*s.nFeatures : (i+1)*s.nFeatures]
		val := s.intercept
		for f, w := range s.coef {
			val += w * xi[f]
		}
		preds[i] = val
	}
	return numgo.NewNDArray([]int{nSamples}, preds), nil
}

// Score returns R² (coefficient of determination).
func (s *SVR) Score(X, y *numgo.NDArray) (float64, error) {
	return s.mixin.Score(s, X, y)
}

// GetParams returns hyperparameters.
func (s *SVR) GetParams() map[string]any {
	return map[string]any{
		"C":            s.C,
		"epsilon":      s.Epsilon,
		"kernel":       s.Kernel,
		"max_iter":     s.MaxIter,
		"random_state": s.RandomState,
	}
}

// SetParams sets hyperparameters from a map.
func (s *SVR) SetParams(params map[string]any) error {
	if v, ok := params["C"]; ok {
		if f, ok := v.(float64); ok {
			s.C = f
		}
	}
	if v, ok := params["epsilon"]; ok {
		if f, ok := v.(float64); ok {
			s.Epsilon = f
		}
	}
	if v, ok := params["kernel"]; ok {
		if str, ok := v.(string); ok {
			if str != "linear" {
				return fmt.Errorf("svm: SVR only supports kernel=\"linear\", got %q", str)
			}
			s.Kernel = str
		}
	}
	if v, ok := params["max_iter"]; ok {
		if n, ok := v.(int); ok {
			s.MaxIter = n
		}
	}
	if v, ok := params["random_state"]; ok {
		switch n := v.(type) {
		case int64:
			s.RandomState = n
		case int:
			s.RandomState = int64(n)
		}
	}
	return nil
}

// --- JSON serialization ---

type svrState struct {
	C           float64   `json:"C"`
	Epsilon     float64   `json:"epsilon"`
	Kernel      string    `json:"kernel"`
	MaxIter     int       `json:"max_iter"`
	RandomState int64     `json:"random_state"`
	Coef        []float64 `json:"coef"`
	Intercept   float64   `json:"intercept"`
	NFeatures   int       `json:"n_features"`
	Fitted      bool      `json:"fitted"`
}

// MarshalJSON serializes the SVR.
func (s *SVR) MarshalJSON() ([]byte, error) {
	return json.Marshal(svrState{
		C:           s.C,
		Epsilon:     s.Epsilon,
		Kernel:      s.Kernel,
		MaxIter:     s.MaxIter,
		RandomState: s.RandomState,
		Coef:        s.coef,
		Intercept:   s.intercept,
		NFeatures:   s.nFeatures,
		Fitted:      s.fitted,
	})
}

// UnmarshalJSON deserializes the SVR.
func (s *SVR) UnmarshalJSON(data []byte) error {
	var st svrState
	if err := json.Unmarshal(data, &st); err != nil {
		return err
	}
	s.C = st.C
	s.Epsilon = st.Epsilon
	s.Kernel = st.Kernel
	s.MaxIter = st.MaxIter
	s.RandomState = st.RandomState
	s.coef = st.Coef
	s.intercept = st.Intercept
	s.nFeatures = st.NFeatures
	s.fitted = st.Fitted
	return nil
}

// --- Interface assertions ---

var _ base.Estimator = (*SVR)(nil)
var _ base.Predictor = (*SVR)(nil)
var _ base.Scorer = (*SVR)(nil)
