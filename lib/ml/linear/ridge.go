package linear

import (
	"encoding/json"
	"fmt"
	"math"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// RidgeRegression implements L2-regularized linear regression.
// Solves via augmented normal equations: (X'X + αI)w = X'y.
type RidgeRegression struct {
	Alpha        float64
	FitIntercept bool
	coef         []float64
	intercept    float64
	fitted       bool
}

func NewRidgeRegression() *RidgeRegression {
	return &RidgeRegression{Alpha: 1.0, FitIntercept: true}
}

func (r *RidgeRegression) WithAlpha(a float64) *RidgeRegression { r.Alpha = a; return r }

func (r *RidgeRegression) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, y); err != nil {
		return err
	}
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	xd, yd := X.Data(), y.Data()

	// Center data if fitting intercept
	xMean := make([]float64, p)
	yMean := 0.0
	if r.FitIntercept {
		for i := 0; i < n; i++ {
			for j := 0; j < p; j++ {
				xMean[j] += xd[i*p+j]
			}
			yMean += yd[i]
		}
		for j := range xMean {
			xMean[j] /= float64(n)
		}
		yMean /= float64(n)
	}

	// Build X'X + αI and X'y (using centered data)
	xtx := make([]float64, p*p)
	xty := make([]float64, p)
	for i := 0; i < n; i++ {
		for j := 0; j < p; j++ {
			xij := xd[i*p+j] - xMean[j]
			xty[j] += xij * (yd[i] - yMean)
			for k := 0; k < p; k++ {
				xtx[j*p+k] += xij * (xd[i*p+k] - xMean[k])
			}
		}
	}
	// Add regularization
	for j := 0; j < p; j++ {
		xtx[j*p+j] += r.Alpha
	}

	// Solve via Gaussian elimination
	r.coef = solveLinearSystem(xtx, xty, p)
	if r.FitIntercept {
		r.intercept = yMean
		for j := 0; j < p; j++ {
			r.intercept -= r.coef[j] * xMean[j]
		}
	}
	r.fitted = true
	return nil
}

func (r *RidgeRegression) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !r.fitted {
		return nil, &base.NotFittedError{Name: "RidgeRegression"}
	}
	return predictLinear(X, r.coef, r.intercept), nil
}

func (r *RidgeRegression) Score(X, y *numgo.NDArray) (float64, error) {
	mixin := base.RegressorMixin{}
	return mixin.Score(r, X, y)
}

func (r *RidgeRegression) Coefficients() []float64 { return r.coef }
func (r *RidgeRegression) Intercept() float64      { return r.intercept }

func (r *RidgeRegression) GetParams() map[string]any {
	return map[string]any{"alpha": r.Alpha, "fit_intercept": r.FitIntercept}
}

func (r *RidgeRegression) SetParams(params map[string]any) error {
	if v, ok := params["alpha"]; ok {
		if f, ok := v.(float64); ok {
			r.Alpha = f
		}
	}
	if v, ok := params["fit_intercept"]; ok {
		if b, ok := v.(bool); ok {
			r.FitIntercept = b
		}
	}
	return nil
}

func (r *RidgeRegression) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Alpha     float64   `json:"alpha"`
		Coef      []float64 `json:"coef"`
		Intercept float64   `json:"intercept"`
		Fitted    bool      `json:"fitted"`
	}{r.Alpha, r.coef, r.intercept, r.fitted})
}

func (r *RidgeRegression) UnmarshalJSON(data []byte) error {
	var aux struct {
		Alpha     float64   `json:"alpha"`
		Coef      []float64 `json:"coef"`
		Intercept float64   `json:"intercept"`
		Fitted    bool      `json:"fitted"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	r.Alpha = aux.Alpha
	r.coef = aux.Coef
	r.intercept = aux.Intercept
	r.fitted = aux.Fitted
	return nil
}

// --- Lasso ---

// Lasso implements L1-regularized linear regression via coordinate descent.
type Lasso struct {
	Alpha        float64
	MaxIter      int
	Tol          float64
	FitIntercept bool
	coef         []float64
	intercept    float64
	fitted       bool
}

func NewLasso() *Lasso {
	return &Lasso{Alpha: 1.0, MaxIter: 1000, Tol: 1e-4, FitIntercept: true}
}

func (l *Lasso) WithAlpha(a float64) *Lasso { l.Alpha = a; return l }
func (l *Lasso) WithMaxIter(n int) *Lasso   { l.MaxIter = n; return l }

func (l *Lasso) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, y); err != nil {
		return err
	}
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	xd, yd := X.Data(), y.Data()

	// Center
	xMean := make([]float64, p)
	yMean := 0.0
	if l.FitIntercept {
		for i := 0; i < n; i++ {
			for j := 0; j < p; j++ {
				xMean[j] += xd[i*p+j]
			}
			yMean += yd[i]
		}
		for j := range xMean {
			xMean[j] /= float64(n)
		}
		yMean /= float64(n)
	}

	l.coef = make([]float64, p)
	nf := float64(n)

	for iter := 0; iter < l.MaxIter; iter++ {
		maxChange := 0.0
		for j := 0; j < p; j++ {
			// Compute partial residual
			rho := 0.0
			xjNorm := 0.0
			for i := 0; i < n; i++ {
				xij := xd[i*p+j] - xMean[j]
				residual := (yd[i] - yMean)
				for k := 0; k < p; k++ {
					if k != j {
						residual -= l.coef[k] * (xd[i*p+k] - xMean[k])
					}
				}
				rho += xij * residual
				xjNorm += xij * xij
			}
			rho /= nf
			xjNorm /= nf

			// Soft thresholding
			old := l.coef[j]
			if xjNorm == 0 {
				l.coef[j] = 0
			} else {
				l.coef[j] = softThreshold(rho, l.Alpha) / xjNorm
			}
			change := math.Abs(l.coef[j] - old)
			if change > maxChange {
				maxChange = change
			}
		}
		if maxChange < l.Tol {
			break
		}
	}

	if l.FitIntercept {
		l.intercept = yMean
		for j := 0; j < p; j++ {
			l.intercept -= l.coef[j] * xMean[j]
		}
	}
	l.fitted = true
	return nil
}

func softThreshold(x, lambda float64) float64 {
	if x > lambda {
		return x - lambda
	}
	if x < -lambda {
		return x + lambda
	}
	return 0
}

func (l *Lasso) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !l.fitted {
		return nil, &base.NotFittedError{Name: "Lasso"}
	}
	return predictLinear(X, l.coef, l.intercept), nil
}

func (l *Lasso) Score(X, y *numgo.NDArray) (float64, error) {
	return (base.RegressorMixin{}).Score(l, X, y)
}

func (l *Lasso) Coefficients() []float64 { return l.coef }
func (l *Lasso) Intercept() float64      { return l.intercept }

func (l *Lasso) GetParams() map[string]any {
	return map[string]any{"alpha": l.Alpha, "max_iter": l.MaxIter}
}

func (l *Lasso) SetParams(params map[string]any) error {
	if v, ok := params["alpha"]; ok {
		if f, ok := v.(float64); ok {
			l.Alpha = f
		}
	}
	if v, ok := params["max_iter"]; ok {
		if n, ok := v.(int); ok {
			l.MaxIter = n
		}
	}
	return nil
}

func (l *Lasso) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Alpha     float64   `json:"alpha"`
		Coef      []float64 `json:"coef"`
		Intercept float64   `json:"intercept"`
		Fitted    bool      `json:"fitted"`
	}{l.Alpha, l.coef, l.intercept, l.fitted})
}

func (l *Lasso) UnmarshalJSON(data []byte) error {
	var aux struct {
		Alpha     float64   `json:"alpha"`
		Coef      []float64 `json:"coef"`
		Intercept float64   `json:"intercept"`
		Fitted    bool      `json:"fitted"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	l.Alpha = aux.Alpha
	l.coef = aux.Coef
	l.intercept = aux.Intercept
	l.fitted = aux.Fitted
	return nil
}

// --- ElasticNet ---

// ElasticNet combines L1 and L2 regularization via coordinate descent.
type ElasticNet struct {
	Alpha        float64
	L1Ratio      float64 // 0=Ridge, 1=Lasso
	MaxIter      int
	Tol          float64
	FitIntercept bool
	coef         []float64
	intercept    float64
	fitted       bool
}

func NewElasticNet() *ElasticNet {
	return &ElasticNet{Alpha: 1.0, L1Ratio: 0.5, MaxIter: 1000, Tol: 1e-4, FitIntercept: true}
}

func (e *ElasticNet) WithAlpha(a float64) *ElasticNet   { e.Alpha = a; return e }
func (e *ElasticNet) WithL1Ratio(r float64) *ElasticNet { e.L1Ratio = r; return e }
func (e *ElasticNet) WithMaxIter(n int) *ElasticNet     { e.MaxIter = n; return e }

func (e *ElasticNet) Fit(X, y *numgo.NDArray) error {
	if err := base.ValidateInput(X, y); err != nil {
		return err
	}
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	xd, yd := X.Data(), y.Data()

	xMean := make([]float64, p)
	yMean := 0.0
	if e.FitIntercept {
		for i := 0; i < n; i++ {
			for j := 0; j < p; j++ {
				xMean[j] += xd[i*p+j]
			}
			yMean += yd[i]
		}
		for j := range xMean {
			xMean[j] /= float64(n)
		}
		yMean /= float64(n)
	}

	l1Penalty := e.Alpha * e.L1Ratio
	l2Penalty := e.Alpha * (1 - e.L1Ratio)
	e.coef = make([]float64, p)
	nf := float64(n)

	for iter := 0; iter < e.MaxIter; iter++ {
		maxChange := 0.0
		for j := 0; j < p; j++ {
			rho := 0.0
			xjNorm := 0.0
			for i := 0; i < n; i++ {
				xij := xd[i*p+j] - xMean[j]
				residual := (yd[i] - yMean)
				for k := 0; k < p; k++ {
					if k != j {
						residual -= e.coef[k] * (xd[i*p+k] - xMean[k])
					}
				}
				rho += xij * residual
				xjNorm += xij * xij
			}
			rho /= nf
			xjNorm /= nf

			old := e.coef[j]
			denom := xjNorm + l2Penalty
			if denom == 0 {
				e.coef[j] = 0
			} else {
				e.coef[j] = softThreshold(rho, l1Penalty) / denom
			}
			change := math.Abs(e.coef[j] - old)
			if change > maxChange {
				maxChange = change
			}
		}
		if maxChange < e.Tol {
			break
		}
	}

	if e.FitIntercept {
		e.intercept = yMean
		for j := 0; j < p; j++ {
			e.intercept -= e.coef[j] * xMean[j]
		}
	}
	e.fitted = true
	return nil
}

func (e *ElasticNet) Predict(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !e.fitted {
		return nil, &base.NotFittedError{Name: "ElasticNet"}
	}
	return predictLinear(X, e.coef, e.intercept), nil
}

func (e *ElasticNet) Score(X, y *numgo.NDArray) (float64, error) {
	return (base.RegressorMixin{}).Score(e, X, y)
}

func (e *ElasticNet) Coefficients() []float64 { return e.coef }
func (e *ElasticNet) Intercept() float64      { return e.intercept }

func (e *ElasticNet) GetParams() map[string]any {
	return map[string]any{"alpha": e.Alpha, "l1_ratio": e.L1Ratio, "max_iter": e.MaxIter}
}

func (e *ElasticNet) SetParams(params map[string]any) error {
	if v, ok := params["alpha"]; ok {
		if f, ok := v.(float64); ok {
			e.Alpha = f
		}
	}
	if v, ok := params["l1_ratio"]; ok {
		if f, ok := v.(float64); ok {
			e.L1Ratio = f
		}
	}
	if v, ok := params["max_iter"]; ok {
		if n, ok := v.(int); ok {
			e.MaxIter = n
		}
	}
	return nil
}

func (e *ElasticNet) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Alpha     float64   `json:"alpha"`
		L1Ratio   float64   `json:"l1_ratio"`
		Coef      []float64 `json:"coef"`
		Intercept float64   `json:"intercept"`
		Fitted    bool      `json:"fitted"`
	}{e.Alpha, e.L1Ratio, e.coef, e.intercept, e.fitted})
}

func (e *ElasticNet) UnmarshalJSON(data []byte) error {
	var aux struct {
		Alpha     float64   `json:"alpha"`
		L1Ratio   float64   `json:"l1_ratio"`
		Coef      []float64 `json:"coef"`
		Intercept float64   `json:"intercept"`
		Fitted    bool      `json:"fitted"`
	}
	if err := json.Unmarshal(data, &aux); err != nil {
		return err
	}
	e.Alpha = aux.Alpha
	e.L1Ratio = aux.L1Ratio
	e.coef = aux.Coef
	e.intercept = aux.Intercept
	e.fitted = aux.Fitted
	return nil
}

// --- Shared helpers ---

// solveLinearSystem solves Ax=b via Gaussian elimination with partial pivoting.
func solveLinearSystem(A, b []float64, n int) []float64 {
	// Augmented matrix
	aug := make([]float64, n*(n+1))
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			aug[i*(n+1)+j] = A[i*n+j]
		}
		aug[i*(n+1)+n] = b[i]
	}

	for col := 0; col < n; col++ {
		// Partial pivoting
		maxRow := col
		maxVal := math.Abs(aug[col*(n+1)+col])
		for row := col + 1; row < n; row++ {
			if v := math.Abs(aug[row*(n+1)+col]); v > maxVal {
				maxVal = v
				maxRow = row
			}
		}
		if maxRow != col {
			for j := 0; j <= n; j++ {
				aug[col*(n+1)+j], aug[maxRow*(n+1)+j] = aug[maxRow*(n+1)+j], aug[col*(n+1)+j]
			}
		}

		pivot := aug[col*(n+1)+col]
		if math.Abs(pivot) < 1e-15 {
			continue // singular
		}

		for row := col + 1; row < n; row++ {
			factor := aug[row*(n+1)+col] / pivot
			for j := col; j <= n; j++ {
				aug[row*(n+1)+j] -= factor * aug[col*(n+1)+j]
			}
		}
	}

	// Back substitution
	x := make([]float64, n)
	for i := n - 1; i >= 0; i-- {
		x[i] = aug[i*(n+1)+n]
		for j := i + 1; j < n; j++ {
			x[i] -= aug[i*(n+1)+j] * x[j]
		}
		if math.Abs(aug[i*(n+1)+i]) > 1e-15 {
			x[i] /= aug[i*(n+1)+i]
		}
	}
	return x
}

// predictLinear computes X @ coef + intercept.
func predictLinear(X *numgo.NDArray, coef []float64, intercept float64) *numgo.NDArray {
	xShape := X.Shape()
	n, p := xShape[0], xShape[1]
	xd := X.Data()
	out := make([]float64, n)
	for i := 0; i < n; i++ {
		out[i] = intercept
		for j := 0; j < p; j++ {
			out[i] += coef[j] * xd[i*p+j]
		}
	}
	return numgo.NewNDArray([]int{n}, out)
}

// Interface assertions
var _ base.Estimator = (*RidgeRegression)(nil)
var _ base.Predictor = (*RidgeRegression)(nil)
var _ base.Scorer = (*RidgeRegression)(nil)
var _ base.Estimator = (*Lasso)(nil)
var _ base.Predictor = (*Lasso)(nil)
var _ base.Scorer = (*Lasso)(nil)
var _ base.Estimator = (*ElasticNet)(nil)
var _ base.Predictor = (*ElasticNet)(nil)
var _ base.Scorer = (*ElasticNet)(nil)

// suppress unused import
var _ = fmt.Sprintf
