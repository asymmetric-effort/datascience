package linear

import (
	"encoding/json"
	"errors"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// makeLinearData creates y = 2*x1 + 3*x2 + 1 + noise
func makeLinearData(n int) (*numgo.NDArray, *numgo.NDArray) {
	xd := make([]float64, n*2)
	yd := make([]float64, n)
	for i := 0; i < n; i++ {
		x1 := float64(i) / float64(n)
		x2 := float64(n-i) / float64(n)
		xd[i*2] = x1
		xd[i*2+1] = x2
		yd[i] = 2*x1 + 3*x2 + 1
	}
	return numgo.NewNDArray([]int{n, 2}, xd), numgo.NewNDArray([]int{n}, yd)
}

// === Ridge ===

func TestRidgePerfectFit(t *testing.T) {
	X, y := makeLinearData(50)
	r := NewRidgeRegression().WithAlpha(0.001)
	if err := r.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	score, _ := r.Score(X, y)
	if score < 0.99 {
		t.Errorf("Ridge R²: expected ≥0.99, got %f", score)
	}
}

func TestRidgeRegularization(t *testing.T) {
	X, y := makeLinearData(50)
	rLow := NewRidgeRegression().WithAlpha(0.01)
	rHigh := NewRidgeRegression().WithAlpha(100)
	rLow.Fit(X, y)
	rHigh.Fit(X, y)

	lowNorm := vecNorm(rLow.Coefficients())
	highNorm := vecNorm(rHigh.Coefficients())
	if highNorm >= lowNorm {
		t.Errorf("higher alpha should produce smaller coefs: low=%.4f high=%.4f", lowNorm, highNorm)
	}
}

func TestRidgeCollinear(t *testing.T) {
	// x2 = 2*x1 (perfect collinearity)
	xd := make([]float64, 20)
	yd := make([]float64, 10)
	for i := 0; i < 10; i++ {
		xd[i*2] = float64(i)
		xd[i*2+1] = float64(2 * i) // collinear
		yd[i] = float64(i) * 3
	}
	X := numgo.NewNDArray([]int{10, 2}, xd)
	y := numgo.NewNDArray([]int{10}, yd)
	r := NewRidgeRegression().WithAlpha(1.0)
	if err := r.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	for _, c := range r.Coefficients() {
		if math.IsNaN(c) {
			t.Error("collinear features should not produce NaN")
		}
	}
}

func TestRidgeCoefficients(t *testing.T) {
	X, y := makeLinearData(20)
	r := NewRidgeRegression().WithAlpha(0.001)
	r.Fit(X, y)
	if len(r.Coefficients()) != 2 {
		t.Errorf("expected 2 coefs, got %d", len(r.Coefficients()))
	}
	// Intercept should be finite
	if math.IsNaN(r.Intercept()) || math.IsInf(r.Intercept(), 0) {
		t.Errorf("intercept should be finite, got %f", r.Intercept())
	}
}

func TestRidgeNotFitted(t *testing.T) {
	r := NewRidgeRegression()
	_, err := r.Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("Predict before Fit should return ErrNotFitted")
	}
}

func TestRidgeJSON(t *testing.T) {
	X, y := makeLinearData(20)
	r := NewRidgeRegression().WithAlpha(0.5)
	r.Fit(X, y)
	data, _ := json.Marshal(r)
	r2 := &RidgeRegression{}
	r2.UnmarshalJSON(data)
	pred1, _ := r.Predict(X)
	pred2, _ := r2.Predict(X)
	for i, v := range pred1.Data() {
		if math.Abs(v-pred2.Data()[i]) > 1e-10 {
			t.Fatal("JSON roundtrip produced different predictions")
		}
	}
}

func TestRidgeJSONInvalid(t *testing.T) {
	r := &RidgeRegression{}
	if err := r.UnmarshalJSON([]byte(`{bad`)); err == nil {
		t.Error("invalid JSON should error")
	}
}

func TestRidgeGetSetParams(t *testing.T) {
	r := NewRidgeRegression()
	r.SetParams(map[string]any{"alpha": 2.0, "fit_intercept": false})
	if r.Alpha != 2.0 {
		t.Error("alpha not set")
	}
	if r.FitIntercept != false {
		t.Error("fit_intercept not set")
	}
	params := r.GetParams()
	if params["alpha"] != 2.0 {
		t.Error("GetParams alpha wrong")
	}
}

func TestRidgeNilInput(t *testing.T) {
	r := NewRidgeRegression()
	err := r.Fit(nil, nil)
	if err == nil {
		t.Error("nil input should error")
	}
}

// === Lasso ===

func TestLassoPerfectFit(t *testing.T) {
	X, y := makeLinearData(50)
	l := NewLasso().WithAlpha(0.001).WithMaxIter(5000)
	if err := l.Fit(X, y); err != nil {
		t.Fatal(err)
	}
	score, _ := l.Score(X, y)
	if score < 0.95 {
		t.Errorf("Lasso R²: expected ≥0.95, got %f", score)
	}
}

func TestLassoSparsity(t *testing.T) {
	// 5 features but only 2 are relevant
	n := 50
	xd := make([]float64, n*5)
	yd := make([]float64, n)
	for i := 0; i < n; i++ {
		for j := 0; j < 5; j++ {
			xd[i*5+j] = float64(i+j) / float64(n)
		}
		yd[i] = 2*xd[i*5] + 3*xd[i*5+1] // only features 0 and 1
	}
	X := numgo.NewNDArray([]int{n, 5}, xd)
	y := numgo.NewNDArray([]int{n}, yd)
	l := NewLasso().WithAlpha(0.5).WithMaxIter(5000)
	l.Fit(X, y)

	zeros := 0
	for _, c := range l.Coefficients() {
		if math.Abs(c) < 0.01 {
			zeros++
		}
	}
	if zeros == 0 {
		t.Error("Lasso with high alpha should produce some zero coefficients")
	}
}

func TestLassoVsRidge(t *testing.T) {
	n := 50
	xd := make([]float64, n*5)
	yd := make([]float64, n)
	for i := 0; i < n; i++ {
		for j := 0; j < 5; j++ {
			xd[i*5+j] = float64(i+j) / float64(n)
		}
		yd[i] = 2*xd[i*5] + 3*xd[i*5+1]
	}
	X := numgo.NewNDArray([]int{n, 5}, xd)
	y := numgo.NewNDArray([]int{n}, yd)

	lasso := NewLasso().WithAlpha(0.5).WithMaxIter(5000)
	lasso.Fit(X, y)
	ridge := NewRidgeRegression().WithAlpha(0.5)
	ridge.Fit(X, y)

	lassoZeros := 0
	ridgeZeros := 0
	for _, c := range lasso.Coefficients() {
		if math.Abs(c) < 0.01 {
			lassoZeros++
		}
	}
	for _, c := range ridge.Coefficients() {
		if math.Abs(c) < 0.01 {
			ridgeZeros++
		}
	}
	if lassoZeros < ridgeZeros {
		t.Error("Lasso should be more sparse than Ridge")
	}
}

func TestLassoNotFitted(t *testing.T) {
	l := NewLasso()
	_, err := l.Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted")
	}
}

func TestLassoJSON(t *testing.T) {
	X, y := makeLinearData(20)
	l := NewLasso().WithAlpha(0.01).WithMaxIter(2000)
	l.Fit(X, y)
	data, _ := json.Marshal(l)
	l2 := &Lasso{}
	l2.UnmarshalJSON(data)
	pred1, _ := l.Predict(X)
	pred2, _ := l2.Predict(X)
	for i, v := range pred1.Data() {
		if math.Abs(v-pred2.Data()[i]) > 1e-10 {
			t.Fatal("JSON roundtrip different")
		}
	}
}

func TestLassoJSONInvalid(t *testing.T) {
	l := &Lasso{}
	if err := l.UnmarshalJSON([]byte(`{bad`)); err == nil {
		t.Error("invalid JSON should error")
	}
}

func TestLassoGetSetParams(t *testing.T) {
	l := NewLasso()
	l.SetParams(map[string]any{"alpha": 2.0, "max_iter": 500})
	if l.Alpha != 2.0 {
		t.Error("alpha not set")
	}
	if l.MaxIter != 500 {
		t.Error("max_iter not set")
	}
	params := l.GetParams()
	if params["alpha"] != 2.0 {
		t.Error("GetParams alpha wrong")
	}
}

func TestLassoNilInput(t *testing.T) {
	if err := NewLasso().Fit(nil, nil); err == nil {
		t.Error("nil input should error")
	}
}

// === ElasticNet ===

func TestElasticNetL1Ratio0(t *testing.T) {
	// l1_ratio=0 → pure Ridge behavior
	X, y := makeLinearData(50)
	en := NewElasticNet().WithAlpha(0.5).WithL1Ratio(0).WithMaxIter(5000)
	en.Fit(X, y)
	ridge := NewRidgeRegression().WithAlpha(0.5)
	ridge.Fit(X, y)
	// Coefficients should be similar (not exact due to different solvers)
	for j := range en.Coefficients() {
		if math.Abs(en.Coefficients()[j]-ridge.Coefficients()[j]) > 1.0 {
			t.Errorf("L1Ratio=0 should approximate Ridge: EN=%v Ridge=%v", en.Coefficients(), ridge.Coefficients())
			break
		}
	}
}

func TestElasticNetL1Ratio1(t *testing.T) {
	// l1_ratio=1 → pure Lasso behavior
	X, y := makeLinearData(50)
	en := NewElasticNet().WithAlpha(0.5).WithL1Ratio(1).WithMaxIter(5000)
	en.Fit(X, y)
	lasso := NewLasso().WithAlpha(0.5).WithMaxIter(5000)
	lasso.Fit(X, y)
	for j := range en.Coefficients() {
		if math.Abs(en.Coefficients()[j]-lasso.Coefficients()[j]) > 0.5 {
			t.Errorf("L1Ratio=1 should approximate Lasso: EN=%v Lasso=%v", en.Coefficients(), lasso.Coefficients())
			break
		}
	}
}

func TestElasticNetNotFitted(t *testing.T) {
	_, err := NewElasticNet().Predict(numgo.NewNDArray([]int{1, 2}, []float64{1, 2}))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Error("not fitted")
	}
}

func TestElasticNetJSON(t *testing.T) {
	X, y := makeLinearData(20)
	en := NewElasticNet().WithAlpha(0.1).WithL1Ratio(0.5).WithMaxIter(2000)
	en.Fit(X, y)
	data, _ := json.Marshal(en)
	en2 := &ElasticNet{}
	en2.UnmarshalJSON(data)
	pred1, _ := en.Predict(X)
	pred2, _ := en2.Predict(X)
	for i, v := range pred1.Data() {
		if math.Abs(v-pred2.Data()[i]) > 1e-10 {
			t.Fatal("JSON roundtrip different")
		}
	}
}

func TestElasticNetJSONInvalid(t *testing.T) {
	en := &ElasticNet{}
	if err := en.UnmarshalJSON([]byte(`{bad`)); err == nil {
		t.Error("invalid JSON should error")
	}
}

func TestElasticNetGetSetParams(t *testing.T) {
	en := NewElasticNet()
	en.SetParams(map[string]any{"alpha": 2.0, "l1_ratio": 0.3, "max_iter": 500})
	if en.Alpha != 2.0 || en.L1Ratio != 0.3 || en.MaxIter != 500 {
		t.Error("params not set correctly")
	}
	params := en.GetParams()
	if params["alpha"] != 2.0 {
		t.Error("GetParams alpha wrong")
	}
}

func TestElasticNetNilInput(t *testing.T) {
	if err := NewElasticNet().Fit(nil, nil); err == nil {
		t.Error("nil input should error")
	}
}

func TestElasticNetScore(t *testing.T) {
	X, y := makeLinearData(50)
	en := NewElasticNet().WithAlpha(0.001).WithMaxIter(5000)
	en.Fit(X, y)
	score, _ := en.Score(X, y)
	if score < 0.9 {
		t.Errorf("ElasticNet R²: expected ≥0.9, got %f", score)
	}
}

func TestLassoCoefficientsAndIntercept(t *testing.T) {
	X, y := makeLinearData(20)
	l := NewLasso().WithAlpha(0.01).WithMaxIter(2000)
	l.Fit(X, y)
	if len(l.Coefficients()) != 2 {
		t.Error("expected 2 coefficients")
	}
	if math.IsNaN(l.Intercept()) {
		t.Error("intercept should not be NaN")
	}
}

func TestElasticNetCoefficientsAndIntercept(t *testing.T) {
	X, y := makeLinearData(20)
	en := NewElasticNet().WithAlpha(0.01).WithMaxIter(2000)
	en.Fit(X, y)
	if len(en.Coefficients()) != 2 {
		t.Error("expected 2 coefficients")
	}
	if math.IsNaN(en.Intercept()) {
		t.Error("intercept should not be NaN")
	}
}

func TestLassoZeroVarianceFeature(t *testing.T) {
	// Feature with constant value → xjNorm = 0
	xd := make([]float64, 30)
	yd := make([]float64, 10)
	for i := 0; i < 10; i++ {
		xd[i*3] = float64(i)
		xd[i*3+1] = 5.0 // constant
		xd[i*3+2] = float64(i * 2)
		yd[i] = float64(i) * 2
	}
	X := numgo.NewNDArray([]int{10, 3}, xd)
	y := numgo.NewNDArray([]int{10}, yd)
	l := NewLasso().WithAlpha(0.1).WithMaxIter(1000)
	l.Fit(X, y)
	// Constant feature should have zero coefficient
	if math.Abs(l.Coefficients()[1]) > 0.01 {
		t.Errorf("constant feature coef should be ~0, got %f", l.Coefficients()[1])
	}
}

func TestElasticNetZeroVarianceFeature(t *testing.T) {
	xd := make([]float64, 30)
	yd := make([]float64, 10)
	for i := 0; i < 10; i++ {
		xd[i*3] = float64(i)
		xd[i*3+1] = 5.0
		xd[i*3+2] = float64(i * 2)
		yd[i] = float64(i) * 2
	}
	X := numgo.NewNDArray([]int{10, 3}, xd)
	y := numgo.NewNDArray([]int{10}, yd)
	en := NewElasticNet().WithAlpha(0.1).WithL1Ratio(0.5).WithMaxIter(1000)
	en.Fit(X, y)
	if math.Abs(en.Coefficients()[1]) > 0.01 {
		t.Errorf("constant feature coef should be ~0, got %f", en.Coefficients()[1])
	}
}

func TestElasticNetZeroVarianceL1Only(t *testing.T) {
	// l1_ratio=1 → l2Penalty=0, constant feature → denom=xjNorm+0=0
	xd := make([]float64, 30)
	yd := make([]float64, 10)
	for i := 0; i < 10; i++ {
		xd[i*3] = float64(i)
		xd[i*3+1] = 5.0 // constant → xjNorm=0 after centering
		xd[i*3+2] = float64(i * 2)
		yd[i] = float64(i) * 2
	}
	X := numgo.NewNDArray([]int{10, 3}, xd)
	y := numgo.NewNDArray([]int{10}, yd)
	en := NewElasticNet().WithAlpha(0.1).WithL1Ratio(1.0).WithMaxIter(1000)
	en.Fit(X, y)
	if math.Abs(en.Coefficients()[1]) > 0.01 {
		t.Errorf("constant feature coef should be 0, got %f", en.Coefficients()[1])
	}
}

func TestRidgeSingularMatrix(t *testing.T) {
	// All features identical → singular X'X (but alpha regularization saves it)
	xd := make([]float64, 20)
	yd := make([]float64, 10)
	for i := 0; i < 10; i++ {
		xd[i*2] = 1.0
		xd[i*2+1] = 1.0 // identical to feature 0
		yd[i] = float64(i)
	}
	X := numgo.NewNDArray([]int{10, 2}, xd)
	y := numgo.NewNDArray([]int{10}, yd)
	r := NewRidgeRegression().WithAlpha(1.0)
	r.Fit(X, y)
	for _, c := range r.Coefficients() {
		if math.IsNaN(c) || math.IsInf(c, 0) {
			t.Error("singular matrix should still produce finite coefficients with regularization")
		}
	}
}

// helper
func vecNorm(v []float64) float64 {
	sum := 0.0
	for _, x := range v {
		sum += x * x
	}
	return math.Sqrt(sum)
}
