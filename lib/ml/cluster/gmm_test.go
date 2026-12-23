package cluster

import (
	"encoding/json"
	"errors"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// makeBlobs generates n samples from k well-separated 2-D Gaussian blobs.
// Each blob has 20 points centered at (c*10, 0).
func makeBlobs(n, k int) *numgo.NDArray {
	d := 2
	data := make([]float64, n*d)
	perCluster := n / k
	// LCG for deterministic noise
	state := uint64(42)
	lcg := func() float64 {
		state = state*6364136223846793005 + 1442695040888963407
		return float64(state>>11)/float64(1<<53)*2 - 1 // [-1,1)
	}
	for c := 0; c < k; c++ {
		start := c * perCluster
		end := start + perCluster
		if c == k-1 {
			end = n
		}
		cx := float64(c) * 10.0
		for i := start; i < end; i++ {
			data[i*d] = cx + lcg()*0.5
			data[i*d+1] = lcg() * 0.5
		}
	}
	return numgo.NewNDArray([]int{n, d}, data)
}

// TestFitPredictThreeBlobs checks that GMM correctly clusters 3 well-separated blobs.
func TestFitPredictThreeBlobs(t *testing.T) {
	X := makeBlobs(60, 3)
	gmm := NewGaussianMixture(3).WithRandomState(7).WithMaxIter(300)
	if err := gmm.Fit(X, nil); err != nil {
		t.Fatalf("Fit error: %v", err)
	}
	labels, err := gmm.Predict(X)
	if err != nil {
		t.Fatalf("Predict error: %v", err)
	}
	// Count per-cluster label consistency for each blob segment
	lData := labels.Data()
	// Each third of data should have the same label
	for seg := 0; seg < 3; seg++ {
		firstLabel := lData[seg*20]
		for i := seg*20 + 1; i < seg*20+20; i++ {
			if lData[i] != firstLabel {
				t.Errorf("blob %d: inconsistent labels (got %v at idx %d, want %v)", seg, lData[i], i, firstLabel)
				break
			}
		}
	}
}

// TestPredictProbabilitySumToOne checks that per-sample probabilities sum to 1.
func TestPredictProbabilitySumToOne(t *testing.T) {
	X := makeBlobs(30, 3)
	gmm := NewGaussianMixture(3).WithRandomState(1)
	gmm.Fit(X, nil)
	probs, err := gmm.PredictProbability(X)
	if err != nil {
		t.Fatalf("PredictProbability error: %v", err)
	}
	shape := probs.Shape()
	if shape[0] != 30 || shape[1] != 3 {
		t.Errorf("unexpected shape %v", shape)
	}
	data := probs.Data()
	for i := 0; i < 30; i++ {
		s := data[i*3] + data[i*3+1] + data[i*3+2]
		if math.Abs(s-1.0) > 1e-9 {
			t.Errorf("row %d: probs sum to %v, want 1.0", i, s)
		}
	}
}

// TestScoreSamplesReturnsLogLikelihoods checks ScoreSamples returns a sensible slice.
func TestScoreSamplesReturnsLogLikelihoods(t *testing.T) {
	X := makeBlobs(30, 3)
	gmm := NewGaussianMixture(3).WithRandomState(2)
	gmm.Fit(X, nil)
	ll, err := gmm.ScoreSamples(X)
	if err != nil {
		t.Fatalf("ScoreSamples error: %v", err)
	}
	if len(ll) != 30 {
		t.Fatalf("expected 30 log-likelihoods, got %d", len(ll))
	}
	for i, v := range ll {
		if math.IsNaN(v) || math.IsInf(v, 1) {
			t.Errorf("log-likelihood[%d] = %v is invalid", i, v)
		}
	}
}

// TestScoreMeanLogLikelihood checks that Score returns mean of ScoreSamples.
func TestScoreMeanLogLikelihood(t *testing.T) {
	X := makeBlobs(30, 3)
	gmm := NewGaussianMixture(3).WithRandomState(3)
	gmm.Fit(X, nil)
	ll, _ := gmm.ScoreSamples(X)
	sum := 0.0
	for _, v := range ll {
		sum += v
	}
	want := sum / float64(len(ll))
	got, err := gmm.Score(X, nil)
	if err != nil {
		t.Fatalf("Score error: %v", err)
	}
	if math.Abs(got-want) > 1e-12 {
		t.Errorf("Score = %v, want %v", got, want)
	}
}

// TestConverged checks that the converged flag is set after fitting separable data.
func TestConverged(t *testing.T) {
	X := makeBlobs(90, 3)
	gmm := NewGaussianMixture(3).WithRandomState(5).WithTol(1e-3)
	gmm.Fit(X, nil)
	if !gmm.Converged() {
		t.Error("expected GMM to converge on well-separated blobs")
	}
}

// TestNIter checks that NIter is populated after fitting.
func TestNIter(t *testing.T) {
	X := makeBlobs(30, 3)
	gmm := NewGaussianMixture(3).WithRandomState(6)
	gmm.Fit(X, nil)
	if gmm.NIter() < 1 {
		t.Error("expected NIter >= 1")
	}
}

// TestDeterminism checks that two runs with the same RandomState give the same result.
func TestDeterminism(t *testing.T) {
	X := makeBlobs(30, 3)
	g1 := NewGaussianMixture(3).WithRandomState(99)
	g1.Fit(X, nil)
	g2 := NewGaussianMixture(3).WithRandomState(99)
	g2.Fit(X, nil)
	w1, w2 := g1.Weights(), g2.Weights()
	for i := range w1 {
		if math.Abs(w1[i]-w2[i]) > 1e-12 {
			t.Errorf("weight[%d]: %v != %v", i, w1[i], w2[i])
		}
	}
}

// TestJSONRoundtrip checks that MarshalJSON/UnmarshalJSON preserves state.
func TestJSONRoundtrip(t *testing.T) {
	X := makeBlobs(30, 3)
	original := NewGaussianMixture(3).WithRandomState(10)
	original.Fit(X, nil)

	b, err := json.Marshal(original)
	if err != nil {
		t.Fatalf("MarshalJSON error: %v", err)
	}
	restored := &GaussianMixture{}
	if err := json.Unmarshal(b, restored); err != nil {
		t.Fatalf("UnmarshalJSON error: %v", err)
	}

	// Weights should match
	for i, w := range original.Weights() {
		if math.Abs(w-restored.Weights()[i]) > 1e-12 {
			t.Errorf("weight[%d]: %v != %v after roundtrip", i, w, restored.Weights()[i])
		}
	}

	// Predict should work after restore
	_, err = restored.Predict(X)
	if err != nil {
		t.Errorf("Predict after JSON restore: %v", err)
	}
}

// TestNotFittedPredict checks that Predict before Fit returns ErrNotFitted.
func TestNotFittedPredict(t *testing.T) {
	X := makeBlobs(10, 2)
	gmm := NewGaussianMixture(2)
	_, err := gmm.Predict(X)
	if !errors.Is(err, base.ErrNotFitted) {
		t.Errorf("expected ErrNotFitted, got %v", err)
	}
}

// TestNotFittedPredictProbability checks that PredictProbability before Fit returns ErrNotFitted.
func TestNotFittedPredictProbability(t *testing.T) {
	X := makeBlobs(10, 2)
	gmm := NewGaussianMixture(2)
	_, err := gmm.PredictProbability(X)
	if !errors.Is(err, base.ErrNotFitted) {
		t.Errorf("expected ErrNotFitted, got %v", err)
	}
}

// TestNotFittedScore checks that Score before Fit returns ErrNotFitted.
func TestNotFittedScore(t *testing.T) {
	X := makeBlobs(10, 2)
	gmm := NewGaussianMixture(2)
	_, err := gmm.Score(X, nil)
	if !errors.Is(err, base.ErrNotFitted) {
		t.Errorf("expected ErrNotFitted, got %v", err)
	}
}

// TestNotFittedScoreSamples checks that ScoreSamples before Fit returns ErrNotFitted.
func TestNotFittedScoreSamples(t *testing.T) {
	X := makeBlobs(10, 2)
	gmm := NewGaussianMixture(2)
	_, err := gmm.ScoreSamples(X)
	if !errors.Is(err, base.ErrNotFitted) {
		t.Errorf("expected ErrNotFitted, got %v", err)
	}
}

// TestNilInputFit checks that Fit with nil X returns an error.
func TestNilInputFit(t *testing.T) {
	gmm := NewGaussianMixture(2)
	err := gmm.Fit(nil, nil)
	if err == nil {
		t.Error("expected error for nil X")
	}
}

// TestNilInputPredict checks that Predict with nil X returns an error.
func TestNilInputPredict(t *testing.T) {
	X := makeBlobs(10, 2)
	gmm := NewGaussianMixture(2)
	gmm.Fit(X, nil)
	_, err := gmm.Predict(nil)
	if err == nil {
		t.Error("expected error for nil X in Predict")
	}
}

// TestNilInputPredictProbability checks PredictProbability with nil X.
func TestNilInputPredictProbability(t *testing.T) {
	X := makeBlobs(10, 2)
	gmm := NewGaussianMixture(2)
	gmm.Fit(X, nil)
	_, err := gmm.PredictProbability(nil)
	if err == nil {
		t.Error("expected error for nil X in PredictProbability")
	}
}

// TestNilInputScore checks Score with nil X.
func TestNilInputScore(t *testing.T) {
	X := makeBlobs(10, 2)
	gmm := NewGaussianMixture(2)
	gmm.Fit(X, nil)
	_, err := gmm.Score(nil, nil)
	if err == nil {
		t.Error("expected error for nil X in Score")
	}
}

// TestNilInputScoreSamples checks ScoreSamples with nil X.
func TestNilInputScoreSamples(t *testing.T) {
	X := makeBlobs(10, 2)
	gmm := NewGaussianMixture(2)
	gmm.Fit(X, nil)
	_, err := gmm.ScoreSamples(nil)
	if err == nil {
		t.Error("expected error for nil X in ScoreSamples")
	}
}

// TestGetParams checks that GetParams returns expected keys.
func TestGetParams(t *testing.T) {
	gmm := NewGaussianMixture(4).WithMaxIter(100).WithTol(1e-3).WithNInit(2).
		WithRandomState(42).WithCovarianceType("full")
	p := gmm.GetParams()
	if p["n_components"].(int) != 4 {
		t.Errorf("n_components: got %v", p["n_components"])
	}
	if p["max_iter"].(int) != 100 {
		t.Errorf("max_iter: got %v", p["max_iter"])
	}
	if p["tol"].(float64) != 1e-3 {
		t.Errorf("tol: got %v", p["tol"])
	}
	if p["n_init"].(int) != 2 {
		t.Errorf("n_init: got %v", p["n_init"])
	}
	if p["random_state"].(int) != 42 {
		t.Errorf("random_state: got %v", p["random_state"])
	}
	if p["covariance_type"].(string) != "full" {
		t.Errorf("covariance_type: got %v", p["covariance_type"])
	}
}

// TestSetParams checks that SetParams correctly updates hyperparameters.
func TestSetParams(t *testing.T) {
	gmm := NewGaussianMixture(2)
	err := gmm.SetParams(map[string]any{
		"n_components":    3,
		"max_iter":        50,
		"tol":             1e-5,
		"n_init":          3,
		"random_state":    77,
		"covariance_type": "diag",
	})
	if err != nil {
		t.Fatalf("SetParams error: %v", err)
	}
	if gmm.NComponents != 3 {
		t.Errorf("NComponents: want 3, got %d", gmm.NComponents)
	}
	if gmm.MaxIter != 50 {
		t.Errorf("MaxIter: want 50, got %d", gmm.MaxIter)
	}
	if gmm.Tol != 1e-5 {
		t.Errorf("Tol: want 1e-5, got %v", gmm.Tol)
	}
	if gmm.NInit != 3 {
		t.Errorf("NInit: want 3, got %d", gmm.NInit)
	}
	if gmm.RandomState != 77 {
		t.Errorf("RandomState: want 77, got %d", gmm.RandomState)
	}
	if gmm.CovarianceType != "diag" {
		t.Errorf("CovarianceType: want diag, got %v", gmm.CovarianceType)
	}
}

// TestSetParamsFloat64 covers the float64 branch of SetParams (from JSON unmarshalling).
func TestSetParamsFloat64(t *testing.T) {
	gmm := NewGaussianMixture(2)
	err := gmm.SetParams(map[string]any{
		"n_components": float64(5),
		"max_iter":     float64(200),
		"n_init":       float64(4),
		"random_state": float64(11),
	})
	if err != nil {
		t.Fatalf("SetParams error: %v", err)
	}
	if gmm.NComponents != 5 {
		t.Errorf("NComponents float64 branch: want 5, got %d", gmm.NComponents)
	}
	if gmm.MaxIter != 200 {
		t.Errorf("MaxIter float64 branch: want 200, got %d", gmm.MaxIter)
	}
}

// TestAccessorsBeforeFit checks that accessors return nil/zero before Fit.
func TestAccessorsBeforeFit(t *testing.T) {
	gmm := NewGaussianMixture(3)
	if gmm.Means() != nil {
		t.Error("Means() before Fit should be nil")
	}
	if gmm.Covariances() != nil {
		t.Error("Covariances() before Fit should be nil")
	}
	if gmm.Weights() != nil {
		t.Error("Weights() before Fit should be nil")
	}
	if gmm.NIter() != 0 {
		t.Error("NIter() before Fit should be 0")
	}
	if gmm.Converged() {
		t.Error("Converged() before Fit should be false")
	}
}

// TestAccessorsAfterFit checks that accessors return valid values after Fit.
func TestAccessorsAfterFit(t *testing.T) {
	X := makeBlobs(30, 3)
	gmm := NewGaussianMixture(3).WithRandomState(20)
	gmm.Fit(X, nil)

	means := gmm.Means()
	if len(means) != 3 {
		t.Fatalf("Means: expected 3 components, got %d", len(means))
	}
	for k, m := range means {
		if len(m) != 2 {
			t.Errorf("means[%d]: expected 2 features, got %d", k, len(m))
		}
	}

	covs := gmm.Covariances()
	if len(covs) != 3 {
		t.Fatalf("Covariances: expected 3 components, got %d", len(covs))
	}

	weights := gmm.Weights()
	if len(weights) != 3 {
		t.Fatalf("Weights: expected 3, got %d", len(weights))
	}
	wSum := 0.0
	for _, w := range weights {
		wSum += w
	}
	if math.Abs(wSum-1.0) > 1e-9 {
		t.Errorf("weights sum = %v, want 1.0", wSum)
	}
}

// TestNInitMultipleRestarts checks that NInit > 1 runs multiple restarts without error.
func TestNInitMultipleRestarts(t *testing.T) {
	X := makeBlobs(30, 3)
	gmm := NewGaussianMixture(3).WithRandomState(50).WithNInit(3)
	if err := gmm.Fit(X, nil); err != nil {
		t.Fatalf("Fit with NInit=3 error: %v", err)
	}
	if gmm.Weights() == nil {
		t.Error("weights nil after multi-restart fit")
	}
}

// TestFitTooFewSamples checks that Fit errors when n_samples < n_components.
func TestFitTooFewSamples(t *testing.T) {
	X := numgo.NewNDArray([]int{2, 2}, []float64{1, 2, 3, 4})
	gmm := NewGaussianMixture(5)
	err := gmm.Fit(X, nil)
	if err == nil {
		t.Error("expected error when n_samples < n_components")
	}
}

// TestFit1D checks that Fit rejects 1-D input.
func TestFit1D(t *testing.T) {
	X := numgo.NewNDArray([]int{10}, make([]float64, 10))
	gmm := NewGaussianMixture(2)
	err := gmm.Fit(X, nil)
	if err == nil {
		t.Error("expected error for 1-D input")
	}
}

// TestPredict1D checks that Predict rejects 1-D input.
func TestPredict1D(t *testing.T) {
	X := makeBlobs(10, 2)
	gmm := NewGaussianMixture(2)
	gmm.Fit(X, nil)
	bad := numgo.NewNDArray([]int{5}, make([]float64, 5))
	_, err := gmm.Predict(bad)
	if err == nil {
		t.Error("expected error for 1-D input in Predict")
	}
}

// TestPredictProbability1D checks that PredictProbability rejects 1-D input.
func TestPredictProbability1D(t *testing.T) {
	X := makeBlobs(10, 2)
	gmm := NewGaussianMixture(2)
	gmm.Fit(X, nil)
	bad := numgo.NewNDArray([]int{5}, make([]float64, 5))
	_, err := gmm.PredictProbability(bad)
	if err == nil {
		t.Error("expected error for 1-D input in PredictProbability")
	}
}

// TestScoreSamples1D checks that ScoreSamples rejects 1-D input.
func TestScoreSamples1D(t *testing.T) {
	X := makeBlobs(10, 2)
	gmm := NewGaussianMixture(2)
	gmm.Fit(X, nil)
	bad := numgo.NewNDArray([]int{5}, make([]float64, 5))
	_, err := gmm.ScoreSamples(bad)
	if err == nil {
		t.Error("expected error for 1-D input in ScoreSamples")
	}
}

// TestSingleComponent checks that a 1-component GMM fits and predicts correctly.
func TestSingleComponent(t *testing.T) {
	X := makeBlobs(10, 1)
	gmm := NewGaussianMixture(1).WithRandomState(100)
	if err := gmm.Fit(X, nil); err != nil {
		t.Fatalf("Fit(1 component) error: %v", err)
	}
	labels, err := gmm.Predict(X)
	if err != nil {
		t.Fatalf("Predict error: %v", err)
	}
	for _, v := range labels.Data() {
		if v != 0 {
			t.Errorf("single component: expected label 0, got %v", v)
		}
	}
}

// TestMaxIterNotConverged checks behaviour when MaxIter is very small.
func TestMaxIterNotConverged(t *testing.T) {
	X := makeBlobs(30, 3)
	gmm := NewGaussianMixture(3).WithRandomState(8).WithMaxIter(2).WithTol(1e-20)
	if err := gmm.Fit(X, nil); err != nil {
		t.Fatalf("Fit error: %v", err)
	}
	// With only 2 iterations and very tight tolerance, convergence is unlikely
	// (but we just verify no crash and state is set)
	if gmm.NIter() > 2 {
		t.Errorf("NIter = %d, expected <= 2", gmm.NIter())
	}
}

// TestInterfaceAssertions ensures the interface satisfaction vars compile.
func TestInterfaceAssertions(t *testing.T) {
	var _ base.Estimator = (*GaussianMixture)(nil)
	var _ base.Predictor = (*GaussianMixture)(nil)
	var _ base.Scorer = (*GaussianMixture)(nil)
}

// TestLogSumExpEmpty exercises the empty-slice branch of logSumExp.
func TestLogSumExpEmpty(t *testing.T) {
	v := logSumExp([]float64{})
	if !math.IsInf(v, -1) {
		t.Errorf("logSumExp([]) = %v, want -Inf", v)
	}
}

// TestLogSumExpAllNegInf exercises the -Inf maxA branch.
func TestLogSumExpAllNegInf(t *testing.T) {
	v := logSumExp([]float64{math.Inf(-1), math.Inf(-1)})
	if !math.IsInf(v, -1) {
		t.Errorf("logSumExp([-Inf,-Inf]) = %v, want -Inf", v)
	}
}

// TestUnmarshalJSONBadInput exercises the error path of UnmarshalJSON.
func TestUnmarshalJSONBadInput(t *testing.T) {
	gmm := &GaussianMixture{}
	err := gmm.UnmarshalJSON([]byte("{bad json"))
	if err == nil {
		t.Error("expected error for bad JSON")
	}
}

// TestChainableMethods checks that With-methods return the same pointer.
func TestChainableMethods(t *testing.T) {
	g := NewGaussianMixture(3)
	g2 := g.WithMaxIter(100).WithTol(1e-5).WithNInit(2).WithRandomState(0).WithCovarianceType("full")
	if g2 != g {
		t.Error("chainable methods should return same pointer")
	}
	if g.MaxIter != 100 || g.Tol != 1e-5 || g.NInit != 2 || g.CovarianceType != "full" {
		t.Error("chainable setters did not update fields")
	}
}

func TestGMMNComponentsZero(t *testing.T) {
	X := numgo.NewNDArray([]int{5, 2}, make([]float64, 10))
	g := NewGaussianMixture(0)
	err := g.Fit(X, nil)
	if err == nil {
		t.Error("NComponents=0 should error")
	}
}

func TestGMMIdenticalPoints(t *testing.T) {
	// All identical → empty components possible, nk guard triggered
	xd := make([]float64, 20)
	X := numgo.NewNDArray([]int{10, 2}, xd)
	g := NewGaussianMixture(2).WithMaxIter(5).WithNInit(1).WithRandomState(42)
	g.Fit(X, nil)
	// Should not panic
}

func TestGMMNInitZero(t *testing.T) {
	xd := []float64{0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5}
	X := numgo.NewNDArray([]int{6, 2}, xd)
	g := NewGaussianMixture(2).WithMaxIter(5)
	g.NInit = 0 // should clamp to 1
	g.Fit(X, nil)
	if !g.fitted {
		t.Error("should be fitted even with NInit=0")
	}
}
