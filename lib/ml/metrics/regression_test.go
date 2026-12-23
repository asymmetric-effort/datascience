package metrics

import (
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// === Regression Metrics ===

func TestMSE(t *testing.T) {
	mse, err := MSE(arr(1, 2, 3), arr(1, 2, 4))
	if err != nil {
		t.Fatal(err)
	}
	expected := 1.0 / 3.0
	if math.Abs(mse-expected) > 1e-10 {
		t.Errorf("MSE: expected %f, got %f", expected, mse)
	}
}

func TestMSEPerfect(t *testing.T) {
	mse, _ := MSE(arr(1, 2, 3), arr(1, 2, 3))
	if mse != 0 {
		t.Errorf("perfect MSE: expected 0, got %f", mse)
	}
}

func TestMSEShapeMismatch(t *testing.T) {
	_, err := MSE(arr(1, 2), arr(1, 2, 3))
	if err == nil {
		t.Error("shape mismatch should error")
	}
}

func TestRMSE(t *testing.T) {
	rmse, _ := RMSE(arr(1, 2, 3), arr(1, 2, 4))
	expected := math.Sqrt(1.0 / 3.0)
	if math.Abs(rmse-expected) > 1e-10 {
		t.Errorf("RMSE: expected %f, got %f", expected, rmse)
	}
}

func TestRMSEShapeMismatch(t *testing.T) {
	_, err := RMSE(arr(1), arr(1, 2))
	if err == nil {
		t.Error("shape mismatch should error")
	}
}

func TestMAE(t *testing.T) {
	mae, _ := MAE(arr(1, 2, 3), arr(1, 2, 4))
	expected := 1.0 / 3.0
	if math.Abs(mae-expected) > 1e-10 {
		t.Errorf("MAE: expected %f, got %f", expected, mae)
	}
}

func TestMAEShapeMismatch(t *testing.T) {
	_, err := MAE(arr(1), arr(1, 2))
	if err == nil {
		t.Error("shape mismatch should error")
	}
}

func TestR2ScorePerfect(t *testing.T) {
	r2, _ := R2Score(arr(1, 2, 3, 4, 5), arr(1, 2, 3, 4, 5))
	if math.Abs(r2-1.0) > 1e-10 {
		t.Errorf("perfect R²: expected 1.0, got %f", r2)
	}
}

func TestR2ScoreMean(t *testing.T) {
	// Predicting the mean → R² = 0
	r2, _ := R2Score(arr(1, 2, 3, 4, 5), arr(3, 3, 3, 3, 3))
	if math.Abs(r2) > 1e-10 {
		t.Errorf("mean-only R²: expected 0, got %f", r2)
	}
}

func TestR2ScoreNegative(t *testing.T) {
	// Worse than mean → R² < 0
	r2, _ := R2Score(arr(1, 2, 3), arr(10, 10, 10))
	if r2 >= 0 {
		t.Errorf("worse-than-mean R²: expected < 0, got %f", r2)
	}
}

func TestR2ScoreConstant(t *testing.T) {
	r2, _ := R2Score(arr(5, 5, 5), arr(5, 5, 5))
	// SS_tot = 0 → R² = 0 by convention
	if r2 != 0 {
		t.Errorf("constant R²: expected 0, got %f", r2)
	}
}

func TestR2ScoreShapeMismatch(t *testing.T) {
	_, err := R2Score(arr(1), arr(1, 2))
	if err == nil {
		t.Error("shape mismatch should error")
	}
}

func TestMedianAbsoluteError(t *testing.T) {
	med, _ := MedianAbsoluteError(arr(1, 2, 3, 4, 5), arr(1, 2, 3, 4, 10))
	// |errors| = [0, 0, 0, 0, 5], median = 0
	if med != 0 {
		t.Errorf("median AE: expected 0, got %f", med)
	}
}

func TestMedianAbsoluteErrorEven(t *testing.T) {
	med, _ := MedianAbsoluteError(arr(1, 2, 3, 4), arr(2, 3, 4, 5))
	// |errors| = [1, 1, 1, 1], median = 1
	if med != 1 {
		t.Errorf("median AE even: expected 1, got %f", med)
	}
}

func TestMedianAbsoluteErrorShapeMismatch(t *testing.T) {
	_, err := MedianAbsoluteError(arr(1), arr(1, 2))
	if err == nil {
		t.Error("shape mismatch should error")
	}
}

func TestMAPE(t *testing.T) {
	mape, _ := MAPE(arr(100, 200, 300), arr(110, 190, 330))
	// |100-110|/100 + |200-190|/200 + |300-330|/300 = 0.1 + 0.05 + 0.1 = 0.25
	// /3 = 0.0833
	expected := 0.25 / 3.0
	if math.Abs(mape-expected) > 1e-10 {
		t.Errorf("MAPE: expected %f, got %f", expected, mape)
	}
}

func TestMAPEZeroTrue(t *testing.T) {
	// Zero true values skipped
	mape, _ := MAPE(arr(0, 100), arr(10, 110))
	// Only index 1 counted: |100-110|/100 / 2 = 0.05
	expected := 0.1 / 2.0
	if math.Abs(mape-expected) > 1e-10 {
		t.Errorf("MAPE zero: expected %f, got %f", expected, mape)
	}
}

func TestMAPEShapeMismatch(t *testing.T) {
	_, err := MAPE(arr(1), arr(1, 2))
	if err == nil {
		t.Error("shape mismatch should error")
	}
}

func TestExplainedVariancePerfect(t *testing.T) {
	ev, _ := ExplainedVarianceScore(arr(1, 2, 3, 4, 5), arr(1, 2, 3, 4, 5))
	if math.Abs(ev-1.0) > 1e-10 {
		t.Errorf("perfect EV: expected 1.0, got %f", ev)
	}
}

func TestExplainedVarianceConstant(t *testing.T) {
	ev, _ := ExplainedVarianceScore(arr(5, 5, 5), arr(5, 5, 5))
	if ev != 0 {
		t.Errorf("constant EV: expected 0, got %f", ev)
	}
}

func TestExplainedVarianceShapeMismatch(t *testing.T) {
	_, err := ExplainedVarianceScore(arr(1), arr(1, 2))
	if err == nil {
		t.Error("shape mismatch should error")
	}
}

// === Clustering Metrics ===

func TestSilhouetteWellSeparated(t *testing.T) {
	// Two well-separated clusters
	X := numgo.NewNDArray([]int{6, 2}, []float64{
		0, 0, 1, 0, 0, 1, // cluster 0
		10, 10, 11, 10, 10, 11, // cluster 1
	})
	labels := arr(0, 0, 0, 1, 1, 1)
	s, err := SilhouetteScore(X, labels)
	if err != nil {
		t.Fatal(err)
	}
	if s < 0.8 {
		t.Errorf("well-separated silhouette: expected >0.8, got %f", s)
	}
}

func TestSilhouetteSingleCluster(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	labels := arr(0, 0, 0)
	_, err := SilhouetteScore(X, labels)
	if err == nil {
		t.Error("single cluster should return error")
	}
}

func TestSilhouetteNilInput(t *testing.T) {
	_, err := SilhouetteScore(nil, arr(0, 1))
	if err == nil {
		t.Error("nil X should error")
	}
}

func TestSilhouette1D(t *testing.T) {
	_, err := SilhouetteScore(arr(1, 2, 3), arr(0, 1, 0))
	if err == nil {
		t.Error("1D X should error")
	}
}

func TestSilhouetteLabelMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	_, err := SilhouetteScore(X, arr(0, 1))
	if err == nil {
		t.Error("label length mismatch should error")
	}
}

func TestARIPerfect(t *testing.T) {
	ari, err := ARI(arr(0, 0, 1, 1, 2, 2), arr(0, 0, 1, 1, 2, 2))
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(ari-1.0) > 1e-10 {
		t.Errorf("perfect ARI: expected 1.0, got %f", ari)
	}
}

func TestARIRandom(t *testing.T) {
	// Different labelings → ARI near 0
	ari, _ := ARI(arr(0, 0, 1, 1), arr(0, 1, 0, 1))
	if math.Abs(ari) > 0.5 {
		t.Errorf("random-ish ARI: expected near 0, got %f", ari)
	}
}

func TestARIShapeMismatch(t *testing.T) {
	_, err := ARI(arr(0, 1), arr(0, 1, 2))
	if err == nil {
		t.Error("shape mismatch should error")
	}
}

func TestNMIPerfect(t *testing.T) {
	nmi, err := NMI(arr(0, 0, 1, 1, 2, 2), arr(0, 0, 1, 1, 2, 2))
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(nmi-1.0) > 1e-10 {
		t.Errorf("perfect NMI: expected 1.0, got %f", nmi)
	}
}

func TestNMIIndependent(t *testing.T) {
	// All same label → entropy = 0 → NMI = 0
	nmi, _ := NMI(arr(0, 0, 0, 0), arr(0, 0, 0, 0))
	if nmi != 0 {
		t.Errorf("trivial NMI: expected 0, got %f", nmi)
	}
}

func TestNMIShapeMismatch(t *testing.T) {
	_, err := NMI(arr(0, 1), arr(0, 1, 2))
	if err == nil {
		t.Error("shape mismatch should error")
	}
}

func TestARISingleElement(t *testing.T) {
	// n=1 → nC2=choose2(1)=0 → returns 0
	ari, err := ARI(arr(0), arr(0))
	if err != nil {
		t.Fatal(err)
	}
	if ari != 0 {
		t.Errorf("single element ARI: expected 0, got %f", ari)
	}
}

func TestARITrivialIdentical(t *testing.T) {
	// Two elements, same labeling → maxIndex == expected → returns 1
	ari, err := ARI(arr(0, 1), arr(0, 1))
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(ari-1.0) > 1e-10 {
		t.Errorf("trivial identical ARI: expected 1.0, got %f", ari)
	}
}
