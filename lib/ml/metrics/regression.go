package metrics

import (
	"fmt"
	"math"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// MSE computes Mean Squared Error.
func MSE(yTrue, yPred *numgo.NDArray) (float64, error) {
	if err := validateInputs(yTrue, yPred); err != nil {
		return 0, err
	}
	td, pd := yTrue.Data(), yPred.Data()
	sum := 0.0
	for i := range td {
		d := td[i] - pd[i]
		sum += d * d
	}
	return sum / float64(len(td)), nil
}

// RMSE computes Root Mean Squared Error.
func RMSE(yTrue, yPred *numgo.NDArray) (float64, error) {
	mse, err := MSE(yTrue, yPred)
	if err != nil {
		return 0, err
	}
	return math.Sqrt(mse), nil
}

// MAE computes Mean Absolute Error.
func MAE(yTrue, yPred *numgo.NDArray) (float64, error) {
	if err := validateInputs(yTrue, yPred); err != nil {
		return 0, err
	}
	td, pd := yTrue.Data(), yPred.Data()
	sum := 0.0
	for i := range td {
		sum += math.Abs(td[i] - pd[i])
	}
	return sum / float64(len(td)), nil
}

// R2Score computes R² (coefficient of determination).
func R2Score(yTrue, yPred *numgo.NDArray) (float64, error) {
	if err := validateInputs(yTrue, yPred); err != nil {
		return 0, err
	}
	td, pd := yTrue.Data(), yPred.Data()
	mean := 0.0
	for _, v := range td {
		mean += v
	}
	mean /= float64(len(td))

	ssRes, ssTot := 0.0, 0.0
	for i := range td {
		ssRes += (td[i] - pd[i]) * (td[i] - pd[i])
		ssTot += (td[i] - mean) * (td[i] - mean)
	}
	if ssTot == 0 {
		return 0, nil
	}
	return 1 - ssRes/ssTot, nil
}

// MedianAbsoluteError returns the median of |yTrue - yPred|.
func MedianAbsoluteError(yTrue, yPred *numgo.NDArray) (float64, error) {
	if err := validateInputs(yTrue, yPred); err != nil {
		return 0, err
	}
	td, pd := yTrue.Data(), yPred.Data()
	errs := make([]float64, len(td))
	for i := range td {
		errs[i] = math.Abs(td[i] - pd[i])
	}
	sort.Float64s(errs)
	n := len(errs)
	if n%2 == 0 {
		return (errs[n/2-1] + errs[n/2]) / 2, nil
	}
	return errs[n/2], nil
}

// MAPE computes Mean Absolute Percentage Error (as a fraction, not percentage).
func MAPE(yTrue, yPred *numgo.NDArray) (float64, error) {
	if err := validateInputs(yTrue, yPred); err != nil {
		return 0, err
	}
	td, pd := yTrue.Data(), yPred.Data()
	sum := 0.0
	for i := range td {
		if td[i] == 0 {
			continue // skip zero true values to avoid division by zero
		}
		sum += math.Abs(td[i]-pd[i]) / math.Abs(td[i])
	}
	return sum / float64(len(td)), nil
}

// ExplainedVarianceScore computes explained variance.
func ExplainedVarianceScore(yTrue, yPred *numgo.NDArray) (float64, error) {
	if err := validateInputs(yTrue, yPred); err != nil {
		return 0, err
	}
	td, pd := yTrue.Data(), yPred.Data()
	n := float64(len(td))

	// Compute variance of y_true
	meanTrue := 0.0
	for _, v := range td {
		meanTrue += v
	}
	meanTrue /= n
	varTrue := 0.0
	for _, v := range td {
		d := v - meanTrue
		varTrue += d * d
	}
	varTrue /= n
	if varTrue == 0 {
		return 0, nil
	}

	// Compute variance of residuals
	residuals := make([]float64, len(td))
	meanRes := 0.0
	for i := range td {
		residuals[i] = td[i] - pd[i]
		meanRes += residuals[i]
	}
	meanRes /= n
	varRes := 0.0
	for _, r := range residuals {
		d := r - meanRes
		varRes += d * d
	}
	varRes /= n

	return 1 - varRes/varTrue, nil
}

// --- Clustering Metrics ---

// SilhouetteScore computes the mean silhouette coefficient.
// X is n_samples × n_features, labels is n_samples (cluster assignments).
func SilhouetteScore(X, labels *numgo.NDArray) (float64, error) {
	if X == nil || labels == nil {
		return 0, fmt.Errorf("metrics: nil input")
	}
	xShape := X.Shape()
	if len(xShape) != 2 {
		return 0, fmt.Errorf("metrics: X must be 2D")
	}
	n := xShape[0]
	nFeatures := xShape[1]
	ld := labels.Data()
	if len(ld) != n {
		return 0, fmt.Errorf("metrics: labels length %d != samples %d", len(ld), n)
	}

	// Find unique clusters
	clusterSet := make(map[float64]bool)
	for _, l := range ld {
		clusterSet[l] = true
	}
	if len(clusterSet) < 2 {
		return 0, fmt.Errorf("metrics: silhouette requires ≥2 clusters")
	}

	xData := X.Data()
	getRow := func(i int) []float64 { return xData[i*nFeatures : (i+1)*nFeatures] }

	euclidean := func(a, b []float64) float64 {
		sum := 0.0
		for k := range a {
			d := a[k] - b[k]
			sum += d * d
		}
		return math.Sqrt(sum)
	}

	totalSil := 0.0
	for i := 0; i < n; i++ {
		ci := ld[i]
		ri := getRow(i)

		// a(i): mean distance to same-cluster points
		aSum, aCount := 0.0, 0
		for j := 0; j < n; j++ {
			if j == i || ld[j] != ci {
				continue
			}
			aSum += euclidean(ri, getRow(j))
			aCount++
		}
		ai := 0.0
		if aCount > 0 {
			ai = aSum / float64(aCount)
		}

		// b(i): min mean distance to any other cluster
		bi := math.Inf(1)
		for c := range clusterSet {
			if c == ci {
				continue
			}
			bSum, bCount := 0.0, 0
			for j := 0; j < n; j++ {
				if ld[j] != c {
					continue
				}
				bSum += euclidean(ri, getRow(j))
				bCount++
			}
			if bCount > 0 {
				mean := bSum / float64(bCount)
				if mean < bi {
					bi = mean
				}
			}
		}

		denom := math.Max(ai, bi)
		if denom > 0 {
			totalSil += (bi - ai) / denom
		}
	}
	return totalSil / float64(n), nil
}

// ARI computes the Adjusted Rand Index between two labelings.
func ARI(labelsTrue, labelsPred *numgo.NDArray) (float64, error) {
	if err := validateInputs(labelsTrue, labelsPred); err != nil {
		return 0, err
	}
	td, pd := labelsTrue.Data(), labelsPred.Data()
	n := len(td)

	// Build contingency table
	trueClasses := make(map[float64]int) // class → index
	predClasses := make(map[float64]int)
	for _, v := range td {
		if _, ok := trueClasses[v]; !ok {
			trueClasses[v] = len(trueClasses)
		}
	}
	for _, v := range pd {
		if _, ok := predClasses[v]; !ok {
			predClasses[v] = len(predClasses)
		}
	}

	nTrue := len(trueClasses)
	nPred := len(predClasses)
	contingency := make([][]int, nTrue)
	for i := range contingency {
		contingency[i] = make([]int, nPred)
	}
	for i := 0; i < n; i++ {
		contingency[trueClasses[td[i]]][predClasses[pd[i]]]++
	}

	// Compute ARI using the formula
	choose2 := func(x int) float64 { return float64(x) * float64(x-1) / 2.0 }

	sumNij := 0.0
	for i := 0; i < nTrue; i++ {
		for j := 0; j < nPred; j++ {
			sumNij += choose2(contingency[i][j])
		}
	}

	sumAi := 0.0
	for i := 0; i < nTrue; i++ {
		ai := 0
		for j := 0; j < nPred; j++ {
			ai += contingency[i][j]
		}
		sumAi += choose2(ai)
	}

	sumBj := 0.0
	for j := 0; j < nPred; j++ {
		bj := 0
		for i := 0; i < nTrue; i++ {
			bj += contingency[i][j]
		}
		sumBj += choose2(bj)
	}

	nC2 := choose2(n)
	if nC2 == 0 {
		return 0, nil
	}

	expected := sumAi * sumBj / nC2
	maxIndex := (sumAi + sumBj) / 2
	if maxIndex == expected {
		return 1, nil
	}
	return (sumNij - expected) / (maxIndex - expected), nil
}

// NMI computes Normalized Mutual Information between two labelings.
func NMI(labelsTrue, labelsPred *numgo.NDArray) (float64, error) {
	if err := validateInputs(labelsTrue, labelsPred); err != nil {
		return 0, err
	}
	td, pd := labelsTrue.Data(), labelsPred.Data()
	n := float64(len(td))

	// Count per-class
	trueCount := make(map[float64]int)
	predCount := make(map[float64]int)
	joint := make(map[[2]float64]int)
	for i := range td {
		trueCount[td[i]]++
		predCount[pd[i]]++
		joint[[2]float64{td[i], pd[i]}]++
	}

	// Entropy
	entropyTrue := 0.0
	for _, c := range trueCount {
		p := float64(c) / n
		if p > 0 {
			entropyTrue -= p * math.Log(p)
		}
	}
	entropyPred := 0.0
	for _, c := range predCount {
		p := float64(c) / n
		if p > 0 {
			entropyPred -= p * math.Log(p)
		}
	}

	// Mutual information
	mi := 0.0
	for key, nij := range joint {
		pij := float64(nij) / n
		pi := float64(trueCount[key[0]]) / n
		pj := float64(predCount[key[1]]) / n
		if pij > 0 && pi > 0 && pj > 0 {
			mi += pij * math.Log(pij/(pi*pj))
		}
	}

	denom := (entropyTrue + entropyPred) / 2
	if denom == 0 {
		return 0, nil
	}
	return mi / denom, nil
}
