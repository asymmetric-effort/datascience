// Package metrics provides batch-style ML evaluation metrics.
// All functions accept *numgo.NDArray and return scores or errors.
package metrics

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// validateInputs checks that yTrue and yPred have matching non-zero lengths.
func validateInputs(yTrue, yPred *numgo.NDArray) error {
	if yTrue == nil || yPred == nil {
		return fmt.Errorf("metrics: nil input")
	}
	tLen := len(yTrue.Data())
	pLen := len(yPred.Data())
	if tLen == 0 {
		return fmt.Errorf("metrics: empty input")
	}
	if tLen != pLen {
		return fmt.Errorf("metrics: shape mismatch: yTrue has %d elements, yPred has %d", tLen, pLen)
	}
	return nil
}

// uniqueClasses returns sorted unique values from the union of two arrays.
func uniqueClasses(yTrue, yPred *numgo.NDArray) []float64 {
	seen := make(map[float64]bool)
	for _, v := range yTrue.Data() {
		seen[v] = true
	}
	for _, v := range yPred.Data() {
		seen[v] = true
	}
	classes := make([]float64, 0, len(seen))
	for c := range seen {
		classes = append(classes, c)
	}
	sort.Float64s(classes)
	return classes
}

// Accuracy computes the fraction of correct predictions.
func Accuracy(yTrue, yPred *numgo.NDArray) (float64, error) {
	if err := validateInputs(yTrue, yPred); err != nil {
		return 0, err
	}
	td, pd := yTrue.Data(), yPred.Data()
	correct := 0
	for i := range td {
		if td[i] == pd[i] {
			correct++
		}
	}
	return float64(correct) / float64(len(td)), nil
}

// perClassCounts computes TP, FP, FN for each class.
func perClassCounts(yTrue, yPred *numgo.NDArray, classes []float64) (tp, fp, fn map[float64]int) {
	tp = make(map[float64]int)
	fp = make(map[float64]int)
	fn = make(map[float64]int)
	td, pd := yTrue.Data(), yPred.Data()
	for i := range td {
		if td[i] == pd[i] {
			tp[td[i]]++
		} else {
			fp[pd[i]]++
			fn[td[i]]++
		}
	}
	return
}

// support counts how many samples belong to each class in yTrue.
func support(yTrue *numgo.NDArray, classes []float64) map[float64]int {
	sup := make(map[float64]int)
	for _, v := range yTrue.Data() {
		sup[v]++
	}
	return sup
}

// Precision computes precision. average: "binary", "macro", "micro", "weighted".
func Precision(yTrue, yPred *numgo.NDArray, average string) (float64, error) {
	if err := validateInputs(yTrue, yPred); err != nil {
		return 0, err
	}
	classes := uniqueClasses(yTrue, yPred)
	if average == "binary" && len(classes) > 2 {
		return 0, fmt.Errorf("metrics: binary average requires exactly 2 classes, got %d", len(classes))
	}
	tp, fp, _ := perClassCounts(yTrue, yPred, classes)
	sup := support(yTrue, classes)

	switch average {
	case "binary":
		// Positive class is the larger value
		posClass := classes[len(classes)-1]
		denom := float64(tp[posClass] + fp[posClass])
		if denom == 0 {
			return 0, nil
		}
		return float64(tp[posClass]) / denom, nil
	case "micro":
		totalTP, totalFP := 0, 0
		for _, c := range classes {
			totalTP += tp[c]
			totalFP += fp[c]
		}
		// totalTP + totalFP == n_samples (each sample is TP or FP for its predicted class)
		return float64(totalTP) / float64(totalTP+totalFP), nil
	case "weighted":
		total := float64(len(yTrue.Data()))
		sum := 0.0
		for _, c := range classes {
			denom := float64(tp[c] + fp[c])
			p := 0.0
			if denom > 0 {
				p = float64(tp[c]) / denom
			}
			sum += p * float64(sup[c]) / total
		}
		return sum, nil
	default: // "macro"
		sum := 0.0
		for _, c := range classes {
			denom := float64(tp[c] + fp[c])
			if denom > 0 {
				sum += float64(tp[c]) / denom
			}
		}
		return sum / float64(len(classes)), nil
	}
}

// Recall computes recall. average: "binary", "macro", "micro", "weighted".
func Recall(yTrue, yPred *numgo.NDArray, average string) (float64, error) {
	if err := validateInputs(yTrue, yPred); err != nil {
		return 0, err
	}
	classes := uniqueClasses(yTrue, yPred)
	if average == "binary" && len(classes) > 2 {
		return 0, fmt.Errorf("metrics: binary average requires exactly 2 classes, got %d", len(classes))
	}
	tp, _, fn := perClassCounts(yTrue, yPred, classes)
	sup := support(yTrue, classes)

	switch average {
	case "binary":
		posClass := classes[len(classes)-1]
		denom := float64(tp[posClass] + fn[posClass])
		if denom == 0 {
			return 0, nil
		}
		return float64(tp[posClass]) / denom, nil
	case "micro":
		totalTP, totalFN := 0, 0
		for _, c := range classes {
			totalTP += tp[c]
			totalFN += fn[c]
		}
		// totalTP + totalFN == n_samples (each sample is TP or FN for its true class)
		return float64(totalTP) / float64(totalTP+totalFN), nil
	case "weighted":
		total := float64(len(yTrue.Data()))
		sum := 0.0
		for _, c := range classes {
			denom := float64(tp[c] + fn[c])
			r := 0.0
			if denom > 0 {
				r = float64(tp[c]) / denom
			}
			sum += r * float64(sup[c]) / total
		}
		return sum, nil
	default: // "macro"
		sum := 0.0
		for _, c := range classes {
			denom := float64(tp[c] + fn[c])
			if denom > 0 {
				sum += float64(tp[c]) / denom
			}
		}
		return sum / float64(len(classes)), nil
	}
}

// F1Score computes the F1 score (harmonic mean of precision and recall).
func F1Score(yTrue, yPred *numgo.NDArray, average string) (float64, error) {
	p, err := Precision(yTrue, yPred, average)
	if err != nil {
		return 0, err
	}
	// Recall uses identical validation to Precision — if Precision passed, Recall will too.
	r, _ := Recall(yTrue, yPred, average)
	if p+r == 0 {
		return 0, nil
	}
	return 2 * p * r / (p + r), nil
}

// ConfusionMatrix computes the confusion matrix.
// Returns n_classes × n_classes matrix where rows=true, cols=predicted.
func ConfusionMatrix(yTrue, yPred *numgo.NDArray) ([][]int, error) {
	if err := validateInputs(yTrue, yPred); err != nil {
		return nil, err
	}
	classes := uniqueClasses(yTrue, yPred)
	n := len(classes)
	classIdx := make(map[float64]int, n)
	for i, c := range classes {
		classIdx[c] = i
	}

	matrix := make([][]int, n)
	for i := range matrix {
		matrix[i] = make([]int, n)
	}

	td, pd := yTrue.Data(), yPred.Data()
	for i := range td {
		row := classIdx[td[i]]
		col := classIdx[pd[i]]
		matrix[row][col]++
	}
	return matrix, nil
}

// LogLoss computes the log loss (cross-entropy loss).
// yTrue: true labels (0 or 1), yProb: predicted probabilities for class 1.
func LogLoss(yTrue, yProb *numgo.NDArray) (float64, error) {
	if err := validateInputs(yTrue, yProb); err != nil {
		return 0, err
	}
	td, pd := yTrue.Data(), yProb.Data()
	eps := 1e-15
	sum := 0.0
	for i := range td {
		p := math.Max(eps, math.Min(1-eps, pd[i]))
		if td[i] == 1 {
			sum -= math.Log(p)
		} else {
			sum -= math.Log(1 - p)
		}
	}
	return sum / float64(len(td)), nil
}

// BalancedAccuracy computes the mean of per-class recalls.
func BalancedAccuracy(yTrue, yPred *numgo.NDArray) (float64, error) {
	if err := validateInputs(yTrue, yPred); err != nil {
		return 0, err
	}
	classes := uniqueClasses(yTrue, yPred)
	tp, _, fn := perClassCounts(yTrue, yPred, classes)
	sum := 0.0
	count := 0
	for _, c := range classes {
		denom := float64(tp[c] + fn[c])
		if denom > 0 {
			sum += float64(tp[c]) / denom
			count++
		}
	}
	// count > 0 guaranteed: validateInputs ensures non-empty input,
	// so at least one class has support (TP+FN > 0).
	return sum / float64(count), nil
}

// CohenKappa computes Cohen's kappa coefficient.
func CohenKappa(yTrue, yPred *numgo.NDArray) (float64, error) {
	if err := validateInputs(yTrue, yPred); err != nil {
		return 0, err
	}
	// ConfusionMatrix also calls validateInputs; it cannot fail here
	// since we already validated above.
	cm, _ := ConfusionMatrix(yTrue, yPred)
	n := len(cm)
	total := 0
	for i := range cm {
		for j := range cm[i] {
			total += cm[i][j]
		}
	}
	// total == n_samples > 0 (guaranteed by validateInputs)

	po := 0.0 // observed agreement
	for i := 0; i < n; i++ {
		po += float64(cm[i][i])
	}
	po /= float64(total)

	pe := 0.0 // expected agreement
	for k := 0; k < n; k++ {
		rowSum, colSum := 0, 0
		for j := 0; j < n; j++ {
			rowSum += cm[k][j]
			colSum += cm[j][k]
		}
		pe += float64(rowSum) * float64(colSum)
	}
	pe /= float64(total) * float64(total)

	if pe == 1 {
		return 1, nil
	}
	return (po - pe) / (1 - pe), nil
}

// ROCAUCScore computes the Area Under the ROC Curve using the trapezoidal rule.
// yTrue: true binary labels (0/1), yScore: predicted scores/probabilities.
func ROCAUCScore(yTrue, yScore *numgo.NDArray) (float64, error) {
	if err := validateInputs(yTrue, yScore); err != nil {
		return 0, err
	}
	td, sd := yTrue.Data(), yScore.Data()
	n := len(td)

	// Sort by score descending
	type pair struct {
		score float64
		label float64
	}
	pairs := make([]pair, n)
	for i := range td {
		pairs[i] = pair{score: sd[i], label: td[i]}
	}
	sort.SliceStable(pairs, func(i, j int) bool {
		return pairs[i].score > pairs[j].score
	})

	// Count positives and negatives
	posCount, negCount := 0, 0
	for _, p := range pairs {
		if p.label == 1 {
			posCount++
		} else {
			negCount++
		}
	}
	if posCount == 0 || negCount == 0 {
		return 0, fmt.Errorf("metrics: ROC AUC requires both positive and negative samples")
	}

	// Compute AUC via trapezoidal rule on ROC curve
	auc := 0.0
	tpCount := 0
	fpCount := 0
	prevFPR := 0.0
	prevTPR := 0.0

	for i, p := range pairs {
		if p.label == 1 {
			tpCount++
		} else {
			fpCount++
		}
		// At threshold boundaries (score changes or end)
		if i == n-1 || pairs[i].score != pairs[i+1].score {
			fpr := float64(fpCount) / float64(negCount)
			tpr := float64(tpCount) / float64(posCount)
			auc += (fpr - prevFPR) * (tpr + prevTPR) / 2
			prevFPR = fpr
			prevTPR = tpr
		}
	}
	return auc, nil
}

// ClassificationReport returns a formatted string with per-class metrics.
func ClassificationReport(yTrue, yPred *numgo.NDArray, labels []string) (string, error) {
	if err := validateInputs(yTrue, yPred); err != nil {
		return "", err
	}
	classes := uniqueClasses(yTrue, yPred)
	tp, fp, fn := perClassCounts(yTrue, yPred, classes)
	sup := support(yTrue, classes)

	var b strings.Builder
	b.WriteString(fmt.Sprintf("%-15s %9s %9s %9s %9s\n", "", "precision", "recall", "f1-score", "support"))
	b.WriteString("\n")

	macroP, macroR, macroF := 0.0, 0.0, 0.0
	weightedP, weightedR, weightedF := 0.0, 0.0, 0.0
	totalSup := 0

	for i, c := range classes {
		label := fmt.Sprintf("%.0f", c)
		if i < len(labels) {
			label = labels[i]
		}

		p := 0.0
		if d := float64(tp[c] + fp[c]); d > 0 {
			p = float64(tp[c]) / d
		}
		r := 0.0
		if d := float64(tp[c] + fn[c]); d > 0 {
			r = float64(tp[c]) / d
		}
		f := 0.0
		if p+r > 0 {
			f = 2 * p * r / (p + r)
		}
		s := sup[c]

		b.WriteString(fmt.Sprintf("%-15s %9.2f %9.2f %9.2f %9d\n", label, p, r, f, s))

		macroP += p
		macroR += r
		macroF += f
		weightedP += p * float64(s)
		weightedR += r * float64(s)
		weightedF += f * float64(s)
		totalSup += s
	}

	nClasses := float64(len(classes))
	b.WriteString("\n")
	b.WriteString(fmt.Sprintf("%-15s %9.2f %9.2f %9.2f %9d\n", "macro avg", macroP/nClasses, macroR/nClasses, macroF/nClasses, totalSup))
	b.WriteString(fmt.Sprintf("%-15s %9.2f %9.2f %9.2f %9d\n", "weighted avg", weightedP/float64(totalSup), weightedR/float64(totalSup), weightedF/float64(totalSup), totalSup))

	return b.String(), nil
}
