// Package selection provides model selection utilities: train/test splitting,
// cross-validation, and fold generation.
package selection

import (
	"fmt"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// CrossValScore performs k-fold cross-validation, returning per-fold scores.
// It calls Fit on the estimator with the training fold and Score on the test fold.
// Note: the estimator is mutated (re-fitted) on each fold.
// The estimator must also implement base.Predictor and base.Scorer.
func CrossValScore(est base.Estimator, X, y *numgo.NDArray, cv int) ([]float64, error) {
	if err := base.ValidateInput(X, y); err != nil {
		return nil, err
	}
	scorer, ok := est.(base.Scorer)
	if !ok {
		return nil, fmt.Errorf("selection: estimator does not implement base.Scorer")
	}

	nSamples := X.Shape()[0]
	kf := KFold{NSplits: cv}
	folds, err := kf.Split(nSamples)
	if err != nil {
		return nil, fmt.Errorf("selection: CrossValScore fold generation failed: %w", err)
	}

	xData := X.Data()
	yData := y.Data()
	nFeats := X.Shape()[1]

	scores := make([]float64, len(folds))
	for i, fold := range folds {
		// Build train arrays.
		nTrain := len(fold.TrainIdx)
		trainX := make([]float64, nTrain*nFeats)
		trainY := make([]float64, nTrain)
		for r, si := range fold.TrainIdx {
			copy(trainX[r*nFeats:(r+1)*nFeats], xData[si*nFeats:(si+1)*nFeats])
			trainY[r] = yData[si]
		}
		Xtrain := numgo.NewNDArray([]int{nTrain, nFeats}, trainX)
		ytrain := numgo.NewNDArray([]int{nTrain}, trainY)

		// Build test arrays.
		nTest := len(fold.TestIdx)
		testX := make([]float64, nTest*nFeats)
		testY := make([]float64, nTest)
		for r, si := range fold.TestIdx {
			copy(testX[r*nFeats:(r+1)*nFeats], xData[si*nFeats:(si+1)*nFeats])
			testY[r] = yData[si]
		}
		Xtest := numgo.NewNDArray([]int{nTest, nFeats}, testX)
		ytest := numgo.NewNDArray([]int{nTest}, testY)

		if err := est.Fit(Xtrain, ytrain); err != nil {
			return nil, fmt.Errorf("selection: CrossValScore fold %d Fit failed: %w", i, err)
		}
		score, err := scorer.Score(Xtest, ytest)
		if err != nil {
			return nil, fmt.Errorf("selection: CrossValScore fold %d Score failed: %w", i, err)
		}
		scores[i] = score
	}
	return scores, nil
}

// CrossValPredict performs k-fold cross-validation, collecting out-of-fold predictions.
// Each sample is predicted exactly once (when it is in the test fold).
// The estimator must also implement base.Predictor.
// Note: the estimator is mutated (re-fitted) on each fold.
func CrossValPredict(est base.Estimator, X, y *numgo.NDArray, cv int) (*numgo.NDArray, error) {
	if err := base.ValidateInput(X, y); err != nil {
		return nil, err
	}
	predictor, ok := est.(base.Predictor)
	if !ok {
		return nil, fmt.Errorf("selection: estimator does not implement base.Predictor")
	}

	nSamples := X.Shape()[0]
	kf := KFold{NSplits: cv}
	folds, err := kf.Split(nSamples)
	if err != nil {
		return nil, fmt.Errorf("selection: CrossValPredict fold generation failed: %w", err)
	}

	xData := X.Data()
	yData := y.Data()
	nFeats := X.Shape()[1]

	predictions := make([]float64, nSamples)
	for i, fold := range folds {
		// Build train arrays.
		nTrain := len(fold.TrainIdx)
		trainX := make([]float64, nTrain*nFeats)
		trainY := make([]float64, nTrain)
		for r, si := range fold.TrainIdx {
			copy(trainX[r*nFeats:(r+1)*nFeats], xData[si*nFeats:(si+1)*nFeats])
			trainY[r] = yData[si]
		}
		Xtrain := numgo.NewNDArray([]int{nTrain, nFeats}, trainX)
		ytrain := numgo.NewNDArray([]int{nTrain}, trainY)

		// Build test arrays.
		nTest := len(fold.TestIdx)
		testX := make([]float64, nTest*nFeats)
		for r, si := range fold.TestIdx {
			copy(testX[r*nFeats:(r+1)*nFeats], xData[si*nFeats:(si+1)*nFeats])
		}
		Xtest := numgo.NewNDArray([]int{nTest, nFeats}, testX)

		if err := est.Fit(Xtrain, ytrain); err != nil {
			return nil, fmt.Errorf("selection: CrossValPredict fold %d Fit failed: %w", i, err)
		}
		preds, err := predictor.Predict(Xtest)
		if err != nil {
			return nil, fmt.Errorf("selection: CrossValPredict fold %d Predict failed: %w", i, err)
		}
		predData := preds.Data()
		for r, si := range fold.TestIdx {
			predictions[si] = predData[r]
		}
	}
	return numgo.NewNDArray([]int{nSamples}, predictions), nil
}
