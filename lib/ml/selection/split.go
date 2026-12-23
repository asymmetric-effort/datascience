// Package selection provides model selection utilities: train/test splitting,
// cross-validation, and fold generation.
package selection

import (
	"fmt"
	"math"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// TrainTestResult holds indices for train/test splits.
type TrainTestResult struct {
	TrainIdx []int
	TestIdx  []int
}

// TrainTestConfig holds configuration for TrainTestSplit.
type TrainTestConfig struct {
	TestSize    float64
	RandomState int64 // -1 = no shuffle
	Stratify    *numgo.NDArray
}

// TrainTestSplit splits data indices into train and test sets.
func TrainTestSplit(nSamples int, cfg TrainTestConfig) (*TrainTestResult, error) {
	if nSamples <= 0 {
		return nil, fmt.Errorf("selection: n_samples must be > 0")
	}
	if cfg.TestSize <= 0 || cfg.TestSize >= 1 {
		return nil, fmt.Errorf("selection: testSize must be in (0, 1), got %f", cfg.TestSize)
	}

	nTest := int(math.Round(float64(nSamples) * cfg.TestSize))
	if nTest == 0 {
		nTest = 1
	}
	nTrain := nSamples - nTest

	indices := make([]int, nSamples)
	for i := range indices {
		indices[i] = i
	}

	if cfg.Stratify != nil {
		return stratifiedSplit(indices, cfg.Stratify, nTest, cfg.RandomState)
	}

	// Shuffle with deterministic PRNG
	if cfg.RandomState >= 0 {
		shuffleInts(indices, cfg.RandomState)
	}

	return &TrainTestResult{
		TrainIdx: indices[:nTrain],
		TestIdx:  indices[nTrain:],
	}, nil
}

func stratifiedSplit(indices []int, y *numgo.NDArray, nTest int, seed int64) (*TrainTestResult, error) {
	yd := y.Data()
	n := len(yd)

	// Group indices by class
	classIndices := make(map[float64][]int)
	for i := 0; i < n; i++ {
		classIndices[yd[i]] = append(classIndices[yd[i]], i)
	}

	// Sort classes for determinism
	var classes []float64
	for c := range classIndices {
		classes = append(classes, c)
	}
	sort.Float64s(classes)

	var train, test []int
	for _, c := range classes {
		ci := classIndices[c]
		if seed >= 0 {
			shuffleInts(ci, seed+int64(len(ci)))
		}
		nClassTest := int(math.Round(float64(len(ci)) * float64(nTest) / float64(n)))
		if nClassTest == 0 && len(ci) > 1 {
			nClassTest = 1
		}
		// nClassTest ≤ len(ci) guaranteed: nTest/n < 1, so round(len(ci)*nTest/n) ≤ len(ci)
		test = append(test, ci[:nClassTest]...)
		train = append(train, ci[nClassTest:]...)
	}

	return &TrainTestResult{TrainIdx: train, TestIdx: test}, nil
}

// Fold holds train/test indices for one cross-validation fold.
type Fold struct {
	TrainIdx []int
	TestIdx  []int
}

// KFold generates k-fold cross-validation splits.
type KFold struct {
	NSplits int
	Shuffle bool
	Seed    int64
}

// Split generates folds for n samples.
func (kf KFold) Split(nSamples int) ([]Fold, error) {
	if kf.NSplits < 2 {
		return nil, fmt.Errorf("selection: n_splits must be ≥ 2, got %d", kf.NSplits)
	}
	if kf.NSplits > nSamples {
		return nil, fmt.Errorf("selection: n_splits (%d) > n_samples (%d)", kf.NSplits, nSamples)
	}

	indices := make([]int, nSamples)
	for i := range indices {
		indices[i] = i
	}
	if kf.Shuffle {
		shuffleInts(indices, kf.Seed)
	}

	folds := make([]Fold, kf.NSplits)
	foldSize := nSamples / kf.NSplits
	extra := nSamples % kf.NSplits

	start := 0
	for i := 0; i < kf.NSplits; i++ {
		end := start + foldSize
		if i < extra {
			end++
		}
		testIdx := make([]int, end-start)
		copy(testIdx, indices[start:end])

		trainIdx := make([]int, 0, nSamples-(end-start))
		trainIdx = append(trainIdx, indices[:start]...)
		trainIdx = append(trainIdx, indices[end:]...)

		folds[i] = Fold{TrainIdx: trainIdx, TestIdx: testIdx}
		start = end
	}
	return folds, nil
}

// StratifiedKFold generates stratified k-fold splits preserving class proportions.
type StratifiedKFold struct {
	NSplits int
	Shuffle bool
	Seed    int64
}

// Split generates stratified folds.
func (skf StratifiedKFold) Split(nSamples int, y *numgo.NDArray) ([]Fold, error) {
	if skf.NSplits < 2 {
		return nil, fmt.Errorf("selection: n_splits must be ≥ 2")
	}
	if skf.NSplits > nSamples {
		return nil, fmt.Errorf("selection: n_splits (%d) > n_samples (%d)", skf.NSplits, nSamples)
	}

	yd := y.Data()
	classIndices := make(map[float64][]int)
	for i, v := range yd {
		classIndices[v] = append(classIndices[v], i)
	}

	var classes []float64
	for c := range classIndices {
		classes = append(classes, c)
	}
	sort.Float64s(classes)

	if skf.Shuffle {
		for _, c := range classes {
			shuffleInts(classIndices[c], skf.Seed)
		}
	}

	// Assign each sample to a fold
	foldAssign := make([]int, nSamples)
	for _, c := range classes {
		ci := classIndices[c]
		for j, idx := range ci {
			foldAssign[idx] = j % skf.NSplits
		}
	}

	folds := make([]Fold, skf.NSplits)
	for i := 0; i < skf.NSplits; i++ {
		var train, test []int
		for idx := 0; idx < nSamples; idx++ {
			if foldAssign[idx] == i {
				test = append(test, idx)
			} else {
				train = append(train, idx)
			}
		}
		folds[i] = Fold{TrainIdx: train, TestIdx: test}
	}
	return folds, nil
}

// TimeSeriesSplit generates time-series aware splits where test always follows train.
type TimeSeriesSplit struct {
	NSplits int
}

// Split generates time-series folds.
func (ts TimeSeriesSplit) Split(nSamples int) ([]Fold, error) {
	if ts.NSplits < 2 {
		return nil, fmt.Errorf("selection: n_splits must be ≥ 2")
	}
	if ts.NSplits+1 > nSamples {
		return nil, fmt.Errorf("selection: n_splits+1 (%d) > n_samples (%d)", ts.NSplits+1, nSamples)
	}

	folds := make([]Fold, ts.NSplits)
	foldSize := nSamples / (ts.NSplits + 1)

	for i := 0; i < ts.NSplits; i++ {
		trainEnd := foldSize * (i + 1)
		testEnd := trainEnd + foldSize
		if i == ts.NSplits-1 {
			testEnd = nSamples
		}
		train := make([]int, trainEnd)
		for j := 0; j < trainEnd; j++ {
			train[j] = j
		}
		test := make([]int, testEnd-trainEnd)
		for j := trainEnd; j < testEnd; j++ {
			test[j-trainEnd] = j
		}
		folds[i] = Fold{TrainIdx: train, TestIdx: test}
	}
	return folds, nil
}

// GroupKFold generates group-aware k-fold splits.
type GroupKFold struct {
	NSplits int
}

// Split generates group-aware folds where no group appears in both train and test.
func (gkf GroupKFold) Split(nSamples int, groups *numgo.NDArray) ([]Fold, error) {
	if gkf.NSplits < 2 {
		return nil, fmt.Errorf("selection: n_splits must be ≥ 2")
	}
	gd := groups.Data()
	uniqueGroups := make(map[float64]bool)
	for _, g := range gd {
		uniqueGroups[g] = true
	}
	nGroups := len(uniqueGroups)
	if gkf.NSplits > nGroups {
		return nil, fmt.Errorf("selection: n_splits (%d) > n_groups (%d)", gkf.NSplits, nGroups)
	}

	// Assign groups to folds
	var sortedGroups []float64
	for g := range uniqueGroups {
		sortedGroups = append(sortedGroups, g)
	}
	sort.Float64s(sortedGroups)

	groupFold := make(map[float64]int)
	for i, g := range sortedGroups {
		groupFold[g] = i % gkf.NSplits
	}

	folds := make([]Fold, gkf.NSplits)
	for i := 0; i < gkf.NSplits; i++ {
		var train, test []int
		for idx := 0; idx < nSamples; idx++ {
			if groupFold[gd[idx]] == i {
				test = append(test, idx)
			} else {
				train = append(train, idx)
			}
		}
		folds[i] = Fold{TrainIdx: train, TestIdx: test}
	}
	return folds, nil
}

// RepeatedKFold generates repeated k-fold splits.
func RepeatedKFold(nSplits, nRepeats int, nSamples int) ([]Fold, error) {
	var allFolds []Fold
	for r := 0; r < nRepeats; r++ {
		kf := KFold{NSplits: nSplits, Shuffle: true, Seed: int64(r)}
		folds, err := kf.Split(nSamples)
		if err != nil {
			return nil, err
		}
		allFolds = append(allFolds, folds...)
	}
	return allFolds, nil
}

// shuffleInts shuffles a slice using a simple deterministic PRNG.
func shuffleInts(data []int, seed int64) {
	rng := uint64(seed)
	for i := len(data) - 1; i > 0; i-- {
		rng = rng*6364136223846793005 + 1442695040888963407
		j := int(rng>>33) % (i + 1)
		data[i], data[j] = data[j], data[i]
	}
}
