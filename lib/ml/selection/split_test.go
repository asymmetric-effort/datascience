package selection

import (
	"testing"

	"github.com/asymmetric-effort/datascience/lib/numgo"
)

func arr(data ...float64) *numgo.NDArray {
	return numgo.NewNDArray([]int{len(data)}, data)
}

// === TrainTestSplit ===

func TestTrainTestSplit(t *testing.T) {
	result, err := TrainTestSplit(100, TrainTestConfig{TestSize: 0.2, RandomState: 42})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.TrainIdx) != 80 {
		t.Errorf("expected 80 train, got %d", len(result.TrainIdx))
	}
	if len(result.TestIdx) != 20 {
		t.Errorf("expected 20 test, got %d", len(result.TestIdx))
	}
}

func TestTrainTestSplitDeterministic(t *testing.T) {
	r1, _ := TrainTestSplit(100, TrainTestConfig{TestSize: 0.2, RandomState: 42})
	r2, _ := TrainTestSplit(100, TrainTestConfig{TestSize: 0.2, RandomState: 42})
	for i := range r1.TrainIdx {
		if r1.TrainIdx[i] != r2.TrainIdx[i] {
			t.Fatal("same seed should produce same split")
		}
	}
}

func TestTrainTestSplitStratified(t *testing.T) {
	// 80 class-0, 20 class-1
	y := make([]float64, 100)
	for i := 80; i < 100; i++ {
		y[i] = 1
	}
	yArr := numgo.NewNDArray([]int{100}, y)
	result, err := TrainTestSplit(100, TrainTestConfig{
		TestSize: 0.2, RandomState: 42, Stratify: yArr,
	})
	if err != nil {
		t.Fatal(err)
	}
	// Test set should have ~4 class-1 (20% of 20)
	class1Test := 0
	for _, idx := range result.TestIdx {
		if y[idx] == 1 {
			class1Test++
		}
	}
	if class1Test < 2 || class1Test > 8 {
		t.Errorf("stratified: expected ~4 class-1 in test, got %d", class1Test)
	}
}

func TestTrainTestSplitInvalidSize(t *testing.T) {
	_, err := TrainTestSplit(100, TrainTestConfig{TestSize: 0})
	if err == nil {
		t.Error("testSize=0 should error")
	}
	_, err = TrainTestSplit(100, TrainTestConfig{TestSize: 1.0})
	if err == nil {
		t.Error("testSize=1.0 should error")
	}
}

func TestTrainTestSplitZeroSamples(t *testing.T) {
	_, err := TrainTestSplit(0, TrainTestConfig{TestSize: 0.2})
	if err == nil {
		t.Error("0 samples should error")
	}
}

// === KFold ===

func TestKFold5(t *testing.T) {
	kf := KFold{NSplits: 5}
	folds, err := kf.Split(100)
	if err != nil {
		t.Fatal(err)
	}
	if len(folds) != 5 {
		t.Errorf("expected 5 folds, got %d", len(folds))
	}
	for i, f := range folds {
		if len(f.TestIdx) != 20 {
			t.Errorf("fold %d: expected 20 test, got %d", i, len(f.TestIdx))
		}
		if len(f.TrainIdx) != 80 {
			t.Errorf("fold %d: expected 80 train, got %d", i, len(f.TrainIdx))
		}
	}
}

func TestKFoldNoOverlap(t *testing.T) {
	kf := KFold{NSplits: 5}
	folds, _ := kf.Split(100)
	for _, f := range folds {
		trainSet := make(map[int]bool)
		for _, idx := range f.TrainIdx {
			trainSet[idx] = true
		}
		for _, idx := range f.TestIdx {
			if trainSet[idx] {
				t.Fatal("train/test overlap")
			}
		}
	}
}

func TestKFoldTooManySplits(t *testing.T) {
	_, err := KFold{NSplits: 20}.Split(10)
	if err == nil {
		t.Error("n_splits > n_samples should error")
	}
}

func TestKFoldTooFew(t *testing.T) {
	_, err := KFold{NSplits: 1}.Split(10)
	if err == nil {
		t.Error("n_splits < 2 should error")
	}
}

// === StratifiedKFold ===

func TestStratifiedKFold(t *testing.T) {
	y := make([]float64, 100)
	for i := 50; i < 100; i++ {
		y[i] = 1
	}
	yArr := numgo.NewNDArray([]int{100}, y)
	skf := StratifiedKFold{NSplits: 5}
	folds, err := skf.Split(100, yArr)
	if err != nil {
		t.Fatal(err)
	}
	if len(folds) != 5 {
		t.Errorf("expected 5 folds, got %d", len(folds))
	}
	// Each test fold should have ~10 of each class
	for i, f := range folds {
		class1 := 0
		for _, idx := range f.TestIdx {
			if y[idx] == 1 {
				class1++
			}
		}
		if class1 < 5 || class1 > 15 {
			t.Errorf("fold %d: expected ~10 class-1, got %d", i, class1)
		}
	}
}

func TestStratifiedKFoldTooMany(t *testing.T) {
	_, err := StratifiedKFold{NSplits: 20}.Split(10, arr(0, 0, 0, 0, 0, 1, 1, 1, 1, 1))
	if err == nil {
		t.Error("n_splits > n_samples should error")
	}
}

func TestStratifiedKFoldTooFew(t *testing.T) {
	_, err := StratifiedKFold{NSplits: 1}.Split(10, arr(0, 0, 0, 0, 0, 1, 1, 1, 1, 1))
	if err == nil {
		t.Error("n_splits < 2 should error")
	}
}

// === TimeSeriesSplit ===

func TestTimeSeriesSplit(t *testing.T) {
	ts := TimeSeriesSplit{NSplits: 5}
	folds, err := ts.Split(100)
	if err != nil {
		t.Fatal(err)
	}
	if len(folds) != 5 {
		t.Errorf("expected 5 folds, got %d", len(folds))
	}
	// Test indices should always be > max train index
	for i, f := range folds {
		maxTrain := 0
		for _, idx := range f.TrainIdx {
			if idx > maxTrain {
				maxTrain = idx
			}
		}
		for _, idx := range f.TestIdx {
			if idx <= maxTrain {
				t.Errorf("fold %d: test index %d <= max train %d", i, idx, maxTrain)
			}
		}
	}
}

func TestTimeSeriesSplitTooMany(t *testing.T) {
	_, err := TimeSeriesSplit{NSplits: 20}.Split(10)
	if err == nil {
		t.Error("n_splits+1 > n_samples should error")
	}
}

func TestTimeSeriesSplitTooFew(t *testing.T) {
	_, err := TimeSeriesSplit{NSplits: 1}.Split(10)
	if err == nil {
		t.Error("n_splits < 2 should error")
	}
}

// === GroupKFold ===

func TestGroupKFold(t *testing.T) {
	groups := arr(0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3)
	gkf := GroupKFold{NSplits: 2}
	folds, err := gkf.Split(12, groups)
	if err != nil {
		t.Fatal(err)
	}
	gd := groups.Data()
	for _, f := range folds {
		trainGroups := make(map[float64]bool)
		testGroups := make(map[float64]bool)
		for _, idx := range f.TrainIdx {
			trainGroups[gd[idx]] = true
		}
		for _, idx := range f.TestIdx {
			testGroups[gd[idx]] = true
		}
		for g := range testGroups {
			if trainGroups[g] {
				t.Errorf("group %v in both train and test", g)
			}
		}
	}
}

func TestGroupKFoldTooManySplits(t *testing.T) {
	_, err := GroupKFold{NSplits: 5}.Split(6, arr(0, 0, 1, 1, 2, 2))
	if err == nil {
		t.Error("n_splits > n_groups should error")
	}
}

func TestGroupKFoldTooFew(t *testing.T) {
	_, err := GroupKFold{NSplits: 1}.Split(4, arr(0, 0, 1, 1))
	if err == nil {
		t.Error("n_splits < 2 should error")
	}
}

// === RepeatedKFold ===

func TestRepeatedKFold(t *testing.T) {
	folds, err := RepeatedKFold(5, 3, 100)
	if err != nil {
		t.Fatal(err)
	}
	if len(folds) != 15 {
		t.Errorf("expected 15 folds (5×3), got %d", len(folds))
	}
}

func TestRepeatedKFoldNoOverlap(t *testing.T) {
	folds, _ := RepeatedKFold(5, 2, 100)
	for _, f := range folds {
		trainSet := make(map[int]bool)
		for _, idx := range f.TrainIdx {
			trainSet[idx] = true
		}
		for _, idx := range f.TestIdx {
			if trainSet[idx] {
				t.Fatal("train/test overlap in repeated fold")
			}
		}
	}
}

// === Edge cases ===

func TestKFoldUneven(t *testing.T) {
	// 11 samples / 3 folds → 4,4,3
	kf := KFold{NSplits: 3}
	folds, _ := kf.Split(11)
	total := 0
	for _, f := range folds {
		total += len(f.TestIdx)
	}
	if total != 11 {
		t.Errorf("uneven split: total test indices should be 11, got %d", total)
	}
}

func TestKFoldShuffle(t *testing.T) {
	kf := KFold{NSplits: 3, Shuffle: true, Seed: 42}
	folds, _ := kf.Split(30)
	if len(folds) != 3 {
		t.Error("shuffle should still produce 3 folds")
	}
}

func TestTrainTestSplitTinyTestSize(t *testing.T) {
	// 3 samples, testSize=0.01 → rounds to 0 → clamped to 1
	result, err := TrainTestSplit(3, TrainTestConfig{TestSize: 0.01, RandomState: 0})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.TestIdx) != 1 {
		t.Errorf("tiny testSize should clamp to 1 test sample, got %d", len(result.TestIdx))
	}
}

func TestStratifiedSplitSmallClass(t *testing.T) {
	// Class 0: 2 samples, Class 1: 8 samples. TestSize=0.1 → class 0 would round to 0 → clamped to 1
	y := make([]float64, 10)
	for i := 2; i < 10; i++ {
		y[i] = 1
	}
	yArr := numgo.NewNDArray([]int{10}, y)
	result, err := TrainTestSplit(10, TrainTestConfig{
		TestSize: 0.1, RandomState: 42, Stratify: yArr,
	})
	if err != nil {
		t.Fatal(err)
	}
	// Should have at least 1 class-0 sample in test
	class0Test := 0
	for _, idx := range result.TestIdx {
		if y[idx] == 0 {
			class0Test++
		}
	}
	if class0Test < 1 {
		t.Error("stratified: small class should have ≥1 test sample")
	}
}

func TestStratifiedSplitLargeTestSize(t *testing.T) {
	// TestSize=0.9 with tiny class → nClassTest could exceed class size → clamped
	y := []float64{0, 1, 1, 1, 1, 1, 1, 1, 1, 1}
	yArr := numgo.NewNDArray([]int{10}, y)
	result, err := TrainTestSplit(10, TrainTestConfig{
		TestSize: 0.9, RandomState: 0, Stratify: yArr,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.TestIdx)+len(result.TrainIdx) != 10 {
		t.Error("total should be 10")
	}
}

func TestStratifiedKFoldShuffle(t *testing.T) {
	y := make([]float64, 20)
	for i := 10; i < 20; i++ {
		y[i] = 1
	}
	yArr := numgo.NewNDArray([]int{20}, y)
	skf := StratifiedKFold{NSplits: 5, Shuffle: true, Seed: 42}
	folds, err := skf.Split(20, yArr)
	if err != nil {
		t.Fatal(err)
	}
	if len(folds) != 5 {
		t.Errorf("expected 5 folds, got %d", len(folds))
	}
}

func TestRepeatedKFoldError(t *testing.T) {
	// nSplits=10 with nSamples=5 → KFold.Split fails
	_, err := RepeatedKFold(10, 2, 5)
	if err == nil {
		t.Error("nSplits > nSamples should propagate error from KFold")
	}
}
