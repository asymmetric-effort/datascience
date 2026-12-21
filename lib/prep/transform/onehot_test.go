package transform

import (
	"encoding/json"
	"errors"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// --- Compile-time interface assertions ---

var _ base.FitTransformer = (*OneHotEncoder)(nil)
var _ base.InverseTransformer = (*OneHotEncoder)(nil)
var _ base.FeatureNameProvider = (*OneHotEncoder)(nil)
var _ base.Serializable = (*OneHotEncoder)(nil)

// ==================== Named test plan items ====================

func TestOneHot3Categories(t *testing.T) {
	// Single feature with 3 categories: [0,1,2]
	X := numgo.NewNDArray([]int{3, 1}, []float64{0, 1, 2})
	e := NewOneHotEncoder()
	Xt, err := e.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// Expected: [[1,0,0],[0,1,0],[0,0,1]]
	data := Xt.Data()
	expected := []float64{1, 0, 0, 0, 1, 0, 0, 0, 1}
	if len(data) != len(expected) {
		t.Fatalf("expected %d values, got %d", len(expected), len(data))
	}
	for i := range expected {
		assertNear(t, data[i], expected[i], "3cat at "+itoa(i))
	}
	if Xt.Shape()[1] != 3 {
		t.Fatalf("expected 3 output columns, got %d", Xt.Shape()[1])
	}
}

func TestOneHotDropFirst(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{0, 1, 2})
	e := NewOneHotEncoder().WithDrop(DropFirst)
	Xt, err := e.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// 3 categories, drop first → 2 columns
	if Xt.Shape()[1] != 2 {
		t.Fatalf("expected 2 output columns, got %d", Xt.Shape()[1])
	}
	data := Xt.Data()
	// Row 0 (cat 0 = dropped): [0, 0]
	assertNear(t, data[0], 0.0, "drop first row0 col0")
	assertNear(t, data[1], 0.0, "drop first row0 col1")
	// Row 1 (cat 1): [1, 0]
	assertNear(t, data[2], 1.0, "drop first row1 col0")
	assertNear(t, data[3], 0.0, "drop first row1 col1")
	// Row 2 (cat 2): [0, 1]
	assertNear(t, data[4], 0.0, "drop first row2 col0")
	assertNear(t, data[5], 1.0, "drop first row2 col1")
}

func TestOneHotDropIfBinary(t *testing.T) {
	// 2 features: col0 has 2 cats (binary), col1 has 3 cats
	X := numgo.NewNDArray([]int{3, 2}, []float64{
		0, 0,
		1, 1,
		0, 2,
	})
	e := NewOneHotEncoder().WithDrop(DropIfBinary)
	Xt, err := e.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// Col0: 2 cats, drop_if_binary → 1 column
	// Col1: 3 cats, drop_if_binary → 3 columns
	// Total: 4 columns
	if Xt.Shape()[1] != 4 {
		t.Fatalf("expected 4 output columns, got %d", Xt.Shape()[1])
	}
}

func TestOneHotInverse(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 1}, []float64{0, 1, 2, 1})
	e := NewOneHotEncoder()
	Xt, _ := e.FitTransform(X)
	Xr, err := e.InverseTransform(Xt)
	if err != nil {
		t.Fatal(err)
	}
	orig := X.Data()
	recovered := Xr.Data()
	for i := range orig {
		assertNear(t, recovered[i], orig[i], "inverse at "+itoa(i))
	}
}

func TestOneHotUnseen(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{0, 1, 2})
	e := NewOneHotEncoder()
	_ = e.Fit(X)
	Xnew := numgo.NewNDArray([]int{1, 1}, []float64{5}) // unseen
	_, err := e.Transform(Xnew)
	if err == nil {
		t.Fatal("expected error for unseen category")
	}
}

func TestOneHotUnseenIgnore(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{0, 1, 2})
	e := NewOneHotEncoder().WithUnseenAction(UnseenIgnore)
	_ = e.Fit(X)
	Xnew := numgo.NewNDArray([]int{2, 1}, []float64{5, 1}) // 5 is unseen
	Xt, err := e.Transform(Xnew)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	// Row 0 (unseen 5): all zeros [0, 0, 0]
	assertNear(t, data[0], 0.0, "unseen col0")
	assertNear(t, data[1], 0.0, "unseen col1")
	assertNear(t, data[2], 0.0, "unseen col2")
	// Row 1 (cat 1): [0, 1, 0]
	assertNear(t, data[3], 0.0, "seen col0")
	assertNear(t, data[4], 1.0, "seen col1")
	assertNear(t, data[5], 0.0, "seen col2")
}

func TestOneHotFeatureNames(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{0, 1, 2})
	e := NewOneHotEncoder().WithFeatureNames([]string{"color"})
	_ = e.Fit(X)
	names, err := e.FeatureNamesOut()
	if err != nil {
		t.Fatal(err)
	}
	// color with categories [0,1,2] → [color_0, color_1, color_2]
	expected := []string{"color_0", "color_1", "color_2"}
	if len(names) != len(expected) {
		t.Fatalf("expected %d names, got %d: %v", len(expected), len(names), names)
	}
	for i := range expected {
		if names[i] != expected[i] {
			t.Errorf("name[%d]: got %s, want %s", i, names[i], expected[i])
		}
	}
}

func TestOneHotMultiColumn(t *testing.T) {
	// 2 categorical features
	X := numgo.NewNDArray([]int{3, 2}, []float64{
		0, 0,
		1, 1,
		2, 0,
	})
	e := NewOneHotEncoder()
	Xt, err := e.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// Col0: 3 cats → 3 columns. Col1: 2 cats → 2 columns. Total: 5
	if Xt.Shape()[1] != 5 {
		t.Fatalf("expected 5 output columns, got %d", Xt.Shape()[1])
	}
}

func TestOneHotRowSums(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 1}, []float64{0, 1, 2, 1})
	e := NewOneHotEncoder()
	Xt, err := e.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	nCols := Xt.Shape()[1]
	for i := 0; i < 4; i++ {
		sum := 0.0
		for j := 0; j < nCols; j++ {
			sum += data[i*nCols+j]
		}
		assertNear(t, sum, 1.0, "row "+itoa(i)+" sum")
	}
}

func TestOneHotRowSumsUnseenIgnore(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{0, 1, 2})
	e := NewOneHotEncoder().WithUnseenAction(UnseenIgnore)
	_ = e.Fit(X)
	Xnew := numgo.NewNDArray([]int{1, 1}, []float64{99})
	Xt, _ := e.Transform(Xnew)
	data := Xt.Data()
	sum := 0.0
	for _, v := range data {
		sum += v
	}
	assertNear(t, sum, 0.0, "unseen-ignore row sum should be 0")
}

func TestOneHotSerialization(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{0, 1, 2})
	e := NewOneHotEncoder().WithDrop(DropFirst).WithFeatureNames([]string{"color"})
	_, _ = e.FitTransform(X)

	data, err := e.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}

	e2 := &OneHotEncoder{}
	if err := e2.UnmarshalJSON(data); err != nil {
		t.Fatal(err)
	}

	Xtest := numgo.NewNDArray([]int{2, 1}, []float64{0, 2})
	r1, _ := e.Transform(Xtest)
	r2, _ := e2.Transform(Xtest)
	d1, d2 := r1.Data(), r2.Data()
	for i := range d1 {
		assertNear(t, d1[i], d2[i], "serialization at "+itoa(i))
	}

	// Feature names should also survive serialization
	n1, _ := e.FeatureNamesOut()
	n2, _ := e2.FeatureNamesOut()
	if len(n1) != len(n2) {
		t.Fatalf("feature names length mismatch: %d vs %d", len(n1), len(n2))
	}
	for i := range n1 {
		if n1[i] != n2[i] {
			t.Errorf("feature name[%d]: %s vs %s", i, n1[i], n2[i])
		}
	}
}

func TestOneHotNotFitted(t *testing.T) {
	e := NewOneHotEncoder()
	X := numgo.NewNDArray([]int{3, 1}, []float64{0, 1, 2})
	_, err := e.Transform(X)
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
	var nfe *base.NotFittedError
	if !errors.As(err, &nfe) {
		t.Fatal("expected NotFittedError type")
	}
}

func TestOneHotInputNotMutated(t *testing.T) {
	data := []float64{0, 1, 2, 1}
	X := numgo.NewNDArray([]int{4, 1}, data)
	origData := make([]float64, len(data))
	copy(origData, X.Data())

	e := NewOneHotEncoder()
	_, _ = e.FitTransform(X)

	for i, v := range X.Data() {
		if v != origData[i] {
			t.Fatalf("input mutated at index %d", i)
		}
	}
}

func TestOneHotSingleCategory(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{0, 0, 0})
	e := NewOneHotEncoder()
	Xt, err := e.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// 1 category → 1 column of all 1s
	if Xt.Shape()[1] != 1 {
		t.Fatalf("expected 1 column, got %d", Xt.Shape()[1])
	}
	for _, v := range Xt.Data() {
		assertNear(t, v, 1.0, "single category should be all 1s")
	}
}

// ==================== Additional coverage tests ====================

func TestOneHotInverseNotFitted(t *testing.T) {
	e := NewOneHotEncoder()
	X := numgo.NewNDArray([]int{1, 3}, []float64{1, 0, 0})
	_, err := e.InverseTransform(X)
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestOneHotFeatureNamesNotFitted(t *testing.T) {
	e := NewOneHotEncoder()
	_, err := e.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestOneHotEmptyInput(t *testing.T) {
	X := numgo.NewNDArray([]int{0, 2}, []float64{})
	e := NewOneHotEncoder()
	err := e.Fit(X)
	if err == nil {
		t.Fatal("expected error for empty input")
	}
}

func TestOneHot1DInput(t *testing.T) {
	X := numgo.NewNDArray([]int{3}, []float64{0, 1, 2})
	e := NewOneHotEncoder()
	err := e.Fit(X)
	if err == nil {
		t.Fatal("expected error for 1D input")
	}
}

func TestOneHotShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{0, 1, 2})
	e := NewOneHotEncoder()
	_ = e.Fit(X)
	Xbad := numgo.NewNDArray([]int{2, 2}, []float64{0, 1, 2, 3})
	_, err := e.Transform(Xbad)
	if err == nil {
		t.Fatal("expected error for shape mismatch")
	}
}

func TestOneHotInverseShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{0, 1, 2})
	e := NewOneHotEncoder()
	_ = e.Fit(X)
	Xbad := numgo.NewNDArray([]int{1, 5}, []float64{1, 0, 0, 0, 0})
	_, err := e.InverseTransform(Xbad)
	if err == nil {
		t.Fatal("expected error for inverse shape mismatch")
	}
}

func TestOneHotTransformNil(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{0, 1, 2})
	e := NewOneHotEncoder()
	_ = e.Fit(X)
	_, err := e.Transform(nil)
	if err == nil {
		t.Fatal("expected error for nil")
	}
}

func TestOneHotInverseNil(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{0, 1, 2})
	e := NewOneHotEncoder()
	_ = e.Fit(X)
	_, err := e.InverseTransform(nil)
	if err == nil {
		t.Fatal("expected error for nil")
	}
}

func TestOneHotFitTransformError(t *testing.T) {
	e := NewOneHotEncoder()
	_, err := e.FitTransform(nil)
	if err == nil {
		t.Fatal("expected error for nil")
	}
}

func TestOneHotUnmarshalError(t *testing.T) {
	e := &OneHotEncoder{}
	err := e.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestOneHotJSONValid(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{0, 1, 2})
	e := NewOneHotEncoder()
	_ = e.Fit(X)
	data, _ := e.MarshalJSON()
	var v map[string]any
	if err := json.Unmarshal(data, &v); err != nil {
		t.Fatal("invalid JSON")
	}
}

func TestOneHotFeatureNamesDefault(t *testing.T) {
	// No WithFeatureNames — should use x0, x1 prefix
	X := numgo.NewNDArray([]int{3, 1}, []float64{0, 1, 2})
	e := NewOneHotEncoder()
	_ = e.Fit(X)
	names, _ := e.FeatureNamesOut()
	if names[0] != "x0_0" || names[1] != "x0_1" || names[2] != "x0_2" {
		t.Errorf("unexpected default names: %v", names)
	}
}

func TestOneHotFeatureNamesDropFirst(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{0, 1, 2})
	e := NewOneHotEncoder().WithDrop(DropFirst).WithFeatureNames([]string{"color"})
	_ = e.Fit(X)
	names, _ := e.FeatureNamesOut()
	// Drop first → only categories 1 and 2
	if len(names) != 2 {
		t.Fatalf("expected 2 names with DropFirst, got %d: %v", len(names), names)
	}
	if names[0] != "color_1" || names[1] != "color_2" {
		t.Errorf("unexpected names: %v", names)
	}
}

func TestOneHotFeatureNamesDropIfBinary(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{
		0, 0,
		1, 1,
		0, 2,
	})
	e := NewOneHotEncoder().WithDrop(DropIfBinary).WithFeatureNames([]string{"binary", "multi"})
	_ = e.Fit(X)
	names, _ := e.FeatureNamesOut()
	// binary: 2 cats, drop_if_binary → 1 name: "binary_1"
	// multi: 3 cats, keep all → 3 names: "multi_0", "multi_1", "multi_2"
	if len(names) != 4 {
		t.Fatalf("expected 4 names, got %d: %v", len(names), names)
	}
	if names[0] != "binary_1" {
		t.Errorf("expected binary_1, got %s", names[0])
	}
}

func TestOneHotInverseDropFirst(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{0, 1, 2})
	e := NewOneHotEncoder().WithDrop(DropFirst)
	Xt, _ := e.FitTransform(X)
	Xr, err := e.InverseTransform(Xt)
	if err != nil {
		t.Fatal(err)
	}
	orig := X.Data()
	recovered := Xr.Data()
	for i := range orig {
		assertNear(t, recovered[i], orig[i], "DropFirst inverse at "+itoa(i))
	}
}

func TestOneHotInverseDropIfBinary(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{0, 1, 0})
	e := NewOneHotEncoder().WithDrop(DropIfBinary)
	Xt, _ := e.FitTransform(X)
	Xr, err := e.InverseTransform(Xt)
	if err != nil {
		t.Fatal(err)
	}
	orig := X.Data()
	recovered := Xr.Data()
	for i := range orig {
		assertNear(t, recovered[i], orig[i], "DropIfBinary inverse at "+itoa(i))
	}
}

func TestOneHotInverseDropIfBinaryMultiCat(t *testing.T) {
	// 2 features: col0 binary (2 cats), col1 non-binary (3 cats)
	X := numgo.NewNDArray([]int{3, 2}, []float64{
		0, 0,
		1, 1,
		0, 2,
	})
	e := NewOneHotEncoder().WithDrop(DropIfBinary)
	Xt, _ := e.FitTransform(X)
	Xr, err := e.InverseTransform(Xt)
	if err != nil {
		t.Fatal(err)
	}
	orig := X.Data()
	recovered := Xr.Data()
	for i := range orig {
		assertNear(t, recovered[i], orig[i], "DropIfBinary multi inverse at "+itoa(i))
	}
}

func TestOneHotInverseAllZerosDropNone(t *testing.T) {
	// All-zeros row in DropNone mode (unseen-ignore case)
	X := numgo.NewNDArray([]int{3, 1}, []float64{0, 1, 2})
	e := NewOneHotEncoder().WithUnseenAction(UnseenIgnore)
	_ = e.Fit(X)
	// Create a manually crafted all-zeros row
	encoded := numgo.NewNDArray([]int{2, 3}, []float64{
		0, 0, 0, // all zeros → should default to first category
		0, 1, 0, // cat 1
	})
	Xr, err := e.InverseTransform(encoded)
	if err != nil {
		t.Fatal(err)
	}
	data := Xr.Data()
	assertNear(t, data[0], 0.0, "all-zeros → first category")
	assertNear(t, data[1], 1.0, "cat 1")
}

func TestOneHotDropFirstSingleCategory(t *testing.T) {
	// Single category with DropFirst → still 1 column (can't drop below 1)
	X := numgo.NewNDArray([]int{3, 1}, []float64{0, 0, 0})
	e := NewOneHotEncoder().WithDrop(DropFirst)
	Xt, err := e.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	if Xt.Shape()[1] != 1 {
		t.Fatalf("expected 1 column for single category with DropFirst, got %d", Xt.Shape()[1])
	}
}
