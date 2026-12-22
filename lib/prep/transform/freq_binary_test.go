package transform

import (
	"encoding/json"
	"errors"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// --- Compile-time interface assertions ---

var _ base.FitTransformer = (*FrequencyEncoder)(nil)
var _ base.FeatureNameProvider = (*FrequencyEncoder)(nil)
var _ base.Serializable = (*FrequencyEncoder)(nil)

var _ base.FitTransformer = (*BinaryEncoder)(nil)
var _ base.InverseTransformer = (*BinaryEncoder)(nil)
var _ base.FeatureNameProvider = (*BinaryEncoder)(nil)
var _ base.Serializable = (*BinaryEncoder)(nil)

// ==================== FrequencyEncoder ====================

func TestFrequencyEncoderFit(t *testing.T) {
	e := NewFrequencyEncoder()
	err := e.FitStrings([][]string{{"a", "b", "a", "a", "b"}})
	if err != nil {
		t.Fatal(err)
	}
}

func TestFrequencyEncoderTransform(t *testing.T) {
	e := NewFrequencyEncoder()
	_ = e.FitStrings([][]string{{"a", "b", "a", "a", "b"}})
	Xt, err := e.TransformStrings([][]string{{"a", "b"}})
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	assertNear(t, data[0], 0.6, "a frequency")
	assertNear(t, data[1], 0.4, "b frequency")
}

func TestFrequencyEncoderUnseen(t *testing.T) {
	e := NewFrequencyEncoder()
	_ = e.FitStrings([][]string{{"a", "b"}})
	_, err := e.TransformStrings([][]string{{"c"}})
	if err == nil {
		t.Fatal("expected error for unseen category")
	}
}

func TestFrequencyEncoderUnseenIgnore(t *testing.T) {
	e := NewFrequencyEncoder().WithUnseenAction(UnseenIgnore).WithUnseenValue(0)
	_ = e.FitStrings([][]string{{"a", "b"}})
	Xt, err := e.TransformStrings([][]string{{"c", "a"}})
	if err != nil {
		t.Fatal(err)
	}
	assertNear(t, Xt.Data()[0], 0.0, "unseen → 0")
	assertNear(t, Xt.Data()[1], 0.5, "a → 0.5")
}

func TestFrequencyEncoderMultiColumn(t *testing.T) {
	e := NewFrequencyEncoder()
	_ = e.FitStrings([][]string{{"a", "b", "a"}, {"x", "x", "y"}})
	Xt, err := e.TransformStrings([][]string{{"a", "b"}, {"x", "y"}})
	if err != nil {
		t.Fatal(err)
	}
	if Xt.Shape()[1] != 2 {
		t.Fatalf("expected 2 columns, got %d", Xt.Shape()[1])
	}
	// Col 0: a=2/3, b=1/3. Col 1: x=2/3, y=1/3
	assertNear(t, Xt.Data()[0], 2.0/3.0, "a freq")
	assertNear(t, Xt.Data()[1], 2.0/3.0, "x freq")
}

func TestFrequencyEncoderNotFitted(t *testing.T) {
	e := NewFrequencyEncoder()
	_, err := e.TransformStrings([][]string{{"a"}})
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
	var nfe *base.NotFittedError
	if !errors.As(err, &nfe) {
		t.Fatal("expected NotFittedError")
	}
}

func TestFrequencyEncoderEmptyInput(t *testing.T) {
	e := NewFrequencyEncoder()
	err := e.FitStrings([][]string{})
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestFrequencyEncoderEmptyRows(t *testing.T) {
	e := NewFrequencyEncoder()
	err := e.FitStrings([][]string{{}})
	if err == nil {
		t.Fatal("expected error for empty rows")
	}
}

func TestFrequencyEncoderColumnLengthMismatch(t *testing.T) {
	e := NewFrequencyEncoder()
	err := e.FitStrings([][]string{{"a", "b"}, {"x"}})
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestFrequencyEncoderTransformColumnMismatch(t *testing.T) {
	e := NewFrequencyEncoder()
	_ = e.FitStrings([][]string{{"a", "b"}})
	_, err := e.TransformStrings([][]string{{"a"}, {"b"}})
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestFrequencyEncoderTransformRowMismatch(t *testing.T) {
	e := NewFrequencyEncoder()
	_ = e.FitStrings([][]string{{"a", "b"}, {"x", "y"}})
	_, err := e.TransformStrings([][]string{{"a", "b"}, {"x"}})
	if err == nil {
		t.Fatal("expected error for row length mismatch")
	}
}

func TestFrequencyEncoderNDArray(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 1}, []float64{1, 2, 1, 1})
	e := NewFrequencyEncoder()
	Xt, err := e.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// 1 appears 3 times, 2 appears 1 time → freq(1)=0.75, freq(2)=0.25
	data := Xt.Data()
	assertNear(t, data[0], 0.75, "1 freq")
	assertNear(t, data[1], 0.25, "2 freq")
}

func TestFrequencyEncoderNDArrayNotFitted(t *testing.T) {
	e := NewFrequencyEncoder()
	_, err := e.Transform(numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3}))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestFrequencyEncoderNDArrayNil(t *testing.T) {
	e := NewFrequencyEncoder()
	_, err := e.FitTransform(nil)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestFrequencyEncoderNDArray1D(t *testing.T) {
	e := NewFrequencyEncoder()
	err := e.Fit(numgo.NewNDArray([]int{3}, []float64{1, 2, 3}))
	if err == nil {
		t.Fatal("expected error for 1D")
	}
}

func TestFrequencyEncoderTransformNDArrayNil(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	e := NewFrequencyEncoder()
	_ = e.Fit(X)
	_, err := e.Transform(nil)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestFrequencyEncoderTransformNDArrayShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	e := NewFrequencyEncoder()
	_ = e.Fit(X)
	_, err := e.Transform(numgo.NewNDArray([]int{2, 2}, []float64{1, 2, 3, 4}))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestFrequencyEncoderSerialization(t *testing.T) {
	e := NewFrequencyEncoder()
	_ = e.FitStrings([][]string{{"a", "b", "a"}})
	data, _ := e.MarshalJSON()
	e2 := &FrequencyEncoder{}
	_ = e2.UnmarshalJSON(data)
	r1, _ := e.TransformStrings([][]string{{"a", "b"}})
	r2, _ := e2.TransformStrings([][]string{{"a", "b"}})
	for i := range r1.Data() {
		assertNear(t, r1.Data()[i], r2.Data()[i], "freq serial")
	}
}

func TestFrequencyEncoderUnmarshalError(t *testing.T) {
	e := &FrequencyEncoder{}
	err := e.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestFrequencyEncoderJSONValid(t *testing.T) {
	e := NewFrequencyEncoder()
	_ = e.FitStrings([][]string{{"a", "b"}})
	data, _ := e.MarshalJSON()
	var m map[string]any
	if err := json.Unmarshal(data, &m); err != nil {
		t.Fatal("invalid JSON")
	}
}

func TestFrequencyEncoderFeatureNames(t *testing.T) {
	e := NewFrequencyEncoder()
	_ = e.FitStrings([][]string{{"a"}, {"b"}})
	names, err := e.FeatureNamesOut()
	if err != nil {
		t.Fatal(err)
	}
	if len(names) != 2 {
		t.Fatalf("expected 2 names, got %d", len(names))
	}
}

func TestFrequencyEncoderFeatureNamesNotFitted(t *testing.T) {
	e := NewFrequencyEncoder()
	_, err := e.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestFrequencyEncoderInputNotMutated(t *testing.T) {
	data := []float64{1, 2, 1}
	X := numgo.NewNDArray([]int{3, 1}, data)
	orig := make([]float64, len(data))
	copy(orig, X.Data())
	e := NewFrequencyEncoder()
	_, _ = e.FitTransform(X)
	for i, v := range X.Data() {
		if v != orig[i] {
			t.Fatalf("mutated at %d", i)
		}
	}
}

// ==================== BinaryEncoder ====================

func TestBinaryEncoder4Categories(t *testing.T) {
	e := NewBinaryEncoder()
	_ = e.FitStrings([][]string{{"a", "b", "c", "d"}})
	Xt, err := e.TransformStrings([][]string{{"a", "b", "c", "d"}})
	if err != nil {
		t.Fatal(err)
	}
	// 4 categories → ceil(log2(4)) = 2 binary columns
	if Xt.Shape()[1] != 2 {
		t.Fatalf("expected 2 binary columns, got %d", Xt.Shape()[1])
	}
	data := Xt.Data()
	// a=0 (00), b=1 (01), c=2 (10), d=3 (11)
	assertNear(t, data[0], 0, "a bit0")
	assertNear(t, data[1], 0, "a bit1")
	assertNear(t, data[2], 0, "b bit0")
	assertNear(t, data[3], 1, "b bit1")
	assertNear(t, data[4], 1, "c bit0")
	assertNear(t, data[5], 0, "c bit1")
	assertNear(t, data[6], 1, "d bit0")
	assertNear(t, data[7], 1, "d bit1")
}

func TestBinaryEncoder5Categories(t *testing.T) {
	e := NewBinaryEncoder()
	_ = e.FitStrings([][]string{{"a", "b", "c", "d", "e"}})
	Xt, err := e.TransformStrings([][]string{{"a", "b", "c", "d", "e"}})
	if err != nil {
		t.Fatal(err)
	}
	// 5 categories → ceil(log2(5)) = 3 binary columns
	if Xt.Shape()[1] != 3 {
		t.Fatalf("expected 3 binary columns, got %d", Xt.Shape()[1])
	}
}

func TestBinaryEncoderInverse(t *testing.T) {
	e := NewBinaryEncoder()
	_ = e.FitStrings([][]string{{"a", "b", "c", "d"}})
	Xt, _ := e.TransformStrings([][]string{{"a", "b", "c", "d"}})
	cols, err := e.InverseTransformStrings(Xt)
	if err != nil {
		t.Fatal(err)
	}
	expected := []string{"a", "b", "c", "d"}
	for i, v := range cols[0] {
		if v != expected[i] {
			t.Errorf("inverse at %d: got %s, want %s", i, v, expected[i])
		}
	}
}

func TestBinaryEncoderVsOneHot(t *testing.T) {
	// 100 categories: OneHot = 100 columns, Binary = ceil(log2(100)) = 7 columns
	cats := make([]string, 100)
	for i := range cats {
		cats[i] = "cat_" + itoa(i)
	}
	e := NewBinaryEncoder()
	_ = e.FitStrings([][]string{cats})
	nBits := int(math.Ceil(math.Log2(100)))
	Xt, _ := e.TransformStrings([][]string{cats})
	if Xt.Shape()[1] != nBits {
		t.Fatalf("expected %d binary columns for 100 categories, got %d", nBits, Xt.Shape()[1])
	}
	// Much fewer than 100 (one-hot)
	if Xt.Shape()[1] >= 100 {
		t.Error("binary should use fewer columns than one-hot")
	}
}

func TestBinaryEncoderNotFitted(t *testing.T) {
	e := NewBinaryEncoder()
	_, err := e.TransformStrings([][]string{{"a"}})
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
	var nfe *base.NotFittedError
	if !errors.As(err, &nfe) {
		t.Fatal("expected NotFittedError")
	}
}

func TestBinaryEncoderInverseNotFitted(t *testing.T) {
	e := NewBinaryEncoder()
	_, err := e.InverseTransformStrings(numgo.NewNDArray([]int{1, 2}, []float64{0, 0}))
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestBinaryEncoderUnseen(t *testing.T) {
	e := NewBinaryEncoder()
	_ = e.FitStrings([][]string{{"a", "b"}})
	_, err := e.TransformStrings([][]string{{"c"}})
	if err == nil {
		t.Fatal("expected error for unseen")
	}
}

func TestBinaryEncoderEmptyInput(t *testing.T) {
	e := NewBinaryEncoder()
	err := e.FitStrings([][]string{})
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestBinaryEncoderEmptyRows(t *testing.T) {
	e := NewBinaryEncoder()
	err := e.FitStrings([][]string{{}})
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestBinaryEncoderColumnLengthMismatch(t *testing.T) {
	e := NewBinaryEncoder()
	err := e.FitStrings([][]string{{"a", "b"}, {"x"}})
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestBinaryEncoderTransformColumnMismatch(t *testing.T) {
	e := NewBinaryEncoder()
	_ = e.FitStrings([][]string{{"a", "b"}})
	_, err := e.TransformStrings([][]string{{"a"}, {"b"}})
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestBinaryEncoderInverseShapeMismatch(t *testing.T) {
	e := NewBinaryEncoder()
	_ = e.FitStrings([][]string{{"a", "b"}})
	_, err := e.InverseTransformStrings(numgo.NewNDArray([]int{1, 5}, []float64{0, 0, 0, 0, 0}))
	if err == nil {
		t.Fatal("expected error for shape mismatch")
	}
}

func TestBinaryEncoderInverseNil(t *testing.T) {
	e := NewBinaryEncoder()
	_ = e.FitStrings([][]string{{"a", "b"}})
	_, err := e.InverseTransformStrings(nil)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestBinaryEncoderInverseInvalidCode(t *testing.T) {
	e := NewBinaryEncoder()
	_ = e.FitStrings([][]string{{"a", "b"}}) // 2 cats → 1 bit
	// Binary code "1" maps to index 1 = "b", that's valid
	// But if we had 2 cats and 1 bit, code "1" = b. No invalid possible with 1 bit.
	// Use 3 cats → 2 bits. Code "11" = 3 but only 3 cats (0,1,2) → valid.
	// Use 3 cats: a=0, b=1, c=2. Code 11=3 → out of range.
	e2 := NewBinaryEncoder()
	_ = e2.FitStrings([][]string{{"a", "b", "c"}})        // 3 cats → 2 bits
	bad := numgo.NewNDArray([]int{1, 2}, []float64{1, 1}) // code 3 → out of range
	_, err := e2.InverseTransformStrings(bad)
	if err == nil {
		t.Fatal("expected error for invalid binary code")
	}
}

func TestBinaryEncoderNDArray(t *testing.T) {
	X := numgo.NewNDArray([]int{4, 1}, []float64{1, 2, 3, 4})
	e := NewBinaryEncoder()
	Xt, err := e.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	// 4 categories → 2 bits
	if Xt.Shape()[1] != 2 {
		t.Fatalf("expected 2 columns, got %d", Xt.Shape()[1])
	}
}

func TestBinaryEncoderNDArrayNotFitted(t *testing.T) {
	e := NewBinaryEncoder()
	_, err := e.Transform(numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3}))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestBinaryEncoderNDArrayNil(t *testing.T) {
	e := NewBinaryEncoder()
	_, err := e.FitTransform(nil)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestBinaryEncoderNDArray1D(t *testing.T) {
	e := NewBinaryEncoder()
	err := e.Fit(numgo.NewNDArray([]int{3}, []float64{1, 2, 3}))
	if err == nil {
		t.Fatal("expected error for 1D")
	}
}

func TestBinaryEncoderTransformNDArrayNil(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	e := NewBinaryEncoder()
	_ = e.Fit(X)
	_, err := e.Transform(nil)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestBinaryEncoderTransformNDArrayShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	e := NewBinaryEncoder()
	_ = e.Fit(X)
	_, err := e.Transform(numgo.NewNDArray([]int{2, 2}, []float64{1, 2, 3, 4}))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestBinaryEncoderInverseNDArray(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{10, 20, 30})
	e := NewBinaryEncoder()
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

func TestBinaryEncoderSerialization(t *testing.T) {
	e := NewBinaryEncoder()
	_ = e.FitStrings([][]string{{"a", "b", "c", "d"}})
	data, _ := e.MarshalJSON()
	e2 := &BinaryEncoder{}
	_ = e2.UnmarshalJSON(data)
	r1, _ := e.TransformStrings([][]string{{"a", "c"}})
	r2, _ := e2.TransformStrings([][]string{{"a", "c"}})
	for i := range r1.Data() {
		assertNear(t, r1.Data()[i], r2.Data()[i], "binary serial")
	}
}

func TestBinaryEncoderUnmarshalError(t *testing.T) {
	e := &BinaryEncoder{}
	err := e.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestBinaryEncoderJSONValid(t *testing.T) {
	e := NewBinaryEncoder()
	_ = e.FitStrings([][]string{{"a", "b"}})
	data, _ := e.MarshalJSON()
	var m map[string]any
	if err := json.Unmarshal(data, &m); err != nil {
		t.Fatal("invalid JSON")
	}
}

func TestBinaryEncoderFeatureNames(t *testing.T) {
	e := NewBinaryEncoder()
	_ = e.FitStrings([][]string{{"a", "b", "c", "d"}})
	names, err := e.FeatureNamesOut()
	if err != nil {
		t.Fatal(err)
	}
	if len(names) != 2 {
		t.Fatalf("expected 2 names, got %d", len(names))
	}
	if names[0] != "x0_bit0" || names[1] != "x0_bit1" {
		t.Errorf("unexpected names: %v", names)
	}
}

func TestBinaryEncoderFeatureNamesNotFitted(t *testing.T) {
	e := NewBinaryEncoder()
	_, err := e.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestBinaryEncoderInputNotMutated(t *testing.T) {
	data := []float64{1, 2, 3}
	X := numgo.NewNDArray([]int{3, 1}, data)
	orig := make([]float64, len(data))
	copy(orig, X.Data())
	e := NewBinaryEncoder()
	_, _ = e.FitTransform(X)
	for i, v := range X.Data() {
		if v != orig[i] {
			t.Fatalf("mutated at %d", i)
		}
	}
}

func TestBinaryEncoderSingleCategory(t *testing.T) {
	e := NewBinaryEncoder()
	_ = e.FitStrings([][]string{{"a", "a", "a"}})
	Xt, err := e.TransformStrings([][]string{{"a"}})
	if err != nil {
		t.Fatal(err)
	}
	// 1 category → 1 bit, always 0
	if Xt.Shape()[1] != 1 {
		t.Fatalf("expected 1 column, got %d", Xt.Shape()[1])
	}
	assertNear(t, Xt.Data()[0], 0, "single category → 0")
}

func TestBinaryEncoderInverseNDArrayError(t *testing.T) {
	e := NewBinaryEncoder()
	_ = e.FitStrings([][]string{{"a", "b", "c"}})         // 3 cats → 2 bits
	bad := numgo.NewNDArray([]int{1, 2}, []float64{1, 1}) // code 3 → out of range
	_, err := e.InverseTransform(bad)
	if err == nil {
		t.Fatal("expected error for invalid code via NDArray")
	}
}
