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

var _ base.FitTransformer = (*LabelEncoder)(nil)
var _ base.InverseTransformer = (*LabelEncoder)(nil)
var _ base.FeatureNameProvider = (*LabelEncoder)(nil)
var _ base.Serializable = (*LabelEncoder)(nil)

var _ base.FitTransformer = (*OrdinalEncoder)(nil)
var _ base.InverseTransformer = (*OrdinalEncoder)(nil)
var _ base.FeatureNameProvider = (*OrdinalEncoder)(nil)
var _ base.Serializable = (*OrdinalEncoder)(nil)

// ==================== LabelEncoder Tests ====================

func TestLabelEncoderFit(t *testing.T) {
	e := NewLabelEncoder()
	err := e.FitStrings([]string{"cat", "dog", "fish"})
	if err != nil {
		t.Fatal(err)
	}
	classes := e.Classes()
	if len(classes) != 3 {
		t.Fatalf("expected 3 classes, got %d", len(classes))
	}
	// Should be sorted alphabetically
	if classes[0] != "cat" || classes[1] != "dog" || classes[2] != "fish" {
		t.Errorf("unexpected class order: %v", classes)
	}
}

func TestLabelEncoderTransform(t *testing.T) {
	e := NewLabelEncoder()
	_ = e.FitStrings([]string{"cat", "dog", "fish"})
	codes, err := e.TransformStrings([]string{"dog", "cat", "fish", "cat"})
	if err != nil {
		t.Fatal(err)
	}
	// cat=0, dog=1, fish=2
	expected := []int{1, 0, 2, 0}
	for i, c := range codes {
		if c != expected[i] {
			t.Errorf("at %d: got %d, want %d", i, c, expected[i])
		}
	}
}

func TestLabelEncoderInverse(t *testing.T) {
	e := NewLabelEncoder()
	_ = e.FitStrings([]string{"cat", "dog", "fish"})
	labels, err := e.InverseTransformStrings([]int{1, 0, 2})
	if err != nil {
		t.Fatal(err)
	}
	expected := []string{"dog", "cat", "fish"}
	for i, l := range labels {
		if l != expected[i] {
			t.Errorf("at %d: got %s, want %s", i, l, expected[i])
		}
	}
}

func TestLabelEncoderUnseen(t *testing.T) {
	e := NewLabelEncoder()
	_ = e.FitStrings([]string{"cat", "dog"})
	_, err := e.TransformStrings([]string{"bird"})
	if err == nil {
		t.Fatal("expected error for unseen label")
	}
}

func TestLabelEncoderUnseenIgnore(t *testing.T) {
	e := NewLabelEncoder().WithUnseenAction(UnseenIgnore)
	_ = e.FitStrings([]string{"cat", "dog"})
	codes, err := e.TransformStrings([]string{"bird", "cat"})
	if err != nil {
		t.Fatal(err)
	}
	if codes[0] != -1 {
		t.Errorf("expected -1 for unseen, got %d", codes[0])
	}
	if codes[1] != 0 {
		t.Errorf("expected 0 for cat, got %d", codes[1])
	}
}

func TestLabelEncoderDuplicates(t *testing.T) {
	e := NewLabelEncoder()
	_ = e.FitStrings([]string{"a", "b", "a", "b", "a"})
	classes := e.Classes()
	if len(classes) != 2 {
		t.Fatalf("expected 2 unique classes, got %d", len(classes))
	}
}

func TestLabelEncoderNotFitted(t *testing.T) {
	e := NewLabelEncoder()
	_, err := e.TransformStrings([]string{"cat"})
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
	var nfe *base.NotFittedError
	if !errors.As(err, &nfe) {
		t.Fatal("expected NotFittedError type")
	}
}

func TestLabelEncoderInverseNotFitted(t *testing.T) {
	e := NewLabelEncoder()
	_, err := e.InverseTransformStrings([]int{0})
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestLabelEncoderInverseInvalidCode(t *testing.T) {
	e := NewLabelEncoder()
	_ = e.FitStrings([]string{"cat", "dog"})
	_, err := e.InverseTransformStrings([]int{5})
	if err == nil {
		t.Fatal("expected error for invalid code")
	}
}

func TestLabelEncoderInverseNegativeCode(t *testing.T) {
	e := NewLabelEncoder()
	_ = e.FitStrings([]string{"cat", "dog"})
	_, err := e.InverseTransformStrings([]int{-1})
	if err == nil {
		t.Fatal("expected error for negative code")
	}
}

func TestLabelEncoderEmptyInput(t *testing.T) {
	e := NewLabelEncoder()
	err := e.FitStrings([]string{})
	if err == nil {
		t.Fatal("expected error for empty input")
	}
}

func TestLabelEncoderSingleCategory(t *testing.T) {
	e := NewLabelEncoder()
	_ = e.FitStrings([]string{"only"})
	codes, err := e.TransformStrings([]string{"only", "only"})
	if err != nil {
		t.Fatal(err)
	}
	if codes[0] != 0 || codes[1] != 0 {
		t.Errorf("expected all 0s, got %v", codes)
	}
}

func TestLabelEncoderClassesBeforeFit(t *testing.T) {
	e := NewLabelEncoder()
	c := e.Classes()
	if c != nil {
		t.Fatal("expected nil before fit")
	}
}

// --- LabelEncoder NDArray interface tests ---

func TestLabelEncoderFitNDArray(t *testing.T) {
	X := numgo.NewNDArray([]int{4}, []float64{1, 2, 3, 2})
	e := NewLabelEncoder()
	err := e.Fit(X)
	if err != nil {
		t.Fatal(err)
	}
	if len(e.Classes()) != 3 {
		t.Fatalf("expected 3 classes, got %d", len(e.Classes()))
	}
}

func TestLabelEncoderTransformNDArray(t *testing.T) {
	X := numgo.NewNDArray([]int{4}, []float64{1, 2, 3, 2})
	e := NewLabelEncoder()
	Xt, err := e.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	// Values 1,2,3 sorted → "1"=0, "2"=1, "3"=2
	if data[0] != 0 || data[1] != 1 || data[2] != 2 || data[3] != 1 {
		t.Errorf("unexpected codes: %v", data)
	}
}

func TestLabelEncoderInverseNDArray(t *testing.T) {
	X := numgo.NewNDArray([]int{3}, []float64{10, 20, 30})
	e := NewLabelEncoder()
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

func TestLabelEncoderFit2D(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	e := NewLabelEncoder()
	err := e.Fit(X)
	if err == nil {
		t.Fatal("expected error for 2D input")
	}
}

func TestLabelEncoderTransformNotFittedNDArray(t *testing.T) {
	e := NewLabelEncoder()
	X := numgo.NewNDArray([]int{3}, []float64{1, 2, 3})
	_, err := e.Transform(X)
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestLabelEncoderTransformNil(t *testing.T) {
	X := numgo.NewNDArray([]int{3}, []float64{1, 2, 3})
	e := NewLabelEncoder()
	_ = e.Fit(X)
	_, err := e.Transform(nil)
	if err == nil {
		t.Fatal("expected error for nil")
	}
}

func TestLabelEncoderTransform2D(t *testing.T) {
	X := numgo.NewNDArray([]int{3}, []float64{1, 2, 3})
	e := NewLabelEncoder()
	_ = e.Fit(X)
	Xbad := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	_, err := e.Transform(Xbad)
	if err == nil {
		t.Fatal("expected error for 2D transform input")
	}
}

func TestLabelEncoderInverseNotFittedNDArray(t *testing.T) {
	e := NewLabelEncoder()
	X := numgo.NewNDArray([]int{3}, []float64{0, 1, 2})
	_, err := e.InverseTransform(X)
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestLabelEncoderInverseNilNDArray(t *testing.T) {
	X := numgo.NewNDArray([]int{3}, []float64{1, 2, 3})
	e := NewLabelEncoder()
	_ = e.Fit(X)
	_, err := e.InverseTransform(nil)
	if err == nil {
		t.Fatal("expected error for nil")
	}
}

func TestLabelEncoderFitTransformError(t *testing.T) {
	e := NewLabelEncoder()
	_, err := e.FitTransform(nil)
	if err == nil {
		t.Fatal("expected error for nil")
	}
}

func TestLabelEncoderFeatureNames(t *testing.T) {
	e := NewLabelEncoder()
	_ = e.FitStrings([]string{"a", "b"})
	names, err := e.FeatureNamesOut()
	if err != nil {
		t.Fatal(err)
	}
	if len(names) != 1 || names[0] != "encoded" {
		t.Errorf("unexpected names: %v", names)
	}
}

func TestLabelEncoderFeatureNamesNotFitted(t *testing.T) {
	e := NewLabelEncoder()
	_, err := e.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestLabelEncoderSerialization(t *testing.T) {
	e := NewLabelEncoder().WithUnseenAction(UnseenIgnore)
	_ = e.FitStrings([]string{"cat", "dog", "fish"})

	data, err := e.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}

	e2 := &LabelEncoder{}
	if err := e2.UnmarshalJSON(data); err != nil {
		t.Fatal(err)
	}

	codes1, _ := e.TransformStrings([]string{"dog", "fish", "unknown"})
	codes2, _ := e2.TransformStrings([]string{"dog", "fish", "unknown"})
	for i := range codes1 {
		if codes1[i] != codes2[i] {
			t.Errorf("serialization mismatch at %d: %d vs %d", i, codes1[i], codes2[i])
		}
	}
}

func TestLabelEncoderUnmarshalError(t *testing.T) {
	e := &LabelEncoder{}
	err := e.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestLabelEncoderJSONValid(t *testing.T) {
	e := NewLabelEncoder()
	_ = e.FitStrings([]string{"a", "b"})
	data, _ := e.MarshalJSON()
	var v map[string]any
	if err := json.Unmarshal(data, &v); err != nil {
		t.Fatal("invalid JSON")
	}
}

// ==================== OrdinalEncoder Tests ====================

func TestOrdinalEncoderFit(t *testing.T) {
	e := NewOrdinalEncoder()
	err := e.FitStringColumns([][]string{
		{"red", "blue", "red", "green"},
		{"small", "large", "small", "medium"},
	})
	if err != nil {
		t.Fatal(err)
	}
	cats := e.Categories()
	if len(cats) != 2 {
		t.Fatalf("expected 2 column categories, got %d", len(cats))
	}
	// Column 0: blue=0, green=1, red=2 (sorted)
	if cats[0][0] != "blue" || cats[0][1] != "green" || cats[0][2] != "red" {
		t.Errorf("unexpected col 0 categories: %v", cats[0])
	}
}

func TestOrdinalEncoderTransform(t *testing.T) {
	e := NewOrdinalEncoder()
	_ = e.FitStringColumns([][]string{
		{"red", "blue", "green"},
		{"small", "large", "medium"},
	})
	Xt, err := e.TransformStringColumns([][]string{
		{"blue", "red"},
		{"large", "small"},
	})
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	// Col 0: blue=0, green=1, red=2. Col 1: large=0, medium=1, small=2
	assertNear(t, data[0], 0.0, "blue")  // row 0, col 0
	assertNear(t, data[1], 0.0, "large") // row 0, col 1
	assertNear(t, data[2], 2.0, "red")   // row 1, col 0
	assertNear(t, data[3], 2.0, "small") // row 1, col 1
}

func TestOrdinalEncoderInverse(t *testing.T) {
	e := NewOrdinalEncoder()
	_ = e.FitStringColumns([][]string{
		{"red", "blue", "green"},
		{"small", "large", "medium"},
	})
	Xt, _ := e.TransformStringColumns([][]string{
		{"blue", "red", "green"},
		{"large", "small", "medium"},
	})
	cols, err := e.InverseTransformStringColumns(Xt)
	if err != nil {
		t.Fatal(err)
	}
	if cols[0][0] != "blue" || cols[0][1] != "red" || cols[0][2] != "green" {
		t.Errorf("col 0 inverse: %v", cols[0])
	}
	if cols[1][0] != "large" || cols[1][1] != "small" || cols[1][2] != "medium" {
		t.Errorf("col 1 inverse: %v", cols[1])
	}
}

func TestOrdinalEncoderUnseen(t *testing.T) {
	e := NewOrdinalEncoder()
	_ = e.FitStringColumns([][]string{{"red", "blue"}})
	_, err := e.TransformStringColumns([][]string{{"yellow"}})
	if err == nil {
		t.Fatal("expected error for unseen category")
	}
}

func TestOrdinalEncoderUnseenIgnore(t *testing.T) {
	e := NewOrdinalEncoder().WithUnseenAction(UnseenIgnore)
	_ = e.FitStringColumns([][]string{{"red", "blue"}})
	Xt, err := e.TransformStringColumns([][]string{{"yellow", "red"}})
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	assertNear(t, data[0], -1.0, "unseen → -1")
	assertNear(t, data[1], 1.0, "red → 1")
}

func TestOrdinalEncoderNotFitted(t *testing.T) {
	e := NewOrdinalEncoder()
	_, err := e.TransformStringColumns([][]string{{"red"}})
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestOrdinalEncoderInverseNotFitted(t *testing.T) {
	e := NewOrdinalEncoder()
	X := numgo.NewNDArray([]int{1, 1}, []float64{0})
	_, err := e.InverseTransformStringColumns(X)
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestOrdinalEncoderInverseInvalidCode(t *testing.T) {
	e := NewOrdinalEncoder()
	_ = e.FitStringColumns([][]string{{"a", "b"}})
	X := numgo.NewNDArray([]int{1, 1}, []float64{99})
	_, err := e.InverseTransformStringColumns(X)
	if err == nil {
		t.Fatal("expected error for invalid code")
	}
}

func TestOrdinalEncoderInverseShapeMismatch(t *testing.T) {
	e := NewOrdinalEncoder()
	_ = e.FitStringColumns([][]string{{"a"}, {"b"}})
	X := numgo.NewNDArray([]int{1, 3}, []float64{0, 0, 0})
	_, err := e.InverseTransformStringColumns(X)
	if err == nil {
		t.Fatal("expected error for shape mismatch")
	}
}

func TestOrdinalEncoderEmptyColumns(t *testing.T) {
	e := NewOrdinalEncoder()
	err := e.FitStringColumns([][]string{})
	if err == nil {
		t.Fatal("expected error for empty columns")
	}
}

func TestOrdinalEncoderEmptyRows(t *testing.T) {
	e := NewOrdinalEncoder()
	err := e.FitStringColumns([][]string{{}})
	if err == nil {
		t.Fatal("expected error for empty rows")
	}
}

func TestOrdinalEncoderColumnLengthMismatch(t *testing.T) {
	e := NewOrdinalEncoder()
	err := e.FitStringColumns([][]string{{"a", "b"}, {"x"}})
	if err == nil {
		t.Fatal("expected error for mismatched column lengths")
	}
}

func TestOrdinalEncoderTransformColumnCountMismatch(t *testing.T) {
	e := NewOrdinalEncoder()
	_ = e.FitStringColumns([][]string{{"a", "b"}})
	_, err := e.TransformStringColumns([][]string{{"a"}, {"b"}})
	if err == nil {
		t.Fatal("expected error for column count mismatch")
	}
}

func TestOrdinalEncoderTransformColumnLengthMismatch(t *testing.T) {
	e := NewOrdinalEncoder()
	_ = e.FitStringColumns([][]string{{"a", "b"}, {"x", "y"}})
	_, err := e.TransformStringColumns([][]string{{"a", "b"}, {"x"}})
	if err == nil {
		t.Fatal("expected error for column length mismatch")
	}
}

func TestOrdinalEncoderCategoriesBeforeFit(t *testing.T) {
	e := NewOrdinalEncoder()
	c := e.Categories()
	if c != nil {
		t.Fatal("expected nil before fit")
	}
}

// --- OrdinalEncoder NDArray interface tests ---

func TestOrdinalEncoderFitNDArray(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 10, 2, 20, 1, 30})
	e := NewOrdinalEncoder()
	err := e.Fit(X)
	if err != nil {
		t.Fatal(err)
	}
}

func TestOrdinalEncoderTransformNDArray(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 10, 2, 20, 3, 10})
	e := NewOrdinalEncoder()
	Xt, err := e.FitTransform(X)
	if err != nil {
		t.Fatal(err)
	}
	if Xt.Shape()[0] != 3 || Xt.Shape()[1] != 2 {
		t.Fatalf("unexpected shape: %v", Xt.Shape())
	}
}

func TestOrdinalEncoderInverseNDArray(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{10, 20, 30})
	e := NewOrdinalEncoder()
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

func TestOrdinalEncoderFit1D(t *testing.T) {
	X := numgo.NewNDArray([]int{3}, []float64{1, 2, 3})
	e := NewOrdinalEncoder()
	err := e.Fit(X)
	if err == nil {
		t.Fatal("expected error for 1D input")
	}
}

func TestOrdinalEncoderTransformNotFittedNDArray(t *testing.T) {
	e := NewOrdinalEncoder()
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	_, err := e.Transform(X)
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestOrdinalEncoderTransformNilNDArray(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	e := NewOrdinalEncoder()
	_ = e.Fit(X)
	_, err := e.Transform(nil)
	if err == nil {
		t.Fatal("expected error for nil")
	}
}

func TestOrdinalEncoderShapeMismatch(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	e := NewOrdinalEncoder()
	_ = e.Fit(X)
	Xbad := numgo.NewNDArray([]int{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	_, err := e.Transform(Xbad)
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestOrdinalEncoderFitTransformError(t *testing.T) {
	e := NewOrdinalEncoder()
	_, err := e.FitTransform(nil)
	if err == nil {
		t.Fatal("expected error for nil")
	}
}

func TestOrdinalEncoderFeatureNames(t *testing.T) {
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	e := NewOrdinalEncoder()
	_ = e.Fit(X)
	names, err := e.FeatureNamesOut()
	if err != nil {
		t.Fatal(err)
	}
	if len(names) != 2 {
		t.Fatalf("expected 2 names, got %d", len(names))
	}
}

func TestOrdinalEncoderFeatureNamesNotFitted(t *testing.T) {
	e := NewOrdinalEncoder()
	_, err := e.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestOrdinalEncoderSerialization(t *testing.T) {
	e := NewOrdinalEncoder()
	_ = e.FitStringColumns([][]string{{"red", "blue", "green"}})

	data, err := e.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}

	e2 := &OrdinalEncoder{}
	if err := e2.UnmarshalJSON(data); err != nil {
		t.Fatal(err)
	}

	Xt1, _ := e.TransformStringColumns([][]string{{"blue", "red"}})
	Xt2, _ := e2.TransformStringColumns([][]string{{"blue", "red"}})
	d1, d2 := Xt1.Data(), Xt2.Data()
	for i := range d1 {
		assertNear(t, d1[i], d2[i], "serialization at "+itoa(i))
	}
}

func TestOrdinalEncoderUnmarshalError(t *testing.T) {
	e := &OrdinalEncoder{}
	err := e.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestOrdinalEncoderJSONValid(t *testing.T) {
	e := NewOrdinalEncoder()
	_ = e.FitStringColumns([][]string{{"a", "b"}})
	data, _ := e.MarshalJSON()
	var v map[string]any
	if err := json.Unmarshal(data, &v); err != nil {
		t.Fatal("invalid JSON")
	}
}

func TestOrdinalEncoderInverseNilNDArray(t *testing.T) {
	e := NewOrdinalEncoder()
	_ = e.FitStringColumns([][]string{{"a", "b"}})
	_, err := e.InverseTransformStringColumns(nil)
	if err == nil {
		t.Fatal("expected error for nil")
	}
}

// ==================== Utility tests ====================

func TestFormatFloatInteger(t *testing.T) {
	if formatFloat(42.0) != "42" {
		t.Errorf("expected '42', got '%s'", formatFloat(42.0))
	}
}

func TestFormatFloatDecimal(t *testing.T) {
	r := formatFloat(3.14)
	if r != "3.14" {
		t.Errorf("expected '3.14', got '%s'", r)
	}
}

func TestFormatFloatNaN(t *testing.T) {
	if formatFloat(nanVal()) != "NaN" {
		t.Error("expected 'NaN'")
	}
}

func TestFormatFloatInf(t *testing.T) {
	if formatFloat(posInf()) != "+Inf" {
		t.Error("expected '+Inf'")
	}
	if formatFloat(negInf()) != "-Inf" {
		t.Error("expected '-Inf'")
	}
}

func TestParseFloatValid(t *testing.T) {
	assertNear(t, parseFloat("42"), 42.0, "parse 42")
	assertNear(t, parseFloat("3.14"), 3.14, "parse 3.14")
}

func TestParseFloatInvalid(t *testing.T) {
	v := parseFloat("not_a_number")
	if !isNaN(v) {
		t.Errorf("expected NaN for invalid string, got %f", v)
	}
}

// --- use_encoded_value tests ---

func TestLabelEncoderUseEncodedValue(t *testing.T) {
	e := NewLabelEncoder().WithUnseenAction(UnseenUseEncodedValue).WithEncodedValue(99)
	_ = e.FitStrings([]string{"cat", "dog"})
	codes, err := e.TransformStrings([]string{"bird", "cat"})
	if err != nil {
		t.Fatal(err)
	}
	if codes[0] != 99 {
		t.Errorf("expected 99 for unseen, got %d", codes[0])
	}
	if codes[1] != 0 {
		t.Errorf("expected 0 for cat, got %d", codes[1])
	}
}

func TestOrdinalEncoderUseEncodedValue(t *testing.T) {
	e := NewOrdinalEncoder().WithUnseenAction(UnseenUseEncodedValue).WithEncodedValue(-999)
	_ = e.FitStringColumns([][]string{{"red", "blue"}})
	Xt, err := e.TransformStringColumns([][]string{{"yellow", "red"}})
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	assertNear(t, data[0], -999.0, "unseen → encoded_value")
	assertNear(t, data[1], 1.0, "red → 1")
}

func TestLabelEncoderUseEncodedValueNDArray(t *testing.T) {
	// Test use_encoded_value via the NDArray Transform path
	X := numgo.NewNDArray([]int{3}, []float64{1, 2, 3})
	e := NewLabelEncoder().WithUnseenAction(UnseenUseEncodedValue).WithEncodedValue(99)
	_ = e.Fit(X)
	Xnew := numgo.NewNDArray([]int{2}, []float64{1, 999}) // 999 is unseen
	Xt, err := e.Transform(Xnew)
	if err != nil {
		t.Fatal(err)
	}
	data := Xt.Data()
	assertNear(t, data[1], 99.0, "unseen via NDArray → encoded value")
}

func TestLabelEncoderUnseenErrorNDArray(t *testing.T) {
	X := numgo.NewNDArray([]int{3}, []float64{1, 2, 3})
	e := NewLabelEncoder() // default: UnseenError
	_ = e.Fit(X)
	Xbad := numgo.NewNDArray([]int{1}, []float64{999})
	_, err := e.Transform(Xbad)
	if err == nil {
		t.Fatal("expected error for unseen via NDArray Transform")
	}
}

func TestLabelEncoderInverseInvalidCodeNDArray(t *testing.T) {
	X := numgo.NewNDArray([]int{3}, []float64{10, 20, 30})
	e := NewLabelEncoder()
	_ = e.Fit(X)
	Xbad := numgo.NewNDArray([]int{1}, []float64{99}) // invalid code
	_, err := e.InverseTransform(Xbad)
	if err == nil {
		t.Fatal("expected error for invalid code via NDArray")
	}
}

func TestOrdinalEncoderInverseNegativeCode(t *testing.T) {
	e := NewOrdinalEncoder()
	_ = e.FitStringColumns([][]string{{"a", "b", "c"}})
	X := numgo.NewNDArray([]int{1, 1}, []float64{-1})
	_, err := e.InverseTransformStringColumns(X)
	if err == nil {
		t.Fatal("expected error for negative code via StringColumns")
	}
}

func TestOrdinalEncoderInverseNDArrayError(t *testing.T) {
	e := NewOrdinalEncoder()
	_ = e.FitStringColumns([][]string{{"a", "b", "c"}})
	X := numgo.NewNDArray([]int{1, 1}, []float64{-1})
	_, err := e.InverseTransform(X) // through the NDArray path
	if err == nil {
		t.Fatal("expected error for negative code via NDArray InverseTransform")
	}
}

func TestLabelEncoderUseEncodedValueSerialization(t *testing.T) {
	e := NewLabelEncoder().WithUnseenAction(UnseenUseEncodedValue).WithEncodedValue(42)
	_ = e.FitStrings([]string{"a", "b"})

	data, _ := e.MarshalJSON()
	e2 := &LabelEncoder{}
	_ = e2.UnmarshalJSON(data)

	codes, err := e2.TransformStrings([]string{"unknown"})
	if err != nil {
		t.Fatal(err)
	}
	if codes[0] != 42 {
		t.Errorf("expected 42 after deserialization, got %d", codes[0])
	}
}

func nanVal() float64 { return math.NaN() }
func posInf() float64 { return math.Inf(1) }
func negInf() float64 { return math.Inf(-1) }
func isNaN(v float64) bool {
	return math.IsNaN(v)
}
