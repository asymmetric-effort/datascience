package base

import (
	"encoding/json"
	"errors"
	"fmt"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// --- Compile-time interface assertions ---

type mockTransformer struct{ fitted bool }

func (m *mockTransformer) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !m.fitted {
		return nil, ErrNotFitted("mockTransformer")
	}
	return X.Copy(), nil
}

var _ Transformer = (*mockTransformer)(nil)

type mockFitTransformer struct {
	fitted       bool
	featureNames []string
}

func (m *mockFitTransformer) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	m.fitted = true
	m.featureNames = make([]string, X.Shape()[1])
	for i := range m.featureNames {
		m.featureNames[i] = fmt.Sprintf("feature_%d", i)
	}
	return nil
}

func (m *mockFitTransformer) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !m.fitted {
		return nil, ErrNotFitted("mockFitTransformer")
	}
	return X.Copy(), nil
}

func (m *mockFitTransformer) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := m.Fit(X, y...); err != nil {
		return nil, err
	}
	return m.Transform(X)
}

func (m *mockFitTransformer) FeatureNamesOut() ([]string, error) {
	if !m.fitted {
		return nil, ErrNotFitted("mockFitTransformer")
	}
	return m.featureNames, nil
}

func (m *mockFitTransformer) MarshalJSON() ([]byte, error) {
	return json.Marshal(map[string]any{"fitted": m.fitted, "features": m.featureNames})
}

func (m *mockFitTransformer) UnmarshalJSON(data []byte) error {
	var v map[string]any
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	m.fitted = v["fitted"].(bool)
	return nil
}

var _ FitTransformer = (*mockFitTransformer)(nil)
var _ FeatureNameProvider = (*mockFitTransformer)(nil)
var _ Serializable = (*mockFitTransformer)(nil)

type mockInverseTransformer struct{ mockFitTransformer }

func (m *mockInverseTransformer) InverseTransform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !m.fitted {
		return nil, ErrNotFitted("mockInverseTransformer")
	}
	return X.Copy(), nil
}

var _ InverseTransformer = (*mockInverseTransformer)(nil)

// --- ErrNotFitted tests ---

func TestErrNotFittedMessage(t *testing.T) {
	err := ErrNotFitted("StandardScaler")
	if err == nil {
		t.Fatal("expected non-nil error")
	}
	msg := err.Error()
	if msg != "StandardScaler: model is not fitted; call Fit() before Transform/Predict" {
		t.Errorf("unexpected message: %s", msg)
	}
}

func TestErrNotFittedIs(t *testing.T) {
	err := ErrNotFitted("TestModel")
	var target *NotFittedError
	if !errors.As(err, &target) {
		t.Fatal("expected errors.As to match NotFittedError")
	}
}

// --- ErrInvalidInput tests ---

func TestErrInvalidInputMessage(t *testing.T) {
	err := ErrInvalidInput("X has 10 rows but y has 5 rows")
	if err == nil {
		t.Fatal("expected non-nil error")
	}
	msg := err.Error()
	if msg != "invalid input: X has 10 rows but y has 5 rows" {
		t.Errorf("unexpected message: %s", msg)
	}
}

func TestErrInvalidInputIs(t *testing.T) {
	err := ErrInvalidInput("bad shape")
	var target *InvalidInputError
	if !errors.As(err, &target) {
		t.Fatal("expected errors.As to match InvalidInputError")
	}
}

// --- IsFitted tests ---

func TestIsFittedFalse(t *testing.T) {
	m := &mockFitTransformer{}
	if IsFitted(m) {
		t.Fatal("expected IsFitted to return false before Fit")
	}
}

func TestIsFittedTrue(t *testing.T) {
	m := &mockFitTransformer{}
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	_ = m.Fit(X)
	if !IsFitted(m) {
		t.Fatal("expected IsFitted to return true after Fit")
	}
}

// --- ValidateArray tests ---

func TestValidateArrayNil(t *testing.T) {
	err := ValidateArray(nil)
	if err == nil {
		t.Fatal("expected error for nil array")
	}
	var target *InvalidInputError
	if !errors.As(err, &target) {
		t.Fatal("expected InvalidInputError")
	}
}

func TestValidateArrayEmpty(t *testing.T) {
	X := numgo.NewNDArray([]int{0, 3}, []float64{})
	err := ValidateArray(X)
	if err == nil {
		t.Fatal("expected error for empty array")
	}
}

func TestValidateArrayValid(t *testing.T) {
	X := numgo.NewNDArray([]int{10, 5}, make([]float64, 50))
	err := ValidateArray(X)
	if err != nil {
		t.Fatalf("expected nil error, got: %v", err)
	}
}

func TestValidateArray1D(t *testing.T) {
	X := numgo.NewNDArray([]int{5}, []float64{1, 2, 3, 4, 5})
	err := ValidateArray(X)
	if err != nil {
		t.Fatalf("expected nil error for 1D array, got: %v", err)
	}
}

// --- Transform before Fit tests ---

func TestTransformBeforeFit(t *testing.T) {
	m := &mockFitTransformer{}
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	_, err := m.Transform(X)
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
	var target *NotFittedError
	if !errors.As(err, &target) {
		t.Fatal("expected NotFittedError type")
	}
}

func TestFitThenTransform(t *testing.T) {
	m := &mockFitTransformer{}
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	if err := m.Fit(X); err != nil {
		t.Fatalf("Fit failed: %v", err)
	}
	result, err := m.Transform(X)
	if err != nil {
		t.Fatalf("Transform failed: %v", err)
	}
	if result == nil {
		t.Fatal("expected non-nil result")
	}
}

func TestFitTransformEquivalence(t *testing.T) {
	m1 := &mockFitTransformer{}
	m2 := &mockFitTransformer{}
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})

	// FitTransform path
	r1, err := m1.FitTransform(X)
	if err != nil {
		t.Fatalf("FitTransform failed: %v", err)
	}

	// Fit + Transform path
	_ = m2.Fit(X)
	r2, err := m2.Transform(X)
	if err != nil {
		t.Fatalf("Transform failed: %v", err)
	}

	// Compare
	d1, d2 := r1.Data(), r2.Data()
	if len(d1) != len(d2) {
		t.Fatalf("length mismatch: %d vs %d", len(d1), len(d2))
	}
	for i := range d1 {
		if d1[i] != d2[i] {
			t.Errorf("data mismatch at %d: %f vs %f", i, d1[i], d2[i])
		}
	}
}

// --- InverseTransform before Fit ---

func TestInverseTransformBeforeFit(t *testing.T) {
	m := &mockInverseTransformer{}
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	_, err := m.InverseTransform(X)
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

// --- FeatureNamesOut tests ---

func TestFeatureNamesBeforeFit(t *testing.T) {
	m := &mockFitTransformer{}
	_, err := m.FeatureNamesOut()
	if err == nil {
		t.Fatal("expected ErrNotFitted")
	}
}

func TestFeatureNamesAfterFit(t *testing.T) {
	m := &mockFitTransformer{}
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	_ = m.Fit(X)
	names, err := m.FeatureNamesOut()
	if err != nil {
		t.Fatalf("FeatureNamesOut failed: %v", err)
	}
	if len(names) != 2 {
		t.Fatalf("expected 2 feature names, got %d", len(names))
	}
	if names[0] != "feature_0" || names[1] != "feature_1" {
		t.Errorf("unexpected names: %v", names)
	}
}

// --- Serializable tests ---

func TestSerializableRoundTrip(t *testing.T) {
	m := &mockFitTransformer{}
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	_ = m.Fit(X)

	data, err := m.MarshalJSON()
	if err != nil {
		t.Fatalf("MarshalJSON failed: %v", err)
	}

	m2 := &mockFitTransformer{}
	if err := m2.UnmarshalJSON(data); err != nil {
		t.Fatalf("UnmarshalJSON failed: %v", err)
	}
	if !m2.fitted {
		t.Fatal("expected fitted=true after deserialization")
	}
}

// --- IsFitted edge case: fitted but Transform returns other error ---

type mockFittedButErrorTransformer struct{ fitted bool }

func (m *mockFittedButErrorTransformer) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	m.fitted = true
	return nil
}

func (m *mockFittedButErrorTransformer) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !m.fitted {
		return nil, ErrNotFitted("mockFittedButError")
	}
	return nil, fmt.Errorf("shape mismatch: expected 5 columns, got %d", X.Shape()[1])
}

func (m *mockFittedButErrorTransformer) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := m.Fit(X, y...); err != nil {
		return nil, err
	}
	return m.Transform(X)
}

func TestIsFittedWithOtherError(t *testing.T) {
	m := &mockFittedButErrorTransformer{}
	X := numgo.NewNDArray([]int{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	_ = m.Fit(X)
	// Transform returns a non-NotFittedError, so IsFitted should return true
	if !IsFitted(m) {
		t.Fatal("expected IsFitted to return true when Transform returns non-NotFittedError")
	}
}

// --- isNotFitted with wrapped error ---

type wrappedError struct {
	msg   string
	inner error
}

func (e *wrappedError) Error() string { return e.msg }
func (e *wrappedError) Unwrap() error { return e.inner }

func TestIsNotFittedWrapped(t *testing.T) {
	inner := ErrNotFitted("inner")
	wrapped := &wrappedError{msg: "outer: not fitted", inner: inner}
	var target *NotFittedError
	// Use errors.As which handles Unwrap chains
	if !errors.As(wrapped, &target) {
		t.Fatal("expected errors.As to find wrapped NotFittedError")
	}
}

func TestIsNotFittedNonNotFittedError(t *testing.T) {
	err := fmt.Errorf("some other error")
	var target *NotFittedError
	if errors.As(err, &target) {
		t.Fatal("expected errors.As to NOT match for non-NotFittedError")
	}
}

func TestIsNotFittedNil(t *testing.T) {
	var target *NotFittedError
	if errors.As(nil, &target) {
		t.Fatal("expected errors.As(nil, ...) to return false")
	}
}

// --- NoCyclicImport: verified by this file compiling ---
