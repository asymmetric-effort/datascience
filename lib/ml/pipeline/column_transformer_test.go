package pipeline

import (
	"encoding/json"
	"errors"
	"fmt"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/ml/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// --- helpers ---

// ctPassthrough is a no-op transformer for testing.
type ctPassthrough struct{ fitted bool }

func (p *ctPassthrough) Fit(X, _ *numgo.NDArray) error { p.fitted = true; return nil }
func (p *ctPassthrough) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !p.fitted {
		return nil, base.ErrNotFitted
	}
	return X, nil
}
func (p *ctPassthrough) FitTransform(X, y *numgo.NDArray) (*numgo.NDArray, error) {
	_ = p.Fit(X, y)
	return p.Transform(X)
}
func (p *ctPassthrough) GetParams() map[string]any      { return map[string]any{} }
func (p *ctPassthrough) SetParams(map[string]any) error { return nil }

// ctScaling multiplies all values by a factor.
type ctScaling struct {
	factor float64
	fitted bool
}

func (s *ctScaling) Fit(X, _ *numgo.NDArray) error { s.fitted = true; return nil }
func (s *ctScaling) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !s.fitted {
		return nil, base.ErrNotFitted
	}
	d := X.Data()
	out := make([]float64, len(d))
	for i, v := range d {
		out[i] = v * s.factor
	}
	return numgo.NewNDArray(X.Shape(), out), nil
}
func (s *ctScaling) FitTransform(X, y *numgo.NDArray) (*numgo.NDArray, error) {
	_ = s.Fit(X, y)
	return s.Transform(X)
}
func (s *ctScaling) GetParams() map[string]any      { return map[string]any{"factor": s.factor} }
func (s *ctScaling) SetParams(map[string]any) error { return nil }

// ctNotTransformer implements Estimator but not Transformer.
type ctNotTransformer struct{}

func (n *ctNotTransformer) Fit(X, y *numgo.NDArray) error  { return nil }
func (n *ctNotTransformer) GetParams() map[string]any      { return nil }
func (n *ctNotTransformer) SetParams(map[string]any) error { return nil }

// --- tests ---

func makeCTMatrix(rows, cols int) *numgo.NDArray {
	data := make([]float64, rows*cols)
	for i := range data {
		data[i] = float64(i + 1)
	}
	return numgo.NewNDArray([]int{rows, cols}, data)
}

func TestColumnTransformer_NewEmpty(t *testing.T) {
	_, err := NewColumnTransformer(nil)
	if err == nil {
		t.Error("expected error for empty transformers")
	}
}

func TestColumnTransformer_NewNonTransformer(t *testing.T) {
	_, err := NewColumnTransformer([]TransformerSpec{
		{Name: "bad", Transformer: &ctNotTransformer{}, Columns: []int{0}},
	})
	if err == nil {
		t.Error("expected error for non-Transformer estimator")
	}
}

func TestColumnTransformer_NewNoColumns(t *testing.T) {
	_, err := NewColumnTransformer([]TransformerSpec{
		{Name: "t", Transformer: &ctPassthrough{}, Columns: nil},
	})
	if err == nil {
		t.Error("expected error for empty columns")
	}
}

func TestColumnTransformer_FitTransformBasic(t *testing.T) {
	ct, err := NewColumnTransformer([]TransformerSpec{
		{Name: "a", Transformer: &ctPassthrough{}, Columns: []int{0, 1}},
		{Name: "b", Transformer: &ctScaling{factor: 2}, Columns: []int{2}},
	})
	if err != nil {
		t.Fatalf("NewColumnTransformer: %v", err)
	}
	X := makeCTMatrix(3, 3)
	out, err := ct.FitTransform(X, nil)
	if err != nil {
		t.Fatalf("FitTransform: %v", err)
	}
	shape := out.Shape()
	if shape[0] != 3 || shape[1] != 3 {
		t.Errorf("expected (3,3), got %v", shape)
	}
}

func TestColumnTransformer_TransformNotFitted(t *testing.T) {
	ct, _ := NewColumnTransformer([]TransformerSpec{
		{Name: "a", Transformer: &ctPassthrough{}, Columns: []int{0}},
	})
	_, err := ct.Transform(makeCTMatrix(2, 2))
	if !errors.Is(err, base.ErrNotFitted) {
		t.Errorf("expected ErrNotFitted, got %v", err)
	}
}

func TestColumnTransformer_WithRemainder_Passthrough(t *testing.T) {
	ct, _ := NewColumnTransformer([]TransformerSpec{
		{Name: "a", Transformer: &ctPassthrough{}, Columns: []int{0}},
	})
	ct.WithRemainder("passthrough")
	X := makeCTMatrix(3, 3) // 3 cols; spec uses col 0 only; cols 1,2 passed through
	out, err := ct.FitTransform(X, nil)
	if err != nil {
		t.Fatalf("FitTransform: %v", err)
	}
	if out.Shape()[1] != 3 {
		t.Errorf("expected 3 output cols with passthrough, got %d", out.Shape()[1])
	}
}

func TestColumnTransformer_GetSetParams(t *testing.T) {
	ct, _ := NewColumnTransformer([]TransformerSpec{
		{Name: "a", Transformer: &ctPassthrough{}, Columns: []int{0}},
	})
	params := ct.GetParams()
	if params["remainder"] != "drop" {
		t.Errorf("default remainder should be drop, got %v", params["remainder"])
	}
	if err := ct.SetParams(map[string]any{"remainder": "passthrough"}); err != nil {
		t.Errorf("SetParams failed: %v", err)
	}
	if ct.remainder != "passthrough" {
		t.Error("remainder not updated")
	}
}

func TestColumnTransformer_SetParamsInvalid(t *testing.T) {
	ct, _ := NewColumnTransformer([]TransformerSpec{
		{Name: "a", Transformer: &ctPassthrough{}, Columns: []int{0}},
	})
	if err := ct.SetParams(map[string]any{"remainder": "invalid"}); err == nil {
		t.Error("expected error for invalid remainder")
	}
}

func TestColumnTransformer_OutOfRangeColumn(t *testing.T) {
	ct, _ := NewColumnTransformer([]TransformerSpec{
		{Name: "a", Transformer: &ctPassthrough{}, Columns: []int{99}},
	})
	_, err := ct.FitTransform(makeCTMatrix(2, 3), nil)
	if err == nil {
		t.Error("expected error for out-of-range column")
	}
}

func TestColumnTransformer_MarshalUnmarshal(t *testing.T) {
	ct, _ := NewColumnTransformer([]TransformerSpec{
		{Name: "a", Transformer: &ctPassthrough{}, Columns: []int{0}},
	})
	ct.nFeatures = 3
	ct.fitted = true
	data, err := json.Marshal(ct)
	if err != nil {
		t.Fatalf("MarshalJSON: %v", err)
	}
	var ct2 ColumnTransformer
	if err := json.Unmarshal(data, &ct2); err != nil {
		t.Fatalf("UnmarshalJSON: %v", err)
	}
	if ct2.nFeatures != 3 || !ct2.fitted {
		t.Error("state not restored correctly")
	}
}

func TestColumnTransformer_FitThenTransform(t *testing.T) {
	ct, _ := NewColumnTransformer([]TransformerSpec{
		{Name: "scale", Transformer: &ctScaling{factor: 3}, Columns: []int{1}},
	})
	X := makeCTMatrix(2, 2)
	if err := ct.Fit(X, nil); err != nil {
		t.Fatalf("Fit: %v", err)
	}
	out, err := ct.Transform(X)
	if err != nil {
		t.Fatalf("Transform: %v", err)
	}
	// col 1 of X (1-indexed: 2, 4) scaled by 3 => 6, 12
	d := out.Data()
	if d[0] != 6 || d[1] != 12 {
		t.Errorf("unexpected values: %v", d)
	}
}

func TestColumnTransformer_InterfaceAssertions(t *testing.T) {
	ct, _ := NewColumnTransformer([]TransformerSpec{
		{Name: "a", Transformer: &ctPassthrough{}, Columns: []int{0}},
	})
	var _ base.Estimator = ct
	var _ base.Transformer = ct
}

func TestColumnTransformer_Fit1DInput(t *testing.T) {
	ct, _ := NewColumnTransformer([]TransformerSpec{
		{Name: "a", Transformer: &ctPassthrough{}, Columns: []int{0}},
	})
	X1D := numgo.NewNDArray([]int{5}, make([]float64, 5))
	if err := ct.Fit(X1D, nil); err == nil {
		t.Error("expected error for 1D input to Fit")
	}
}

func TestColumnTransformer_Transform1DInput(t *testing.T) {
	ct, _ := NewColumnTransformer([]TransformerSpec{
		{Name: "a", Transformer: &ctPassthrough{}, Columns: []int{0}},
	})
	ct.fitted = true
	ct.nFeatures = 1
	X1D := numgo.NewNDArray([]int{5}, make([]float64, 5))
	if _, err := ct.Transform(X1D); err == nil {
		t.Error("expected error for 1D input to Transform")
	}
}

// delayedErrorTransformer succeeds on FitTransform but fails on Transform.
type delayedErrorTransformer struct {
	callCount int
}

func (d *delayedErrorTransformer) Fit(X, _ *numgo.NDArray) error { return nil }
func (d *delayedErrorTransformer) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	d.callCount++
	if d.callCount > 1 {
		return nil, fmt.Errorf("intentional transform error on second call")
	}
	return X, nil
}
func (d *delayedErrorTransformer) FitTransform(X, y *numgo.NDArray) (*numgo.NDArray, error) {
	return d.Transform(X) // first call succeeds
}
func (d *delayedErrorTransformer) GetParams() map[string]any      { return map[string]any{} }
func (d *delayedErrorTransformer) SetParams(map[string]any) error { return nil }

func TestColumnTransformer_TransformError(t *testing.T) {
	det := &delayedErrorTransformer{}
	ct, _ := NewColumnTransformer([]TransformerSpec{
		{Name: "err", Transformer: det, Columns: []int{0}},
	})
	X := makeCTMatrix(3, 2)
	// Fit calls FitTransform (1st call → succeeds).
	if err := ct.Fit(X, nil); err != nil {
		t.Fatalf("Fit: %v", err)
	}
	// Transform calls Transform directly (2nd call → fails).
	if _, err := ct.Transform(X); err == nil {
		t.Error("expected error from Transform on second call")
	}
}

func TestColumnTransformer_UnmarshalJSON_Empty(t *testing.T) {
	var ct ColumnTransformer
	if err := ct.UnmarshalJSON([]byte(`{"remainder":"passthrough","n_features":4,"fitted":true}`)); err != nil {
		t.Fatalf("UnmarshalJSON: %v", err)
	}
	if ct.remainder != "passthrough" || ct.nFeatures != 4 || !ct.fitted {
		t.Error("state not restored correctly")
	}
}

func TestColumnTransformer_UnmarshalJSON_InvalidJSON(t *testing.T) {
	var ct ColumnTransformer
	err := ct.UnmarshalJSON([]byte(`{bad json`))
	if err == nil {
		t.Error("expected error for invalid JSON")
	}
}

// failingFitTransformer always fails on FitTransform.
type failingFitTransformer struct{ ctPassthrough }

func (f *failingFitTransformer) FitTransform(X, y *numgo.NDArray) (*numgo.NDArray, error) {
	return nil, fmt.Errorf("intentional FitTransform failure")
}

func TestColumnTransformer_FitTransformError(t *testing.T) {
	ct, err := NewColumnTransformer([]TransformerSpec{
		{Name: "fail", Transformer: &failingFitTransformer{}, Columns: []int{0}},
	})
	if err != nil {
		t.Fatalf("NewColumnTransformer: %v", err)
	}
	X := makeCTMatrix(3, 2)
	if err := ct.Fit(X, nil); err == nil {
		t.Error("expected error when FitTransform fails")
	}
}

func TestColumnTransformer_TransformExtractColumnsError(t *testing.T) {
	ct, err := NewColumnTransformer([]TransformerSpec{
		{Name: "a", Transformer: &ctPassthrough{}, Columns: []int{0, 1}},
	})
	if err != nil {
		t.Fatalf("NewColumnTransformer: %v", err)
	}
	// Fit with 3 columns
	X := makeCTMatrix(3, 3)
	if err := ct.Fit(X, nil); err != nil {
		t.Fatalf("Fit: %v", err)
	}
	// Transform with only 1 column — spec asks for columns {0,1} but input has only 1
	XSmall := numgo.NewNDArray([]int{3, 1}, []float64{1, 2, 3})
	if _, err := ct.Transform(XSmall); err == nil {
		t.Error("expected error when Transform input has fewer columns than spec requires")
	}
}

func TestColumnTransformer_FitExtractColumnsError(t *testing.T) {
	// Create transformer with column index that will be out of range for the input
	scaler := &ctPassthrough{}
	ct, err := NewColumnTransformer([]TransformerSpec{
		{Name: "oob", Transformer: scaler, Columns: []int{99}},
	})
	if err != nil {
		t.Fatalf("NewColumnTransformer: %v", err)
	}
	X := makeCTMatrix(3, 2) // only 2 columns, but spec asks for column 99
	if err := ct.Fit(X, nil); err == nil {
		t.Error("expected error when column index is out of range")
	}
}
