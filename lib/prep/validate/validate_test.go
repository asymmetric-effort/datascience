package validate

import (
	"fmt"
	"math"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/tabgo"
)

// --- Compile-time interface assertions ---

var _ base.Serializable = (*SchemaValidator)(nil)
var _ base.Serializable = (*RangeChecker)(nil)
var _ base.Serializable = (*CardinalityGuard)(nil)

// ==================== SchemaValidator ====================

func TestSchemaValidatorPass(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"age":  tabgo.NewSeries("age", []any{25.0, 30.0, 35.0}),
		"name": tabgo.NewSeries("name", []any{"alice", "bob", "carol"}),
	})
	sv := NewSchemaValidator([]ColumnSchema{
		{Name: "age", Dtype: "float64", Nullable: true},
		{Name: "name", Dtype: "string", Nullable: true},
	})
	errs := sv.Validate(df)
	if len(errs) != 0 {
		t.Errorf("expected 0 errors, got %d: %v", len(errs), errs)
	}
}

func TestSchemaValidatorMissingColumn(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"age": tabgo.NewSeries("age", []any{25.0}),
	})
	sv := NewSchemaValidator([]ColumnSchema{
		{Name: "age", Dtype: "float64"},
		{Name: "name", Dtype: "string"},
	})
	errs := sv.Validate(df)
	if len(errs) != 1 {
		t.Fatalf("expected 1 error, got %d", len(errs))
	}
	if errs[0].Column != "name" {
		t.Errorf("expected error for 'name', got '%s'", errs[0].Column)
	}
	if errs[0].Description != "column missing from DataFrame" {
		t.Errorf("unexpected description: %s", errs[0].Description)
	}
}

func TestSchemaValidatorWrongDtype(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"age": tabgo.NewSeries("age", []any{"twenty-five"}), // string, not float64
	})
	sv := NewSchemaValidator([]ColumnSchema{
		{Name: "age", Dtype: "float64"},
	})
	errs := sv.Validate(df)
	if len(errs) != 1 {
		t.Fatalf("expected 1 error, got %d", len(errs))
	}
	if errs[0].Column != "age" {
		t.Errorf("expected error for 'age'")
	}
}

func TestSchemaValidatorNullable(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"age": tabgo.NewSeries("age", []any{25.0, nil, 35.0}),
	})
	sv := NewSchemaValidator([]ColumnSchema{
		{Name: "age", Dtype: "float64", Nullable: false},
	})
	errs := sv.Validate(df)
	if len(errs) != 1 {
		t.Fatalf("expected 1 error for nil value, got %d", len(errs))
	}
	if errs[0].Row != 1 {
		t.Errorf("expected error at row 1, got row %d", errs[0].Row)
	}
}

func TestSchemaValidatorNullableNaN(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"age": tabgo.NewSeries("age", []any{25.0, math.NaN(), 35.0}),
	})
	sv := NewSchemaValidator([]ColumnSchema{
		{Name: "age", Dtype: "float64", Nullable: false},
	})
	errs := sv.Validate(df)
	if len(errs) != 1 {
		t.Fatalf("expected 1 error for NaN value, got %d", len(errs))
	}
}

func TestSchemaValidatorMultipleErrors(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"age": tabgo.NewSeries("age", []any{"not_a_number"}),
	})
	sv := NewSchemaValidator([]ColumnSchema{
		{Name: "age", Dtype: "float64"},
		{Name: "name", Dtype: "string"},
		{Name: "email", Dtype: "string"},
	})
	errs := sv.Validate(df)
	// 1 wrong dtype + 2 missing columns = 3 errors
	if len(errs) != 3 {
		t.Fatalf("expected 3 errors, got %d: %v", len(errs), errs)
	}
}

func TestSchemaValidatorNilDF(t *testing.T) {
	sv := NewSchemaValidator([]ColumnSchema{{Name: "x"}})
	errs := sv.Validate(nil)
	if len(errs) != 1 {
		t.Fatal("expected error for nil DataFrame")
	}
}

func TestSchemaValidatorNoDtypeCheck(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"x": tabgo.NewSeries("x", []any{"anything"}),
	})
	sv := NewSchemaValidator([]ColumnSchema{
		{Name: "x", Dtype: ""}, // any dtype
	})
	errs := sv.Validate(df)
	if len(errs) != 0 {
		t.Errorf("expected 0 errors with empty dtype, got %d", len(errs))
	}
}

func TestSchemaValidatorAllNil(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"x": tabgo.NewSeries("x", []any{nil, nil}),
	})
	sv := NewSchemaValidator([]ColumnSchema{
		{Name: "x", Dtype: "float64", Nullable: true},
	})
	errs := sv.Validate(df)
	// dtype inferred as "unknown" since all nil → dtype mismatch (1 error)
	// Nullable: true → no null errors
	if len(errs) != 1 {
		t.Fatalf("expected 1 dtype error, got %d: %v", len(errs), errs)
	}
}

func TestSchemaValidatorIntDtype(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"x": tabgo.NewSeries("x", []any{1, 2, 3}),
	})
	sv := NewSchemaValidator([]ColumnSchema{
		{Name: "x", Dtype: "int"},
	})
	errs := sv.Validate(df)
	if len(errs) != 0 {
		t.Errorf("expected 0 errors for int dtype, got %d", len(errs))
	}
}

func TestSchemaValidatorBoolDtype(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"x": tabgo.NewSeries("x", []any{true, false}),
	})
	sv := NewSchemaValidator([]ColumnSchema{
		{Name: "x", Dtype: "bool"},
	})
	errs := sv.Validate(df)
	if len(errs) != 0 {
		t.Errorf("expected 0 errors for bool dtype, got %d", len(errs))
	}
}

// ==================== RangeChecker ====================

func TestRangeCheckerPass(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"age": tabgo.NewSeries("age", []any{18.0, 25.0, 65.0}),
	})
	rc := NewRangeChecker([]RangeSpec{
		{Column: "age", Min: 0, Max: 120},
	})
	errs := rc.Validate(df)
	if len(errs) != 0 {
		t.Errorf("expected 0 errors, got %d", len(errs))
	}
}

func TestRangeCheckerOutOfRange(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"age": tabgo.NewSeries("age", []any{18.0, 150.0, 65.0}),
	})
	rc := NewRangeChecker([]RangeSpec{
		{Column: "age", Min: 0, Max: 120},
	})
	errs := rc.Validate(df)
	if len(errs) != 1 {
		t.Fatalf("expected 1 error, got %d", len(errs))
	}
	if errs[0].Row != 1 {
		t.Errorf("expected error at row 1, got row %d", errs[0].Row)
	}
}

func TestRangeCheckerBelowMin(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"temp": tabgo.NewSeries("temp", []any{-50.0, 20.0, 30.0}),
	})
	rc := NewRangeChecker([]RangeSpec{
		{Column: "temp", Min: -40, Max: 60},
	})
	errs := rc.Validate(df)
	if len(errs) != 1 {
		t.Fatalf("expected 1 error, got %d", len(errs))
	}
	if errs[0].Row != 0 {
		t.Errorf("expected error at row 0")
	}
}

func TestRangeCheckerMultiColumn(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"age":    tabgo.NewSeries("age", []any{25.0, 150.0}),
		"salary": tabgo.NewSeries("salary", []any{50000.0, -1000.0}),
	})
	rc := NewRangeChecker([]RangeSpec{
		{Column: "age", Min: 0, Max: 120},
		{Column: "salary", Min: 0, Max: 1000000},
	})
	errs := rc.Validate(df)
	if len(errs) != 2 {
		t.Fatalf("expected 2 errors, got %d", len(errs))
	}
}

func TestRangeCheckerNilDF(t *testing.T) {
	rc := NewRangeChecker([]RangeSpec{{Column: "x", Min: 0, Max: 1}})
	errs := rc.Validate(nil)
	if len(errs) != 1 {
		t.Fatal("expected error for nil")
	}
}

func TestRangeCheckerMissingColumn(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"x": tabgo.NewSeries("x", []any{1.0}),
	})
	rc := NewRangeChecker([]RangeSpec{
		{Column: "missing", Min: 0, Max: 1},
	})
	errs := rc.Validate(df)
	if len(errs) != 1 {
		t.Fatalf("expected 1 error, got %d", len(errs))
	}
}

func TestRangeCheckerNaN(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"x": tabgo.NewSeries("x", []any{1.0, math.NaN(), 3.0}),
	})
	rc := NewRangeChecker([]RangeSpec{
		{Column: "x", Min: 0, Max: 10},
	})
	errs := rc.Validate(df)
	// NaN skipped → 0 errors
	if len(errs) != 0 {
		t.Errorf("expected 0 errors (NaN skipped), got %d", len(errs))
	}
}

// ==================== CardinalityGuard ====================

func TestCardinalityGuardPass(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"color": tabgo.NewSeries("color", []any{"red", "blue", "green", "red", "blue"}),
	})
	cg := NewCardinalityGuard([]CardinalitySpec{
		{Column: "color", MaxCategories: 10},
	})
	errs := cg.Validate(df)
	if len(errs) != 0 {
		t.Errorf("expected 0 errors, got %d", len(errs))
	}
}

func TestCardinalityGuardExceeded(t *testing.T) {
	vals := make([]any, 15)
	for i := range vals {
		vals[i] = "cat_" + fmt.Sprintf("%d", i)
	}
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"color": tabgo.NewSeries("color", vals),
	})
	cg := NewCardinalityGuard([]CardinalitySpec{
		{Column: "color", MaxCategories: 10},
	})
	errs := cg.Validate(df)
	if len(errs) != 1 {
		t.Fatalf("expected 1 error, got %d", len(errs))
	}
}

func TestCardinalityGuardNewCategories(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"color": tabgo.NewSeries("color", []any{"red", "blue", "purple"}),
	})
	cg := NewCardinalityGuard([]CardinalitySpec{
		{Column: "color", KnownCategories: []string{"red", "blue", "green"}},
	})
	errs := cg.Validate(df)
	// "purple" is new → data drift warning
	if len(errs) != 1 {
		t.Fatalf("expected 1 error for new category, got %d", len(errs))
	}
}

func TestCardinalityGuardNilDF(t *testing.T) {
	cg := NewCardinalityGuard([]CardinalitySpec{{Column: "x"}})
	errs := cg.Validate(nil)
	if len(errs) != 1 {
		t.Fatal("expected error for nil")
	}
}

func TestCardinalityGuardMissingColumn(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"x": tabgo.NewSeries("x", []any{1}),
	})
	cg := NewCardinalityGuard([]CardinalitySpec{
		{Column: "missing", MaxCategories: 5},
	})
	errs := cg.Validate(df)
	if len(errs) != 1 {
		t.Fatalf("expected 1 error, got %d", len(errs))
	}
}

// ==================== Structured error tests ====================

func TestValidationErrorString(t *testing.T) {
	e := ValidationError{Column: "age", Row: 5, Description: "out of range"}
	s := e.Error()
	if s != `column "age" row 5: out of range` {
		t.Errorf("unexpected error string: %s", s)
	}
}

func TestValidationErrorStringNoRow(t *testing.T) {
	e := ValidationError{Column: "age", Row: -1, Description: "missing"}
	s := e.Error()
	if s != `column "age": missing` {
		t.Errorf("unexpected error string: %s", s)
	}
}

func TestAllNoPanic(t *testing.T) {
	// All validators should return errors, never panic
	sv := NewSchemaValidator([]ColumnSchema{{Name: "x", Dtype: "float64", Nullable: false}})
	rc := NewRangeChecker([]RangeSpec{{Column: "x", Min: 0, Max: 1}})
	cg := NewCardinalityGuard([]CardinalitySpec{{Column: "x", MaxCategories: 1}})

	// nil DataFrame
	_ = sv.Validate(nil)
	_ = rc.Validate(nil)
	_ = cg.Validate(nil)

	// empty DataFrame
	emptyDF := tabgo.NewDataFrame(map[string]*tabgo.Series{})
	_ = sv.Validate(emptyDF)
	_ = rc.Validate(emptyDF)
	_ = cg.Validate(emptyDF)
}

func TestSchemaValidatorUnknownDtype(t *testing.T) {
	// Use a type that's not float64/int/string/bool
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"x": tabgo.NewSeries("x", []any{[]byte{1, 2, 3}}),
	})
	sv := NewSchemaValidator([]ColumnSchema{
		{Name: "x", Dtype: "float64", Nullable: true},
	})
	errs := sv.Validate(df)
	if len(errs) != 1 {
		t.Fatalf("expected 1 dtype error, got %d", len(errs))
	}
}

func TestEmptyDataFrame(t *testing.T) {
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"x": tabgo.NewSeries("x", []any{}),
	})
	sv := NewSchemaValidator([]ColumnSchema{{Name: "x", Dtype: "float64"}})
	errs := sv.Validate(df)
	// Empty column → dtype is "unknown" → mismatch
	// But we also check: does it panic? No.
	_ = errs

	rc := NewRangeChecker([]RangeSpec{{Column: "x", Min: 0, Max: 1}})
	_ = rc.Validate(df)

	cg := NewCardinalityGuard([]CardinalitySpec{{Column: "x", MaxCategories: 5}})
	_ = cg.Validate(df)
}

// ==================== Serialization round-trip tests ====================

func TestSchemaValidatorSerialization(t *testing.T) {
	sv := NewSchemaValidator([]ColumnSchema{
		{Name: "age", Dtype: "float64", Nullable: false},
		{Name: "name", Dtype: "string", Nullable: true},
	})
	data, err := sv.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}
	sv2 := &SchemaValidator{}
	if err := sv2.UnmarshalJSON(data); err != nil {
		t.Fatal(err)
	}
	if len(sv2.Columns) != 2 {
		t.Fatalf("expected 2 columns, got %d", len(sv2.Columns))
	}
	if sv2.Columns[0].Name != "age" || sv2.Columns[0].Dtype != "float64" || sv2.Columns[0].Nullable != false {
		t.Errorf("column 0 mismatch: %+v", sv2.Columns[0])
	}
	if sv2.Columns[1].Name != "name" || sv2.Columns[1].Dtype != "string" || sv2.Columns[1].Nullable != true {
		t.Errorf("column 1 mismatch: %+v", sv2.Columns[1])
	}

	// Validate produces same results
	df := tabgo.NewDataFrame(map[string]*tabgo.Series{
		"age": tabgo.NewSeries("age", []any{25.0}),
	})
	errs1 := sv.Validate(df)
	errs2 := sv2.Validate(df)
	if len(errs1) != len(errs2) {
		t.Errorf("validation error count mismatch: %d vs %d", len(errs1), len(errs2))
	}
}

func TestRangeCheckerSerialization(t *testing.T) {
	rc := NewRangeChecker([]RangeSpec{
		{Column: "age", Min: 0, Max: 120},
		{Column: "salary", Min: 0, Max: 1000000},
	})
	data, err := rc.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}
	rc2 := &RangeChecker{}
	if err := rc2.UnmarshalJSON(data); err != nil {
		t.Fatal(err)
	}
	if len(rc2.Ranges) != 2 {
		t.Fatalf("expected 2 ranges, got %d", len(rc2.Ranges))
	}
	if rc2.Ranges[0].Column != "age" || rc2.Ranges[0].Min != 0 || rc2.Ranges[0].Max != 120 {
		t.Errorf("range 0 mismatch: %+v", rc2.Ranges[0])
	}
}

func TestCardinalityGuardSerialization(t *testing.T) {
	cg := NewCardinalityGuard([]CardinalitySpec{
		{Column: "color", MaxCategories: 10, KnownCategories: []string{"red", "blue", "green"}},
	})
	data, err := cg.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}
	cg2 := &CardinalityGuard{}
	if err := cg2.UnmarshalJSON(data); err != nil {
		t.Fatal(err)
	}
	if len(cg2.Specs) != 1 {
		t.Fatalf("expected 1 spec, got %d", len(cg2.Specs))
	}
	if cg2.Specs[0].Column != "color" || cg2.Specs[0].MaxCategories != 10 {
		t.Errorf("spec mismatch: %+v", cg2.Specs[0])
	}
	if len(cg2.Specs[0].KnownCategories) != 3 {
		t.Errorf("expected 3 known categories, got %d", len(cg2.Specs[0].KnownCategories))
	}
}

func TestSchemaValidatorUnmarshalError(t *testing.T) {
	sv := &SchemaValidator{}
	err := sv.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestRangeCheckerUnmarshalError(t *testing.T) {
	rc := &RangeChecker{}
	err := rc.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestCardinalityGuardUnmarshalError(t *testing.T) {
	cg := &CardinalityGuard{}
	err := cg.UnmarshalJSON([]byte("invalid"))
	if err == nil {
		t.Fatal("expected error")
	}
}
