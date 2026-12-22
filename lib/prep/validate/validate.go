// Package validate provides data validation utilities for checking
// DataFrame schema, value ranges, and categorical cardinality.
package validate

import (
	"encoding/json"
	"fmt"
	"math"

	"github.com/asymmetric-effort/datascience/lib/tabgo"
)

// ValidationError describes a single data validation violation.
type ValidationError struct {
	Column      string // column name
	Row         int    // row index (-1 if not row-specific)
	Description string // human-readable description
}

func (e *ValidationError) Error() string {
	if e.Row >= 0 {
		return fmt.Sprintf("column %q row %d: %s", e.Column, e.Row, e.Description)
	}
	return fmt.Sprintf("column %q: %s", e.Column, e.Description)
}

// ColumnSchema describes expected properties of a single column.
type ColumnSchema struct {
	Name     string `json:"name"`
	Dtype    string `json:"dtype"`    // "float64", "int", "string", "bool", or "" for any
	Nullable bool   `json:"nullable"` // if false, NaN/nil values are a violation
}

// SchemaValidator checks that a DataFrame matches an expected schema.
type SchemaValidator struct {
	Columns []ColumnSchema
}

// NewSchemaValidator creates a new SchemaValidator with the given column schemas.
func NewSchemaValidator(columns []ColumnSchema) *SchemaValidator {
	return &SchemaValidator{Columns: columns}
}

// Validate checks the DataFrame against the schema and returns all violations.
func (s *SchemaValidator) Validate(df *tabgo.DataFrame) []ValidationError {
	var errs []ValidationError

	if df == nil {
		errs = append(errs, ValidationError{Column: "", Row: -1, Description: "DataFrame is nil"})
		return errs
	}

	dfCols := make(map[string]bool)
	for _, c := range df.Columns() {
		dfCols[c] = true
	}

	for _, cs := range s.Columns {
		// Check column exists
		if !dfCols[cs.Name] {
			errs = append(errs, ValidationError{
				Column: cs.Name, Row: -1,
				Description: "column missing from DataFrame",
			})
			continue
		}

		series := df.Column(cs.Name)

		// Check dtype
		if cs.Dtype != "" {
			actualDtype := inferDtype(series)
			if actualDtype != cs.Dtype {
				errs = append(errs, ValidationError{
					Column: cs.Name, Row: -1,
					Description: fmt.Sprintf("expected dtype %q, got %q", cs.Dtype, actualDtype),
				})
			}
		}

		// Check nullable
		if !cs.Nullable {
			vals := series.Values()
			for i, v := range vals {
				if isNullValue(v) {
					errs = append(errs, ValidationError{
						Column: cs.Name, Row: i,
						Description: "non-nullable column contains null/NaN value",
					})
				}
			}
		}
	}

	return errs
}

// inferDtype returns the dtype string for a Series based on its first non-nil value.
func inferDtype(s *tabgo.Series) string {
	for _, v := range s.Values() {
		if v == nil {
			continue
		}
		switch v.(type) {
		case float64:
			return "float64"
		case int:
			return "int"
		case string:
			return "string"
		case bool:
			return "bool"
		default:
			return fmt.Sprintf("%T", v)
		}
	}
	return "unknown"
}

// isNullValue checks if a value is nil or NaN.
func isNullValue(v any) bool {
	if v == nil {
		return true
	}
	if f, ok := v.(float64); ok && math.IsNaN(f) {
		return true
	}
	return false
}

// RangeSpec defines the valid range for a column.
type RangeSpec struct {
	Column string  `json:"column"`
	Min    float64 `json:"min"` // inclusive minimum
	Max    float64 `json:"max"` // inclusive maximum
}

// RangeChecker validates that column values fall within specified bounds.
type RangeChecker struct {
	Ranges []RangeSpec
}

// NewRangeChecker creates a new RangeChecker with the given range specs.
func NewRangeChecker(ranges []RangeSpec) *RangeChecker {
	return &RangeChecker{Ranges: ranges}
}

// Validate checks all configured columns for out-of-range values.
func (r *RangeChecker) Validate(df *tabgo.DataFrame) []ValidationError {
	var errs []ValidationError

	if df == nil {
		errs = append(errs, ValidationError{Column: "", Row: -1, Description: "DataFrame is nil"})
		return errs
	}

	dfCols := make(map[string]bool)
	for _, c := range df.Columns() {
		dfCols[c] = true
	}

	for _, spec := range r.Ranges {
		if !dfCols[spec.Column] {
			errs = append(errs, ValidationError{
				Column: spec.Column, Row: -1,
				Description: "column not found in DataFrame",
			})
			continue
		}
		series := df.Column(spec.Column)

		floats := series.Float64()
		for i, v := range floats {
			if math.IsNaN(v) {
				continue // NaN values skipped (checked by SchemaValidator)
			}
			if v < spec.Min {
				errs = append(errs, ValidationError{
					Column: spec.Column, Row: i,
					Description: fmt.Sprintf("value %g < min %g", v, spec.Min),
				})
			}
			if v > spec.Max {
				errs = append(errs, ValidationError{
					Column: spec.Column, Row: i,
					Description: fmt.Sprintf("value %g > max %g", v, spec.Max),
				})
			}
		}
	}

	return errs
}

// CardinalitySpec defines the expected cardinality for a column.
type CardinalitySpec struct {
	Column          string   `json:"column"`
	MaxCategories   int      `json:"max_categories"`
	KnownCategories []string `json:"known_categories"` // if set, new categories trigger a warning
}

// CardinalityGuard checks that categorical columns don't exceed expected cardinality.
type CardinalityGuard struct {
	Specs []CardinalitySpec
}

// NewCardinalityGuard creates a new CardinalityGuard.
func NewCardinalityGuard(specs []CardinalitySpec) *CardinalityGuard {
	return &CardinalityGuard{Specs: specs}
}

// Validate checks all configured columns for cardinality violations.
func (g *CardinalityGuard) Validate(df *tabgo.DataFrame) []ValidationError {
	var errs []ValidationError

	if df == nil {
		errs = append(errs, ValidationError{Column: "", Row: -1, Description: "DataFrame is nil"})
		return errs
	}

	cgCols := make(map[string]bool)
	for _, c := range df.Columns() {
		cgCols[c] = true
	}

	for _, spec := range g.Specs {
		if !cgCols[spec.Column] {
			errs = append(errs, ValidationError{
				Column: spec.Column, Row: -1,
				Description: "column not found in DataFrame",
			})
			continue
		}
		series := df.Column(spec.Column)

		unique := series.Unique()
		nUnique := len(unique)

		if spec.MaxCategories > 0 && nUnique > spec.MaxCategories {
			errs = append(errs, ValidationError{
				Column: spec.Column, Row: -1,
				Description: fmt.Sprintf("cardinality %d exceeds max %d",
					nUnique, spec.MaxCategories),
			})
		}

		if len(spec.KnownCategories) > 0 {
			known := make(map[string]bool, len(spec.KnownCategories))
			for _, c := range spec.KnownCategories {
				known[c] = true
			}
			for _, u := range unique {
				s := fmt.Sprintf("%v", u)
				if !known[s] {
					errs = append(errs, ValidationError{
						Column: spec.Column, Row: -1,
						Description: fmt.Sprintf("new category %q not in known set (data drift)", s),
					})
				}
			}
		}
	}

	return errs
}

// --- JSON Serialization ---

// MarshalJSON serializes the SchemaValidator.
func (s *SchemaValidator) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Columns []ColumnSchema `json:"columns"`
	}{Columns: s.Columns})
}

// UnmarshalJSON restores a SchemaValidator from JSON.
func (s *SchemaValidator) UnmarshalJSON(data []byte) error {
	var v struct {
		Columns []ColumnSchema `json:"columns"`
	}
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	s.Columns = v.Columns
	return nil
}

// MarshalJSON serializes the RangeChecker.
func (r *RangeChecker) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Ranges []RangeSpec `json:"ranges"`
	}{Ranges: r.Ranges})
}

// UnmarshalJSON restores a RangeChecker from JSON.
func (r *RangeChecker) UnmarshalJSON(data []byte) error {
	var v struct {
		Ranges []RangeSpec `json:"ranges"`
	}
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	r.Ranges = v.Ranges
	return nil
}

// MarshalJSON serializes the CardinalityGuard.
func (g *CardinalityGuard) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Specs []CardinalitySpec `json:"specs"`
	}{Specs: g.Specs})
}

// UnmarshalJSON restores a CardinalityGuard from JSON.
func (g *CardinalityGuard) UnmarshalJSON(data []byte) error {
	var v struct {
		Specs []CardinalitySpec `json:"specs"`
	}
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	g.Specs = v.Specs
	return nil
}
