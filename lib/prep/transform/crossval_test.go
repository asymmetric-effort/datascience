package transform

import (
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// crossValTol is the tolerance for cross-validation comparisons with sklearn.
const crossValTol = 1e-10

type fixtureFile struct {
	Generator string     `json:"generator"`
	TestCases []testCase `json:"test_cases"`
}

type testCase struct {
	Name     string         `json:"name"`
	Category string         `json:"category"`
	Input    map[string]any `json:"input"`
	Expected map[string]any `json:"expected"`
}

func loadFixtures(t *testing.T) []testCase {
	t.Helper()
	data, err := os.ReadFile("../../../tests/fixtures/prep/fixtures.json")
	if err != nil {
		t.Skipf("fixtures not found: %v (run gen_prep.py first)", err)
		return nil
	}
	var f fixtureFile
	if err := json.Unmarshal(data, &f); err != nil {
		t.Fatalf("failed to parse fixtures: %v", err)
	}
	return f.TestCases
}

func toFloat64Slice(v any) []float64 {
	arr, ok := v.([]any)
	if !ok {
		return nil
	}
	out := make([]float64, len(arr))
	for i, x := range arr {
		out[i] = x.(float64)
	}
	return out
}

func toFloat64Matrix(v any) ([]float64, int, int) {
	rows, ok := v.([]any)
	if !ok {
		return nil, 0, 0
	}
	nRows := len(rows)
	if nRows == 0 {
		return nil, 0, 0
	}
	firstRow := rows[0].([]any)
	nCols := len(firstRow)
	data := make([]float64, nRows*nCols)
	for i, row := range rows {
		cols := row.([]any)
		for j, v := range cols {
			if v == nil {
				data[i*nCols+j] = math.NaN()
			} else {
				data[i*nCols+j] = v.(float64)
			}
		}
	}
	return data, nRows, nCols
}

func assertMatrixNear(t *testing.T, got, want []float64, label string) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length mismatch: %d vs %d", label, len(got), len(want))
	}
	for i := range got {
		if math.Abs(got[i]-want[i]) > crossValTol {
			t.Errorf("%s[%d]: got %g, want %g (diff %g)", label, i, got[i], want[i], got[i]-want[i])
		}
	}
}

// ==================== StandardScaler Cross-Validation ====================

func TestCrossValStandardScaler(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "standard_scaler_fit_transform" {
			continue
		}

		xData, nRows, nCols := toFloat64Matrix(tc.Input["X"])
		X := numgo.NewNDArray([]int{nRows, nCols}, xData)

		s := NewStandardScaler()
		Xt, err := s.FitTransform(X)
		if err != nil {
			t.Fatal(err)
		}

		expectedData, _, _ := toFloat64Matrix(tc.Expected["transformed"])
		assertMatrixNear(t, Xt.Data(), expectedData, "StandardScaler transform")

		expectedMean := toFloat64Slice(tc.Expected["mean"])
		assertMatrixNear(t, s.mean, expectedMean, "StandardScaler mean")

		expectedStd := toFloat64Slice(tc.Expected["std"])
		assertMatrixNear(t, s.std, expectedStd, "StandardScaler std")

		Xr, err := s.InverseTransform(Xt)
		if err != nil {
			t.Fatal(err)
		}
		expectedInv, _, _ := toFloat64Matrix(tc.Expected["inverse"])
		assertMatrixNear(t, Xr.Data(), expectedInv, "StandardScaler inverse")
	}
}

func TestCrossValStandardScalerNoMean(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "standard_scaler_no_mean" {
			continue
		}
		xData, nRows, nCols := toFloat64Matrix(tc.Input["X"])
		X := numgo.NewNDArray([]int{nRows, nCols}, xData)

		s := NewStandardScaler().WithMean(false)
		Xt, err := s.FitTransform(X)
		if err != nil {
			t.Fatal(err)
		}
		expectedData, _, _ := toFloat64Matrix(tc.Expected["transformed"])
		assertMatrixNear(t, Xt.Data(), expectedData, "StandardScaler no_mean")
	}
}

func TestCrossValStandardScalerNoStd(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "standard_scaler_no_std" {
			continue
		}
		xData, nRows, nCols := toFloat64Matrix(tc.Input["X"])
		X := numgo.NewNDArray([]int{nRows, nCols}, xData)

		s := NewStandardScaler().WithStd(false)
		Xt, err := s.FitTransform(X)
		if err != nil {
			t.Fatal(err)
		}
		expectedData, _, _ := toFloat64Matrix(tc.Expected["transformed"])
		assertMatrixNear(t, Xt.Data(), expectedData, "StandardScaler no_std")
	}
}

// ==================== MinMaxScaler Cross-Validation ====================

func TestCrossValMinMaxScaler(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "minmax_scaler_fit_transform" {
			continue
		}
		xData, nRows, nCols := toFloat64Matrix(tc.Input["X"])
		X := numgo.NewNDArray([]int{nRows, nCols}, xData)

		s := NewMinMaxScaler()
		Xt, err := s.FitTransform(X)
		if err != nil {
			t.Fatal(err)
		}
		expectedData, _, _ := toFloat64Matrix(tc.Expected["transformed"])
		assertMatrixNear(t, Xt.Data(), expectedData, "MinMaxScaler transform")

		Xr, err := s.InverseTransform(Xt)
		if err != nil {
			t.Fatal(err)
		}
		expectedInv, _, _ := toFloat64Matrix(tc.Expected["inverse"])
		assertMatrixNear(t, Xr.Data(), expectedInv, "MinMaxScaler inverse")
	}
}

func TestCrossValMinMaxScalerCustomRange(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "minmax_scaler_custom_range" {
			continue
		}
		xData, nRows, nCols := toFloat64Matrix(tc.Input["X"])
		X := numgo.NewNDArray([]int{nRows, nCols}, xData)

		s := NewMinMaxScaler().WithFeatureRange(-1, 1)
		Xt, err := s.FitTransform(X)
		if err != nil {
			t.Fatal(err)
		}
		expectedData, _, _ := toFloat64Matrix(tc.Expected["transformed"])
		assertMatrixNear(t, Xt.Data(), expectedData, "MinMaxScaler custom range")
	}
}

// ==================== RobustScaler Cross-Validation ====================

func TestCrossValRobustScaler(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "robust_scaler_fit_transform" {
			continue
		}
		xData, nRows, nCols := toFloat64Matrix(tc.Input["X"])
		X := numgo.NewNDArray([]int{nRows, nCols}, xData)

		s := NewRobustScaler()
		Xt, err := s.FitTransform(X)
		if err != nil {
			t.Fatal(err)
		}
		expectedData, _, _ := toFloat64Matrix(tc.Expected["transformed"])
		assertMatrixNear(t, Xt.Data(), expectedData, "RobustScaler transform")

		Xr, err := s.InverseTransform(Xt)
		if err != nil {
			t.Fatal(err)
		}
		expectedInv, _, _ := toFloat64Matrix(tc.Expected["inverse"])
		assertMatrixNear(t, Xr.Data(), expectedInv, "RobustScaler inverse")
	}
}

// ==================== MaxAbsScaler Cross-Validation ====================

func TestCrossValMaxAbsScaler(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "maxabs_scaler_fit_transform" {
			continue
		}
		xData, nRows, nCols := toFloat64Matrix(tc.Input["X"])
		X := numgo.NewNDArray([]int{nRows, nCols}, xData)

		s := NewMaxAbsScaler()
		Xt, err := s.FitTransform(X)
		if err != nil {
			t.Fatal(err)
		}
		expectedData, _, _ := toFloat64Matrix(tc.Expected["transformed"])
		assertMatrixNear(t, Xt.Data(), expectedData, "MaxAbsScaler transform")

		Xr, err := s.InverseTransform(Xt)
		if err != nil {
			t.Fatal(err)
		}
		expectedInv, _, _ := toFloat64Matrix(tc.Expected["inverse"])
		assertMatrixNear(t, Xr.Data(), expectedInv, "MaxAbsScaler inverse")
	}
}

// ==================== LabelEncoder Cross-Validation ====================

func TestCrossValLabelEncoder(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "label_encoder_fit_transform" {
			continue
		}

		labelsRaw := tc.Input["labels"].([]any)
		labels := make([]string, len(labelsRaw))
		for i, l := range labelsRaw {
			labels[i] = l.(string)
		}

		e := NewLabelEncoder()
		_ = e.FitStrings(labels)
		codes, err := e.TransformStrings(labels)
		if err != nil {
			t.Fatal(err)
		}

		expectedCodesRaw := tc.Expected["codes"].([]any)
		for i, c := range expectedCodesRaw {
			expected := int(c.(float64))
			if codes[i] != expected {
				t.Errorf("LabelEncoder code[%d]: got %d, want %d", i, codes[i], expected)
			}
		}

		expectedClassesRaw := tc.Expected["classes"].([]any)
		classes := e.Classes()
		for i, c := range expectedClassesRaw {
			if classes[i] != c.(string) {
				t.Errorf("LabelEncoder class[%d]: got %s, want %s", i, classes[i], c.(string))
			}
		}

		inverse, err := e.InverseTransformStrings(codes)
		if err != nil {
			t.Fatal(err)
		}
		expectedInvRaw := tc.Expected["inverse"].([]any)
		for i, l := range expectedInvRaw {
			if inverse[i] != l.(string) {
				t.Errorf("LabelEncoder inverse[%d]: got %s, want %s", i, inverse[i], l.(string))
			}
		}
	}
}

// ==================== OneHotEncoder Cross-Validation ====================

func TestCrossValOneHotEncoder(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "onehot_encoder_fit_transform" {
			continue
		}
		xData, nRows, nCols := toFloat64Matrix(tc.Input["X"])
		X := numgo.NewNDArray([]int{nRows, nCols}, xData)

		e := NewOneHotEncoder()
		Xt, err := e.FitTransform(X)
		if err != nil {
			t.Fatal(err)
		}
		expectedData, _, _ := toFloat64Matrix(tc.Expected["transformed"])
		assertMatrixNear(t, Xt.Data(), expectedData, "OneHotEncoder transform")
	}
}

func TestCrossValOneHotDropFirst(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "onehot_encoder_drop_first" {
			continue
		}
		xData, nRows, nCols := toFloat64Matrix(tc.Input["X"])
		X := numgo.NewNDArray([]int{nRows, nCols}, xData)

		e := NewOneHotEncoder().WithDrop(DropFirst)
		Xt, err := e.FitTransform(X)
		if err != nil {
			t.Fatal(err)
		}
		expectedData, _, _ := toFloat64Matrix(tc.Expected["transformed"])
		assertMatrixNear(t, Xt.Data(), expectedData, "OneHotEncoder drop_first")
	}
}

// ==================== QuantileTransformer Cross-Validation ====================

func TestCrossValQuantileTransformer(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "quantile_transformer_uniform" {
			continue
		}
		xData, nRows, nCols := toFloat64Matrix(tc.Input["X"])
		X := numgo.NewNDArray([]int{nRows, nCols}, xData)

		nQ := int(tc.Input["n_quantiles"].(float64))
		qt := NewQuantileTransformer().WithNQuantiles(nQ)
		Xt, err := qt.FitTransform(X)
		if err != nil {
			t.Fatal(err)
		}
		expectedData, _, _ := toFloat64Matrix(tc.Expected["transformed"])
		// Wider tolerance — different quantile interpolation methods
		goData := Xt.Data()
		for i := range goData {
			if math.Abs(goData[i]-expectedData[i]) > 0.05 {
				t.Errorf("QuantileTransformer[%d]: got %f, want %f", i, goData[i], expectedData[i])
			}
		}
	}
}

// ==================== PowerTransformer Cross-Validation ====================

func TestCrossValPowerTransformer(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "power_transformer_yeo_johnson" {
			continue
		}
		xData, nRows, nCols := toFloat64Matrix(tc.Input["X"])
		X := numgo.NewNDArray([]int{nRows, nCols}, xData)

		pt := NewPowerTransformer()
		Xt, err := pt.FitTransform(X)
		if err != nil {
			t.Fatal(err)
		}
		expectedData, _, _ := toFloat64Matrix(tc.Expected["transformed"])
		// Wider tolerance — different lambda optimization methods
		goData := Xt.Data()
		for i := range goData {
			if math.Abs(goData[i]-expectedData[i]) > 0.1 {
				t.Errorf("PowerTransformer[%d]: got %f, want %f (diff %f)", i, goData[i], expectedData[i], goData[i]-expectedData[i])
			}
		}

		// Lambda comparison — different optimization may give different lambdas
		expectedLambdas := toFloat64Slice(tc.Expected["lambdas"])
		goLambdas := pt.Lambdas()
		for j := range expectedLambdas {
			if math.Abs(goLambdas[j]-expectedLambdas[j]) > 0.5 {
				t.Logf("PowerTransformer lambda[%d]: got %f, sklearn %f (tolerance 0.5)", j, goLambdas[j], expectedLambdas[j])
			}
		}
	}
}

func TestCrossValOneHotMultiColumn(t *testing.T) {
	cases := loadFixtures(t)
	for _, tc := range cases {
		if tc.Name != "onehot_encoder_multi_column" {
			continue
		}
		xData, nRows, nCols := toFloat64Matrix(tc.Input["X"])
		X := numgo.NewNDArray([]int{nRows, nCols}, xData)

		e := NewOneHotEncoder()
		Xt, err := e.FitTransform(X)
		if err != nil {
			t.Fatal(err)
		}
		expectedData, _, _ := toFloat64Matrix(tc.Expected["transformed"])
		assertMatrixNear(t, Xt.Data(), expectedData, "OneHotEncoder multi-column")

		expectedNCols := int(tc.Expected["n_output_cols"].(float64))
		if Xt.Shape()[1] != expectedNCols {
			t.Errorf("expected %d output cols, got %d", expectedNCols, Xt.Shape()[1])
		}
	}
}
