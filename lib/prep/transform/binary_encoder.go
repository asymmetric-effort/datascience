package transform

import (
	"encoding/json"
	"math"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
)

// BinaryEncoder encodes categories as binary digit columns.
// Each category is first assigned an ordinal integer (sorted alphabetically),
// then that integer is decomposed into ceil(log2(n)) binary digit columns.
//
// For 4 categories: 2 binary columns (00, 01, 10, 11).
// For 5 categories: 3 binary columns (000, 001, 010, 011, 100).
//
// More compact than one-hot for high cardinality features.
type BinaryEncoder struct {
	categories [][]string // per-feature sorted categories
	catToIdx   []map[string]int
	nBits      []int // per-feature number of binary digits
	nFeatures  int
	nOutputF   int
	fitted     bool
}

// NewBinaryEncoder creates a new BinaryEncoder.
func NewBinaryEncoder() *BinaryEncoder {
	return &BinaryEncoder{}
}

// FitStrings learns categories from string columns.
func (e *BinaryEncoder) FitStrings(columns [][]string) error {
	if len(columns) == 0 {
		return base.ErrInvalidInput("BinaryEncoder requires at least one column")
	}
	nRows := len(columns[0])
	for _, col := range columns {
		if len(col) != nRows {
			return base.ErrInvalidInput("all columns must have the same length")
		}
	}
	if nRows == 0 {
		return base.ErrInvalidInput("BinaryEncoder requires at least one row")
	}

	e.nFeatures = len(columns)
	e.categories = make([][]string, e.nFeatures)
	e.catToIdx = make([]map[string]int, e.nFeatures)
	e.nBits = make([]int, e.nFeatures)
	e.nOutputF = 0

	for j := 0; j < e.nFeatures; j++ {
		seen := make(map[string]bool)
		for _, v := range columns[j] {
			seen[v] = true
		}
		cats := make([]string, 0, len(seen))
		for c := range seen {
			cats = append(cats, c)
		}
		sort.Strings(cats)
		e.categories[j] = cats
		e.catToIdx[j] = make(map[string]int, len(cats))
		for i, c := range cats {
			e.catToIdx[j][c] = i
		}
		nCats := len(cats)
		if nCats <= 1 {
			e.nBits[j] = 1
		} else {
			e.nBits[j] = int(math.Ceil(math.Log2(float64(nCats))))
			if e.nBits[j] == 0 { // defensive: ceil(log2(n)) for n≥2 is always ≥1
				e.nBits[j] = 1
			}
		}
		e.nOutputF += e.nBits[j]
	}

	e.fitted = true
	return nil
}

// TransformStrings encodes string columns to binary digit columns.
func (e *BinaryEncoder) TransformStrings(columns [][]string) (*numgo.NDArray, error) {
	if !e.fitted {
		return nil, base.ErrNotFitted("BinaryEncoder")
	}
	if len(columns) != e.nFeatures {
		return nil, base.ErrInvalidInput("expected " + itoa(e.nFeatures) + " columns")
	}
	nRows := len(columns[0])
	out := make([]float64, nRows*e.nOutputF)

	for i := 0; i < nRows; i++ {
		col := 0
		for j := 0; j < e.nFeatures; j++ {
			idx, ok := e.catToIdx[j][columns[j][i]]
			if !ok {
				return nil, base.ErrInvalidInput("unseen category in column " +
					itoa(j) + ": " + columns[j][i])
			}
			// Decompose idx into binary digits (MSB first)
			for b := e.nBits[j] - 1; b >= 0; b-- {
				if (idx>>b)&1 == 1 {
					out[i*e.nOutputF+col] = 1.0
				}
				col++
			}
		}
	}

	return numgo.NewNDArray([]int{nRows, e.nOutputF}, out), nil
}

// InverseTransformStrings converts binary columns back to string categories.
func (e *BinaryEncoder) InverseTransformStrings(X *numgo.NDArray) ([][]string, error) {
	if !e.fitted {
		return nil, base.ErrNotFitted("BinaryEncoder")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	if len(shape) != 2 || shape[1] != e.nOutputF {
		return nil, base.ErrInvalidInput("shape mismatch for inverse transform")
	}

	nRows := shape[0]
	data := X.Data()
	result := make([][]string, e.nFeatures)
	for j := 0; j < e.nFeatures; j++ {
		result[j] = make([]string, nRows)
	}

	for i := 0; i < nRows; i++ {
		col := 0
		for j := 0; j < e.nFeatures; j++ {
			// Reconstruct integer from binary digits
			idx := 0
			for b := e.nBits[j] - 1; b >= 0; b-- {
				if data[i*e.nOutputF+col] == 1.0 {
					idx |= 1 << b
				}
				col++
			}
			if idx < 0 || idx >= len(e.categories[j]) {
				return nil, base.ErrInvalidInput("invalid binary code in row " + itoa(i))
			}
			result[j][i] = e.categories[j][idx]
		}
	}

	return result, nil
}

// Fit satisfies FitTransformer via NDArray.
func (e *BinaryEncoder) Fit(X *numgo.NDArray, y ...*numgo.NDArray) error {
	if err := base.ValidateArray(X); err != nil {
		return err
	}
	shape := X.Shape()
	if len(shape) != 2 {
		return base.ErrInvalidInput("BinaryEncoder requires 2D input")
	}
	nRows, nCols := shape[0], shape[1]
	data := X.Data()
	columns := make([][]string, nCols)
	for j := 0; j < nCols; j++ {
		columns[j] = make([]string, nRows)
		for i := 0; i < nRows; i++ {
			columns[j][i] = formatFloat(data[i*nCols+j])
		}
	}
	return e.FitStrings(columns)
}

// Transform satisfies FitTransformer via NDArray.
func (e *BinaryEncoder) Transform(X *numgo.NDArray) (*numgo.NDArray, error) {
	if !e.fitted {
		return nil, base.ErrNotFitted("BinaryEncoder")
	}
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	if len(shape) != 2 || shape[1] != e.nFeatures {
		return nil, base.ErrInvalidInput("shape mismatch")
	}
	nRows, nCols := shape[0], shape[1]
	data := X.Data()
	columns := make([][]string, nCols)
	for j := 0; j < nCols; j++ {
		columns[j] = make([]string, nRows)
		for i := 0; i < nRows; i++ {
			columns[j][i] = formatFloat(data[i*nCols+j])
		}
	}
	return e.TransformStrings(columns)
}

// FitTransform fits and transforms in one step.
func (e *BinaryEncoder) FitTransform(X *numgo.NDArray, y ...*numgo.NDArray) (*numgo.NDArray, error) {
	if err := e.Fit(X, y...); err != nil {
		return nil, err
	}
	return e.Transform(X)
}

// InverseTransform reverses the encoding via NDArray.
func (e *BinaryEncoder) InverseTransform(X *numgo.NDArray) (*numgo.NDArray, error) {
	cols, err := e.InverseTransformStrings(X)
	if err != nil {
		return nil, err
	}
	nRows := len(cols[0])
	out := make([]float64, nRows*e.nFeatures)
	for i := 0; i < nRows; i++ {
		for j := 0; j < e.nFeatures; j++ {
			out[i*e.nFeatures+j] = parseFloat(cols[j][i])
		}
	}
	return numgo.NewNDArray([]int{nRows, e.nFeatures}, out), nil
}

// FeatureNamesOut returns binary column names like "x0_bit0", "x0_bit1".
func (e *BinaryEncoder) FeatureNamesOut() ([]string, error) {
	if !e.fitted {
		return nil, base.ErrNotFitted("BinaryEncoder")
	}
	names := make([]string, 0, e.nOutputF)
	for j := 0; j < e.nFeatures; j++ {
		for b := 0; b < e.nBits[j]; b++ {
			names = append(names, "x"+itoa(j)+"_bit"+itoa(b))
		}
	}
	return names, nil
}

type binaryEncoderJSON struct {
	Categories [][]string `json:"categories"`
	NBits      []int      `json:"n_bits"`
	NFeatures  int        `json:"n_features"`
	NOutputF   int        `json:"n_output_features"`
	Fitted     bool       `json:"fitted"`
}

func (e *BinaryEncoder) MarshalJSON() ([]byte, error) {
	return json.Marshal(binaryEncoderJSON{
		Categories: e.categories, NBits: e.nBits,
		NFeatures: e.nFeatures, NOutputF: e.nOutputF, Fitted: e.fitted,
	})
}

func (e *BinaryEncoder) UnmarshalJSON(data []byte) error {
	var v binaryEncoderJSON
	if err := json.Unmarshal(data, &v); err != nil {
		return err
	}
	e.categories = v.Categories
	e.nBits = v.NBits
	e.nFeatures = v.NFeatures
	e.nOutputF = v.NOutputF
	e.fitted = v.Fitted
	e.catToIdx = make([]map[string]int, e.nFeatures)
	for j, cats := range e.categories {
		e.catToIdx[j] = make(map[string]int, len(cats))
		for i, c := range cats {
			e.catToIdx[j][c] = i
		}
	}
	return nil
}
