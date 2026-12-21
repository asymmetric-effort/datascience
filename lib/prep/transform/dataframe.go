package transform

import (
	"github.com/asymmetric-effort/datascience/lib/base"
	"github.com/asymmetric-effort/datascience/lib/numgo"
	"github.com/asymmetric-effort/datascience/lib/tabgo"
)

// DataFrameToNDArray converts a tabgo DataFrame with numeric columns into
// a 2D numgo.NDArray of shape (nRows, nCols). Column order follows
// df.Columns(). Non-numeric values are converted to NaN.
func DataFrameToNDArray(df *tabgo.DataFrame) (*numgo.NDArray, []string, error) {
	if df == nil {
		return nil, nil, base.ErrInvalidInput("DataFrame is nil")
	}
	cols := df.Columns()
	if len(cols) == 0 {
		return nil, nil, base.ErrInvalidInput("DataFrame has no columns")
	}
	nRows := df.Len()
	if nRows == 0 {
		return nil, nil, base.ErrInvalidInput("DataFrame has 0 rows")
	}
	nCols := len(cols)

	data := make([]float64, nRows*nCols)
	for j, colName := range cols {
		series := df.Column(colName)
		floats := series.Float64()
		for i := 0; i < nRows; i++ {
			data[i*nCols+j] = floats[i]
		}
	}

	return numgo.NewNDArray([]int{nRows, nCols}, data), cols, nil
}

// NDArrayToDataFrame converts a 2D numgo.NDArray back into a tabgo DataFrame
// using the provided column names.
func NDArrayToDataFrame(X *numgo.NDArray, columns []string) (*tabgo.DataFrame, error) {
	if err := base.ValidateArray(X); err != nil {
		return nil, err
	}
	shape := X.Shape()
	if len(shape) != 2 {
		return nil, base.ErrInvalidInput("NDArrayToDataFrame requires 2D input")
	}
	nRows, nCols := shape[0], shape[1]
	if len(columns) != nCols {
		return nil, base.ErrInvalidInput("column count mismatch: " +
			itoa(len(columns)) + " names for " + itoa(nCols) + " columns")
	}

	data := X.Data()
	colMap := make(map[string]*tabgo.Series, nCols)
	for j, name := range columns {
		vals := make([]any, nRows)
		for i := 0; i < nRows; i++ {
			vals[i] = data[i*nCols+j]
		}
		colMap[name] = tabgo.NewSeries(name, vals)
	}

	return tabgo.NewDataFrame(colMap), nil
}

// FitDF fits a FitTransformer using a DataFrame's numeric columns.
func FitDF(ft base.FitTransformer, df *tabgo.DataFrame) ([]string, error) {
	X, cols, err := DataFrameToNDArray(df)
	if err != nil {
		return nil, err
	}
	return cols, ft.Fit(X)
}

// TransformDF transforms a DataFrame using a fitted Transformer,
// returning a new DataFrame with the same column names.
func TransformDF(t base.Transformer, df *tabgo.DataFrame, columns []string) (*tabgo.DataFrame, error) {
	X, _, err := DataFrameToNDArray(df)
	if err != nil {
		return nil, err
	}
	Xt, err := t.Transform(X)
	if err != nil {
		return nil, err
	}
	return NDArrayToDataFrame(Xt, columns)
}

// FitTransformDF fits and transforms a DataFrame in one step.
func FitTransformDF(ft base.FitTransformer, df *tabgo.DataFrame) (*tabgo.DataFrame, []string, error) {
	X, cols, err := DataFrameToNDArray(df)
	if err != nil {
		return nil, nil, err
	}
	Xt, err := ft.FitTransform(X)
	if err != nil {
		return nil, nil, err
	}
	result, err := NDArrayToDataFrame(Xt, cols)
	if err != nil {
		return nil, nil, err
	}
	return result, cols, nil
}
