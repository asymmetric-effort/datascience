// Package integrate provides convenience functions for creating vizgo charts
// from tabgo DataFrames and numgo NDArrays.
package integrate

import (
	"fmt"
	"math"

	"github.com/asymmetric-effort/datascience/lib/numgo"
	"github.com/asymmetric-effort/datascience/lib/tabgo"
	"github.com/asymmetric-effort/datascience/lib/vizgo/chart"
)

// hasColumn checks if the DataFrame has a column with the given name.
func hasColumn(df *tabgo.DataFrame, name string) bool {
	for _, c := range df.Columns() {
		if c == name {
			return true
		}
	}
	return false
}

// LineChartFromDF creates a line chart from DataFrame columns.
func LineChartFromDF(df *tabgo.DataFrame, xCol, yCol string) (*chart.LineChart, error) {
	if !hasColumn(df, xCol) {
		return nil, fmt.Errorf("column %q not found", xCol)
	}
	if !hasColumn(df, yCol) {
		return nil, fmt.Errorf("column %q not found", yCol)
	}
	x := df.Column(xCol).Float64()
	y := df.Column(yCol).Float64()
	return chart.NewLineChart(chart.Series{X: x, Y: y}), nil
}

// ScatterFromDF creates a scatter plot from DataFrame columns.
func ScatterFromDF(df *tabgo.DataFrame, xCol, yCol string) (*chart.ScatterPlot, error) {
	if !hasColumn(df, xCol) {
		return nil, fmt.Errorf("column %q not found", xCol)
	}
	if !hasColumn(df, yCol) {
		return nil, fmt.Errorf("column %q not found", yCol)
	}
	x := df.Column(xCol).Float64()
	y := df.Column(yCol).Float64()
	if len(x) == 0 {
		return nil, fmt.Errorf("column %q has no numeric values", xCol)
	}
	return chart.NewScatterPlot(x, y), nil
}

// BarFromDF creates a bar chart from DataFrame columns.
func BarFromDF(df *tabgo.DataFrame, labelCol, valueCol string) (*chart.BarChart, error) {
	if !hasColumn(df, labelCol) {
		return nil, fmt.Errorf("column %q not found", labelCol)
	}
	if !hasColumn(df, valueCol) {
		return nil, fmt.Errorf("column %q not found", valueCol)
	}

	labelSeries := df.Column(labelCol)
	labels := make([]string, labelSeries.Len())
	for i, v := range labelSeries.Values() {
		labels[i] = fmt.Sprintf("%v", v)
	}

	values := df.Column(valueCol).Float64()
	return chart.NewBarChart(labels, chart.BarSeries{Values: values}), nil
}

// HistogramFromDF creates a histogram from a single DataFrame column.
func HistogramFromDF(df *tabgo.DataFrame, col string) (*chart.Histogram, error) {
	if !hasColumn(df, col) {
		return nil, fmt.Errorf("column %q not found", col)
	}
	data := df.Column(col).Float64()
	return chart.NewHistogram(data), nil
}

// HeatmapFromDF creates a heatmap from DataFrame numeric columns (correlation matrix).
func HeatmapFromDF(df *tabgo.DataFrame) (*chart.Heatmap, error) {
	cols := df.Columns()
	if len(cols) == 0 {
		return chart.NewHeatmap([][]float64{}), nil
	}

	// Extract numeric columns
	var numCols []string
	var colData [][]float64
	for _, col := range cols {
		s := df.Column(col)
		if s == nil {
			continue
		}
		f := s.Float64()
		if len(f) > 0 {
			numCols = append(numCols, col)
			colData = append(colData, f)
		}
	}

	if len(numCols) == 0 {
		return chart.NewHeatmap([][]float64{}), nil
	}

	// Compute correlation matrix
	n := len(numCols)
	corr := make([][]float64, n)
	for i := 0; i < n; i++ {
		corr[i] = make([]float64, n)
		for j := 0; j < n; j++ {
			corr[i][j] = pearsonCorrelation(colData[i], colData[j])
		}
	}

	return chart.NewHeatmap(corr).WithRowLabels(numCols).WithColLabels(numCols), nil
}

// HeatmapFromMatrix creates a heatmap from an NDArray.
func HeatmapFromMatrix(m *numgo.NDArray) (*chart.Heatmap, error) {
	shape := m.Shape()
	if len(shape) != 2 {
		return nil, fmt.Errorf("expected 2D array, got %dD", len(shape))
	}
	rows, cols := shape[0], shape[1]
	data := m.Data()
	matrix := make([][]float64, rows)
	for i := 0; i < rows; i++ {
		matrix[i] = make([]float64, cols)
		copy(matrix[i], data[i*cols:(i+1)*cols])
	}
	return chart.NewHeatmap(matrix), nil
}

// LineChartFromArray creates a line chart using array index as x-axis.
func LineChartFromArray(y *numgo.NDArray) (*chart.LineChart, error) {
	data := y.Data()
	x := make([]float64, len(data))
	for i := range x {
		x[i] = float64(i)
	}
	return chart.NewLineChart(chart.Series{X: x, Y: data}), nil
}

// ScatterFromArrays creates a scatter plot from two NDArrays.
func ScatterFromArrays(x, y *numgo.NDArray) (*chart.ScatterPlot, error) {
	xd := x.Data()
	yd := y.Data()
	if len(xd) == 0 || len(yd) == 0 {
		return nil, fmt.Errorf("empty arrays")
	}
	return chart.NewScatterPlot(xd, yd), nil
}

// pearsonCorrelation computes Pearson's r between two slices.
func pearsonCorrelation(a, b []float64) float64 {
	n := len(a)
	if n != len(b) || n == 0 {
		return 0
	}
	var sumA, sumB, sumAB, sumA2, sumB2 float64
	for i := 0; i < n; i++ {
		sumA += a[i]
		sumB += b[i]
		sumAB += a[i] * b[i]
		sumA2 += a[i] * a[i]
		sumB2 += b[i] * b[i]
	}
	nf := float64(n)
	num := nf*sumAB - sumA*sumB
	den := math.Sqrt((nf*sumA2 - sumA*sumA) * (nf*sumB2 - sumB*sumB))
	if den == 0 {
		return 0
	}
	return num / den
}
