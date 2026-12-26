//go:build ignore

// Generate example SVG files for each chart type.
// Run with: go run docs/examples/generate.go
package main

import (
	"fmt"
	"os"

	"github.com/asymmetric-effort/datascience/lib/vizgo/chart"
	"github.com/asymmetric-effort/datascience/lib/vizgo/ml"
	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

func save(name, svg string) {
	err := os.WriteFile("docs/examples/"+name+".svg", []byte(svg), 0644)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error writing %s: %v\n", name, err)
		os.Exit(1)
	}
	fmt.Printf("wrote docs/examples/%s.svg\n", name)
}

func main() {
	th := theme.Light

	// Line chart
	lc := chart.NewLineChart(
		chart.Series{Name: "Train", Y: []float64{0.9, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12}},
		chart.Series{Name: "Validation", Y: []float64{0.95, 0.8, 0.65, 0.55, 0.5, 0.48, 0.47}},
	).WithTitle("Training Loss").WithXLabel("Epoch").WithYLabel("Loss").WithTheme(th)
	save("line_chart", lc.SVG())

	// Scatter plot
	sc := chart.NewScatterPlot(
		[]float64{1, 2, 3, 4, 5, 6, 7, 8},
		[]float64{2.1, 3.9, 6.2, 7.8, 10.1, 12.0, 13.9, 16.2},
	).WithTitle("Feature vs Target").WithXLabel("Feature").WithYLabel("Target").WithTheme(th)
	save("scatter_plot", sc.SVG())

	// Bar chart
	bc := chart.NewBarChart(
		[]string{"Python", "Go", "Rust", "Java", "C++"},
		chart.BarSeries{Name: "2024", Values: []float64{35, 20, 15, 18, 12}},
		chart.BarSeries{Name: "2025", Values: []float64{30, 28, 20, 15, 10}},
	).WithTitle("Language Popularity").WithYLabel("Percentage").WithTheme(th)
	save("bar_chart", bc.SVG())

	// Histogram
	data := []float64{1.2, 1.5, 2.1, 2.3, 2.8, 3.1, 3.4, 3.5, 3.8, 4.0, 4.2, 4.5, 4.8, 5.1, 5.5}
	hist := chart.NewHistogram(data).WithTitle("Value Distribution").WithXLabel("Value").WithYLabel("Count").WithTheme(th)
	save("histogram", hist.SVG())

	// Heatmap
	hm := chart.NewHeatmap([][]float64{
		{1.0, 0.8, 0.2},
		{0.8, 1.0, 0.5},
		{0.2, 0.5, 1.0},
	}).WithRowLabels([]string{"A", "B", "C"}).WithColLabels([]string{"A", "B", "C"}).
		WithTitle("Correlation Matrix").WithTheme(th)
	save("heatmap", hm.SVG())

	// Pie chart
	pie := chart.NewPieChart(
		[]string{"Desktop", "Mobile", "Tablet"},
		[]float64{55, 35, 10},
	).WithTitle("Device Usage").WithTheme(th)
	save("pie_chart", pie.SVG())

	// ROC curve
	roc := ml.NewROCCurve(
		[]float64{0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0},
		[]float64{0, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0},
	).WithAUC(0.87).WithDiagonal(true).WithTitle("ROC Curve").WithTheme(th)
	save("roc_curve", roc.SVG())

	// Confusion matrix
	cm := ml.NewConfusionMatrix(
		[][]int{{45, 5}, {8, 42}},
		[]string{"Positive", "Negative"},
	).WithTitle("Confusion Matrix").WithTheme(th)
	save("confusion_matrix", cm.SVG())

	fmt.Println("Done — 8 example SVGs generated.")
}
