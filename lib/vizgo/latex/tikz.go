package latex

import (
	"fmt"
	"strings"
)

// TikZLine generates PGFPlots code for a line chart.
func TikZLine(title, xLabel, yLabel string, series []TikZSeries) string {
	var b strings.Builder
	b.WriteString("\\begin{tikzpicture}\n")
	b.WriteString("\\begin{axis}[\n")
	if title != "" {
		b.WriteString(fmt.Sprintf("    title={%s},\n", title))
	}
	if xLabel != "" {
		b.WriteString(fmt.Sprintf("    xlabel={%s},\n", xLabel))
	}
	if yLabel != "" {
		b.WriteString(fmt.Sprintf("    ylabel={%s},\n", yLabel))
	}
	b.WriteString("    legend pos=north west,\n")
	b.WriteString("]\n")

	for _, s := range series {
		b.WriteString("\\addplot coordinates {\n")
		for i := 0; i < len(s.X) && i < len(s.Y); i++ {
			b.WriteString(fmt.Sprintf("    (%g, %g)\n", s.X[i], s.Y[i]))
		}
		b.WriteString("};\n")
		if s.Name != "" {
			b.WriteString(fmt.Sprintf("\\addlegendentry{%s}\n", s.Name))
		}
	}

	b.WriteString("\\end{axis}\n")
	b.WriteString("\\end{tikzpicture}\n")
	return b.String()
}

// TikZScatter generates PGFPlots code for a scatter plot.
func TikZScatter(title, xLabel, yLabel string, x, y []float64) string {
	var b strings.Builder
	b.WriteString("\\begin{tikzpicture}\n")
	b.WriteString("\\begin{axis}[\n")
	if title != "" {
		b.WriteString(fmt.Sprintf("    title={%s},\n", title))
	}
	if xLabel != "" {
		b.WriteString(fmt.Sprintf("    xlabel={%s},\n", xLabel))
	}
	if yLabel != "" {
		b.WriteString(fmt.Sprintf("    ylabel={%s},\n", yLabel))
	}
	b.WriteString("    only marks,\n")
	b.WriteString("]\n")

	b.WriteString("\\addplot coordinates {\n")
	for i := 0; i < len(x) && i < len(y); i++ {
		b.WriteString(fmt.Sprintf("    (%g, %g)\n", x[i], y[i]))
	}
	b.WriteString("};\n")

	b.WriteString("\\end{axis}\n")
	b.WriteString("\\end{tikzpicture}\n")
	return b.String()
}

// TikZBar generates PGFPlots code for a bar chart.
func TikZBar(title, xLabel, yLabel string, labels []string, values []float64) string {
	var b strings.Builder
	b.WriteString("\\begin{tikzpicture}\n")
	b.WriteString("\\begin{axis}[\n")
	b.WriteString("    ybar,\n")
	if title != "" {
		b.WriteString(fmt.Sprintf("    title={%s},\n", title))
	}
	if xLabel != "" {
		b.WriteString(fmt.Sprintf("    xlabel={%s},\n", xLabel))
	}
	if yLabel != "" {
		b.WriteString(fmt.Sprintf("    ylabel={%s},\n", yLabel))
	}
	if len(labels) > 0 {
		b.WriteString("    symbolic x coords={")
		b.WriteString(strings.Join(labels, ","))
		b.WriteString("},\n")
		b.WriteString("    xtick=data,\n")
	}
	b.WriteString("]\n")

	b.WriteString("\\addplot coordinates {\n")
	for i := 0; i < len(values); i++ {
		label := fmt.Sprintf("%d", i)
		if i < len(labels) {
			label = labels[i]
		}
		b.WriteString(fmt.Sprintf("    (%s, %g)\n", label, values[i]))
	}
	b.WriteString("};\n")

	b.WriteString("\\end{axis}\n")
	b.WriteString("\\end{tikzpicture}\n")
	return b.String()
}

// TikZHistogram generates PGFPlots code for a histogram.
func TikZHistogram(title, xLabel, yLabel string, binEdges, counts []float64) string {
	var b strings.Builder
	b.WriteString("\\begin{tikzpicture}\n")
	b.WriteString("\\begin{axis}[\n")
	b.WriteString("    ybar interval,\n")
	if title != "" {
		b.WriteString(fmt.Sprintf("    title={%s},\n", title))
	}
	if xLabel != "" {
		b.WriteString(fmt.Sprintf("    xlabel={%s},\n", xLabel))
	}
	if yLabel != "" {
		b.WriteString(fmt.Sprintf("    ylabel={%s},\n", yLabel))
	}
	b.WriteString("]\n")

	b.WriteString("\\addplot coordinates {\n")
	for i := 0; i < len(binEdges) && i < len(counts); i++ {
		b.WriteString(fmt.Sprintf("    (%g, %g)\n", binEdges[i], counts[i]))
	}
	b.WriteString("};\n")

	b.WriteString("\\end{axis}\n")
	b.WriteString("\\end{tikzpicture}\n")
	return b.String()
}

// TikZHeatmap generates PGFPlots code for a heatmap.
func TikZHeatmap(title string, matrix [][]float64, rowLabels, colLabels []string) string {
	var b strings.Builder
	b.WriteString("\\begin{tikzpicture}\n")
	b.WriteString("\\begin{axis}[\n")
	b.WriteString("    colormap/viridis,\n")
	b.WriteString("    colorbar,\n")
	if title != "" {
		b.WriteString(fmt.Sprintf("    title={%s},\n", title))
	}
	b.WriteString("    view={0}{90},\n")
	b.WriteString("]\n")

	if len(matrix) > 0 {
		b.WriteString("\\addplot [matrix plot, point meta=explicit] coordinates {\n")
		for i, row := range matrix {
			for j, v := range row {
				b.WriteString(fmt.Sprintf("    (%d, %d) [%g]\n", j, len(matrix)-1-i, v))
			}
			b.WriteString("\n")
		}
		b.WriteString("};\n")
	}

	b.WriteString("\\end{axis}\n")
	b.WriteString("\\end{tikzpicture}\n")
	return b.String()
}

// TikZSeries represents a named data series for TikZ export.
type TikZSeries struct {
	Name string
	X    []float64
	Y    []float64
}
