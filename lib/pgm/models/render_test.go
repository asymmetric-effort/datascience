package models

import (
	"bytes"
	"encoding/xml"
	imgpng "image/png"
	"strings"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/vizgo/png"
	"github.com/asymmetric-effort/datascience/lib/vizgo/svg"
)

func TestBNRenderSVG(t *testing.T) {
	bn := NewBayesianNetwork()
	bn.AddNode("Rain")
	bn.AddNode("Sprinkler")
	bn.AddNode("Wet")
	bn.AddEdge("Rain", "Wet")
	bn.AddEdge("Sprinkler", "Wet")

	svgStr, err := bn.RenderSVG()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(svgStr, "<svg") {
		t.Error("should produce valid SVG")
	}
	if !strings.Contains(svgStr, "Rain") || !strings.Contains(svgStr, "Wet") {
		t.Error("node labels missing")
	}
	// Should have circles for nodes
	circleCount := strings.Count(svgStr, "<circle")
	if circleCount < 3 {
		t.Errorf("expected ≥3 circles, got %d", circleCount)
	}
}

func TestBNRenderSVGDirected(t *testing.T) {
	bn := NewBayesianNetwork()
	bn.AddNode("A")
	bn.AddNode("B")
	bn.AddEdge("A", "B")

	svgStr, err := bn.RenderSVG()
	if err != nil {
		t.Fatal(err)
	}
	// Directed edges should have arrowheads
	if !strings.Contains(svgStr, "<polygon") {
		t.Error("directed BN should have arrowhead polygons")
	}
}

func TestBNSaveSVG(t *testing.T) {
	bn := NewBayesianNetwork()
	bn.AddNode("A")
	bn.AddNode("B")
	bn.AddEdge("A", "B")

	err := bn.SaveSVG("/tmp/vizgo_bn_test.svg")
	if err != nil {
		t.Fatal(err)
	}
}

func TestBNRenderPNG(t *testing.T) {
	bn := NewBayesianNetwork()
	bn.AddNode("A")
	bn.AddNode("B")
	bn.AddEdge("A", "B")

	data, err := bn.RenderPNG()
	if err != nil {
		t.Fatal(err)
	}
	// Should be valid PNG
	_, err = imgpng.Decode(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("PNG decode failed: %v", err)
	}
}

func TestBNSavePNG(t *testing.T) {
	bn := NewBayesianNetwork()
	bn.AddNode("A")
	bn.AddNode("B")
	bn.AddEdge("A", "B")

	err := bn.SavePNG("/tmp/vizgo_bn_test.png")
	if err != nil {
		t.Fatal(err)
	}
}

func TestBNRenderToCanvasSVG(t *testing.T) {
	bn := NewBayesianNetwork()
	bn.AddNode("X")
	bn.AddNode("Y")
	bn.AddEdge("X", "Y")

	cv := svg.New(800, 600)
	err := bn.RenderToCanvas(cv)
	if err != nil {
		t.Fatal(err)
	}
	svgStr := cv.SVG()
	if !strings.Contains(svgStr, "<circle") {
		t.Error("RenderToCanvas should produce circles")
	}
}

func TestBNRenderToCanvasPNG(t *testing.T) {
	bn := NewBayesianNetwork()
	bn.AddNode("X")
	bn.AddNode("Y")
	bn.AddEdge("X", "Y")

	r := png.New(800, 600)
	err := bn.RenderToCanvas(r)
	if err != nil {
		t.Fatal(err)
	}
	data := r.PNG()
	_, err = imgpng.Decode(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("PNG decode failed: %v", err)
	}
}

func TestBNRenderSVGXMLValidity(t *testing.T) {
	bn := NewBayesianNetwork()
	bn.AddNode("A & B")
	bn.AddNode("<C>")
	bn.AddEdge("A & B", "<C>")

	svgStr, err := bn.RenderSVG()
	if err != nil {
		t.Fatal(err)
	}
	decoder := xml.NewDecoder(strings.NewReader(svgStr))
	for {
		_, err := decoder.Token()
		if err != nil {
			if err.Error() == "EOF" {
				break
			}
			t.Fatalf("not valid XML: %v", err)
		}
	}
}

func TestBNRenderSVGHierarchical(t *testing.T) {
	// BN uses hierarchical layout by default
	bn := NewBayesianNetwork()
	bn.AddNode("A")
	bn.AddNode("B")
	bn.AddNode("C")
	bn.AddEdge("A", "B")
	bn.AddEdge("A", "C")

	svgStr, err := bn.RenderSVG()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(svgStr, "Bayesian Network") {
		t.Error("title should say Bayesian Network")
	}
}

func TestBNRenderSVGEmpty(t *testing.T) {
	bn := NewBayesianNetwork()
	_, err := bn.RenderSVG()
	if err == nil {
		t.Error("empty model should return error")
	}
}

func TestBNRenderSVGNil(t *testing.T) {
	var bn *BayesianNetwork
	_, err := bn.RenderSVG()
	if err == nil {
		t.Error("nil model should return error")
	}
}

func TestBNRenderPNGNil(t *testing.T) {
	var bn *BayesianNetwork
	_, err := bn.RenderPNG()
	if err == nil {
		t.Error("nil model should return error")
	}
}

func TestBNRenderToCanvasNil(t *testing.T) {
	var bn *BayesianNetwork
	err := bn.RenderToCanvas(svg.New(800, 600))
	if err == nil {
		t.Error("nil model should return error")
	}
}

func TestBNSavePNGNil(t *testing.T) {
	var bn *BayesianNetwork
	err := bn.SavePNG("/tmp/should_not_exist.png")
	if err == nil {
		t.Error("nil model should return error")
	}
}

func TestMNRenderSVG(t *testing.T) {
	mn := NewMarkovNetwork()
	mn.AddNode("A")
	mn.AddNode("B")
	mn.AddNode("C")
	mn.AddEdge("A", "B")
	mn.AddEdge("B", "C")

	svgStr, err := mn.RenderSVG()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(svgStr, "Markov Network") {
		t.Error("title should say Markov Network")
	}
	// Undirected: no arrowheads
	if strings.Contains(svgStr, "<polygon") {
		t.Error("undirected MN should not have arrowhead polygons")
	}
}

func TestMNRenderSVGEmpty(t *testing.T) {
	mn := NewMarkovNetwork()
	_, err := mn.RenderSVG()
	if err == nil {
		t.Error("empty MN should return error")
	}
}

func TestMNRenderSVGNil(t *testing.T) {
	var mn *MarkovNetwork
	_, err := mn.RenderSVG()
	if err == nil {
		t.Error("nil MN should return error")
	}
}

func TestNBRenderSVG(t *testing.T) {
	nb, err := NewNaiveBayes("Class", []string{"F1", "F2"})
	if err != nil {
		t.Fatal(err)
	}

	svgStr, err := nb.RenderSVG()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(svgStr, "Naive Bayes") {
		t.Error("title should say Naive Bayes")
	}
	if !strings.Contains(svgStr, "Class") {
		t.Error("class node label missing")
	}
}

func TestNBRenderSVGNil(t *testing.T) {
	var nb *NaiveBayes
	_, err := nb.RenderSVG()
	if err == nil {
		t.Error("nil NB should return error")
	}
}

func TestBNExistingMethodsUnchanged(t *testing.T) {
	// Verify existing methods still work
	bn := NewBayesianNetwork()
	bn.AddNode("A")
	bn.AddNode("B")
	bn.AddEdge("A", "B")
	if len(bn.Nodes()) != 2 {
		t.Error("Nodes() should still work")
	}
	if len(bn.Edges()) != 1 {
		t.Error("Edges() should still work")
	}
}
