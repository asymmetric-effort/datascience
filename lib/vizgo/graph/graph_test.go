package graph

import (
	"encoding/xml"
	"math"
	"strings"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

// === Force-Directed Layout Tests ===

func TestForceDirectedBasic(t *testing.T) {
	nodes := []string{"A", "B", "C"}
	edges := [][2]string{{"A", "B"}, {"B", "C"}}
	layout := NewForceDirected(nodes, edges)
	pos := layout.Compute()
	if len(pos) != 3 {
		t.Errorf("expected 3 positions, got %d", len(pos))
	}
	for _, node := range nodes {
		if _, ok := pos[node]; !ok {
			t.Errorf("missing position for node %s", node)
		}
	}
}

func TestForceDirectedDeterministic(t *testing.T) {
	nodes := []string{"A", "B", "C", "D"}
	edges := [][2]string{{"A", "B"}, {"B", "C"}, {"C", "D"}, {"D", "A"}}
	compute := func() map[string]canvas.Point {
		return NewForceDirected(nodes, edges).Compute()
	}
	first := compute()
	for i := 0; i < 20; i++ {
		pos := compute()
		for _, node := range nodes {
			if pos[node].X != first[node].X || pos[node].Y != first[node].Y {
				t.Fatalf("not deterministic at iteration %d, node %s", i, node)
			}
		}
	}
}

func TestForceDirectedSeed(t *testing.T) {
	nodes := []string{"A", "B", "C"}
	edges := [][2]string{{"A", "B"}, {"B", "C"}}
	pos1 := NewForceDirected(nodes, edges).Compute()
	pos2 := NewForceDirected(nodes, edges).WithSeed(42).Compute()
	// Seeded should produce different positions
	same := true
	for _, node := range nodes {
		if pos1[node].X != pos2[node].X || pos1[node].Y != pos2[node].Y {
			same = false
			break
		}
	}
	if same {
		t.Error("WithSeed should produce different positions than default")
	}
	// Same seed should be deterministic
	pos3 := NewForceDirected(nodes, edges).WithSeed(42).Compute()
	for _, node := range nodes {
		if pos2[node].X != pos3[node].X || pos2[node].Y != pos3[node].Y {
			t.Error("same seed should produce same positions")
			break
		}
	}
}

func TestForceDirectedIterations(t *testing.T) {
	nodes := []string{"A", "B"}
	edges := [][2]string{{"A", "B"}}
	pos1 := NewForceDirected(nodes, edges).WithIterations(10).Compute()
	pos2 := NewForceDirected(nodes, edges).WithIterations(500).Compute()
	// Different iteration counts may produce different results
	_ = pos1
	_ = pos2
	// Just verify no panic
}

func TestForceDirectedNoOverlap(t *testing.T) {
	nodes := []string{"A", "B", "C", "D", "E"}
	edges := [][2]string{{"A", "B"}, {"B", "C"}, {"C", "D"}, {"D", "E"}}
	pos := NewForceDirected(nodes, edges).WithIterations(300).Compute()
	minDist := 10.0 // node diameter threshold
	for i := 0; i < len(nodes); i++ {
		for j := i + 1; j < len(nodes); j++ {
			pi := pos[nodes[i]]
			pj := pos[nodes[j]]
			dist := math.Sqrt((pi.X-pj.X)*(pi.X-pj.X) + (pi.Y-pj.Y)*(pi.Y-pj.Y))
			if dist < minDist {
				t.Errorf("nodes %s and %s overlap: dist=%.2f", nodes[i], nodes[j], dist)
			}
		}
	}
}

func TestForceDirectedBounds(t *testing.T) {
	nodes := []string{"A", "B", "C", "D"}
	edges := [][2]string{{"A", "B"}, {"C", "D"}}
	pos := NewForceDirected(nodes, edges).WithWidth(800).WithHeight(600).Compute()
	for _, node := range nodes {
		p := pos[node]
		if p.X < 0 || p.X > 800 || p.Y < 0 || p.Y > 600 {
			t.Errorf("node %s out of bounds: (%.1f, %.1f)", node, p.X, p.Y)
		}
	}
}

func TestForceDirectedEmpty(t *testing.T) {
	pos := NewForceDirected([]string{}, nil).Compute()
	if len(pos) != 0 {
		t.Error("empty graph should return empty positions")
	}
}

func TestForceDirectedSingleNode(t *testing.T) {
	pos := NewForceDirected([]string{"A"}, nil).Compute()
	if len(pos) != 1 {
		t.Error("single node should return 1 position")
	}
	// Should be centered
	p := pos["A"]
	if p.X < 300 || p.X > 500 || p.Y < 200 || p.Y > 400 {
		t.Errorf("single node should be roughly centered, got (%.1f, %.1f)", p.X, p.Y)
	}
}

func TestForceDirected100Nodes(t *testing.T) {
	n := 100
	nodes := make([]string, n)
	for i := 0; i < n; i++ {
		nodes[i] = string(rune('A'+i%26)) + string(rune('0'+i/26))
	}
	var edges [][2]string
	for i := 0; i < n-1; i++ {
		edges = append(edges, [2]string{nodes[i], nodes[i+1]})
	}
	pos := NewForceDirected(nodes, edges).WithIterations(100).Compute()
	if len(pos) != n {
		t.Errorf("expected %d positions, got %d", n, len(pos))
	}
}

// === Network Graph Visualization Tests ===

func TestNetworkGraphBasic(t *testing.T) {
	nodes := []string{"A", "B", "C"}
	edges := [][2]string{{"A", "B"}, {"B", "C"}}
	pos := NewForceDirected(nodes, edges).Compute()
	ng := NewNetworkGraph(nodes, edges, pos)
	svg := ng.SVG()
	// Should have 3 circles (nodes) and 2 lines (edges)
	circleCount := strings.Count(svg, "<circle")
	if circleCount != 3 {
		t.Errorf("expected 3 circles, got %d", circleCount)
	}
	lineCount := strings.Count(svg, "<line")
	if lineCount < 2 {
		t.Errorf("expected ≥2 lines, got %d", lineCount)
	}
}

func TestNetworkGraphDirected(t *testing.T) {
	nodes := []string{"A", "B"}
	edges := [][2]string{{"A", "B"}}
	pos := map[string]canvas.Point{
		"A": {X: 200, Y: 300},
		"B": {X: 600, Y: 300},
	}
	ng := NewNetworkGraph(nodes, edges, pos).WithDirected(true)
	svg := ng.SVG()
	// Directed edges should have arrowheads (polygon)
	if !strings.Contains(svg, "<polygon") {
		t.Error("directed graph should have arrowhead polygons")
	}
}

func TestNetworkGraphLabels(t *testing.T) {
	nodes := []string{"Alpha", "Beta"}
	edges := [][2]string{{"Alpha", "Beta"}}
	pos := map[string]canvas.Point{
		"Alpha": {X: 200, Y: 300},
		"Beta":  {X: 600, Y: 300},
	}
	ng := NewNetworkGraph(nodes, edges, pos).WithLabels(true)
	svg := ng.SVG()
	if !strings.Contains(svg, "Alpha") || !strings.Contains(svg, "Beta") {
		t.Error("node labels missing")
	}
}

func TestNetworkGraphNoLabels(t *testing.T) {
	nodes := []string{"A", "B"}
	edges := [][2]string{{"A", "B"}}
	pos := map[string]canvas.Point{
		"A": {X: 200, Y: 300},
		"B": {X: 600, Y: 300},
	}
	ng := NewNetworkGraph(nodes, edges, pos).WithLabels(false)
	svg := ng.SVG()
	// Circles should still be present
	if !strings.Contains(svg, "<circle") {
		t.Error("nodes should still render without labels")
	}
}

func TestNetworkGraphEdgeLabels(t *testing.T) {
	nodes := []string{"A", "B"}
	edges := [][2]string{{"A", "B"}}
	pos := map[string]canvas.Point{
		"A": {X: 200, Y: 300},
		"B": {X: 600, Y: 300},
	}
	edgeLabels := map[[2]string]string{
		{"A", "B"}: "0.75",
	}
	ng := NewNetworkGraph(nodes, edges, pos).WithEdgeLabels(edgeLabels)
	svg := ng.SVG()
	if !strings.Contains(svg, "0.75") {
		t.Error("edge label missing")
	}
}

func TestNetworkGraphSingleNode(t *testing.T) {
	nodes := []string{"Only"}
	pos := map[string]canvas.Point{
		"Only": {X: 400, Y: 300},
	}
	ng := NewNetworkGraph(nodes, nil, pos)
	svg := ng.SVG()
	circleCount := strings.Count(svg, "<circle")
	if circleCount != 1 {
		t.Errorf("single node: expected 1 circle, got %d", circleCount)
	}
}

func TestNetworkGraphEmpty(t *testing.T) {
	ng := NewNetworkGraph([]string{}, nil, map[string]canvas.Point{})
	svg := ng.SVG()
	if !strings.Contains(svg, "<svg") {
		t.Error("empty graph should produce valid SVG")
	}
}

func TestNetworkGraphTitle(t *testing.T) {
	ng := NewNetworkGraph([]string{"A"}, nil, map[string]canvas.Point{
		"A": {X: 400, Y: 300},
	}).WithTitle("Network")
	svg := ng.SVG()
	if !strings.Contains(svg, "Network") {
		t.Error("title missing")
	}
}

func TestNetworkGraphChainable(t *testing.T) {
	ng := NewNetworkGraph([]string{"A"}, nil, map[string]canvas.Point{
		"A": {X: 400, Y: 300},
	}).WithTitle("T").WithTheme(theme.Light).
		WithWidth(1000).WithHeight(800).
		WithNodeRadius(15).WithLabels(true).
		WithDirected(false)
	svg := ng.SVG()
	if !strings.Contains(svg, "T") {
		t.Error("chained config should work")
	}
}

func TestNetworkGraphDeterminism(t *testing.T) {
	nodes := []string{"A", "B", "C"}
	edges := [][2]string{{"A", "B"}, {"B", "C"}}
	make := func() string {
		pos := NewForceDirected(nodes, edges).Compute()
		return NewNetworkGraph(nodes, edges, pos).WithTitle("Test").SVG()
	}
	first := make()
	for i := 0; i < 50; i++ {
		if make() != first {
			t.Fatal("not deterministic")
		}
	}
}

func TestNetworkGraphXMLValidity(t *testing.T) {
	nodes := []string{"A & B", "<C>"}
	edges := [][2]string{{"A & B", "<C>"}}
	pos := map[string]canvas.Point{
		"A & B": {X: 200, Y: 300},
		"<C>":   {X: 600, Y: 300},
	}
	ng := NewNetworkGraph(nodes, edges, pos).WithTitle("Test & <Graph>").WithDirected(true)
	svg := ng.SVG()
	decoder := xml.NewDecoder(strings.NewReader(svg))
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

func TestNetworkGraphSaveSVG(t *testing.T) {
	pos := map[string]canvas.Point{"A": {X: 400, Y: 300}}
	ng := NewNetworkGraph([]string{"A"}, nil, pos)
	err := ng.SaveSVG("/tmp/vizgo_network_test.svg")
	if err != nil {
		t.Fatal(err)
	}
}

func TestNetworkGraphMissingPosition(t *testing.T) {
	// Node without position should be skipped
	nodes := []string{"A", "B"}
	edges := [][2]string{{"A", "B"}}
	pos := map[string]canvas.Point{
		"A": {X: 200, Y: 300},
		// B is missing
	}
	ng := NewNetworkGraph(nodes, edges, pos)
	svg := ng.SVG()
	// Should not panic, only render A
	circleCount := strings.Count(svg, "<circle")
	if circleCount != 1 {
		t.Errorf("missing position: expected 1 circle, got %d", circleCount)
	}
}
