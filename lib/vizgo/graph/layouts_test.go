package graph

import (
	"math"
	"strings"
	"testing"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
)

// === Hierarchical Layout Tests ===

func TestHierarchicalErr(t *testing.T) {
	h := NewHierarchical([]string{"A", "B"}, [][2]string{{"A", "B"}})
	if h.Err() != nil {
		t.Error("valid DAG should have no construction error")
	}
}

func TestHierarchicalBasic(t *testing.T) {
	nodes := []string{"A", "B", "C", "D"}
	edges := [][2]string{{"A", "B"}, {"A", "C"}, {"B", "D"}, {"C", "D"}}
	h := NewHierarchical(nodes, edges)
	pos, err := h.Compute()
	if err != nil {
		t.Fatal(err)
	}
	if len(pos) != 4 {
		t.Errorf("expected 4 positions, got %d", len(pos))
	}
}

func TestHierarchicalLayerAssignment(t *testing.T) {
	// A → B → C (linear chain)
	nodes := []string{"A", "B", "C"}
	edges := [][2]string{{"A", "B"}, {"B", "C"}}
	pos, err := NewHierarchical(nodes, edges).Compute()
	if err != nil {
		t.Fatal(err)
	}
	// In TopToBottom: A.Y < B.Y < C.Y
	if pos["A"].Y >= pos["B"].Y || pos["B"].Y >= pos["C"].Y {
		t.Errorf("layer order wrong: A.Y=%.1f B.Y=%.1f C.Y=%.1f", pos["A"].Y, pos["B"].Y, pos["C"].Y)
	}
}

func TestHierarchicalLeftToRight(t *testing.T) {
	nodes := []string{"A", "B", "C"}
	edges := [][2]string{{"A", "B"}, {"B", "C"}}
	pos, err := NewHierarchical(nodes, edges).WithDirection(LeftToRight).Compute()
	if err != nil {
		t.Fatal(err)
	}
	// In LeftToRight: A.X < B.X < C.X
	if pos["A"].X >= pos["B"].X || pos["B"].X >= pos["C"].X {
		t.Errorf("LR order wrong: A.X=%.1f B.X=%.1f C.X=%.1f", pos["A"].X, pos["B"].X, pos["C"].X)
	}
}

func TestHierarchicalBottomToTop(t *testing.T) {
	nodes := []string{"A", "B", "C"}
	edges := [][2]string{{"A", "B"}, {"B", "C"}}
	pos, err := NewHierarchical(nodes, edges).WithDirection(BottomToTop).Compute()
	if err != nil {
		t.Fatal(err)
	}
	// In BottomToTop: A.Y > B.Y > C.Y (root at bottom)
	if pos["A"].Y <= pos["B"].Y || pos["B"].Y <= pos["C"].Y {
		t.Errorf("BT order wrong: A.Y=%.1f B.Y=%.1f C.Y=%.1f", pos["A"].Y, pos["B"].Y, pos["C"].Y)
	}
}

func TestHierarchicalRightToLeft(t *testing.T) {
	nodes := []string{"A", "B", "C"}
	edges := [][2]string{{"A", "B"}, {"B", "C"}}
	pos, err := NewHierarchical(nodes, edges).WithDirection(RightToLeft).Compute()
	if err != nil {
		t.Fatal(err)
	}
	// In RightToLeft: A.X > B.X > C.X
	if pos["A"].X <= pos["B"].X || pos["B"].X <= pos["C"].X {
		t.Errorf("RL order wrong: A.X=%.1f B.X=%.1f C.X=%.1f", pos["A"].X, pos["B"].X, pos["C"].X)
	}
}

func TestHierarchicalEvenSpacing(t *testing.T) {
	// A → B, A → C (B and C in same layer)
	nodes := []string{"A", "B", "C"}
	edges := [][2]string{{"A", "B"}, {"A", "C"}}
	pos, err := NewHierarchical(nodes, edges).WithNodeSpacing(60).Compute()
	if err != nil {
		t.Fatal(err)
	}
	// B and C should be in the same layer, spaced 60px apart
	diff := math.Abs(pos["B"].X - pos["C"].X)
	if diff < 50 || diff > 70 {
		t.Errorf("node spacing: expected ~60, got %.1f", diff)
	}
}

func TestHierarchicalLayerSpacing(t *testing.T) {
	nodes := []string{"A", "B"}
	edges := [][2]string{{"A", "B"}}
	pos, err := NewHierarchical(nodes, edges).WithLayerSpacing(100).Compute()
	if err != nil {
		t.Fatal(err)
	}
	diff := math.Abs(pos["B"].Y - pos["A"].Y)
	if diff < 90 || diff > 110 {
		t.Errorf("layer spacing: expected ~100, got %.1f", diff)
	}
}

func TestHierarchicalCycleDetection(t *testing.T) {
	nodes := []string{"A", "B", "C"}
	edges := [][2]string{{"A", "B"}, {"B", "C"}, {"C", "A"}} // cycle
	_, err := NewHierarchical(nodes, edges).Compute()
	if err == nil {
		t.Error("cyclic graph should return error")
	}
	if err.Error() != "hierarchical layout: graph contains cycle" {
		t.Errorf("unexpected error: %s", err.Error())
	}
}

func TestHierarchicalSingleNode(t *testing.T) {
	pos, err := NewHierarchical([]string{"A"}, nil).Compute()
	if err != nil {
		t.Fatal(err)
	}
	if len(pos) != 1 {
		t.Error("single node should return 1 position")
	}
}

func TestHierarchicalEmpty(t *testing.T) {
	pos, err := NewHierarchical([]string{}, nil).Compute()
	if err != nil {
		t.Fatal(err)
	}
	if len(pos) != 0 {
		t.Error("empty should return empty positions")
	}
}

func TestHierarchicalDeterminism(t *testing.T) {
	nodes := []string{"A", "B", "C", "D"}
	edges := [][2]string{{"A", "B"}, {"A", "C"}, {"B", "D"}, {"C", "D"}}
	compute := func() map[string]canvas.Point {
		pos, _ := NewHierarchical(nodes, edges).Compute()
		return pos
	}
	first := compute()
	for i := 0; i < 20; i++ {
		pos := compute()
		for _, n := range nodes {
			if pos[n].X != first[n].X || pos[n].Y != first[n].Y {
				t.Fatalf("hierarchical not deterministic at iter %d, node %s", i, n)
			}
		}
	}
}

func TestHierarchicalChainable(t *testing.T) {
	h := NewHierarchical([]string{"A", "B"}, [][2]string{{"A", "B"}}).
		WithWidth(1000).WithHeight(800).
		WithDirection(LeftToRight).
		WithLayerSpacing(100).
		WithNodeSpacing(50)
	pos, err := h.Compute()
	if err != nil {
		t.Fatal(err)
	}
	if len(pos) != 2 {
		t.Error("chained config should work")
	}
}

func TestHierarchicalCompatibleWithNetwork(t *testing.T) {
	nodes := []string{"A", "B", "C"}
	edges := [][2]string{{"A", "B"}, {"A", "C"}}
	pos, err := NewHierarchical(nodes, edges).Compute()
	if err != nil {
		t.Fatal(err)
	}
	// Should work with NewNetworkGraph
	ng := NewNetworkGraph(nodes, edges, pos).WithDirected(true)
	svg := ng.SVG()
	if !strings.Contains(svg, "<circle") {
		t.Error("hierarchical positions should work with NetworkGraph")
	}
}

// === Circular Layout Tests ===

func TestCircularBasic(t *testing.T) {
	nodes := []string{"A", "B", "C", "D"}
	edges := [][2]string{{"A", "B"}, {"B", "C"}, {"C", "D"}, {"D", "A"}}
	pos := NewCircular(nodes, edges).Compute()
	if len(pos) != 4 {
		t.Errorf("expected 4 positions, got %d", len(pos))
	}
}

func TestCircularEqualAngles(t *testing.T) {
	nodes := []string{"A", "B", "C", "D"}
	pos := NewCircular(nodes, nil).Compute()

	cx, cy := 400.0, 300.0
	// All nodes should be equidistant from center
	var radii []float64
	for _, n := range nodes {
		p := pos[n]
		r := math.Sqrt((p.X-cx)*(p.X-cx) + (p.Y-cy)*(p.Y-cy))
		radii = append(radii, r)
	}
	for i := 1; i < len(radii); i++ {
		if math.Abs(radii[i]-radii[0]) > 1 {
			t.Errorf("nodes not equidistant: radii differ by %.1f", radii[i]-radii[0])
		}
	}
}

func TestCircularRadius(t *testing.T) {
	nodes := []string{"A", "B", "C"}
	pos := NewCircular(nodes, nil).WithRadius(300).Compute()
	cx, cy := 400.0, 300.0
	for _, n := range nodes {
		p := pos[n]
		r := math.Sqrt((p.X-cx)*(p.X-cx) + (p.Y-cy)*(p.Y-cy))
		if math.Abs(r-300) > 1 {
			t.Errorf("node %s at radius %.1f, expected 300", n, r)
		}
	}
}

func TestCircularDegreeSort(t *testing.T) {
	// C has highest degree
	nodes := []string{"A", "B", "C", "D"}
	edges := [][2]string{{"C", "A"}, {"C", "B"}, {"C", "D"}, {"A", "B"}}
	pos := NewCircular(nodes, edges).WithSortBy("degree").Compute()
	// C (degree 3) should be at top (angle = -π/2, highest Y at top of circle)
	// In our coordinate system, top = smallest Y
	if pos["C"].Y > pos["A"].Y && pos["C"].Y > pos["B"].Y {
		t.Error("highest degree node should be at top of circle")
	}
}

func TestCircularNameSort(t *testing.T) {
	nodes := []string{"D", "B", "A", "C"}
	pos := NewCircular(nodes, nil).WithSortBy("name").Compute()
	// A should be at angle 0 (top), B at π/2, etc.
	// Just verify it's deterministic
	pos2 := NewCircular(nodes, nil).WithSortBy("name").Compute()
	for _, n := range nodes {
		if pos[n].X != pos2[n].X || pos[n].Y != pos2[n].Y {
			t.Error("name sort should be deterministic")
		}
	}
}

func TestCircularEmpty(t *testing.T) {
	pos := NewCircular([]string{}, nil).Compute()
	if len(pos) != 0 {
		t.Error("empty should return empty positions")
	}
}

func TestCircularSingleNode(t *testing.T) {
	pos := NewCircular([]string{"A"}, nil).Compute()
	if len(pos) != 1 {
		t.Error("single node should return 1 position")
	}
}

func TestCircularCompatibleWithNetwork(t *testing.T) {
	nodes := []string{"A", "B", "C"}
	edges := [][2]string{{"A", "B"}, {"B", "C"}}
	pos := NewCircular(nodes, edges).Compute()
	ng := NewNetworkGraph(nodes, edges, pos)
	svg := ng.SVG()
	if !strings.Contains(svg, "<circle") {
		t.Error("circular positions should work with NetworkGraph")
	}
}

func TestCircularDeterminism(t *testing.T) {
	nodes := []string{"A", "B", "C", "D"}
	edges := [][2]string{{"A", "B"}, {"C", "D"}}
	compute := func() map[string]canvas.Point {
		return NewCircular(nodes, edges).WithRadius(200).Compute()
	}
	first := compute()
	for i := 0; i < 20; i++ {
		pos := compute()
		for _, n := range nodes {
			if pos[n].X != first[n].X || pos[n].Y != first[n].Y {
				t.Fatalf("circular not deterministic at iter %d, node %s", i, n)
			}
		}
	}
}

func TestCircularChainable(t *testing.T) {
	c := NewCircular([]string{"A", "B"}, nil).
		WithWidth(1000).WithHeight(800).
		WithRadius(250).WithSortBy("degree")
	pos := c.Compute()
	if len(pos) != 2 {
		t.Error("chained config should work")
	}
}
