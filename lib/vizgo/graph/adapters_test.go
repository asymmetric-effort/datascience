//go:build unit

package graph

import (
	"testing"

	"github.com/asymmetric-effort/datascience/lib/graphgo"
	"github.com/asymmetric-effort/datascience/lib/pgm/base"
)

func TestDiGraphAdapter(t *testing.T) {
	g := graphgo.NewDiGraph()
	g.AddNodes("A", "B", "C")
	g.AddEdge("A", "B")
	g.AddEdge("B", "C")

	adapter := FromDiGraph(g)

	if !adapter.IsDirected() {
		t.Error("DiGraphAdapter should be directed")
	}

	nodes := adapter.Nodes()
	if len(nodes) != 3 {
		t.Errorf("expected 3 nodes, got %d", len(nodes))
	}

	pairs := adapter.EdgePairs()
	if len(pairs) != 2 {
		t.Errorf("expected 2 edges, got %d", len(pairs))
	}
}

func TestGraphAdapter(t *testing.T) {
	g := graphgo.NewGraph()
	g.AddNode("X")
	g.AddNode("Y")
	g.AddNode("Z")
	g.AddEdge("X", "Y")
	g.AddEdge("Y", "Z")

	adapter := FromGraph(g)

	if adapter.IsDirected() {
		t.Error("GraphAdapter should not be directed")
	}

	nodes := adapter.Nodes()
	if len(nodes) != 3 {
		t.Errorf("expected 3 nodes, got %d", len(nodes))
	}

	pairs := adapter.EdgePairs()
	if len(pairs) != 2 {
		t.Errorf("expected 2 edges, got %d", len(pairs))
	}
}

func TestDAGAdapter(t *testing.T) {
	d := base.NewDAG()
	d.AddNodes("A", "B", "C")
	d.AddEdge("A", "B")
	d.AddEdge("A", "C")

	adapter := FromDAG(d)

	if !adapter.IsDirected() {
		t.Error("DAGAdapter should be directed")
	}

	nodes := adapter.Nodes()
	if len(nodes) != 3 {
		t.Errorf("expected 3 nodes, got %d", len(nodes))
	}

	pairs := adapter.EdgePairs()
	if len(pairs) != 2 {
		t.Errorf("expected 2 edges, got %d", len(pairs))
	}
}
