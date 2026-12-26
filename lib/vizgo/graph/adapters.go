package graph

import (
	"github.com/asymmetric-effort/datascience/lib/graphgo"
	"github.com/asymmetric-effort/datascience/lib/pgm/base"
)

// DiGraphAdapter wraps a graphgo.DiGraph for use with vizgo graph layouts.
type DiGraphAdapter struct {
	g *graphgo.DiGraph
}

// FromDiGraph creates a layout adapter from a graphgo.DiGraph.
func FromDiGraph(g *graphgo.DiGraph) *DiGraphAdapter {
	return &DiGraphAdapter{g: g}
}

// Nodes returns the graph's node names.
func (a *DiGraphAdapter) Nodes() []string { return a.g.Nodes() }

// IsDirected returns true for directed graphs.
func (a *DiGraphAdapter) IsDirected() bool { return true }

// EdgePairs returns edges as (from, to) string pairs.
func (a *DiGraphAdapter) EdgePairs() [][2]string {
	edges := a.g.Edges()
	pairs := make([][2]string, len(edges))
	for i, e := range edges {
		pairs[i] = [2]string{e.Src, e.Dst}
	}
	return pairs
}

// DAGAdapter wraps a pgm/base.DAG for use with vizgo graph layouts.
type DAGAdapter struct {
	d *base.DAG
}

// FromDAG creates a layout adapter from a pgm/base.DAG.
func FromDAG(d *base.DAG) *DAGAdapter {
	return &DAGAdapter{d: d}
}

// Nodes returns the DAG's node names.
func (a *DAGAdapter) Nodes() []string { return a.d.Nodes() }

// IsDirected returns true for DAGs.
func (a *DAGAdapter) IsDirected() bool { return true }

// EdgePairs returns edges as (from, to) string pairs.
func (a *DAGAdapter) EdgePairs() [][2]string {
	edges := a.d.Edges()
	pairs := make([][2]string, len(edges))
	for i, e := range edges {
		pairs[i] = [2]string{e.Src, e.Dst}
	}
	return pairs
}
