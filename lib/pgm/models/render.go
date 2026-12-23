package models

import (
	"errors"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
	vizgraph "github.com/asymmetric-effort/datascience/lib/vizgo/graph"
	"github.com/asymmetric-effort/datascience/lib/vizgo/png"
	"github.com/asymmetric-effort/datascience/lib/vizgo/svg"
)

// RenderSVG returns valid SVG string of the Bayesian network.
func (bn *BayesianNetwork) RenderSVG() (string, error) {
	if bn == nil || bn.dag == nil {
		return "", errors.New("nil model")
	}
	nodes := bn.Nodes()
	edges := bn.Edges()
	if len(nodes) == 0 {
		return "", errors.New("empty model")
	}

	pos, err := vizgraph.NewHierarchical(nodes, edges).Compute()
	if err != nil {
		return "", err
	}
	ng := vizgraph.NewNetworkGraph(nodes, edges, pos).
		WithDirected(true).WithLabels(true).WithTitle("Bayesian Network")
	return ng.SVG(), nil
}

// SaveSVG renders and saves the Bayesian network to an SVG file.
func (bn *BayesianNetwork) SaveSVG(filename string) error {
	svgStr, err := bn.RenderSVG()
	if err != nil {
		return err
	}
	r := svg.New(800, 600)
	_ = svgStr
	// Use the network graph's SaveSVG directly
	nodes := bn.Nodes()
	edges := bn.Edges()
	pos, err := vizgraph.NewHierarchical(nodes, edges).Compute()
	if err != nil {
		return err
	}
	ng := vizgraph.NewNetworkGraph(nodes, edges, pos).
		WithDirected(true).WithLabels(true).WithTitle("Bayesian Network")
	_ = r
	return ng.SaveSVG(filename)
}

// RenderPNG returns valid PNG bytes of the Bayesian network.
func (bn *BayesianNetwork) RenderPNG() ([]byte, error) {
	if bn == nil || bn.dag == nil {
		return nil, errors.New("nil model")
	}
	nodes := bn.Nodes()
	edges := bn.Edges()
	if len(nodes) == 0 {
		return nil, errors.New("empty model")
	}

	pos, err := vizgraph.NewHierarchical(nodes, edges).Compute()
	if err != nil {
		return nil, err
	}
	ng := vizgraph.NewNetworkGraph(nodes, edges, pos).
		WithDirected(true).WithLabels(true).WithTitle("Bayesian Network")
	r := png.New(800, 600)
	ng.Render(r)
	return r.PNG(), nil
}

// SavePNG renders and saves the Bayesian network to a PNG file.
func (bn *BayesianNetwork) SavePNG(filename string) error {
	if bn == nil || bn.dag == nil {
		return errors.New("nil model")
	}
	nodes := bn.Nodes()
	edges := bn.Edges()
	pos, err := vizgraph.NewHierarchical(nodes, edges).Compute()
	if err != nil {
		return err
	}
	ng := vizgraph.NewNetworkGraph(nodes, edges, pos).
		WithDirected(true).WithLabels(true).WithTitle("Bayesian Network")
	r := png.New(800, 600)
	ng.Render(r)
	return r.SavePNG(filename)
}

// RenderToCanvas renders the Bayesian network onto the given canvas.
func (bn *BayesianNetwork) RenderToCanvas(cv canvas.Canvas) error {
	if bn == nil || bn.dag == nil {
		return errors.New("nil model")
	}
	nodes := bn.Nodes()
	edges := bn.Edges()
	pos, err := vizgraph.NewHierarchical(nodes, edges).Compute()
	if err != nil {
		return err
	}
	ng := vizgraph.NewNetworkGraph(nodes, edges, pos).
		WithDirected(true).WithLabels(true)
	ng.Render(cv)
	return nil
}

// RenderSVG returns valid SVG string of the Markov network.
func (mn *MarkovNetwork) RenderSVG() (string, error) {
	if mn == nil {
		return "", errors.New("nil model")
	}
	nodes := mn.Nodes()
	edges := mn.Edges()
	if len(nodes) == 0 {
		return "", errors.New("empty model")
	}

	pos := vizgraph.NewForceDirected(nodes, edges).Compute()
	ng := vizgraph.NewNetworkGraph(nodes, edges, pos).
		WithDirected(false).WithLabels(true).WithTitle("Markov Network")
	return ng.SVG(), nil
}

// RenderSVG returns valid SVG string of the Naive Bayes model.
func (nb *NaiveBayes) RenderSVG() (string, error) {
	if nb == nil {
		return "", errors.New("nil model")
	}
	nodes := nb.Nodes()
	edges := nb.Edges()
	if len(nodes) == 0 {
		return "", errors.New("empty model")
	}

	// Use circular layout: class node at center, features around
	pos := vizgraph.NewCircular(nodes, edges).Compute()
	ng := vizgraph.NewNetworkGraph(nodes, edges, pos).
		WithDirected(true).WithLabels(true).WithTitle("Naive Bayes")
	return ng.SVG(), nil
}
