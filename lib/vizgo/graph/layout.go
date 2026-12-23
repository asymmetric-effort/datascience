// Package graph provides network/graph visualization with force-directed layout.
package graph

import (
	"math"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
)

// GraphData is the interface for graph input (supports both directed and undirected).
type GraphData interface {
	Nodes() []string
	IsDirected() bool
}

// EdgeProvider provides edges as (from, to) pairs.
type EdgeProvider interface {
	EdgePairs() [][2]string
}

// ForceDirectedConfig holds configuration for the layout engine.
type ForceDirectedConfig struct {
	Width      float64
	Height     float64
	Iterations int
	Seed       int64 // -1 = default circular init
	Padding    float64
}

// ForceDirectedLayout computes node positions using the Fruchterman-Reingold algorithm.
type ForceDirectedLayout struct {
	nodes  []string
	edges  [][2]string
	config ForceDirectedConfig
}

// NewForceDirected creates a layout engine from nodes and edge pairs.
func NewForceDirected(nodes []string, edges [][2]string) *ForceDirectedLayout {
	return &ForceDirectedLayout{
		nodes: nodes,
		edges: edges,
		config: ForceDirectedConfig{
			Width:      800,
			Height:     600,
			Iterations: 300,
			Seed:       -1,
			Padding:    40,
		},
	}
}

func (f *ForceDirectedLayout) WithWidth(w float64) *ForceDirectedLayout {
	f.config.Width = w
	return f
}
func (f *ForceDirectedLayout) WithHeight(h float64) *ForceDirectedLayout {
	f.config.Height = h
	return f
}
func (f *ForceDirectedLayout) WithIterations(n int) *ForceDirectedLayout {
	f.config.Iterations = n
	return f
}
func (f *ForceDirectedLayout) WithSeed(s int64) *ForceDirectedLayout {
	f.config.Seed = s
	return f
}

// Compute runs the force-directed algorithm and returns node positions.
func (f *ForceDirectedLayout) Compute() map[string]canvas.Point {
	n := len(f.nodes)
	if n == 0 {
		return map[string]canvas.Point{}
	}

	w := f.config.Width - 2*f.config.Padding
	h := f.config.Height - 2*f.config.Padding
	pad := f.config.Padding

	// Initialize positions
	pos := make(map[string]canvas.Point, n)
	if f.config.Seed >= 0 {
		// Pseudo-random init using seed
		rng := uint64(f.config.Seed)
		for _, node := range f.nodes {
			rng = rng*6364136223846793005 + 1442695040888963407
			px := float64(rng%10000) / 10000.0 * w
			rng = rng*6364136223846793005 + 1442695040888963407
			py := float64(rng%10000) / 10000.0 * h
			pos[node] = canvas.Point{X: pad + px, Y: pad + py}
		}
	} else {
		// Circular init (deterministic)
		for i, node := range f.nodes {
			angle := 2 * math.Pi * float64(i) / float64(n)
			pos[node] = canvas.Point{
				X: pad + w/2 + (w/2-10)*math.Cos(angle),
				Y: pad + h/2 + (h/2-10)*math.Sin(angle),
			}
		}
	}

	if n == 1 {
		pos[f.nodes[0]] = canvas.Point{X: pad + w/2, Y: pad + h/2}
		return pos
	}

	// Fruchterman-Reingold
	area := w * h
	k := math.Sqrt(area / float64(n)) // optimal distance
	temp := w / 10.0

	nodeIdx := make(map[string]int, n)
	for i, nd := range f.nodes {
		nodeIdx[nd] = i
	}

	dx := make([]float64, n)
	dy := make([]float64, n)

	for iter := 0; iter < f.config.Iterations; iter++ {
		// Reset displacement
		for i := range dx {
			dx[i] = 0
			dy[i] = 0
		}

		// Repulsive forces between all pairs
		for i := 0; i < n; i++ {
			for j := i + 1; j < n; j++ {
				pi := pos[f.nodes[i]]
				pj := pos[f.nodes[j]]
				ddx := pi.X - pj.X
				ddy := pi.Y - pj.Y
				dist := math.Sqrt(ddx*ddx + ddy*ddy)
				if dist < 0.01 {
					dist = 0.01
				}
				force := k * k / dist
				fx := ddx / dist * force
				fy := ddy / dist * force
				dx[i] += fx
				dy[i] += fy
				dx[j] -= fx
				dy[j] -= fy
			}
		}

		// Attractive forces along edges
		for _, edge := range f.edges {
			i, okI := nodeIdx[edge[0]]
			j, okJ := nodeIdx[edge[1]]
			if !okI || !okJ {
				continue
			}
			pi := pos[f.nodes[i]]
			pj := pos[f.nodes[j]]
			ddx := pi.X - pj.X
			ddy := pi.Y - pj.Y
			dist := math.Sqrt(ddx*ddx + ddy*ddy)
			if dist < 0.01 {
				dist = 0.01
			}
			force := dist * dist / k
			fx := ddx / dist * force
			fy := ddy / dist * force
			dx[i] -= fx
			dy[i] -= fy
			dx[j] += fx
			dy[j] += fy
		}

		// Apply displacement with temperature limit
		for i, nd := range f.nodes {
			disp := math.Sqrt(dx[i]*dx[i] + dy[i]*dy[i])
			if disp < 0.01 {
				continue
			}
			scale := math.Min(disp, temp) / disp
			p := pos[nd]
			p.X += dx[i] * scale
			p.Y += dy[i] * scale
			// Clamp to bounds
			p.X = math.Max(pad, math.Min(pad+w, p.X))
			p.Y = math.Max(pad, math.Min(pad+h, p.Y))
			pos[nd] = p
		}

		// Cool
		temp *= 0.95
	}

	return pos
}

// sortedNodes returns nodes in deterministic order.
func sortedNodes(nodes []string) []string {
	sorted := make([]string, len(nodes))
	copy(sorted, nodes)
	sort.Strings(sorted)
	return sorted
}
